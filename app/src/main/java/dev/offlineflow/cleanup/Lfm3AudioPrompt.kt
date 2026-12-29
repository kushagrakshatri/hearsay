package dev.offlineflow.cleanup

/**
 * System prompt builder and lightweight post-processing for single-model LFM3-Audio-2B
 * audio-to-clean-text dictation. Pure Kotlin (no Android dependencies) so it is JUnit-testable.
 */
object Lfm3AudioPrompt {
    const val MAX_VOCAB = 40
    /** Dictionary terms kept in the static Level-1 prefix, leaving room for on-screen names. */
    const val MAX_DICTIONARY = 32
    const val MAX_SCREEN_NAMES = 10

    const val VERBATIM_SYSTEM = "Perform ASR in English."

    private const val CLEAN_BASE =
        "Transcribe the spoken English audio into clean, ready-to-send text. " +
            "Keep the speaker's words, meaning, and tone. " +
            "Remove filler words (um, uh, er, hmm), stutters, and false starts. " +
            "Apply spoken self-corrections. " +
            "Use proper capitalization, punctuation, and natural digits for numbers and times. " +
            "Never drop meaning words, and never answer, reply to, or comment on what was said. " +
            "Output only the cleaned text."

    private const val CASUAL_NOTE = " Keep a natural casual tone for texting."
    private const val POLISHED_NOTE = " Use complete sentences with polished punctuation."

    /**
     * System prompt split into a cacheable static prefix (style rules + saved dictionary, constant
     * across apps/screens) and a small dynamic tail (additional on-screen names only).
     */
    data class SplitPrompt(val staticSystem: String, val dynamicSystem: String)

    private fun baseFor(style: Style): String = when (style) {
        Style.VERBATIM -> VERBATIM_SYSTEM
        Style.CASUAL -> CLEAN_BASE + CASUAL_NOTE
        Style.POLISHED -> CLEAN_BASE + POLISHED_NOTE
    }

    /**
     * Builds the LFM3-Audio system prompt for [style], appending up to [MAX_VOCAB] deduplicated
     * dictionary terms and on-screen names when non-empty. Whole-clip fallback uses this single
     * sentence; streaming uses [splitSystemPrompt] so the dictionary prefix stays cacheable.
     */
    fun systemPrompt(
        style: Style,
        dictionary: List<String> = emptyList(),
        screenNames: List<String> = emptyList(),
    ): String {
        val base = baseFor(style)
        val dictTerms = Lfm3Vocab.dictionaryTerms(dictionary, MAX_DICTIONARY)
        val remaining = (MAX_VOCAB - dictTerms.size).coerceIn(0, MAX_SCREEN_NAMES)
        val extraNames = Lfm3Vocab.screenNames(screenNames, dictTerms, remaining)
        val terms = dictTerms + extraNames
        if (terms.isEmpty()) return base
        return "$base\nThe speaker uses these words and names; spell them exactly like this if spoken: ${terms.joinToString(", ")}."
    }

    /**
     * Splits the system prompt into:
     * - [SplitPrompt.staticSystem]: style base rules + saved [dictionary] (up to [MAX_VOCAB] terms,
     *   normalized, deduplicated, sorted). Independent of [screenNames] so the KV snapshot stays
     *   valid across screens.
     * - [SplitPrompt.dynamicSystem]: only additional [screenNames] not already in [dictionary]
     *   (deduplicated, capped at [MAX_SCREEN_NAMES] and so total vocab <= [MAX_VOCAB]), formatted as
     *   `"\nOn-screen names: Name1, Name2."` or `""` when empty.
     */
    fun splitSystemPrompt(
        style: Style,
        dictionary: List<String> = emptyList(),
        screenNames: List<String> = emptyList(),
    ): SplitPrompt {
        val base = baseFor(style)
        val dictTerms = Lfm3Vocab.dictionaryTerms(dictionary, MAX_DICTIONARY)
        val staticSystem = if (dictTerms.isEmpty()) {
            base
        } else {
            "$base\nThe speaker uses these words and names; spell them exactly like this if spoken: ${dictTerms.joinToString(", ")}."
        }
        val remaining = (MAX_VOCAB - dictTerms.size).coerceIn(0, MAX_SCREEN_NAMES)
        if (remaining == 0 || screenNames.isEmpty()) {
            return SplitPrompt(staticSystem, "")
        }
        val extraNames = Lfm3Vocab.screenNames(screenNames, dictTerms, remaining)
        val dynamicSystem = if (extraNames.isEmpty()) {
            ""
        } else {
            "\nOn-screen names: ${extraNames.joinToString(", ")}."
        }
        return SplitPrompt(staticSystem, dynamicSystem)
    }

    /**
     * Testing telemetry ("names_vocab"): counts of dictionary terms and on-screen names that reached
     * the prompt. Uses the same [Lfm3Vocab] selection as [splitSystemPrompt]. Never includes the
     * actual on-screen names.
     */
    fun vocabReport(
        dictionary: List<String>,
        screenNames: List<String>,
        split: SplitPrompt,
        screenNamesLate: Boolean = false,
        screenNamesFromCache: Boolean = false,
    ): Map<String, Any> {
        val dictTerms = Lfm3Vocab.dictionaryTerms(dictionary, MAX_DICTIONARY)
        val extra = Lfm3Vocab.screenNames(
            screenNames,
            dictTerms,
            (MAX_VOCAB - dictTerms.size).coerceIn(0, MAX_SCREEN_NAMES),
        )
        val shown = if (split.dynamicSystem.isEmpty()) 0 else extra.size
        return linkedMapOf(
            "dictionary_terms" to dictionary.size,
            "dictionary_in_prompt" to dictTerms.size,
            "screen_names_seen" to screenNames.size,
            "screen_names_in_prompt" to shown,
            "screen_names_late" to screenNamesLate,
            "screen_names_from_cache" to screenNamesFromCache,
        )
    }

    /** Level-1 / Level-2 prefix-cache keys for the split prompt of this style + vocabulary. */
    fun prefixCacheKeys(
        style: Style,
        dictionary: List<String> = emptyList(),
        screenNames: List<String> = emptyList(),
    ): Pair<String, String> {
        val split = splitSystemPrompt(style, dictionary, screenNames)
        return Lfm3Vocab.staticCacheKey(split.staticSystem) to
            Lfm3Vocab.fullCacheKey(split.staticSystem, split.dynamicSystem)
    }

    /** Lightweight cleanup for live-streamed partial text (strip leading whitespace / wrapping quote). */
    fun cleanPartial(raw: String): String {
        var t = raw.trimStart()
        if (t.startsWith("\"")) {
            t = t.substring(1).trimStart()
            if (t.endsWith("\"") && t.count { it == '"' } == 1) {
                t = t.dropLast(1)
            }
        }
        return t
    }

    /**
     * Deduplicates [dictionary] and [screenNames] case-insensitively, preferring entries with
     * explicit casing (mixed/uppercase over all-lowercase) and capping at [maxTerms].
     */
    fun mergeVocab(
        dictionary: List<String>,
        screenNames: List<String> = emptyList(),
        maxTerms: Int = MAX_VOCAB,
    ): List<String> {
        if (maxTerms <= 0) return emptyList()
        val chosen = LinkedHashMap<String, String>()
        for (raw in dictionary.asSequence() + screenNames.asSequence()) {
            val clean = raw.trim().replace(Regex("\\s+"), " ")
            if (clean.isEmpty()) continue
            val key = clean.lowercase()
            val prev = chosen[key]
            if (prev == null) {
                chosen[key] = clean
            } else if (Lfm3Vocab.casingScore(clean) > Lfm3Vocab.casingScore(prev)) {
                chosen[key] = clean
            }
        }
        return chosen.values.take(maxTerms)
    }

    /** Light post-pass matching Hearsay's style conventions (strip wrapping quotes; drop trailing period on short casual line). */
    fun postProcess(text: String, style: Style): String {
        var t = text.trim()
        if (t.length > 1 && t.first() == '"' && t.last() == '"' && t.count { it == '"' } == 2) {
            t = t.substring(1, t.length - 1).trim()
        }
        if (style == Style.CASUAL && t.endsWith(".") && !t.endsWith("..") && t.count { it in ".!?" } == 1) {
            t = t.dropLast(1)
        }
        return t
    }

    /** Sensible generation budget proportional to clip length (~6 tokens/sec + headroom). */
    fun maxTokensFor(audioSamples: Int, sampleRate: Int = 16_000): Int {
        val secs = if (sampleRate > 0) audioSamples / sampleRate else 0
        return (secs * 6 + 96).coerceIn(128, 1024)
    }
}
