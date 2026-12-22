package dev.offlineflow.cleanup

/**
 * System prompt builder and lightweight post-processing for single-model LFM3-Audio-2B
 * audio-to-clean-text dictation. Pure Kotlin (no Android dependencies) so it is JUnit-testable.
 */
object Lfm3AudioPrompt {
    const val MAX_VOCAB = 40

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
     * Builds the LFM3-Audio system prompt for [style], appending up to [MAX_VOCAB] deduplicated
     * dictionary terms and on-screen names when non-empty.
     */
    fun systemPrompt(
        style: Style,
        dictionary: List<String> = emptyList(),
        screenNames: List<String> = emptyList(),
    ): String {
        val base = when (style) {
            Style.VERBATIM -> VERBATIM_SYSTEM
            Style.CASUAL -> CLEAN_BASE + CASUAL_NOTE
            Style.POLISHED -> CLEAN_BASE + POLISHED_NOTE
        }
        val terms = mergeVocab(dictionary, screenNames)
        if (terms.isEmpty()) return base
        return "$base\nThe speaker uses these words and names; spell them exactly like this if spoken: ${terms.joinToString(", ")}."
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
            } else if (casingScore(clean) > casingScore(prev)) {
                chosen[key] = clean
            }
        }
        return chosen.values.take(maxTerms)
    }

    /** Prefers mixed/exact casing (e.g. "GitHub", "Kushagra") over all-lowercase ("github"). */
    private fun casingScore(s: String): Int {
        val hasUpper = s.any { it.isUpperCase() }
        val hasLower = s.any { it.isLowerCase() }
        return when {
            hasUpper && hasLower -> 2
            hasUpper -> 1
            else -> 0
        }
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
