package dev.offlineflow.cleanup

/**
 * Collects the user's dictionary and on-screen names for the LFM3-Audio-2B prompt.
 * Pure Kotlin (no Android types) so collection, bounds, and prefix-cache keys are JUnit-testable.
 *
 * The static dictionary prefix is sorted so equivalent dictionaries share a Level-1 KV snapshot.
 * On-screen names keep ScreenNames' frequency ranking when capping, then sort so the same set
 * of names shares a Level-2 snapshot even if the accessibility walk reports them in a new order.
 */
object Lfm3Vocab {
    const val MIN_TERM_CHARS = 2
    const val MAX_TERM_CHARS = 40

    /**
     * How long streaming waits for the floating-mic / IME name read before opening the LFM3 stream.
     * The previous 100 ms window often expired while the accessibility tree was still being walked,
     * so the model never saw on-screen names. Audio hops queue until the stream opens.
     */
    const val SCREEN_NAMES_WAIT_MS = 300L

    private val WS = Regex("\\s+")

    /** Trim, collapse whitespace, and drop terms that cannot be spoken as a name or jargon word. */
    fun normalize(raw: String): String? {
        val clean = raw.trim().replace(WS, " ")
        if (clean.length < MIN_TERM_CHARS || clean.length > MAX_TERM_CHARS) return null
        if (clean.none { it.isLetterOrDigit() }) return null
        return clean
    }

    /**
     * Case-insensitive dedupe that keeps the first-seen slot and prefers mixed/exact casing
     * ("GitHub" over "github"). Empty / too-short / too-long entries are dropped.
     */
    fun dedupe(terms: List<String>): List<String> {
        val chosen = LinkedHashMap<String, String>()
        for (raw in terms) {
            val clean = normalize(raw) ?: continue
            val key = clean.lowercase()
            val prev = chosen[key]
            if (prev == null || casingScore(clean) > casingScore(prev)) chosen[key] = clean
        }
        return chosen.values.toList()
    }

    /**
     * Dictionary spellings for the cacheable static prompt (up to [maxTerms]).
     * When the dictionary is larger than the cap, name-like and recently learned entries win so a
     * newly corrected "Hark" / "Mugdha" / "BotArk" is not dropped behind older jargon. The selected
     * terms are then sorted case-insensitively so reordering the dictionary does not bust Level-1.
     */
    fun dictionaryTerms(spellings: List<String>, maxTerms: Int = Lfm3AudioPrompt.MAX_DICTIONARY): List<String> {
        if (maxTerms <= 0) return emptyList()
        val deduped = dedupe(spellings)
        val selected = if (deduped.size <= maxTerms) {
            deduped
        } else {
            deduped.mapIndexed { index, term -> Triple(term, index, priority(term, index)) }
                .sortedWith(
                    compareByDescending<Triple<String, Int, Int>> { it.third }
                        .thenByDescending { it.second },
                )
                .take(maxTerms)
                .map { it.first }
        }
        return selected.sortedWith(compareBy<String> { it.lowercase() }.thenBy { it })
    }

    /**
     * Extra on-screen names not already in [dictionary], capped at [maxNames]. Frequency order from
     * [ScreenNames] is preserved while capping; the kept names are then sorted for a stable Level-2 key.
     */
    fun screenNames(
        names: List<String>,
        dictionary: List<String> = emptyList(),
        maxNames: Int = Lfm3AudioPrompt.MAX_SCREEN_NAMES,
    ): List<String> {
        if (maxNames <= 0) return emptyList()
        val dictKeys = dictionary.mapTo(HashSet(dictionary.size * 2)) { it.lowercase() }
        val extra = dedupe(names).filter { it.lowercase() !in dictKeys }.take(maxNames)
        return extra.sortedWith(compareBy<String> { it.lowercase() }.thenBy { it })
    }

    /**
     * Level-1 cache identity: the static system prompt (style rules + saved dictionary). Independent
     * of on-screen names so switching apps does not rebuild the dictionary prefix.
     */
    fun staticCacheKey(staticSystem: String): String = staticSystem

    /**
     * Level-2 cache identity: static prefix + dynamic on-screen tail, matching native
     * `make_full_prefix_key` (`static`, NUL, `dynamic`).
     */
    fun fullCacheKey(staticSystem: String, dynamicSystem: String): String =
        staticSystem + "\u0000" + dynamicSystem

    /** Prefers mixed/exact casing (e.g. "GitHub", "Kushagra") over all-lowercase ("github"). */
    fun casingScore(s: String): Int {
        val hasUpper = s.any { it.isUpperCase() }
        val hasLower = s.any { it.isLowerCase() }
        return when {
            hasUpper && hasLower -> 2
            hasUpper -> 1
            else -> 0
        }
    }

    /**
     * Higher is kept when the dictionary exceeds [Lfm3AudioPrompt.MAX_VOCAB]. Recency is the
     * dictionary index (learned words are appended). Name-like casing and digits outrank plain
     * lowercase words so "AGY" / "BART" / "BotArk" survive a large dictionary.
     */
    internal fun priority(term: String, index: Int): Int {
        var score = index
        val hasUpper = term.any { it.isUpperCase() }
        val hasLower = term.any { it.isLowerCase() }
        when {
            hasUpper && hasLower -> score += 1_000
            hasUpper -> score += 800
        }
        if (term.any { it.isDigit() }) score += 200
        if (term.any { it == '-' || it == ' ' }) score += 50
        return score
    }
}
