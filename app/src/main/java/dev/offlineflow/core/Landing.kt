package dev.offlineflow.core

/** What happened to a dictation at the moment it should land in the text box. */
object Landing {
    private val PUNCTUATION = Regex("[^\\p{L}\\p{M}\\p{N}\\s'$%@#&+=/-]+|(?<!\\p{N})[-/]|[-/](?!\\p{N})")
    private val SPACES = Regex("\\s+")

    private fun words(s: String) =
        s.lowercase().replace('\u2019', '\'').replace(PUNCTUATION, " ").trim().split(SPACES)

    /**
     * Whether cleanup changed what was said, so "Undo" has something to give back. Spacing, capitals and
     * sentence punctuation alone don't count.
     */
    fun cleanupChanged(raw: String, inserted: String): Boolean =
        raw.isNotBlank() && words(raw) != words(inserted)

    /**
     * Whether an accepted set-text or paste really changed the box. [before] is the text before writing,
     * [updated] what it should become, [now] what the box holds (null: it can't be read any more, so
     * don't call that a failure, or a retry could type everything twice).
     */
    fun landed(before: String, updated: String, now: String?): Boolean =
        now == null || updated == before || now != before
}
