package dev.offlineflow.core

/** Whether a dictation that landed has anything to undo. */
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
}
