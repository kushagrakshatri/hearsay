package dev.offlineflow.asr

import java.io.File

/**
 * Formats user vocabulary (dictionary + on-screen names) into pre-tokenized BPE hotword lines
 * for sherpa-onnx's `OnlineRecognizer.createStream(hotwords)` with `modified_beam_search`.
 *
 * Nemotron's sherpa-onnx export ships `tokens.txt` (SentencePiece BPE tokens with `▁` word prefix)
 * without a separate `bpe.vocab` file. Greedy longest-match over `tokens.txt` produces valid token
 * sequences directly, with zero extra model files.
 */
class BpeHotwords(private val vocab: Set<String>) {
    private val maxLen: Int = vocab.maxOfOrNull { it.length } ?: 0

    /**
     * Tokenizes [phrase] into BPE pieces from [vocab], or returns null if any character cannot be
     * covered. Tries exact casing first (Nemotron is case-sensitive), then lowercase for words
     * whose capitalized form isn't representable.
     */
    fun tokenize(phrase: String): List<String>? {
        val words = phrase.trim().split(WHITESPACE).filter { it.isNotEmpty() }
        if (words.isEmpty() || maxLen == 0) return null
        val out = ArrayList<String>(words.size * 2)
        for (w in words) {
            val pieces = splitWord(WORD_PREFIX + w) ?: splitWord(WORD_PREFIX + w.lowercase()) ?: return null
            out += pieces
        }
        return out
    }

    /**
     * Formats up to [maxPhrases] unique phrases into sherpa-onnx hotwords text (`tok1 tok2 :score`
     * per line). Skips very short (<3 chars) terms to avoid false boosts on common function words.
     */
    fun format(phrases: Iterable<String>, score: Float = DEFAULT_SCORE, maxPhrases: Int = MAX_PHRASES): String {
        if (vocab.isEmpty()) return ""
        val seen = LinkedHashSet<String>()
        val lines = ArrayList<String>()
        for (raw in phrases) {
            val clean = raw.trim().replace(WHITESPACE, " ")
            if (clean.length < MIN_PHRASE_LEN) continue
            if (!seen.add(clean.lowercase())) continue
            val pieces = tokenize(clean) ?: continue
            lines += "${pieces.joinToString(" ")} :$score"
            if (lines.size >= maxPhrases) break
        }
        return lines.joinToString("\n")
    }

    private fun splitWord(s: String): List<String>? {
        val out = ArrayList<String>()
        var i = 0
        while (i < s.length) {
            var matched: String? = null
            val limit = minOf(s.length, i + maxLen)
            for (end in limit downTo i + 1) {
                val sub = s.substring(i, end)
                if (sub in vocab) {
                    matched = sub
                    break
                }
            }
            if (matched == null) return null
            out += matched
            i += matched.length
        }
        return out
    }

    companion object {
        private const val WORD_PREFIX = "\u2581" // SentencePiece ▁
        private val WHITESPACE = Regex("\\s+")
        const val DEFAULT_SCORE = 1.5f
        const val MAX_PHRASES = 64
        const val MIN_PHRASE_LEN = 3

        fun fromTokensFile(file: File): BpeHotwords {
            if (!file.exists()) return BpeHotwords(emptySet())
            val set = HashSet<String>(2048)
            file.forEachLine { line ->
                val sp = line.indexOf(' ')
                val tok = (if (sp > 0) line.substring(0, sp) else line).trim()
                if (tok.isNotEmpty() && tok != "<blk>" && tok != "<unk>") set += tok
            }
            return BpeHotwords(set)
        }
    }
}
