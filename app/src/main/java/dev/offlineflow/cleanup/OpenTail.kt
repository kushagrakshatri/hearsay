package dev.offlineflow.cleanup

/**
 * Live cleanup that never cleans a fragment alone (testing switch "Sentence-by-sentence live
 * cleanup"). Measured on 40 replayed streams (tools/eval/seams, arm B2): word error 0.056 vs 0.078
 * for cleaning each pause-cut piece alone, deleted words 81 vs 126, wrong sentence breaks 30 vs 89.
 *
 * Each new piece is cleaned together with the raw words not yet committed (the open tail), with a
 * prompt that allows an unfinished ending. Every sentence the model closed before its last one is
 * committed (the model saw what followed it); the raw words behind the last sentence stay open.
 * Nothing here is decided by word lists: the model's own sentence ends decide the seams, and raw
 * words are matched to them by alignment.
 *
 * Re-cleaning the open tail would mean writing the same words again each time, so the start of the
 * answer is given to the model instead (answer prefill): words that came out the same in two
 * cleans in a row, except the last [LAG] (a correction often reaches back a few words), are fixed
 * and only the rest is written. A fuse commits the tail at [FUSE] raw words to protect the 2048-token
 * context; there is no word cap otherwise.
 *
 * [clean]: (input, answerStart) -> the model's whole answer, normally beginning with answerStart;
 * null when it failed or looked wrong (the rules text is kept then). Not thread-safe.
 */
class OpenTail(private val clean: (input: String, answerStart: String) -> String?) {
    private val committed = ArrayList<String>()
    private var openRaw = ""
    private var out = ""
    private var fixed: List<String> = emptyList()
    private val seen = ArrayList<String>()

    /** For diagnostics: raw words still open, words given to the model on the last call, fuse trips, model calls. */
    var openWords = 0; private set
    var fixedWords = 0; private set
    var fuseTrips = 0; private set
    var calls = 0; private set

    /** How many pieces this tail has taken in. */
    val pieceCount: Int get() = seen.size

    /**
     * True when [pieces] carry on the ones taken in so far (same dictation): each piece seen has the
     * same number of words and the same first word (dictionary fixes may respell words in between).
     */
    fun continues(pieces: List<String>): Boolean =
        pieces.size >= seen.size && seen.indices.all {
            val a = words(seen[it]); val b = words(pieces[it])
            a.size == b.size && a.firstOrNull()?.let(::norm) == b.firstOrNull()?.let(::norm)
        }

    /** Takes in the pieces not seen yet. */
    fun add(pieces: List<String>) {
        for (p in pieces.drop(seen.size)) { seen += p; step(p.trim()) }
    }

    /**
     * The text so far. The open tail was cleaned as a fragment, so it may end with no punctuation:
     * with [finalPeriod], a tail ending in a letter or digit gets a period (the speaker is done).
     */
    fun text(finalPeriod: Boolean = true): String {
        val t = Joins.join(committed + listOfNotNull(out.takeIf { it.isNotBlank() }), period = true)
        return if (finalPeriod && t.isNotEmpty() && t.last().isLetterOrDigit()) "$t." else t
    }

    private fun step(piece: String) {
        if (piece.isEmpty()) return
        openRaw = if (openRaw.isEmpty()) piece else Joins.join(listOf(openRaw, piece))
        val input = RulesCleaner.open(openRaw)
        val prev = words(out)
        val start = fixed.joinToString(" ")
        calls++
        val got = if (input.isBlank()) "" else if (words(input).size < 3) input else clean(input, start)
        val next = got?.takeIf { it.isNotBlank() } ?: input
        if (next === input) fixed = emptyList()
        else {
            val nw = words(next)
            var k = 0
            while (k < prev.size && k < nw.size && prev[k] == nw[k]) k++
            fixed = nw.take((k).coerceAtMost(nw.size - LAG).coerceAtLeast(0))
        }
        fixedWords = words(start).size
        out = next
        commitClosed()
        if (words(openRaw).size >= FUSE) {
            fuseTrips++
            committed += out; openRaw = ""; out = ""; fixed = emptyList()
        }
        openWords = words(openRaw).size
    }

    /** Commits every sentence before the last; the raw words behind the last one stay open. */
    private fun commitClosed() {
        val sents = SENT_SPLIT.split(out.trim())
        if (sents.size < 2) return
        val last = sents.last()
        val k = rawStart(last, openRaw) ?: return
        if (k <= 0) return
        val done = sents.dropLast(1).joinToString(" ")
        committed += done
        openRaw = words(openRaw).drop(k).joinToString(" ")
        val n = words(done).size
        fixed = if (fixed.size > n) fixed.drop(n) else emptyList()
        out = last
    }

    companion object {
        /** The newest words never fixed, so the model can still rework them. */
        const val LAG = 4
        /** Raw words in the open tail that commit it regardless (context safety, not a seam rule). */
        const val FUSE = 200

        private val SENT_SPLIT = Regex("(?<=[.!?])['\"\u201d)]?\\s+(?=[A-Z0-9\"'])")

        fun words(s: String): List<String> = s.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }

        private fun norm(w: String) = w.trim('.', ',', '!', '?', ';', ':', '"', '\'').lowercase()

        /**
         * Index in [raw]'s words where the cleaned [sentence] begins, from the first block of words
         * the two share (difflib's matching blocks), or null when they share none.
         */
        fun rawStart(sentence: String, raw: String): Int? {
            val a = words(raw).map(::norm); val b = words(sentence).map(::norm)
            val (ai, bi) = firstBlock(a, b) ?: return null
            return (ai - bi).coerceAtLeast(0)
        }

        /** Start of the first matching block of a longest-match alignment (as difflib.get_matching_blocks()[0]). */
        private fun firstBlock(a: List<String>, b: List<String>): Pair<Int, Int>? {
            fun longest(alo: Int, ahi: Int, blo: Int, bhi: Int): Triple<Int, Int, Int> {
                var best = Triple(alo, blo, 0)
                var lens = HashMap<Int, Int>()
                for (i in alo until ahi) {
                    val next = HashMap<Int, Int>()
                    for (j in blo until bhi) if (a[i] == b[j]) {
                        val l = (lens[j - 1] ?: 0) + 1
                        next[j] = l
                        if (l > best.third) best = Triple(i - l + 1, j - l + 1, l)
                    }
                    lens = next
                }
                return best
            }
            // Recurse to the left of each longest match until the leftmost block is found.
            var alo = 0; var ahi = a.size; var blo = 0; var bhi = b.size
            var found: Pair<Int, Int>? = null
            while (alo < ahi && blo < bhi) {
                val (i, j, n) = longest(alo, ahi, blo, bhi)
                if (n == 0) break
                found = i to j
                ahi = i; bhi = j
            }
            return found
        }
    }
}
