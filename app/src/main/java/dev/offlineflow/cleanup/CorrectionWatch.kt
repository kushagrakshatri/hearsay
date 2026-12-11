package dev.offlineflow.cleanup

/** A real fix the user made to what Hearsay typed: [typed] → [now], [distance] characters apart. */
data class Correction(val typed: String, val now: String, val distance: Int, val similarity: Double)

/**
 * Remembers the last thing Hearsay inserted into a field, so once the user is done fixing it
 * we can see what they changed. Only the inserted stretch is compared, never the rest of the field.
 *
 * The field is watched as it changes ([observe]) and the last state that still reads as a fix of
 * the inserted words is kept. Sending the message (the box empties), retyping something unrelated,
 * or leaving the field ends the watch without touching that snapshot, so a fix made just before
 * sending is still seen, and an emptied box is never mistaken for one.
 */
class CorrectionWatch(private val maxAgeMs: Long = 5 * 60_000L) {
    private var target: Any? = null
    private var before = ""
    private var piece = ""
    private var after = ""
    private var at = 0L
    // The last state that read as a fix, and whether the stretch is gone (sent, cleared, replaced).
    private var snapshot: Correction? = null
    private var closed = false

    val watching: Any? get() = target

    /** [full] is the field's text right after inserting [piece] at [start]. */
    fun begin(field: Any, full: String, start: Int, piece: String, now: Long) {
        clear()
        if (piece.isBlank() || start < 0 || start + piece.length > full.length || full.substring(start, start + piece.length) != piece) return
        this.target = field; this.piece = piece; at = now
        before = full.substring(0, start); after = full.substring(start + piece.length)
    }

    /** The field's text changed to [current]: keep it when it reads as a fix of the inserted words. */
    fun observe(field: Any, current: String, now: Long) {
        if (target == null || target != field || closed) return
        if (now - at > maxAgeMs) { closed = true; return }
        when (val s = judge(current)) {
            State.Gone -> closed = true
            State.Same -> snapshot = null // put back as it was: nothing to report
            State.Partway -> {}           // more words typed after it, or part-way through clearing it
            is State.Fixed -> snapshot = s.c
        }
    }

    /**
     * The fix to report, after a last look at [current] (null when the field can't be read any more),
     * or null when the inserted words were left alone, the field was sent or cleared, or it's too old.
     */
    fun edited(field: Any, current: String?, now: Long): Correction? {
        if (target == null || target != field) return null
        if (current != null) observe(field, current, now)
        return snapshot
    }

    fun clear() { target = null; piece = ""; before = ""; after = ""; snapshot = null; closed = false }

    private sealed class State {
        object Gone : State()
        object Same : State()
        object Partway : State()
        class Fixed(val c: Correction) : State()
    }

    private fun judge(current: String): State {
        // Typing after the insert at the end of the field is fine: it's just more words.
        val afterOk = after.isEmpty() || current.endsWith(after)
        if (!current.startsWith(before) || !afterOk || current.length < before.length + after.length)
            // Box emptied (sent): done. Otherwise the user is editing around it; keep watching.
            return if (current.isBlank()) State.Gone else State.Partway
        val middle = current.substring(before.length, current.length - after.length)
        if (middle == piece) return State.Same
        val typed = piece.trim(); val now = middle.trim()
        if (now.isEmpty()) return State.Gone // sent or cleared
        if (now == typed) return State.Same  // only the spacing around it changed
        // Whole words added after it (the user kept typing), or backspacing that has only cut it short so far.
        if (now.startsWith(typed) && (!typed.last().isLetterOrDigit() || !now[typed.length].isLetterOrDigit())) return State.Partway
        if (typed.startsWith(now)) return State.Partway
        val c = compare(typed, now) ?: return State.Gone
        return if (c.similarity >= MIN_SIMILARITY) State.Fixed(c) else State.Gone
    }

    companion object {
        /** A fix keeps at least half the characters; below that it's a different message, not an edit. */
        const val MIN_SIMILARITY = 0.5
        private const val MAX_LEN = 4000

        /** Character edit distance and 1 − distance / longer length; null for texts too long to compare. */
        fun compare(typed: String, now: String): Correction? {
            if (typed.length > MAX_LEN || now.length > MAX_LEN) return null
            val d = distance(typed, now)
            val longer = maxOf(typed.length, now.length)
            return Correction(typed, now, d, if (longer == 0) 1.0 else 1.0 - d.toDouble() / longer)
        }

        fun distance(a: String, b: String): Int {
            if (a == b) return 0
            if (a.isEmpty()) return b.length
            if (b.isEmpty()) return a.length
            var prev = IntArray(b.length + 1) { it }
            var cur = IntArray(b.length + 1)
            for (i in 1..a.length) {
                cur[0] = i
                for (j in 1..b.length) {
                    val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                    cur[j] = minOf(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
                }
                val t = prev; prev = cur; cur = t
            }
            return prev[b.length]
        }
    }
}
