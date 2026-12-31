package dev.offlineflow.core

/** The one text box a dictation is meant for, as [Delivery] sees it. */
interface TextBox {
    data class Field(val text: String, val selStart: Int, val selEnd: Int)

    /** What the box holds now (not its hint), or null when it can't be read. */
    fun read(): Field?
    /** Still the box the user is in: the same view on the same screen. */
    fun focused(): Boolean
    fun set(value: String): Boolean
    fun select(start: Int, end: Int)
    fun paste(piece: String): Boolean
}

/**
 * Writes one dictation into one [box] and only says it landed when the box reads back what was meant.
 * It never writes over text it didn't put there, and never into a box the user has left.
 */
class Delivery(private val box: TextBox, private val pause: suspend (Long) -> Unit) {
    enum class Result {
        /** The box reads what was meant. */
        LANDED,
        /** The box holds none of it, so writing it again can't type it twice. */
        REJECTED,
        /** Something else is there (cut short, edited by the user) or the box can't be read. Don't retry. */
        UNCONFIRMED,
        /** The user is in another box. Nothing was written there. */
        MOVED,
    }

    /**
     * [piece] was to go in at [start], making the box read [expected]; [after] is what it did read. [base] is the box
     * before this dictation and [left] how it was left, for a retry. [ignored]: the app said yes to set-text and did
     * nothing, so only paste will do.
     */
    class Outcome(
        val result: Result, val piece: String = "", val start: Int = 0, val expected: String? = null,
        val after: String? = null, val base: TextBox.Field? = null, val left: String? = null, val ignored: Boolean = false,
    )

    private var base: TextBox.Field? = null
    /** Every value written as a live preview: the box reading one of these is still only ours. */
    private val written = ArrayList<String>()

    private fun ours(now: String) = base?.let { same(now, it.text) } == true || written.any { same(now, it) }

    /** Shows [words] at the cursor while the model is still writing. False: stop previewing. */
    fun preview(words: String): Boolean {
        if (!box.focused()) return false
        val now = box.read() ?: return false
        // A selection is replaced by the final words only, never previewed over.
        val at = base ?: now.takeIf { it.selStart == it.selEnd } ?: return false
        if (base != null && !ours(now.text)) return false
        val before = at.text.substring(0, at.selStart)
        val piece = spaced(before, words)
        val value = before + piece + at.text.substring(at.selEnd)
        if (!box.set(value)) return false
        base = at
        written += value
        box.select(before.length + piece.length, before.length + piece.length)
        return true
    }

    /** Takes our preview back out, if the box still holds nothing but that. */
    fun restore() {
        val at = base ?: return
        if (written.isEmpty()) return
        val now = box.read() ?: return
        if (ours(now.text) && box.set(at.text)) box.select(at.selStart, at.selEnd)
    }

    /** Replaces the selection (or inserts at the cursor) with [words]; pastes when set-text is refused. */
    suspend fun commit(words: String, pasteOnly: Boolean = false, onWritten: () -> Unit = {}): Outcome {
        if (!box.focused()) {
            restore()
            return Outcome(Result.MOVED, base = base, left = box.read()?.text)
        }
        val previewed = written.isNotEmpty()
        // Nothing written yet: a box we can't read is simply one that got nothing.
        val now = box.read()
            ?: return Outcome(if (previewed) Result.UNCONFIRMED else Result.REJECTED, base = base)
        // The user typed over the preview: leave their draft exactly as it is.
        if (previewed && !ours(now.text)) return Outcome(Result.UNCONFIRMED, base = base, left = now.text)
        // Without a preview, the box as it is now (with any edits made meanwhile) is what we add to.
        val at = if (previewed) base!! else now
        val before = at.text.substring(0, at.selStart)
        val piece = spaced(before, words)
        val expected = before + piece + at.text.substring(at.selEnd)
        val set = !pasteOnly && box.set(expected)
        var accepted = set
        if (set) box.select(before.length + piece.length, before.length + piece.length)
        else {
            restore()
            // Paste only into a clean box: on top of a preview it would type the words twice.
            if (!previewed || box.read()?.text?.let { same(it, at.text) } == true) {
                box.select(at.selStart, at.selEnd)
                accepted = box.paste(piece)
            }
        }
        onWritten()
        var seen: String? = null
        var tries = 0
        while (tries++ < TRIES) {
            seen = box.read()?.text
            if (seen != null && same(seen, expected)) {
                return Outcome(Result.LANDED, piece, before.length, expected, seen, at)
            }
            if (!accepted) break
            pause(STEP_MS)
        }
        val untouched = seen != null && (same(seen, now.text) || previewed && ours(seen))
        if (!untouched) return Outcome(Result.UNCONFIRMED, piece, before.length, expected, seen, at, seen)
        base = at
        restore()
        return Outcome(Result.REJECTED, piece, before.length, expected, seen, at, box.read()?.text, ignored = set)
    }

    /**
     * Tries a [Result.REJECTED] or [Result.MOVED] dictation again, because the user asked. [sameBox]: [box] is the one
     * the words were first meant for, and [base] / [left] are how it was before and after that try.
     */
    suspend fun retry(words: String, sameBox: Boolean, base: TextBox.Field?, left: String?, pasteOnly: Boolean): Outcome {
        val now = box.read() ?: return Outcome(Result.REJECTED, base = base, left = left)
        if (sameBox && base != null) {
            // It got there late after all.
            if (count(now.text, words) > count(base.text, words)) {
                return Outcome(Result.LANDED, after = now.text, base = base)
            }
            // Untouched since the failed try: write where it was meant to go, over any half-written preview.
            if (same(now.text, base.text)) this.base = base
            else if (left != null && same(now.text, left)) { this.base = base; written += left }
        }
        return commit(words, pasteOnly)
    }

    companion object {
        /** Reading the box back: up to about a second, enough for a paste or a slow app. */
        private const val TRIES = 20
        private const val STEP_MS = 50L
        private val SPACES = Regex("[\\s\\u00a0]+")
        private val INVISIBLE = Regex("[\\u200b\\u200c\\u200d\\ufeff]")

        /**
         * What apps legitimately do to text they're given: capitals, spacing, curly quotes, the ellipsis
         * character, invisible markers. Anything else (a missing word or letter) is a different text.
         */
        fun normalize(s: String): String = s.replace(INVISIBLE, "")
            .replace('\u2018', '\'').replace('\u2019', '\'').replace('\u201c', '"').replace('\u201d', '"')
            .replace("\u2026", "...").replace(SPACES, " ").trim().lowercase()

        fun same(a: String, b: String) = normalize(a) == normalize(b)

        /** How many times [words] appear in [text] as whole words, so "ok" isn't found in "book". */
        private fun count(text: String, words: String): Int {
            val w = normalize(words)
            if (w.isEmpty()) return 0
            val t = normalize(text)
            var n = 0
            var i = t.indexOf(w)
            while (i >= 0) {
                val clearBefore = i == 0 || !t[i - 1].isLetterOrDigit() || !w.first().isLetterOrDigit()
                val clearAfter = i + w.length == t.length || !t[i + w.length].isLetterOrDigit() || !w.last().isLetterOrDigit()
                if (clearBefore && clearAfter) n++
                i = t.indexOf(w, i + w.length)
            }
            return n
        }

        private fun spaced(before: String, words: String) =
            if (before.isNotEmpty() && !before.last().isWhitespace()) " $words" else words
    }
}
