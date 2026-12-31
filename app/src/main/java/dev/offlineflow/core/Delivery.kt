package dev.offlineflow.core

/** The one text box a dictation is meant for, as [Delivery] sees it. */
interface TextBox {
    /** [known] false: the app reports no text at all for this box, so it may hold some we can't see. */
    data class Field(val text: String, val selStart: Int, val selEnd: Int, val known: Boolean = true)

    /** What the box holds now (not its hint), or null when it can't be read. */
    fun read(): Field?
    /** Still the same view on the same screen, focused or not. Nothing is written to it otherwise. */
    fun intact(): Boolean
    /** [intact], and the box the user is in. */
    fun focused(): Boolean
    fun set(value: String): Boolean
    fun select(start: Int, end: Int)
    fun paste(piece: String): Boolean

    companion object {
        /**
         * A box that answers but reports no text. Many apps do that for an empty one, so it reads as empty but
         * not [Field.known]. If it has shown text before, or has a cursor past the start, it just can't be read.
         */
        fun unreported(hadText: Boolean, selStart: Int, selEnd: Int): Field? =
            if (hadText || selStart > 0 || selEnd > 0) null else Field("", 0, 0, known = false)
    }
}

/**
 * Writes one dictation into one [box] and only says it landed when the box reads back what was meant.
 *
 * Two questions, answered differently. Did our words arrive? The app may re-capitalize or re-space the words
 * we inserted, but the rest of the draft must be exactly as it was. May we write over what's there? Only when
 * it is exactly, character for character, what was there or what we put there.
 */
class Delivery(private val box: TextBox, private val pause: suspend (Long) -> Unit) {
    enum class Result {
        /** The box reads what was meant. */
        LANDED,
        /** The app refused the write, or none was made: typing it again can't double it. */
        REJECTED,
        /**
         * Can't tell: the app took the write and it isn't there (yet?), something else is there, or the box
         * can't be read. Never typed again by us.
         */
        UNCONFIRMED,
        /** The user is in another box. Nothing final was written anywhere. */
        MOVED,
    }

    /**
     * [piece] was to go in at [start] of [base], the box before this dictation; [after] is what it did read.
     * [left] is how the box was left, for a retry.
     */
    class Outcome(
        val result: Result, val piece: String = "", val start: Int = 0, val after: String? = null,
        val base: TextBox.Field? = null, val left: String? = null,
    ) {
        /** [now] holds the words where they were meant to go, with the rest of the draft untouched. */
        fun arrivedIn(now: String): Boolean = base != null && piece.isNotEmpty() &&
            arrived(now, base.text.substring(0, base.selStart), piece, base.text.substring(base.selEnd))
    }

    private var base: TextBox.Field? = null
    /** Exactly what the box was given, or read back, for each live preview: reading one of these is still only ours. */
    private val written = ArrayList<String>()

    private fun ours(now: String) = now == base?.text || now in written

    /** Shows [words] at the cursor while the model is still writing. False: stop previewing. */
    fun preview(words: String): Boolean {
        if (!box.focused()) return false
        val now = box.read()?.takeIf { it.known } ?: return false
        // A selection is replaced by the final words only, never previewed over.
        val at = base ?: now.takeIf { it.selStart == it.selEnd } ?: return false
        if (base != null && !ours(now.text)) return false
        val before = at.text.substring(0, at.selStart)
        val after = at.text.substring(at.selEnd)
        val piece = spaced(before, words)
        val value = before + piece + after
        if (!box.set(value)) return false
        base = at
        written += value
        // The app may have re-capitalized or re-spaced it as it went in: that exact text is ours too.
        box.read()?.takeIf { it.known && it.text != value && arrived(it.text, before, piece, after) }
            ?.let { written += it.text }
        box.select(before.length + piece.length, before.length + piece.length)
        return true
    }

    /** Takes our preview back out, if this is still the same box and it holds nothing but that. */
    fun restore() {
        val at = base ?: return
        if (written.isEmpty() || !box.intact()) return
        val now = box.read()?.takeIf { it.known } ?: return
        if (ours(now.text) && box.set(at.text)) box.select(at.selStart, at.selEnd)
    }

    /** Replaces the selection (or inserts at the cursor) with [words]; pastes when set-text is refused. */
    suspend fun commit(words: String, onWritten: () -> Unit = {}): Outcome {
        if (!box.focused()) {
            restore()
            if (written.isEmpty()) return Outcome(Result.MOVED, base = base)
            if (!box.intact()) return Outcome(Result.MOVED, base = base, left = written.lastOrNull())
            val seen = box.read()?.takeIf { it.known }
                ?: return Outcome(Result.UNCONFIRMED, base = base)
            return when {
                seen.text == base?.text -> Outcome(Result.MOVED, base = base)
                seen.text in written -> Outcome(Result.MOVED, base = base, left = seen.text)
                else -> Outcome(Result.UNCONFIRMED, base = base)
            }
        }
        val previewed = written.isNotEmpty()
        // Nothing written yet: a box we can't read is simply one that got nothing.
        val now = box.read()
            ?: return Outcome(if (previewed) Result.UNCONFIRMED else Result.REJECTED, base = base)
        // The user typed over the preview: leave their draft exactly as it is.
        if (previewed && !(now.known && ours(now.text))) return Outcome(Result.UNCONFIRMED, base = base)
        // Without a preview, the box as it is now (with any edits made meanwhile) is what we add to.
        val at = if (previewed) base!! else now
        val before = at.text.substring(0, at.selStart)
        val after = at.text.substring(at.selEnd)
        val piece = spaced(before, words)
        // Text we can't see must not be written over: set-text replaces everything, paste only adds.
        val set = at.known && box.set(before + piece + after)
        var accepted = set
        if (set) box.select(before.length + piece.length, before.length + piece.length)
        else {
            restore()
            // Paste only into a clean box: on top of a preview it would type the words twice.
            if (!previewed || box.read()?.text == at.text) {
                if (at.known) box.select(at.selStart, at.selEnd)
                accepted = box.paste(piece)
            }
        }
        onWritten()
        var tries = 0
        while (tries++ < TRIES) {
            if (!box.intact()) break
            val seen = box.read()
            if (seen != null && seen.known && arrived(seen.text, before, piece, after)) {
                return Outcome(Result.LANDED, piece, before.length, seen.text, at)
            }
            if (!accepted) break
            pause(STEP_MS)
        }
        // A write the app took may still be on its way, so it is never made again, and nothing is written after it.
        if (accepted || !at.known) return Outcome(Result.UNCONFIRMED, piece, before.length, base = at)
        restore()
        if (!previewed) return Outcome(Result.REJECTED, piece, before.length, base = at)
        if (!box.intact()) return Outcome(Result.REJECTED, piece, before.length, base = at, left = written.lastOrNull())
        val seen = box.read()?.takeIf { it.known }
            ?: return Outcome(Result.UNCONFIRMED, piece, before.length, base = at)
        return when {
            seen.text == at.text -> Outcome(Result.REJECTED, piece, before.length, base = at)
            seen.text in written -> Outcome(Result.REJECTED, piece, before.length, base = at, left = seen.text)
            else -> Outcome(Result.UNCONFIRMED, piece, before.length, base = at)
        }
    }

    /**
     * Writes a [Result.REJECTED] or [Result.MOVED] dictation, because the user asked: neither has a final write
     * still on its way. [sameBox]: [box] is the one the words were first meant for, and [base] / [left] are how
     * it was before and after that try ([left] is only ever an exact preview string still owned by Hearsay).
     */
    suspend fun retry(words: String, sameBox: Boolean, base: TextBox.Field?, left: String?): Outcome {
        val now = box.read() ?: return Outcome(Result.REJECTED, base = base, left = left)
        // A half-written preview of ours may still be in the box it was meant for.
        if (sameBox && base != null && left != null && left != base.text) {
            if (!now.known) return Outcome(Result.UNCONFIRMED, base = base)
            if (now.text == left) {
                this.base = base
                written += left
            } else if (now.text != base.text) {
                // It has been edited since: adding the words would leave the half-written copy beside them.
                return Outcome(Result.UNCONFIRMED, base = base)
            }
        }
        return commit(words)
    }

    companion object {
        /** Reading the box back: up to about a second, enough for a paste or a slow app. */
        private const val TRIES = 20
        private const val STEP_MS = 50L
        private val SPACES = Regex("[\\s\\u00a0]+")
        private val INVISIBLE = Regex("[\\u200b\\u200c\\u200d\\ufeff]")

        /**
         * What apps legitimately do to words they're given: capitals, spacing, curly quotes, the ellipsis
         * character, invisible markers. The ends aren't trimmed, so a lost space between two words still shows.
         */
        private fun fold(s: String): String = s.replace(INVISIBLE, "")
            .replace('\u2018', '\'').replace('\u2019', '\'').replace('\u201c', '"').replace('\u201d', '"')
            .replace("\u2026", "...").replace(SPACES, " ").lowercase()

        /**
         * [now] is [before] + [piece] + [after], where only [piece] may differ as [fold] allows. An app may also
         * add whitespace at the very end of the box when [after] is empty; any existing suffix (including
         * whitespace-only suffixes such as trailing newlines) must survive intact.
         */
        private fun arrived(now: String, before: String, piece: String, after: String): Boolean {
            val atEnd = after.isEmpty()
            val body = if (atEnd) now.trimEnd() else now
            val tail = if (atEnd) "" else after
            if (body.length < before.length + tail.length || !body.startsWith(before) || !body.endsWith(tail)) return false
            val got = fold(body.substring(before.length, body.length - tail.length))
            val want = fold(piece)
            return if (atEnd) got == want.trimEnd() else got == want
        }

        private fun spaced(before: String, words: String) =
            if (before.isNotEmpty() && !before.last().isWhitespace()) " $words" else words
    }
}
