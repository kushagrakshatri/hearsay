package dev.offlineflow.core

import dev.offlineflow.core.Delivery.Result
import dev.offlineflow.core.TextBox.Field
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeliveryTest {
    /** A host app's text box, with the ways real ones misbehave. */
    private class Box(var text: String = "", var sel: Int = text.length) : TextBox {
        var selEnd = sel
        var readable = true
        var here = true
        var refuseSet = false
        var ignoreSet = false
        var refusePaste = false
        var ignorePaste = false
        /** What the app does to anything it is given. */
        var filter: (String) -> String = { it }
        /** Applies a write only after this many reads. */
        var lateBy = 0
        private var pending: String? = null
        val sets = mutableListOf<String>()
        var pastes = 0

        fun type(value: String) { text = value; sel = value.length; selEnd = sel }

        override fun read(): Field? {
            pending?.let { if (lateBy-- <= 0) { type(filter(it)); pending = null } }
            return if (readable) Field(text, sel, selEnd) else null
        }
        override fun focused() = here
        override fun set(value: String): Boolean {
            if (refuseSet) return false
            sets += value
            if (!ignoreSet) apply(value)
            return true
        }
        override fun select(start: Int, end: Int) { sel = start.coerceAtMost(text.length); selEnd = end.coerceAtMost(text.length) }
        override fun paste(piece: String): Boolean {
            if (refusePaste) return false
            pastes++
            if (!ignorePaste) apply(text.substring(0, sel) + piece + text.substring(selEnd))
            return true
        }
        private fun apply(value: String) { if (lateBy > 0) pending = value else type(filter(value)) }
    }

    private fun delivery(box: Box) = Delivery(box) { }
    private fun commit(box: Box, words: String) = runBlocking { delivery(box).commit(words) }

    @Test fun exactWriteLands() {
        val box = Box("Hi")
        val out = commit(box, "there")
        assertEquals(Result.LANDED, out.result)
        assertEquals("Hi there", box.text)
        assertEquals(" there", out.piece)
        assertEquals(2, out.start)
    }

    @Test fun appNormalizedWriteLands() {
        val box = Box().apply { filter = { "I\u2019ll  be there\u2026\n".replaceFirstChar { c -> c.uppercase() } } }
        assertEquals(Result.LANDED, commit(box, "i'll be there...").result)
    }

    @Test fun truncatedWriteIsNotSuccess() {
        val box = Box().apply { filter = { it.take(5) } }
        val out = commit(box, "see you tomorrow")
        assertEquals(Result.UNCONFIRMED, out.result)
        assertEquals("see y", box.text)
    }

    @Test fun unchangedPreviewIsNotSuccessAndComesOut() {
        val box = Box("Hi")
        val d = delivery(box)
        assertTrue(d.preview("see you"))
        assertEquals("Hi see you", box.text)
        box.filter = { "Hi see you" } // the app keeps the preview, whatever comes next
        val out = runBlocking { d.commit("see you tomorrow") }
        assertEquals(Result.REJECTED, out.result)
    }

    @Test fun refusedFinalWriteRestoresThePreviewAndDoesNotPasteOnTopOfIt() {
        val box = Box("Hi")
        val d = delivery(box)
        d.preview("see you")
        box.refuseSet = true
        val out = runBlocking { d.commit("see you tomorrow") }
        assertEquals(Result.REJECTED, out.result)
        assertEquals(0, box.pastes)
        assertEquals("Hi see you", box.text)
    }

    @Test fun ignoredSetTextIsRejectedAndRetryPastesOnce() {
        val box = Box("Hi").apply { ignoreSet = true }
        val out = commit(box, "there")
        assertEquals(Result.REJECTED, out.result)
        assertTrue(out.ignored)
        assertEquals("Hi", box.text)
        val again = runBlocking { delivery(box).retry("there", true, out.base, out.left, pasteOnly = true) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Hi there", box.text)
        assertEquals(1, box.pastes)
    }

    @Test fun refusedSetTextFallsBackToPaste() {
        val box = Box("Hi").apply { refuseSet = true }
        assertEquals(Result.LANDED, commit(box, "there").result)
        assertEquals("Hi there", box.text)
    }

    @Test fun ignoredOrRefusedPasteIsRejected() {
        val ignored = Box("Hi").apply { refuseSet = true; ignorePaste = true }
        assertEquals(Result.REJECTED, commit(ignored, "there").result)
        val refused = Box("Hi").apply { refuseSet = true; refusePaste = true }
        assertEquals(Result.REJECTED, commit(refused, "there").result)
        assertEquals("Hi", refused.text)
    }

    @Test fun lateWriteStillCounts() {
        val box = Box("Hi").apply { lateBy = 5 }
        assertEquals(Result.LANDED, commit(box, "there").result)
    }

    @Test fun veryLateWriteIsNotTypedTwiceByRetry() {
        val box = Box("Hi").apply { lateBy = 30 }
        val out = commit(box, "there")
        assertEquals(Result.REJECTED, out.result)
        box.lateBy = 0; box.read() // it arrives after the fact
        assertEquals("Hi there", box.text)
        val again = runBlocking { delivery(box).retry("there", true, out.base, out.left, pasteOnly = false) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Hi there", box.text)
    }

    @Test fun unreadableAfterWritingIsUnconfirmed() {
        val box = object : TextBox {
            var wrote = false
            override fun read() = if (wrote) null else Field("Hi", 2, 2)
            override fun focused() = true
            override fun set(value: String): Boolean { wrote = true; return true }
            override fun select(start: Int, end: Int) {}
            override fun paste(piece: String) = false
        }
        assertEquals(Result.UNCONFIRMED, runBlocking { Delivery(box) { }.commit("there") }.result)
    }

    @Test fun userEditOverThePreviewIsLeftAlone() {
        val box = Box("Hi")
        val d = delivery(box)
        d.preview("see")
        box.type("Hi Sam, see")
        assertFalse(d.preview("see you"))
        val out = runBlocking { d.commit("see you tomorrow") }
        d.restore()
        assertEquals(Result.UNCONFIRMED, out.result)
        assertEquals("Hi Sam, see", box.text)
    }

    @Test fun editDuringFinishingWithoutPreviewIsKept() {
        val box = Box("Hi")
        val d = delivery(box)
        box.type("Hi Sam,")
        assertEquals(Result.LANDED, runBlocking { d.commit("see you") }.result)
        assertEquals("Hi Sam, see you", box.text)
    }

    @Test fun focusChangeDuringFinishingWritesNowhereElse() {
        val box = Box("Hi")
        val d = delivery(box)
        d.preview("see")
        box.here = false
        val out = runBlocking { d.commit("see you") }
        assertEquals(Result.MOVED, out.result)
        assertEquals("Hi", box.text) // our own preview taken back out of the box we put it in
        val other = Box("Dear team")
        val again = runBlocking { delivery(other).retry("see you", false, out.base, out.left, pasteOnly = false) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Dear team see you", other.text)
    }

    @Test fun retryReplacesALeftoverPreviewInsteadOfAddingToIt() {
        val box = Box("Hi")
        val again = runBlocking {
            box.type("Hi see")
            delivery(box).retry("see you", true, Field("Hi", 2, 2), "Hi see", pasteOnly = false)
        }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Hi see you", box.text)
    }

    @Test fun retryDoesNotMistakeAWordInsideAnotherForALateArrival() {
        val box = Box("Hi")
        box.type("Hi books")
        val again = runBlocking { delivery(box).retry("ok", true, Field("Hi", 2, 2), "Hi", pasteOnly = false) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Hi books ok", box.text)
    }

    @Test fun selectionIsReplacedNotPreviewed() {
        val box = Box("Hi Bob now").apply { select(3, 6) }
        val d = delivery(box)
        assertFalse(d.preview("Sam"))
        assertEquals(Result.LANDED, runBlocking { d.commit("Sam") }.result)
        assertEquals("Hi Sam now", box.text.replace("  ", " "))
    }
}
