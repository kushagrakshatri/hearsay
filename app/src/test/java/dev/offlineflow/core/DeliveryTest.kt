package dev.offlineflow.core

import dev.offlineflow.core.Delivery.Result
import dev.offlineflow.core.TextBox.Field
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DeliveryTest {
    /** A host app's text box, with the ways real ones misbehave. */
    private class Box(var text: String = "", var sel: Int = text.length) : TextBox {
        var selEnd = sel
        var readable = true
        var here = true
        /** False: the view is gone, or now shows another conversation. */
        var intact = true
        /** False: the app reports no text for this box, whatever is in it. */
        var reports = true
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
            return when {
                !readable -> null
                !reports -> TextBox.unreported(false, 0, 0)
                else -> Field(text, sel, selEnd)
            }
        }
        override fun intact() = intact
        override fun focused() = here && intact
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

    // ---------------------------------------------------------------- did it arrive?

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

    @Test fun unchangedPreviewIsNotSuccessAndNothingIsWrittenAfterTheFinalWrite() {
        val box = Box("Hi")
        val d = delivery(box)
        assertTrue(d.preview("see you"))
        assertEquals("Hi see you", box.text)
        box.filter = { "Hi see you" } // the app keeps the preview, whatever comes next
        val out = runBlocking { d.commit("see you tomorrow") }
        assertEquals(Result.UNCONFIRMED, out.result)
        assertEquals("Hi see you tomorrow", box.sets.last())
    }

    @Test fun arrivalAllowsHostFormattingOfOurWordsOnly() {
        val box = Box("Hi ").apply { ignoreSet = true }
        val out = commit(box, "i'll come")
        assertTrue(out.arrivedIn("Hi I\u2019ll  Come\n"))
        assertFalse(out.arrivedIn("hi i'll come")) // the draft before it changed
        assertFalse(out.arrivedIn("Hii'll come"))
        assertFalse(out.arrivedIn("Hi i'll"))
    }

    @Test fun aLostSpaceBetweenWordsIsNotAnArrival() {
        val box = Box("Hi").apply { ignoreSet = true }
        assertFalse(commit(box, "there").arrivedIn("Hithere"))
    }

    @Test fun theSamePhraseSomewhereElseIsNotAnArrival() {
        val box = Box("Hi").apply { ignoreSet = true }
        val out = commit(box, "there")
        assertFalse(out.arrivedIn("there Hi"))
        assertFalse(out.arrivedIn("Hi there you there"))
        assertTrue(out.arrivedIn("Hi there"))
    }

    // ---------------------------------------------------------------- may it be typed again?

    @Test fun refusedSetTextFallsBackToPaste() {
        val box = Box("Hi").apply { refuseSet = true }
        assertEquals(Result.LANDED, commit(box, "there").result)
        assertEquals("Hi there", box.text)
    }

    @Test fun ignoredSetTextIsNeverTypedAgainByUs() {
        val box = Box("Hi").apply { ignoreSet = true }
        // Ignored and merely slow look the same, so no second write and no Retry.
        assertEquals(Result.UNCONFIRMED, commit(box, "there").result)
        assertEquals("Hi", box.text)
        assertEquals(1, box.sets.size)
        assertEquals(0, box.pastes)
    }

    @Test fun refusedPasteIsRejectedAndIgnoredPasteIsUnconfirmed() {
        val refused = Box("Hi").apply { refuseSet = true; refusePaste = true }
        assertEquals(Result.REJECTED, commit(refused, "there").result)
        assertEquals("Hi", refused.text)
        val ignored = Box("Hi").apply { refuseSet = true; ignorePaste = true }
        assertEquals(Result.UNCONFIRMED, commit(ignored, "there").result)
    }

    @Test fun retryAfterARefusalWritesOnce() {
        val box = Box("Hi").apply { refuseSet = true; refusePaste = true }
        val out = commit(box, "there")
        box.refuseSet = false
        val again = runBlocking { delivery(box).retry("there", true, out.base, out.left) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Hi there", box.text)
    }

    @Test fun retryWritesEvenIfTheUserTypedThePhraseElsewhere() {
        val box = Box("Hi").apply { refuseSet = true; refusePaste = true }
        val out = commit(box, "there")
        box.refuseSet = false
        box.type("there, Hi")
        val again = runBlocking { delivery(box).retry("there", true, out.base, out.left) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("there, Hi there", box.text) // written, not merely reported as already there
    }

    @Test fun lateWriteStillCounts() {
        val box = Box("Hi").apply { lateBy = 5 }
        assertEquals(Result.LANDED, commit(box, "there").result)
    }

    @Test fun reusedViewSwitchingDuringPollingPauseIsUnconfirmed() {
        val box = Box("Hi").apply { lateBy = 3 }
        var pauses = 0
        val d = Delivery(box) {
            if (++pauses == 1) {
                // User switched to another conversation reusing the same accessibility node whose text matches.
                box.intact = false
                box.lateBy = 0
                box.type("Hi there")
            }
        }
        val out = runBlocking { d.commit("there") }
        assertEquals(Result.UNCONFIRMED, out.result)
    }

    @Test fun acceptedWriteStillPendingOffersNoRetryAndArrivesOnce() {
        val box = Box("Hi").apply { lateBy = 30 }
        val out = commit(box, "there")
        // Still on its way when the chip goes up: it must be Copy (UNCONFIRMED), not Retry (REJECTED).
        assertEquals(Result.UNCONFIRMED, out.result)
        assertEquals("Hi", box.text)
        box.lateBy = 0; box.read() // it arrives after the fact
        assertEquals("Hi there", box.text)
        assertTrue(out.arrivedIn(box.text))
        assertEquals(1, box.sets.size)
        assertEquals(0, box.pastes)
    }

    @Test fun acceptedPasteStillPendingOffersNoRetry() {
        val box = Box("Hi").apply { refuseSet = true; lateBy = 30 }
        assertEquals(Result.UNCONFIRMED, commit(box, "there").result)
        assertEquals(1, box.pastes)
    }

    @Test fun unreadableAfterWritingIsUnconfirmed() {
        val box = object : TextBox {
            var wrote = false
            override fun read() = if (wrote) null else Field("Hi", 2, 2)
            override fun intact() = true
            override fun focused() = true
            override fun set(value: String): Boolean { wrote = true; return true }
            override fun select(start: Int, end: Int) {}
            override fun paste(piece: String) = false
        }
        assertEquals(Result.UNCONFIRMED, runBlocking { Delivery(box) { }.commit("there") }.result)
    }

    // ---------------------------------------------------------------- may it be written over?

    @Test fun refusedFinalWriteDoesNotPasteOnTopOfThePreview() {
        val box = Box("Hi")
        val d = delivery(box)
        d.preview("see you")
        box.refuseSet = true
        val out = runBlocking { d.commit("see you tomorrow") }
        assertEquals(Result.REJECTED, out.result)
        assertEquals(0, box.pastes)
        assertEquals("Hi see you", box.text)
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

    @Test fun caseOnlyEditOfThePreviewIsKept() {
        val box = Box("Hi")
        val d = delivery(box)
        d.preview("see you")
        box.type("Hi See you")
        assertFalse(d.preview("see you soon"))
        assertEquals(Result.UNCONFIRMED, runBlocking { d.commit("see you soon") }.result)
        d.restore()
        assertEquals("Hi See you", box.text)
    }

    @Test fun newlineAndSpaceOnlyEditsAreKept() {
        for (edited in listOf("Hi see you\n", "Hi\nsee you", "Hi  see you")) {
            val box = Box("Hi")
            val d = delivery(box)
            d.preview("see you")
            box.type(edited)
            assertEquals(Result.UNCONFIRMED, runBlocking { d.commit("see you soon") }.result)
            d.restore()
            assertEquals(edited, box.text)
        }
    }

    @Test fun whatTheAppMadeOfOurPreviewIsStillOurs() {
        val box = Box().apply { filter = { it.replaceFirstChar { c -> c.uppercase() } } }
        val d = delivery(box)
        assertTrue(d.preview("see"))
        assertTrue(d.preview("see you"))
        assertEquals(Result.LANDED, runBlocking { d.commit("see you soon") }.result)
        assertEquals("See you soon", box.text)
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
        val again = runBlocking { delivery(other).retry("see you", false, out.base, out.left) }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Dear team see you", other.text)
    }

    @Test fun reusedViewShowingAnotherConversationIsNeverWritten() {
        val box = Box("Hi")
        val d = delivery(box)
        d.preview("see")
        val writes = box.sets.size
        box.intact = false // same view, same text, another chat
        val out = runBlocking { d.commit("see you") }
        d.restore()
        assertEquals(Result.MOVED, out.result)
        assertEquals(writes, box.sets.size)
        assertEquals("Hi see", box.text)
        assertEquals("Hi see", out.left) // so going back and retrying writes over it, not after it
    }

    @Test fun retryReplacesALeftoverPreviewInsteadOfAddingToIt() {
        val box = Box("Hi see")
        val again = runBlocking { delivery(box).retry("see you", true, Field("Hi", 2, 2), "Hi see") }
        assertEquals(Result.LANDED, again.result)
        assertEquals("Hi see you", box.text)
    }

    @Test fun leftoverPreviewThatWasEditedIsNotAddedTo() {
        val box = Box("Hi see, Sam")
        val again = runBlocking { delivery(box).retry("see you", true, Field("Hi", 2, 2), "Hi see") }
        assertEquals(Result.UNCONFIRMED, again.result)
        assertEquals("Hi see, Sam", box.text)
    }

    @Test fun editedPreviewMovedAndReturnedNeverOverwritesOnRetry() {
        val box = Box("Hi")
        val d = delivery(box)
        assertTrue(d.preview("see"))
        assertEquals("Hi see", box.text)
        box.type("Hi Sam, see")
        box.here = false // moved to another field in the same app while finishing
        val out = runBlocking { d.commit("see you") }
        // Rollback declined to touch the user edit, so delivery is UNCONFIRMED (Copy), never MOVED with edited `left`.
        assertEquals(Result.UNCONFIRMED, out.result)
        assertNull(out.left)
        assertEquals("Hi Sam, see", box.text)

        // Even if the box became detached before moving and was edited before returning, Retry must not overwrite it.
        val box2 = Box("Hi")
        val d2 = delivery(box2)
        assertTrue(d2.preview("see"))
        box2.intact = false
        val out2 = runBlocking { d2.commit("see you") }
        assertEquals(Result.MOVED, out2.result)
        assertEquals("Hi see", out2.left)
        box2.intact = true
        box2.here = true
        box2.type("Hi Sam, see")
        val again = runBlocking { delivery(box2).retry("see you", true, out2.base, out2.left) }
        assertEquals(Result.UNCONFIRMED, again.result)
        assertEquals("Hi Sam, see", box2.text)
    }

    @Test fun droppedWhitespaceOnlySuffixIsNotLanded() {
        val box = Box("Hi\n\n", sel = 2).apply { filter = { "Hi there" } } // host strips both existing newlines
        val out = commit(box, "there")
        assertEquals(Result.UNCONFIRMED, out.result)
        assertFalse(out.arrivedIn("Hi there"))
        assertFalse(out.arrivedIn("Hi there\n"))
        // Positive control: exact whitespace suffix preserved + legitimate host formatting of inserted words.
        assertTrue(out.arrivedIn("Hi There\n\n"))
    }

    @Test fun selectionIsReplacedNotPreviewed() {
        val box = Box("Hi Bob now").apply { select(3, 6) }
        val d = delivery(box)
        assertFalse(d.preview("Sam"))
        assertEquals(Result.LANDED, runBlocking { d.commit("Sam") }.result)
        assertEquals("Hi Sam now", box.text.replace("  ", " "))
    }

    // ---------------------------------------------------------------- boxes that report no text

    @Test fun missingTextIsNeverWrittenOver() {
        val box = Box("a draft we cannot see. ").apply { reports = false }
        val d = delivery(box)
        assertFalse(d.preview("see"))
        val out = runBlocking { d.commit("see you") }
        assertEquals(Result.UNCONFIRMED, out.result)
        assertTrue(box.sets.isEmpty())
        assertEquals(1, box.pastes)
        assertEquals("a draft we cannot see. see you", box.text)
    }

    @Test fun emptyBoxThatReportsNoTextLandsByPasteOnceItShows() {
        var text: String? = null
        val box = object : TextBox {
            override fun read() = text?.let { Field(it, it.length, it.length) } ?: TextBox.unreported(false, -1, -1)
            override fun intact() = true
            override fun focused() = true
            override fun set(value: String): Boolean = error("must not replace text it can't see")
            override fun select(start: Int, end: Int) {}
            override fun paste(piece: String): Boolean { text = piece; return true }
        }
        assertEquals(Result.LANDED, runBlocking { Delivery(box) { }.commit("there") }.result)
    }

    @Test fun textThatStopsBeingReportedIsUnreadableNotEmpty() {
        assertNull(TextBox.unreported(hadText = true, selStart = 0, selEnd = 0))
        assertNull(TextBox.unreported(hadText = false, selStart = 4, selEnd = 4))
        assertEquals(false, TextBox.unreported(hadText = false, selStart = -1, selEnd = -1)?.known)
    }
}
