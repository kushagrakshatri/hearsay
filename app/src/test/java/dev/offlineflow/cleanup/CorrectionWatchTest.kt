package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class CorrectionWatchTest {
    private fun watch() = CorrectionWatch(maxAgeMs = 10_000).apply {
        begin("f", "Hello Kushagr about it.", 6, "Kushagr about it.", 0)
    }

    private fun pair(c: Correction?) = c?.let { it.typed to it.now }

    @Test fun seesFix() {
        val c = watch().edited("f", "Hello Kushagra about it.", 1000)
        assertEquals("Kushagr about it." to "Kushagra about it.", pair(c))
        assertEquals(1, c!!.distance)
    }

    @Test fun unchanged() = assertNull(watch().edited("f", "Hello Kushagr about it.", 1000))
    @Test fun otherField() = assertNull(watch().edited("g", "Hello Kushagra about it.", 1000))
    @Test fun editedAround() = assertNull(watch().edited("f", "Hi Kushagra about it.", 1000))
    @Test fun tooOld() = assertNull(watch().edited("f", "Hello Kushagra about it.", 20_000))

    @Test fun textAfterKept() {
        val w = CorrectionWatch().apply { begin("f", "A Kushagr B", 2, "Kushagr", 0) }
        assertEquals("Kushagr" to "Kushagra", pair(w.edited("f", "A Kushagra B", 1)))
    }

    // The bug: sending the message empties the box, which used to be reported as an edit to "".
    @Test fun sentIsNotAnEdit() {
        val w = CorrectionWatch().apply { begin("f", "See you at five.", 0, "See you at five.", 0) }
        assertNull(w.edited("f", "", 1000))
    }

    @Test fun sentWithTextBeforeIsNotAnEdit() = assertNull(watch().edited("f", "", 1000))

    @Test fun fixThenSendKeepsTheFix() {
        val w = CorrectionWatch().apply { begin("f", "Meet Kushagr at five.", 0, "Meet Kushagr at five.", 0) }
        w.observe("f", "Meet Kushagra at five.", 100)
        w.observe("f", "", 200) // sent
        w.observe("f", "Okay", 300) // the next message: unrelated, ignored
        assertEquals("Meet Kushagr at five." to "Meet Kushagra at five.", pair(w.edited("f", "Okay sounds good", 400)))
    }

    @Test fun clearingByBackspaceIsNotAnEdit() {
        val w = CorrectionWatch().apply { begin("f", "Running late", 0, "Running late", 0) }
        for (n in "Running late".length - 1 downTo 0) w.observe("f", "Running late".take(n), n.toLong())
        assertNull(w.edited("f", "", 100))
    }

    @Test fun unrelatedTextIsNotAnEdit() {
        val w = CorrectionWatch().apply { begin("f", "Running late", 0, "Running late", 0) }
        assertNull(w.edited("f", "What time is dinner tomorrow?", 100))
    }

    @Test fun moreWordsTypedIsNotAnEdit() {
        val w = CorrectionWatch().apply { begin("f", "Running late.", 0, "Running late.", 0) }
        assertNull(w.edited("f", "Running late. Be there soon", 100))
    }

    @Test fun finishingAWordIsAnEdit() {
        val w = CorrectionWatch().apply { begin("f", "Thanks Kushagr", 0, "Thanks Kushagr", 0) }
        assertEquals("Thanks Kushagr" to "Thanks Kushagra", pair(w.edited("f", "Thanks Kushagra", 100)))
    }

    @Test fun putBackAsItWasIsNotAnEdit() {
        val w = watch()
        w.observe("f", "Hello Kushagra about it.", 100)
        assertNull(w.edited("f", "Hello Kushagr about it.", 200))
    }

    @Test fun leadingSpaceIgnored() {
        val w = CorrectionWatch().apply { begin("f", "Hi there teh plan", 8, " teh plan", 0) }
        val c = w.edited("f", "Hi there the plan", 100)
        assertEquals("teh plan" to "the plan", pair(c))
        assertEquals(2, c!!.distance)
    }

    @Test fun distance() {
        assertEquals(3, CorrectionWatch.distance("kitten", "sitting"))
        assertEquals(0, CorrectionWatch.distance("a", "a"))
        assertEquals(4, CorrectionWatch.distance("", "abcd"))
    }
}
