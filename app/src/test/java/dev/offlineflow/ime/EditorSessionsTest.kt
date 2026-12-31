package dev.offlineflow.ime

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class EditorSessionsTest {
    private var connection = "none"
    private val sessions = EditorSessions { connection }

    /** The keyboard moves to a box, as onStartInput reports it. */
    private fun focus(box: String, practice: Boolean = false, restarting: Boolean = true): EditorSessions<String>.Session {
        connection = box
        sessions.start(box, practice, restarting)
        return sessions.current
    }

    @Test fun aNormalDictationCannotReachThePracticeBox() {
        val origin = focus("chat")
        focus("practice", practice = true)
        assertNull(origin.connection())
        assertFalse(origin.practice) // and it stays what it was: the route doesn't change under it
    }

    @Test fun aPracticeDictationCannotReachANormalBox() {
        val origin = focus("practice", practice = true)
        focus("chat")
        assertNull(origin.connection())
        assertTrue(origin.practice)
    }

    @Test fun anotherNormalBoxIsAnotherSessionEvenWhenAndroidSaysRestarting() {
        val origin = focus("chat")
        focus("subject", restarting = true)
        assertNull(origin.connection())
    }

    @Test fun anAppRestartingTheSameBoxKeepsTheSession() {
        val origin = focus("chat", restarting = false)
        focus("chat", restarting = true)
        assertEquals("chat", origin.connection())
    }

    @Test fun comingBackDoesNotReviveTheOldSession() {
        val origin = focus("chat")
        focus("mail")
        focus("chat")
        assertNull(origin.connection())
    }

    @Test fun aFreshStartOnTheSameBoxIsANewSession() {
        val origin = focus("chat")
        focus("chat", restarting = false)
        assertNull(origin.connection())
    }

    @Test fun nothingIsReachableAfterInputEnds() {
        val origin = focus("chat")
        sessions.end()
        assertNull(origin.connection())
        assertFalse(origin.here)
    }
}
