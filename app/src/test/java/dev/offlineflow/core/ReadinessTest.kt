package dev.offlineflow.core

import org.junit.Assert.assertEquals
import org.junit.Test

class ReadinessTest {
    private fun of(keyboardEnabled: Boolean, selected: Boolean, service: Boolean, on: Boolean, mic: Boolean = true) =
        Readiness.of(mic, true, keyboardEnabled, selected, service, on)

    @Test fun enabledButUnselectedKeyboardWithNoFloatingMicIsPaused() =
        assertEquals(Readiness.PAUSED, of(true, false, false, true))

    @Test fun floatingMicSwitchedOffIsPaused() = assertEquals(Readiness.PAUSED, of(false, false, true, false))

    @Test fun selectedKeyboardIsReady() = assertEquals(Readiness.READY, of(true, true, false, false))

    @Test fun floatingMicOnIsReady() = assertEquals(Readiness.READY, of(false, false, true, true))

    @Test fun nothingInstalledOrNoMicIsSetup() {
        assertEquals(Readiness.SETUP, of(false, false, false, true))
        assertEquals(Readiness.SETUP, of(true, true, true, true, mic = false))
    }
}
