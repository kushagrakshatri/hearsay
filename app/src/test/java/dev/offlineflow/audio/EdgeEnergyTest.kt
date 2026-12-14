package dev.offlineflow.audio

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.sin

class EdgeEnergyTest {
    private fun tone(n: Int) = FloatArray(n) { (0.3 * sin(it * 0.2)).toFloat() }
    private fun quiet(n: Int) = FloatArray(n) { if (it % 2 == 0) 0.0005f else -0.0005f }

    @Test fun silenceAtBothEndsIsNotClipped() {
        val e = EdgeEnergy.measure(quiet(8000) + tone(32000) + quiet(8000))!!
        assertFalse(e.clippedStart); assertFalse(e.clippedEnd)
    }

    @Test fun speechRunningIntoTheReleaseIsClipped() {
        val e = EdgeEnergy.measure(quiet(8000) + tone(32000))!!
        assertFalse(e.clippedStart); assertTrue(e.clippedEnd)
    }

    @Test fun speechAtThePressIsClipped() {
        val e = EdgeEnergy.measure(tone(32000) + quiet(8000))!!
        assertTrue(e.clippedStart); assertFalse(e.clippedEnd)
    }

    @Test fun tooShortOrSilentGivesNothingClipped() {
        assertNull(EdgeEnergy.measure(tone(1000)))
        val e = EdgeEnergy.measure(quiet(20000))!!
        assertFalse(e.clippedStart || e.clippedEnd)
    }
}
