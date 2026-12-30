package dev.offlineflow.core

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LandingTest {
    @Test fun spacingCapitalsAndPunctuationAreNotCleanup() {
        assertFalse(Landing.cleanupChanged("so i'll be there at six", " So I\u2019ll be there, at six."))
    }

    @Test fun droppedFillersAreCleanup() =
        assertTrue(Landing.cleanupChanged("um so I'll be there at six", "So I'll be there at six."))

    @Test fun changedNumbersAndSymbolsAreCleanup() {
        assertTrue(Landing.cleanupChanged("it is five percent", "It is 5%."))
        assertTrue(Landing.cleanupChanged("call 5 6", "Call 5-6."))
    }

    @Test fun respelledNameIsCleanup() = assertTrue(Landing.cleanupChanged("hear say works", "Hearsay works."))

    @Test fun nothingHeardHasNothingToUndo() = assertFalse(Landing.cleanupChanged("  ", "Hello."))

    @Test fun unchangedBoxDidNotLand() = assertFalse(Landing.landed("Hi", "Hi there", "Hi"))

    @Test fun changedBoxLanded() {
        assertTrue(Landing.landed("Hi", "Hi there", "Hi there"))
        assertTrue(Landing.landed("Hi", "Hi there", "Hi  there")) // the app reformatted it
    }

    @Test fun unreadableBoxIsNotRetried() = assertTrue(Landing.landed("Hi", "Hi there", null))

    @Test fun replacingASelectionWithTheSameWordsLanded() = assertTrue(Landing.landed("Hi", "Hi", "Hi"))
}
