package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Test

class RulesCleanerTest {
    @Test fun dropsLoneFillers() {
        assertEquals("So it works.", RulesCleaner.clean("um so uh it works"))
        assertEquals("Okay, fine.", RulesCleaner.clean("hmm okay, fine"))
    }

    @Test fun keepsWordsThatOnlyLookLikeFillers() {
        assertEquals("Mm-hmm.", RulesCleaner.clean("Mm-hmm."))
        assertEquals("Uh-huh, sure.", RulesCleaner.clean("uh-huh, sure"))
        assertEquals("Bring an umbrella.", RulesCleaner.clean("bring an umbrella"))
        assertEquals("Uhh's not a word.", RulesCleaner.clean("uhh's not a word"))
    }
}
