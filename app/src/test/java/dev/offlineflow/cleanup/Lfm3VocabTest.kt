package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Lfm3VocabTest {

    @Test fun normalizeTrimsCollapsesAndRejectsJunk() {
        assertEquals("BotArk", Lfm3Vocab.normalize("  BotArk  "))
        assertEquals("LFM3 Audio", Lfm3Vocab.normalize("LFM3   Audio"))
        assertEquals("F5", Lfm3Vocab.normalize("F5"))
        assertNull(Lfm3Vocab.normalize(" "))
        assertNull(Lfm3Vocab.normalize("A"))
        assertNull(Lfm3Vocab.normalize("---"))
        assertNull(Lfm3Vocab.normalize("x".repeat(Lfm3Vocab.MAX_TERM_CHARS + 1)))
    }

    @Test fun dedupePrefersExactCasingAndDropsDupes() {
        assertEquals(
            listOf("Hark", "Mugdha", "GitHub"),
            Lfm3Vocab.dedupe(listOf("  hark ", "Hark", "Mugdha", "github", "GitHub", "", "A")),
        )
    }

    @Test fun dictionaryTermsSortForAStableStaticPrefix() {
        assertEquals(
            listOf("AGY", "BART", "BotArk", "Hark", "Mugdha"),
            Lfm3Vocab.dictionaryTerms(listOf("Mugdha", "Hark", "BotArk", "AGY", "BART")),
        )
        assertEquals(
            Lfm3Vocab.dictionaryTerms(listOf("Hark", "Mugdha", "AGY")),
            Lfm3Vocab.dictionaryTerms(listOf("AGY", "Mugdha", "Hark")),
        )
    }

    @Test fun dictionaryCapKeepsRecentlyLearnedNameLikeTerms() {
        val older = (1..40).map { "jargon$it" }
        val learned = listOf("BotArk", "Hark", "AGY", "Mugdha", "BART")
        val selected = Lfm3Vocab.dictionaryTerms(older + learned)
        assertEquals(Lfm3AudioPrompt.MAX_DICTIONARY, selected.size)
        for (name in learned) assertTrue("$name should survive the cap", name in selected)
        assertFalse("oldest lowercase jargon should yield to learned names", "jargon1" in selected)
    }

    @Test fun screenNamesDropDictionaryDupesKeepFrequencyCapThenSort() {
        val dict = Lfm3Vocab.dictionaryTerms(listOf("Hark", "GitHub"))
        val screen = listOf("hark", "GITHUB", "  Mugdha ", "Mugdha", "BART", "AGY") +
            (1..20).map { "Contact$it" }
        val kept = Lfm3Vocab.screenNames(screen, dict)
        assertEquals(Lfm3AudioPrompt.MAX_SCREEN_NAMES, kept.size)
        assertFalse(kept.any { it.equals("Hark", true) || it.equals("GitHub", true) })
        assertEquals(kept, kept.sortedWith(compareBy<String> { it.lowercase() }.thenBy { it }))
        assertTrue("Mugdha" in kept)
        assertTrue("AGY" in kept)
        assertTrue("BART" in kept)
        // Frequency order from ScreenNames is Contact1.. before later contacts; cap keeps the first extras.
        assertTrue("Contact1" in kept)
        assertFalse("Contact20" in kept)
    }

    @Test fun screenNameOrderDoesNotChangeTheSelectedSet() {
        val dict = listOf("Hearsay")
        val a = Lfm3Vocab.screenNames(listOf("BART", "AGY", "Mugdha"), dict)
        val b = Lfm3Vocab.screenNames(listOf("Mugdha", "BART", "AGY"), dict)
        assertEquals(a, b)
        assertEquals(listOf("AGY", "BART", "Mugdha"), a)
    }

    @Test fun dictionarySpellingsIncludeFixWrittenFormsAndLearnedNames() {
        val dict = Dictionary.parse(
            """
            Hearsay
            my heart -> Hark
            Mugdha
            AGY
            """.trimIndent(),
        )
        val terms = Lfm3Vocab.dictionaryTerms(dict.spellings)
        assertEquals(listOf("AGY", "Hark", "Hearsay", "Mugdha"), terms)
        val prompt = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict.spellings, listOf("BART"))
        assertTrue(prompt.staticSystem.contains("Hark"))
        assertTrue(prompt.staticSystem.contains("Mugdha"))
        assertEquals("\nOn-screen names: BART.", prompt.dynamicSystem)
    }

    @Test fun cacheKeysSeparateStaticDictionaryFromDynamicScreenNames() {
        val staticA = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, listOf("Hark", "Mugdha")).staticSystem
        val staticB = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, listOf("Mugdha", "Hark")).staticSystem
        assertEquals(Lfm3Vocab.staticCacheKey(staticA), Lfm3Vocab.staticCacheKey(staticB))

        val withBart = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, listOf("Hark"), listOf("BART"))
        val withAgy = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, listOf("Hark"), listOf("AGY"))
        val sameBart = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, listOf("Hark"), listOf("BART"))
        assertEquals(
            Lfm3Vocab.fullCacheKey(withBart.staticSystem, withBart.dynamicSystem),
            Lfm3Vocab.fullCacheKey(sameBart.staticSystem, sameBart.dynamicSystem),
        )
        assertNotEquals(
            Lfm3Vocab.fullCacheKey(withBart.staticSystem, withBart.dynamicSystem),
            Lfm3Vocab.fullCacheKey(withAgy.staticSystem, withAgy.dynamicSystem),
        )
        assertEquals(withBart.staticSystem, withAgy.staticSystem)
    }
}
