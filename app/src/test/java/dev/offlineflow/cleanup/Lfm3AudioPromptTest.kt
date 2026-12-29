package dev.offlineflow.cleanup

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class Lfm3AudioPromptTest {

    @Test fun verbatimWithoutVocabIsExactAsrPrompt() {
        assertEquals("Perform ASR in English.", Lfm3AudioPrompt.systemPrompt(Style.VERBATIM))
        assertEquals("Perform ASR in English.", Lfm3AudioPrompt.systemPrompt(Style.VERBATIM, emptyList(), emptyList()))
    }

    @Test fun casualAndPolishedIncludeCleanupRulesAndDifferByStyle() {
        val casual = Lfm3AudioPrompt.systemPrompt(Style.CASUAL)
        val polished = Lfm3AudioPrompt.systemPrompt(Style.POLISHED)

        assertNotEquals(casual, polished)
        for (p in listOf(casual, polished)) {
            assertTrue(p.contains("filler", ignoreCase = true))
            assertTrue(p.contains("never answer", ignoreCase = true))
            assertTrue(p.contains("meaning words", ignoreCase = true))
            assertTrue(p.contains("digits", ignoreCase = true))
            assertFalse(p.contains("spell them exactly like this"))
        }
        assertTrue(casual.contains("casual", ignoreCase = true))
        assertTrue(polished.contains("polished", ignoreCase = true))
    }

    @Test fun appendsDeduplicatedVocabPreferringExactCasing() {
        val prompt = Lfm3AudioPrompt.systemPrompt(
            style = Style.POLISHED,
            dictionary = listOf("  kushagra ", "GitHub", "Emile", ""),
            screenNames = listOf("Kushagra", "github", "Claus", "Jenny", "Montigny", "   "),
        )
        assertTrue(
            prompt.endsWith(
                "\nThe speaker uses these words and names; spell them exactly like this if spoken: " +
                    "Kushagra, GitHub, Emile, Claus, Jenny, Montigny."
            )
        )
    }

    @Test fun verbatimAppendsVocabWhenProvided() {
        val prompt = Lfm3AudioPrompt.systemPrompt(
            style = Style.VERBATIM,
            dictionary = listOf("Hearsay"),
            screenNames = listOf("LFM3"),
        )
        assertTrue(prompt.startsWith("Perform ASR in English.\n"))
        assertTrue(prompt.endsWith("spell them exactly like this if spoken: Hearsay, LFM3."))
    }

    @Test fun capsVocabAtMaxTerms() {
        val dict = (1..30).map { "DictWord$it" }
        val screen = (1..30).map { "ScreenName$it" }
        val merged = Lfm3AudioPrompt.mergeVocab(dict, screen)

        assertEquals(Lfm3AudioPrompt.MAX_VOCAB, merged.size)
        assertEquals("DictWord1", merged.first())
        assertEquals("ScreenName10", merged.last())
    }

    @Test fun postProcessHandlesQuotesAndCasualTrailingPeriod() {
        assertEquals("See you at 6", Lfm3AudioPrompt.postProcess("\"See you at 6.\"", Style.CASUAL))
        assertEquals("See you at 6.", Lfm3AudioPrompt.postProcess("\"See you at 6.\"", Style.POLISHED))
        assertEquals("First sentence. Second one.", Lfm3AudioPrompt.postProcess("First sentence. Second one.", Style.CASUAL))
        assertEquals("Are you free?", Lfm3AudioPrompt.postProcess("Are you free?", Style.CASUAL))
        assertEquals("Wait...", Lfm3AudioPrompt.postProcess("Wait...", Style.CASUAL))
    }

    @Test fun maxTokensScalesWithinBounds() {
        assertEquals(128, Lfm3AudioPrompt.maxTokensFor(16_000 * 2))
        assertEquals(156, Lfm3AudioPrompt.maxTokensFor(16_000 * 10))
        assertEquals(1024, Lfm3AudioPrompt.maxTokensFor(16_000 * 300))
    }

    @Test fun splitSystemPromptKeepsStaticPrefixInvariantAcrossScreenNames() {
        val dict = listOf("Kushagra", "Hearsay", "GitHub")
        val a = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, listOf("Sutter", "Splitwise"))
        val b = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, listOf("Emile", "Claus", "Jenny", "Montigny"))
        val c = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, emptyList())

        assertEquals(a.staticSystem, b.staticSystem)
        assertEquals(a.staticSystem, c.staticSystem)
        assertEquals(Lfm3AudioPrompt.systemPrompt(Style.POLISHED, dict), a.staticSystem)
        assertEquals("\nOn-screen names: Sutter, Splitwise.", a.dynamicSystem)
        assertEquals("\nOn-screen names: Emile, Claus, Jenny, Montigny.", b.dynamicSystem)
        assertEquals("", c.dynamicSystem)
    }

    @Test fun splitSystemPromptDedupsScreenNamesAgainstDictionaryAndPrefersExactCasing() {
        val split = Lfm3AudioPrompt.splitSystemPrompt(
            style = Style.CASUAL,
            dictionary = listOf("Kushagra", "GitHub"),
            screenNames = listOf("kushagra", "GITHUB", "  emile ", "Emile", "Claus", "   "),
        )
        assertTrue(split.staticSystem.endsWith("spell them exactly like this if spoken: Kushagra, GitHub."))
        assertEquals("\nOn-screen names: Emile, Claus.", split.dynamicSystem)
    }

    @Test fun splitSystemPromptCapsCombinedVocabAtMaxVocab() {
        val dict = (1..35).map { "Dict$it" }
        val screen = (1..20).map { "Screen$it" }
        val split = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, screen)
        assertEquals("\nOn-screen names: Screen1, Screen2, Screen3, Screen4, Screen5.", split.dynamicSystem)

        val fullDict = (1..45).map { "Dict$it" }
        val splitFull = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, fullDict, screen)
        assertEquals("", splitFull.dynamicSystem)
    }

    @Test fun splitSystemPromptCapsExtraScreenNamesAtMaxScreenNames() {
        val dict = listOf("Kushagra", "Hearsay")
        val screen = listOf("kushagra") + (1..35).map { "Contact$it" }
        val split = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, screen)
        val expected = (1..Lfm3AudioPrompt.MAX_SCREEN_NAMES).joinToString(", ") { "Contact$it" }
        assertEquals("\nOn-screen names: $expected.", split.dynamicSystem)
    }

    @Test fun cleanPartialStripsLeadingSpaceAndWrappingQuotes() {
        assertEquals("", Lfm3AudioPrompt.cleanPartial("   "))
        assertEquals("", Lfm3AudioPrompt.cleanPartial(" \" "))
        assertEquals("Hello", Lfm3AudioPrompt.cleanPartial("\"Hello"))
        assertEquals("Hello world.", Lfm3AudioPrompt.cleanPartial("\"Hello world.\""))
        assertEquals("He said \"hi", Lfm3AudioPrompt.cleanPartial(" He said \"hi"))
    }

    @Test fun vocabReportCountsWhatReachedThePrompt() {
        val dict = listOf("BotArk", "AGY")
        val screen = listOf("Hark", "botark", "Mugdha")
        val r = Lfm3AudioPrompt.vocabReport(dict, screen, Lfm3AudioPrompt.splitSystemPrompt(Style.CASUAL, dict, screen))
        assertEquals(2, r["dictionary_in_prompt"])
        assertEquals(3, r["screen_names_seen"])
        assertEquals(2, r["screen_names_in_prompt"])
        assertEquals("Hark, Mugdha", r["screen_names"])
    }

    @Test fun vocabReportEmpty() {
        val r = Lfm3AudioPrompt.vocabReport(emptyList(), emptyList(), Lfm3AudioPrompt.splitSystemPrompt(Style.CASUAL))
        assertEquals(0, r["screen_names_in_prompt"])
        assertEquals("", r["screen_names"])
    }
}
