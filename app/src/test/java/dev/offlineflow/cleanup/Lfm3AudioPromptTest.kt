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
            dictionary = listOf("  Kushagra ", "GitHub", "Emile", ""),
            screenNames = listOf("kushagra", "github", "Claus", "Jenny", "Montigny", "   "),
        )
        assertTrue(
            prompt.endsWith(
                "\nThe speaker uses these words and names; spell them exactly like this if spoken: " +
                    "Emile, GitHub, Kushagra, Claus, Jenny, Montigny."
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
        assertEquals("\nOn-screen names: Splitwise, Sutter.", a.dynamicSystem)
        assertEquals("\nOn-screen names: Claus, Emile, Jenny, Montigny.", b.dynamicSystem)
        assertEquals("", c.dynamicSystem)
    }

    @Test fun splitSystemPromptDedupsScreenNamesAgainstDictionaryAndPrefersExactCasing() {
        val split = Lfm3AudioPrompt.splitSystemPrompt(
            style = Style.CASUAL,
            dictionary = listOf("Kushagra", "GitHub"),
            screenNames = listOf("kushagra", "GITHUB", "  emile ", "Emile", "Claus", "   "),
        )
        assertTrue(split.staticSystem.endsWith("spell them exactly like this if spoken: GitHub, Kushagra."))
        assertEquals("\nOn-screen names: Claus, Emile.", split.dynamicSystem)
    }

    @Test fun splitSystemPromptCapsCombinedVocabAtMaxVocab() {
        val dict = (1..35).map { "Dict$it" }
        val screen = (1..20).map { "Screen$it" }
        val split = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, screen)
        val dictTerms = Lfm3Vocab.dictionaryTerms(dict)
        assertEquals(Lfm3AudioPrompt.MAX_DICTIONARY, dictTerms.size)
        val remaining = (Lfm3AudioPrompt.MAX_VOCAB - dictTerms.size).coerceAtMost(Lfm3AudioPrompt.MAX_SCREEN_NAMES)
        val extra = Lfm3Vocab.screenNames(screen, dictTerms, remaining)
        assertEquals("\nOn-screen names: ${extra.joinToString(", ")}.", split.dynamicSystem)
        assertTrue(extra.isNotEmpty())

        val fullDict = (1..45).map { "Dict$it" }
        val splitFull = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, fullDict, screen)
        assertTrue("a full dictionary must still leave room for on-screen names", splitFull.dynamicSystem.isNotEmpty())
    }

    @Test fun splitSystemPromptCapsExtraScreenNamesAtMaxScreenNames() {
        val dict = listOf("Kushagra", "Hearsay")
        val screen = listOf("kushagra") + (1..35).map { "Contact$it" }
        val split = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, screen)
        val expected = (1..Lfm3AudioPrompt.MAX_SCREEN_NAMES).map { "Contact$it" }
            .sortedWith(compareBy<String> { it.lowercase() }.thenBy { it })
            .joinToString(", ")
        assertEquals("\nOn-screen names: $expected.", split.dynamicSystem)
    }

    @Test fun prefixCacheKeysHitWhenDictionaryAndScreenNameSetsMatch() {
        val dict = listOf("Hark", "Mugdha", "BotArk")
        val (staticA, fullA) = Lfm3AudioPrompt.prefixCacheKeys(
            Style.CASUAL, dict, listOf("BART", "AGY"),
        )
        val (staticB, fullB) = Lfm3AudioPrompt.prefixCacheKeys(
            Style.CASUAL, dict.reversed(), listOf("AGY", "BART"),
        )
        val (staticC, fullC) = Lfm3AudioPrompt.prefixCacheKeys(
            Style.CASUAL, dict, emptyList(),
        )
        val (staticD, _) = Lfm3AudioPrompt.prefixCacheKeys(
            Style.CASUAL, dict + "Hearsay", listOf("BART", "AGY"),
        )
        assertEquals(staticA, staticB)
        assertEquals(fullA, fullB)
        assertEquals(staticA, staticC)
        assertNotEquals(fullA, fullC)
        assertNotEquals(staticA, staticD)
        assertTrue(fullA.startsWith(staticA))
        assertTrue('\u0000' in fullA)
    }

    @Test fun learnedNamesAreInjectedEvenWhenTheDictionaryIsOverCap() {
        val dict = (1..40).map { "jargon$it" } + listOf("BotArk", "Hark", "AGY", "Mugdha", "BART")
        val split = Lfm3AudioPrompt.splitSystemPrompt(Style.POLISHED, dict, listOf("Priya"))
        for (name in listOf("BotArk", "Hark", "AGY", "Mugdha", "BART")) {
            assertTrue(split.staticSystem.contains(name))
        }
        // Dictionary is capped below MAX_VOCAB so on-screen names still reach the dynamic tail.
        assertEquals("\nOn-screen names: Priya.", split.dynamicSystem)
        assertTrue(split.staticSystem.contains("spell them exactly like this if spoken:"))
        assertFalse(split.staticSystem.contains("Priya"))
        assertTrue(split.staticSystem.contains("spell them exactly like this if spoken:"))
        assertTrue(split.staticSystem.contains("filler"))
        assertTrue(split.staticSystem.contains("never answer"))
    }

    @Test fun cleanPartialStripsLeadingSpaceAndWrappingQuotes() {
        assertEquals("", Lfm3AudioPrompt.cleanPartial("   "))
        assertEquals("", Lfm3AudioPrompt.cleanPartial(" \" "))
        assertEquals("Hello", Lfm3AudioPrompt.cleanPartial("\"Hello"))
        assertEquals("Hello world.", Lfm3AudioPrompt.cleanPartial("\"Hello world.\""))
        assertEquals("He said \"hi", Lfm3AudioPrompt.cleanPartial(" He said \"hi"))
    }

    @Test fun vocabReportCountsWhatReachedThePromptWithoutNamingScreenNames() {
        val dict = listOf("BotArk", "AGY")
        val screen = listOf("Hark", "botark", "Mugdha")
        val split = Lfm3AudioPrompt.splitSystemPrompt(Style.CASUAL, dict, screen)
        val r = Lfm3AudioPrompt.vocabReport(dict, screen, split, screenNamesLate = true)
        assertEquals(2, r["dictionary_in_prompt"])
        assertEquals(3, r["screen_names_seen"])
        assertEquals(2, r["screen_names_in_prompt"])
        assertEquals(true, r["screen_names_late"])
        assertFalse(r.containsKey("screen_names"))
        assertFalse(r.values.any { it is String && (it.contains("Hark") || it.contains("Mugdha")) })
    }

    @Test fun vocabReportEmpty() {
        val r = Lfm3AudioPrompt.vocabReport(emptyList(), emptyList(), Lfm3AudioPrompt.splitSystemPrompt(Style.CASUAL))
        assertEquals(0, r["screen_names_in_prompt"])
        assertFalse(r.containsKey("screen_names"))
    }
}
