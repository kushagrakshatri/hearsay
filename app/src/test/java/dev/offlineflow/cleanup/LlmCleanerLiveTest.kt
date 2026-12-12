package dev.offlineflow.cleanup

import dev.offlineflow.llm.TextEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Live clean-ahead for Hearsay Clean + names (test-100 regression): stretches cleaned while the user talks must be reused
 * at release when on-screen names are known, and a dictation with nothing cleaned ahead gets one whole-text pass.
 */
class LlmCleanerLiveTest {
    private val retriever: NameRetriever by lazy {
        val f = listOf("src/main/assets", "app/src/main/assets").map { File(it, NameRetriever.ASSET) }.first { it.exists() }
        f.inputStream().use { NameRetriever.load(it) }
    }

    /** Echoes the transcript (dropping the names line) and records every user turn it was asked to complete. */
    private class Echo : TextEngine {
        val turns = ArrayList<String>()
        override val backend = "fake CPU"
        override val preparedCount = 1
        override fun prepare(system: String, examples: List<String>) = 1
        override fun complete(handle: Int, note: String?, user: String, maxTokens: Int): String {
            turns += user
            return user.substringAfter("\n\n", user).replaceFirstChar { it.uppercase() }.let { if (it.endsWith(".")) it else "$it." }
        }
        override fun close() {}
    }

    private val pieces = listOf(
        "hey cash agra can you send me the slides",
        "i want to go over them with mug da before the meeting",
        "we can meet at the office around three tomorrow",
    )
    private val screen = listOf("Kushagra", "Mugdha", "Vidushi", "Pleasanton")

    private fun soFar(n: Int) = pieces.take(n)

    @Test fun liveStretchesWithScreenNamesAreReusedAtRelease() {
        val e = Echo()
        val c = LlmCleaner.forTest(e, emptyList(), zeroShot = true, retriever = retriever)
        for (n in 1..pieces.size) c.cleanAhead(soFar(n), Style.POLISHED, names = screen)
        val live = e.turns.size
        assertEquals(pieces.size, live)
        assertTrue("a stretch was shown a names line", e.turns.any { it.startsWith("Relevant vocabulary: ") })
        c.clean(Joins.join(pieces), Style.POLISHED, screen, pieces)
        assertEquals("nothing cleaned again at release", live, e.turns.size)
        assertEquals(pieces.size, c.lastReused)
        assertEquals(0, c.lastLive?.get("reused_other_names"))
    }

    @Test fun stretchCleanedWithoutANameItWouldNowBeShownIsCleanedAgain() {
        val e = Echo()
        val c = LlmCleaner.forTest(e, emptyList(), zeroShot = true, retriever = retriever)
        for (n in 1..pieces.size) c.cleanAhead(soFar(n), Style.POLISHED) // no screen names while talking
        val live = e.turns.size
        c.clean(Joins.join(pieces), Style.POLISHED, screen, pieces)
        val again = e.turns.drop(live)
        // Only stretches the final pass shows a name are cleaned again, each with its names line.
        assertTrue(again.isNotEmpty())
        assertTrue(again.all { it.startsWith("Relevant vocabulary: ") })
        assertEquals(pieces.size - again.size, c.lastReused)
    }

    @Test fun nothingCleanedAheadIsOneWholePass() {
        val e = Echo()
        val c = LlmCleaner.forTest(e, emptyList(), zeroShot = true, retriever = retriever)
        c.clean(Joins.join(pieces), Style.POLISHED, screen, pieces)
        assertEquals(1, e.turns.size)
        assertEquals("whole", c.lastLive?.get("final"))
        assertTrue(e.turns[0].endsWith(RulesCleaner.clean(Joins.join(pieces))))
    }

    @Test fun reusableOnlyWhenEveryWantedNameWasShown() {
        assertTrue(LlmCleaner.reusable(listOf("A", "B"), listOf("A")))
        assertTrue(LlmCleaner.reusable(listOf("A"), emptyList()))
        assertFalse(LlmCleaner.reusable(emptyList(), listOf("A")))
        assertFalse(LlmCleaner.reusable(listOf("B"), listOf("A", "B")))
    }
}
