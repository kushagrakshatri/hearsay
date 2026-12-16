package dev.offlineflow.cleanup

import dev.offlineflow.core.StreamDecoder
import dev.offlineflow.core.StreamFeed
import dev.offlineflow.llm.TextEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LivePrefillTest {
    @Test
    fun turnStartIsExactPrefixOfTurnAcrossAllFormats() {
        for (fmt in LlmCleaner.Format.entries) {
            val user = "I am testing Wispr Flow on Pixel"
            val prefix = "I am testing Wispr "
            assertTrue("${fmt.name} turn must start with turnStart", fmt.turn(user).startsWith(fmt.turnStart(prefix)))
        }
    }

    @Test
    fun stablePrefixDropsTrailingWordAndRequiresThreeStableWords() {
        assertEquals("", LlmCleaner.stablePrefix("hello"))
        assertEquals("", LlmCleaner.stablePrefix("one two three"))
        assertEquals("one two three ", LlmCleaner.stablePrefix("one two three four"))
        assertEquals("one two three ", LlmCleaner.stablePrefix("  one two three partial"))
    }

    @Test
    fun prefillAheadFeedsStablePrefixAndRespectsGuards() {
        val prefilled = ArrayList<String>()
        val fake = object : TextEngine {
            override val backend = "fake"
            override val preparedCount = 1
            override fun prepare(system: String, examples: List<String>) = 0
            override fun complete(handle: Int, note: String?, user: String, maxTokens: Int) = user
            override fun prefill(handle: Int, note: String?, userPrefix: String): Boolean {
                prefilled += userPrefix
                return true
            }
            override fun close() {}
        }
        val cleaner = LlmCleaner.forTest(fake, emptyList(), zeroShot = true, retriever = null)

        // Too short (<3 stable words) -> skipped
        assertFalse(cleaner.prefillAhead("one two three", Style.POLISHED))
        // Verbatim -> skipped
        assertFalse(cleaner.prefillAhead("one two three four", Style.VERBATIM))
        // Not talking anymore -> skipped
        assertFalse(cleaner.prefillAhead("one two three four", Style.POLISHED, stillTalking = { false }))
        // Valid live partial -> prefills stable prefix with trailing space
        assertTrue(cleaner.prefillAhead("I am testing Hearsay stream", Style.POLISHED))
        assertEquals(listOf("I am testing Hearsay "), prefilled)
    }

    @Test
    fun streamFeedEmitsGrowingPartialsOnlyWhileTalking() = runBlocking {
        val partials = ArrayList<String>()
        val texts = ArrayDeque(listOf("I am", "I am", "I am testing Hearsay now"))
        val decoded = java.util.concurrent.CountDownLatch(3)
        val dec = object : StreamDecoder {
            private var cur = ""
            override fun accept(samples: FloatArray) {}
            override fun decodeReady(): LongArray {
                if (texts.isNotEmpty()) {
                    cur = texts.removeFirst()
                    decoded.countDown()
                }
                return longArrayOf(5L)
            }
            override fun finishInput() {}
            override fun text() = cur
            override fun close() {}
        }
        val feed = StreamFeed(
            scope = this,
            dispatcher = Dispatchers.Default.limitedParallelism(1),
            open = { dec },
            hopMs = 100,
            onPartial = { synchronized(partials) { partials += it } },
        )
        val hop = FloatArray(1600)
        feed.feed(hop)
        feed.feed(hop)
        feed.feed(hop)
        assertTrue(decoded.await(2, java.util.concurrent.TimeUnit.SECONDS))
        val res = feed.finish()
        assertEquals("I am testing Hearsay now", res?.text)
        assertEquals(listOf("I am", "I am testing Hearsay now"), partials)
    }
}
