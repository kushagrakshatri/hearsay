package dev.offlineflow.asr

import dev.offlineflow.cleanup.Lfm3AudioPrompt
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.StreamFeed
import dev.offlineflow.llm.StreamRunStats
import dev.offlineflow.llm.TokenListener
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.Executors

class Lfm3StreamDecoderTest {
    private val pool = Executors.newSingleThreadExecutor { r -> Thread(r, "speech") }
    private val speech = pool.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + speech)

    @After
    fun tearDown() {
        pool.shutdownNow()
    }

    private class FakeStreamClient(
        private val startOk: Boolean = true,
        private val failPushAt: Int = -1,
        private val failFinish: Boolean = false,
        private val rawOutput: String = "Hello world.",
        private val tokenPieces: List<String>? = null,
        private val rowsPerPush: (Int) -> Int = { n -> if (n >= 5120) 4 else 0 },
    ) : Lfm3StreamClient {
        var startCalls = 0
        var lastStaticSystem: String? = null
        var lastDynamicSystem: String? = null
        var lastStepMs = 0
        val pushedSizes = ArrayList<Int>()
        val threads = ArrayList<String>()
        var finishCalls = 0
        var lastMaxTokens = 0
        var cancelCalls = 0

        override fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Boolean {
            threads += Thread.currentThread().name
            startCalls++
            lastStaticSystem = staticSystem
            lastDynamicSystem = dynamicSystem
            lastStepMs = stepMs
            return startOk
        }

        override fun streamPush(pcm: FloatArray): Int {
            threads += Thread.currentThread().name
            if (pushedSizes.size == failPushAt) return -1
            pushedSizes += pcm.size
            return rowsPerPush(pcm.size)
        }

        override fun streamFinish(maxTokens: Int, listener: TokenListener?): String {
            threads += Thread.currentThread().name
            finishCalls++
            lastMaxTokens = maxTokens
            if (failFinish) throw IllegalStateException("stream finish failed")
            if (listener != null && tokenPieces != null) {
                for (p in tokenPieces) listener.onToken(p)
            }
            return tokenPieces?.joinToString("") ?: rawOutput
        }

        override fun streamCancel() {
            cancelCalls++
        }
    }

    private fun StreamFeed.talkMs(ms: Int) {
        repeat(ms / 100) { feed(FloatArray(1600) { 0.05f }) }
    }

    @Test
    fun multiHopFeedPrefillsHopsAndPostProcessesOutput() {
        val client = FakeStreamClient(rawOutput = "\"Emile Claus met Jenny Montigny.\"")
        val split = Lfm3AudioPrompt.splitSystemPrompt(
            Style.CASUAL,
            dictionary = listOf("Hearsay"),
            screenNames = listOf("Emile", "Claus", "Jenny", "Montigny"),
        )
        var now = 100L
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = {
                Lfm3StreamDecoder(
                    client = client,
                    staticSystem = split.staticSystem,
                    dynamicSystem = split.dynamicSystem,
                    style = Style.CASUAL,
                    maxTokens = 1024,
                    hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
                    clock = { now += 12L; now },
                )
            },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )

        // 1.5 s = 24,000 samples -> four 320 ms hops (5,120 * 4 = 20,480) + 3,520 sample tail (220 ms)
        feed.talkMs(1500)
        val result = runBlocking { feed.finish() }
        assertNotNull(result)
        result!!

        assertEquals(1, client.startCalls)
        assertEquals(split.staticSystem, client.lastStaticSystem)
        assertEquals(split.dynamicSystem, client.lastDynamicSystem)
        assertEquals(320, Lfm3SpeechEngine.DEFAULT_HOP_MS)
        assertEquals(320, client.lastStepMs)
        assertEquals(listOf(5120, 5120, 5120, 5120, 3520), client.pushedSizes)
        assertEquals(1, client.finishCalls)
        assertEquals(Lfm3AudioPrompt.maxTokensFor(24_000), client.lastMaxTokens)
        assertEquals(1, client.cancelCalls)
        assertTrue(client.threads.all { it.startsWith("speech") })
        // Wrapping quotes stripped + trailing period removed for single-sentence CASUAL.
        assertEquals("Emile Claus met Jenny Montigny", result.text)
        assertEquals(320, result.stats["chunk_ms"])
        assertEquals(1500L, result.stats["audio_ms"])
        assertEquals(5, result.stats["hops"])
        assertEquals(4, result.stats["chunks_run"])
        assertFalse(feed.busy)
    }

    @Test
    fun cancelMidStreamFreesNativeStreamAndSkipsFinish() {
        val client = FakeStreamClient()
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )

        feed.talkMs(1000) // three 320 ms hops queued
        assertTrue(feed.busy)
        feed.cancel()
        feed.talkMs(1000) // ignored after cancel

        runBlocking { withContext(speech) {} }
        runBlocking { withContext(speech) {} }

        assertEquals(0, client.finishCalls)
        assertEquals(1, client.cancelCalls)
        assertFalse(feed.busy)
        var partialCalled = false
        assertNull(runBlocking { feed.finish(onPartial = { partialCalled = true }) })
        assertFalse(partialCalled)
    }

    @Test
    fun shortClipUnderOneHopStillStartsPushesAndFinishes() {
        val client = FakeStreamClient(rawOutput = "Sounds good.")
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )

        feed.talkMs(300) // 4,800 samples < 5,120 (1 hop)
        val result = runBlocking { feed.finish() }
        assertNotNull(result)
        result!!

        assertEquals(1, client.startCalls)
        assertEquals(listOf(4800), client.pushedSizes)
        assertEquals(1, client.finishCalls)
        assertEquals("Sounds good.", result.text)
        assertEquals(1, result.stats["hops"])
        assertEquals(300L, result.stats["audio_ms"])
        assertFalse(feed.busy)
    }

    @Test
    fun streamStartFailureReturnsNullForWholeClipFallback() {
        val client = FakeStreamClient(startOk = false)
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )

        feed.talkMs(600)
        assertNull(runBlocking { feed.finish() })
        assertNotNull(feed.error)
        assertEquals(0, client.pushedSizes.size)
        assertEquals(0, client.finishCalls)
        assertFalse(feed.busy)
    }

    @Test
    fun streamPushContextOverflowReturnsNullAndCancelsCleanly() {
        val client = FakeStreamClient(failPushAt = 1)
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )

        feed.talkMs(1500)
        assertNull(runBlocking { feed.finish() })
        assertNotNull(feed.error)
        assertEquals(1, client.pushedSizes.size)
        assertEquals(0, client.finishCalls)
        assertEquals(1, client.cancelCalls)
        assertFalse(feed.busy)
    }

    @Test
    fun streamFinishErrorReturnsNullAndCancelsCleanly() {
        val client = FakeStreamClient(failFinish = true)
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )

        feed.talkMs(600)
        assertNull(runBlocking { feed.finish() })
        assertNotNull(feed.error)
        assertEquals(1, client.finishCalls)
        assertEquals(1, client.cancelCalls)
        assertFalse(feed.busy)
    }

    @Test
    fun directDecoderDrainsUnpushedAudioOnFinishAndCloseIsIdempotent() {
        val client = FakeStreamClient(rawOutput = "Direct clip.")
        val decoder = Lfm3StreamDecoder(client, "prompt", style = Style.POLISHED, maxTokens = 64, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS)

        decoder.accept(FloatArray(1600))
        decoder.accept(FloatArray(1600))
        decoder.finishInput()
        // Repeated decodeReady/finishInput/close after completion are safe no-ops.
        assertEquals(0, decoder.decodeReady().size)
        decoder.finishInput()
        assertEquals("Direct clip.", decoder.text())
        assertEquals(listOf(3200), client.pushedSizes)
        assertEquals(64, client.lastMaxTokens)

        decoder.close()
        decoder.close()
        assertEquals(1, client.cancelCalls)
    }

    @Test
    fun streamFeedForwardsLivePartialTokensAndStripsLeadingQuote() {
        val client = FakeStreamClient(tokenPieces = listOf("\"", "An", " important", " person", ".", "\""))
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "static", "\nOn-screen names: Emile.", Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )
        val partials = ArrayList<String>()
        feed.talkMs(600)
        val result = runBlocking { feed.finish(onPartial = { partials += it }) }
        assertNotNull(result)
        assertEquals("An important person.", result!!.text)
        assertEquals(
            listOf("An", "An important", "An important person", "An important person.", "An important person."),
            partials,
        )
    }

    @Test
    fun partialCallbackExceptionDoesNotAbortDecodeOrDropTranscript() {
        val client = FakeStreamClient(tokenPieces = listOf("Hello", " world", "."))
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "static", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS) },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
        )
        var calls = 0
        feed.talkMs(500)
        val result = runBlocking {
            feed.finish(onPartial = {
                calls++
                throw RuntimeException("UI callback boom")
            })
        }
        assertNotNull(result)
        assertEquals("Hello world.", result!!.text)
        // Failed once on first token, disabled for remaining tokens without crashing decode.
        assertEquals(1, calls)
    }

    @Test
    fun streamRunStatsDerivedMetrics() {
        val stats = StreamRunStats(
            prefixMs = 300,
            streamPushMs = 580,
            flushMs = 50,
            decodeMs = 250,
            tokens = 20,
            audioSamples = 128_000,
            firstTokenMs = 95,
            prefixCacheHit = true,
        )
        assertEquals(300L, stats.postReleaseMs)
        assertEquals(8000L, stats.audioMs)
        assertEquals(80.0, stats.tokensPerSec!!, 1e-9)
        assertEquals(95L, stats.firstTokenMs)
        assertTrue(stats.prefixCacheHit)
    }
}
