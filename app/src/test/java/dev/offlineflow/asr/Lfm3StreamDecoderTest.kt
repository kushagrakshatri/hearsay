package dev.offlineflow.asr

import dev.offlineflow.cleanup.Lfm3AudioPrompt
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.StreamFeed
import dev.offlineflow.llm.StreamRunStats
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
        private val rowsPerPush: (Int) -> Int = { n -> if (n >= 7680) 6 else 0 },
    ) : Lfm3StreamClient {
        var startCalls = 0
        var lastSystemPrompt: String? = null
        var lastStepMs = 0
        val pushedSizes = ArrayList<Int>()
        val threads = ArrayList<String>()
        var finishCalls = 0
        var lastMaxTokens = 0
        var cancelCalls = 0

        override fun streamStart(systemPrompt: String, stepMs: Int): Boolean {
            threads += Thread.currentThread().name
            startCalls++
            lastSystemPrompt = systemPrompt
            lastStepMs = stepMs
            return startOk
        }

        override fun streamPush(pcm: FloatArray): Int {
            threads += Thread.currentThread().name
            if (pushedSizes.size == failPushAt) return -1
            pushedSizes += pcm.size
            return rowsPerPush(pcm.size)
        }

        override fun streamFinish(maxTokens: Int): String {
            threads += Thread.currentThread().name
            finishCalls++
            lastMaxTokens = maxTokens
            if (failFinish) throw IllegalStateException("stream finish failed")
            return rawOutput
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
        val prompt = Lfm3AudioPrompt.systemPrompt(Style.CASUAL, listOf("Emile", "Claus", "Jenny", "Montigny"))
        var now = 100L
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = {
                Lfm3StreamDecoder(
                    client = client,
                    systemPrompt = prompt,
                    style = Style.CASUAL,
                    maxTokens = 1024,
                    hopMs = 480,
                    clock = { now += 12L; now },
                )
            },
            hopMs = 480,
        )

        // 1.5 s = 24,000 samples -> three 480 ms hops (7,680 * 3 = 23,040) + 960 sample tail (60 ms)
        feed.talkMs(1500)
        val result = runBlocking { feed.finish() }
        assertNotNull(result)
        result!!

        assertEquals(1, client.startCalls)
        assertEquals(prompt, client.lastSystemPrompt)
        assertEquals(480, client.lastStepMs)
        assertEquals(listOf(7680, 7680, 7680, 960), client.pushedSizes)
        assertEquals(1, client.finishCalls)
        assertEquals(Lfm3AudioPrompt.maxTokensFor(24_000), client.lastMaxTokens)
        assertEquals(1, client.cancelCalls)
        assertTrue(client.threads.all { it.startsWith("speech") })
        // Wrapping quotes stripped + trailing period removed for single-sentence CASUAL.
        assertEquals("Emile Claus met Jenny Montigny", result.text)
        assertEquals(480, result.stats["chunk_ms"])
        assertEquals(1500L, result.stats["audio_ms"])
        assertEquals(4, result.stats["hops"])
        assertEquals(3, result.stats["chunks_run"])
        assertFalse(feed.busy)
    }

    @Test
    fun cancelMidStreamFreesNativeStreamAndSkipsFinish() {
        val client = FakeStreamClient()
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", Style.POLISHED, hopMs = 480) },
            hopMs = 480,
        )

        feed.talkMs(1000) // two 480 ms hops queued
        assertTrue(feed.busy)
        feed.cancel()
        feed.talkMs(1000) // ignored after cancel

        runBlocking { withContext(speech) {} }
        runBlocking { withContext(speech) {} }

        assertEquals(0, client.finishCalls)
        assertEquals(1, client.cancelCalls)
        assertFalse(feed.busy)
        assertNull(runBlocking { feed.finish() })
    }

    @Test
    fun shortClipUnderOneHopStillStartsPushesAndFinishes() {
        val client = FakeStreamClient(rawOutput = "Sounds good.")
        val feed = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { Lfm3StreamDecoder(client, "prompt", Style.POLISHED, hopMs = 480) },
            hopMs = 480,
        )

        feed.talkMs(300) // 4,800 samples < 7,680 (1 hop)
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
            open = { Lfm3StreamDecoder(client, "prompt", Style.POLISHED, hopMs = 480) },
            hopMs = 480,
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
            open = { Lfm3StreamDecoder(client, "prompt", Style.POLISHED, hopMs = 480) },
            hopMs = 480,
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
            open = { Lfm3StreamDecoder(client, "prompt", Style.POLISHED, hopMs = 480) },
            hopMs = 480,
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
        val decoder = Lfm3StreamDecoder(client, "prompt", Style.POLISHED, maxTokens = 64, hopMs = 480)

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
    fun streamRunStatsDerivedMetrics() {
        val stats = StreamRunStats(
            prefixMs = 300,
            streamPushMs = 580,
            flushMs = 50,
            decodeMs = 250,
            tokens = 20,
            audioSamples = 128_000,
        )
        assertEquals(300L, stats.postReleaseMs)
        assertEquals(8000L, stats.audioMs)
        assertEquals(80.0, stats.tokensPerSec!!, 1e-9)
    }
}
