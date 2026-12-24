package dev.offlineflow.asr

import dev.offlineflow.cleanup.Lfm3AudioPrompt
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.StreamFeed
import dev.offlineflow.llm.AudioRunStats
import dev.offlineflow.llm.Lfm3AudioEngine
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
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class Lfm3StreamDecoderTest {
    private val pool = Executors.newSingleThreadExecutor { r -> Thread(r, "speech") }
    private val speech = pool.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + speech)

    @After
    fun tearDown() {
        Lfm3SpeechEngine.useGpu = false
        Lfm3SpeechEngine.gpuFailedAtRuntime = false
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
        var streamSeq = 0L
        var activeStreamId = 0L
        var lastStaticSystem: String? = null
        var lastDynamicSystem: String? = null
        var lastStepMs = 0
        val pushedSizes = ArrayList<Int>()
        val threads = ArrayList<String>()
        var finishCalls = 0
        var lastMaxTokens = 0
        var cancelCalls = 0
        var ignoredStaleCancels = 0

        override fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Long {
            threads += Thread.currentThread().name
            startCalls++
            lastStaticSystem = staticSystem
            lastDynamicSystem = dynamicSystem
            lastStepMs = stepMs
            if (!startOk) {
                activeStreamId = 0L
                return 0L
            }
            activeStreamId = ++streamSeq
            return activeStreamId
        }

        override fun streamPush(pcm: FloatArray): Int {
            threads += Thread.currentThread().name
            if (activeStreamId == 0L) return -1
            if (pushedSizes.size == failPushAt) return -1
            pushedSizes += pcm.size
            return rowsPerPush(pcm.size)
        }

        override fun streamFinish(maxTokens: Int, listener: TokenListener?): String {
            threads += Thread.currentThread().name
            if (activeStreamId == 0L) throw IllegalStateException("no active stream")
            finishCalls++
            lastMaxTokens = maxTokens
            if (failFinish) {
                activeStreamId = 0L
                throw IllegalStateException("stream finish failed")
            }
            if (listener != null && tokenPieces != null) {
                for (p in tokenPieces) listener.onToken(p)
            }
            activeStreamId = 0L
            return tokenPieces?.joinToString("") ?: rawOutput
        }

        override fun streamCancel(expectedStreamId: Long) {
            if (expectedStreamId != 0L && activeStreamId != expectedStreamId) {
                ignoredStaleCancels++
                return
            }
            cancelCalls++
            activeStreamId = 0L
        }
    }

    private class FakeAudioBackend(
        override val backend: String,
        override val pinned: Boolean? = true,
        private val streamFailAtPush: Int = -1,
        private val transcribeOutput: String = "Clean output.",
        private val transcribeThrows: Throwable? = null,
        private val transcribeEmptyEvalFailure: Boolean = false,
    ) : Lfm3AudioBackend {
        override val usingGpu: Boolean get() = backend.startsWith("vulkan")
        override val supportsAudioStream: Boolean = true
        override var lastRun: AudioRunStats? = null
        override var lastStreamRun: StreamRunStats? = null
        var closed = false
        var transcribeCalls = 0
        private var seq = 0L
        private var active = 0L
        private var pushes = 0

        override fun warmPrefix(staticSystem: String): Boolean = true

        override fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Long {
            active = ++seq
            pushes = 0
            return active
        }

        override fun streamPush(pcm: FloatArray): Int {
            if (pushes == streamFailAtPush) {
                active = 0L
                return -1
            }
            pushes++
            return 4
        }

        override fun streamFinish(maxTokens: Int, listener: TokenListener?): String {
            active = 0L
            return transcribeOutput
        }

        override fun streamCancel(expectedStreamId: Long) {
            if (expectedStreamId == 0L || active == expectedStreamId) active = 0L
        }

        override fun transcribe(systemPrompt: String, pcm: FloatArray, maxTokens: Int, listener: TokenListener?): String {
            transcribeCalls++
            transcribeThrows?.let { throw it }
            if (transcribeEmptyEvalFailure) {
                lastRun = AudioRunStats(0, 0, 0, pcm.size, -1)
                return ""
            }
            lastRun = AudioRunStats(100, 50, 3, pcm.size, 110)
            return transcribeOutput
        }

        override fun close() {
            closed = true
        }
    }

    private fun StreamFeed.talkMs(ms: Int) {
        repeat(ms / 100) { feed(FloatArray(1600) { 0.05f }) }
    }

    /** Feeds 100 ms reads with speech-thread sync so each hop is processed as it arrives (real-time pacing). */
    private fun StreamFeed.talkMsPaced(ms: Int) {
        repeat(ms / 100) {
            feed(FloatArray(1600) { 0.05f })
            runBlocking { withContext(speech) {} }
        }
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
        feed.talkMsPaced(1500)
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
        // streamFinish already freed the stream, so close()'s streamCancel(streamId) is a safe stale no-op.
        assertEquals(0, client.cancelCalls)
        assertEquals(1, client.ignoredStaleCancels)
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

        feed.talkMsPaced(1000) // three 320 ms hops pushed mid-stream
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

        feed.talkMsPaced(1500)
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
        assertEquals(0L, client.activeStreamId)
        assertEquals(1, client.ignoredStaleCancels)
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
        // First close sees stream already finished (stale no-op), second close is a Kotlin-side no-op.
        assertEquals(0, client.cancelCalls)
        assertEquals(1, client.ignoredStaleCancels)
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

    @Test
    fun cancelOldFeedRightBeforeNewFeedNeverCancelsNewStream() {
        val client = FakeStreamClient(rawOutput = "Second dictation.")
        val opened1 = CountDownLatch(1)
        val feed1 = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = {
                Lfm3StreamDecoder(client, "static", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS)
                    .also { opened1.countDown() }
            },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
            eagerOpen = true,
        )
        assertTrue(opened1.await(5, TimeUnit.SECONDS))
        runBlocking { withContext(speech) {} }
        assertEquals(1L, client.activeStreamId)

        // Immediately cancel old feed and open a new eagerOpen feed on the same dispatcher + client.
        feed1.cancel()
        val feed2 = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = {
                Lfm3StreamDecoder(client, "static", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS)
            },
            hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
            eagerOpen = true,
        )

        feed2.talkMs(640)
        val result = runBlocking { feed2.finish() }
        assertNotNull("new dictation stream must not be killed by stale cancel", result)
        assertEquals("Second dictation.", result!!.text)
        assertEquals(2, client.startCalls)
        assertEquals(1, client.finishCalls)
        assertFalse(feed1.busy)
        assertFalse(feed2.busy)
    }

    @Test
    fun staleDecoderCloseAfterNewStreamStartIsNoOp() {
        val client = FakeStreamClient(rawOutput = "Still alive.")
        val stale = Lfm3StreamDecoder(client, "static", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS)
        val active = Lfm3StreamDecoder(client, "static", style = Style.POLISHED, hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS)
        assertEquals(2L, client.activeStreamId)

        // Even if stale.close() runs out of order after the new stream started, stream_id guard protects active.
        stale.close()
        assertEquals(2L, client.activeStreamId)
        assertEquals(1, client.ignoredStaleCancels)

        active.accept(FloatArray(5120) { 0.05f })
        active.decodeReady()
        active.finishInput()
        assertEquals("Still alive.", active.text())
        active.close()
    }

    @Test
    fun speechEngineReportsVulkanAndCpuBackendInSetup() {
        val gpuBackend = FakeAudioBackend(backend = "vulkan (Mali-G715)", pinned = true)
        val gpuEngine = Lfm3SpeechEngine(gpuBackend, threads = 4, cores = intArrayOf(4, 5, 6, 7), initialGpuIntent = true)
        assertTrue(gpuEngine.usingGpu)
        assertEquals("vulkan (Mali-G715)", gpuEngine.setup.ep)
        assertEquals(4, gpuEngine.setup.threads)
        assertEquals(listOf(4, 5, 6, 7), gpuEngine.setup.cores)
        assertEquals(true, gpuEngine.setup.pinned)

        val cpuBackend = FakeAudioBackend(backend = "cpu", pinned = false)
        val cpuEngine = Lfm3SpeechEngine(cpuBackend, threads = 4, cores = intArrayOf(4, 5, 6, 7), initialGpuIntent = false)
        assertFalse(cpuEngine.usingGpu)
        assertEquals("cpu", cpuEngine.setup.ep)
        assertEquals(false, cpuEngine.setup.pinned)

        val fallbackBackend = FakeAudioBackend(backend = "cpu (vulkan init fallback)", pinned = true)
        val fallbackEngine = Lfm3SpeechEngine(fallbackBackend, threads = 4, cores = intArrayOf(4, 5, 6, 7), initialGpuIntent = true)
        assertFalse(fallbackEngine.usingGpu)
        assertEquals("cpu (vulkan init fallback)", fallbackEngine.setup.ep)

        // JVM unit tests without native libhearsayllm.so safely return false.
        assertFalse(Lfm3AudioEngine.hasVulkanGpu())
    }

    @Test
    fun speechEngineAutoFallsBackToCpuOnRuntimeGpuFailure() {
        Lfm3SpeechEngine.useGpu = true
        Lfm3SpeechEngine.gpuFailedAtRuntime = false

        val brokenGpu = FakeAudioBackend(backend = "vulkan (Mali-G715)", streamFailAtPush = 0)
        val cpuFallback = FakeAudioBackend(backend = "cpu", transcribeOutput = "Recovered on CPU.")
        var reloadCalls = 0
        val engine = Lfm3SpeechEngine(
            audio = brokenGpu,
            threads = 4,
            cores = intArrayOf(4, 5, 6, 7),
            initialGpuIntent = true,
            reloadCpu = {
                reloadCalls++
                cpuFallback
            },
        )

        // Streaming push fails on GPU -> marks gpuFailedAtRuntime = true.
        val decoder = engine.openStream("static", "", Style.POLISHED)
        decoder.accept(FloatArray(5120) { 0.05f })
        var threw = false
        try {
            decoder.decodeReady()
        } catch (_: IllegalStateException) {
            threw = true
        }
        decoder.close()
        assertTrue(threw)
        assertTrue(Lfm3SpeechEngine.gpuFailedAtRuntime)
        assertFalse(Lfm3SpeechEngine.effectiveUseGpu())

        // Whole-clip fallback reloads seamlessly on CPU and succeeds.
        val out = engine.transcribeClean(FloatArray(16_000) { 0.05f }, "sys", 128)
        assertEquals("Recovered on CPU.", out)
        assertEquals(1, reloadCalls)
        assertTrue(brokenGpu.closed)
        assertFalse(engine.usingGpu)
        assertEquals("cpu", engine.setup.ep)
        assertFalse(engine.requestedGpu)
    }

    @Test
    fun speechEngineWholeClipRetriesOnCpuWhenGpuTranscribeFails() {
        Lfm3SpeechEngine.useGpu = true
        Lfm3SpeechEngine.gpuFailedAtRuntime = false

        val brokenGpu = FakeAudioBackend(backend = "vulkan (Adreno 750)", transcribeEmptyEvalFailure = true)
        val cpuFallback = FakeAudioBackend(backend = "cpu", transcribeOutput = "Whole clip CPU retry.")
        val engine = Lfm3SpeechEngine(
            audio = brokenGpu,
            threads = 4,
            cores = intArrayOf(4, 5, 6, 7),
            initialGpuIntent = true,
            reloadCpu = { cpuFallback },
        )

        val out = engine.transcribeClean(FloatArray(16_000) { 0.05f }, "sys", 128)
        assertEquals("Whole clip CPU retry.", out)
        assertTrue(Lfm3SpeechEngine.gpuFailedAtRuntime)
        assertTrue(brokenGpu.closed)
        assertEquals(1, brokenGpu.transcribeCalls)
        assertEquals(1, cpuFallback.transcribeCalls)
        assertEquals("cpu", engine.setup.ep)
    }
}
