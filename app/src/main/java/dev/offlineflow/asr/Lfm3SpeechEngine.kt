package dev.offlineflow.asr

import dev.offlineflow.cleanup.Lfm3AudioPrompt
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.StreamDecoder
import dev.offlineflow.llm.AudioRunStats
import dev.offlineflow.llm.CpuCores
import dev.offlineflow.llm.Lfm3AudioEngine
import dev.offlineflow.llm.StreamRunStats
import dev.offlineflow.llm.TokenListener
import dev.offlineflow.model.ModelManager
import dev.offlineflow.telemetry.Telemetry
import java.io.File

/**
 * Native streaming hooks behind [Lfm3StreamDecoder], abstracted so the [StreamDecoder] lifecycle
 * can be unit-tested on the JVM without loading JNI libraries.
 */
internal interface Lfm3StreamClient {
    /** Opens a streaming session and returns a positive monotonic stream ID, or `0L` on failure. */
    fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Long
    fun streamPush(pcm: FloatArray): Int
    fun streamFinish(maxTokens: Int, listener: TokenListener? = null): String
    /** Cancels the active stream; when [expectedStreamId] > 0, no-ops if a newer stream is active. */
    fun streamCancel(expectedStreamId: Long = 0L)
}

/**
 * Thin abstraction over [Lfm3AudioEngine] so [Lfm3SpeechEngine] setup reporting and GPU->CPU
 * runtime fallback can be unit-tested on the JVM without loading JNI libraries.
 */
internal interface Lfm3AudioBackend : Lfm3StreamClient, AutoCloseable {
    val pinned: Boolean?
    val backend: String
    val usingGpu: Boolean
    val supportsAudioStream: Boolean
    val lastRun: AudioRunStats?
    val lastStreamRun: StreamRunStats?
    fun warmPrefix(staticSystem: String): Boolean
    fun transcribe(systemPrompt: String, pcm: FloatArray, maxTokens: Int, listener: TokenListener? = null): String
}

private class NativeLfm3AudioBackend(private val engine: Lfm3AudioEngine) : Lfm3AudioBackend {
    override val pinned: Boolean? get() = engine.pinned
    override val backend: String get() = engine.backend
    override val usingGpu: Boolean get() = engine.usingGpu
    override val supportsAudioStream: Boolean get() = engine.supportsAudioStream
    override val lastRun: AudioRunStats? get() = engine.lastRun
    override val lastStreamRun: StreamRunStats? get() = engine.lastStreamRun
    override fun warmPrefix(staticSystem: String): Boolean = engine.warmPrefix(staticSystem)
    override fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Long =
        engine.streamStartId(staticSystem, dynamicSystem, stepMs)
    override fun streamPush(pcm: FloatArray): Int = engine.streamPush(pcm)
    override fun streamFinish(maxTokens: Int, listener: TokenListener?): String = engine.streamFinish(maxTokens, listener)
    override fun streamCancel(expectedStreamId: Long) = engine.streamCancel(expectedStreamId)
    override fun transcribe(systemPrompt: String, pcm: FloatArray, maxTokens: Int, listener: TokenListener?): String =
        engine.transcribe(systemPrompt, pcm, maxTokens, listener)
    override fun close() = engine.close()
}

/**
 * [StreamDecoder] backed by LFM3-Audio-2B's causal streaming audio encoder (`mtmd_audio_stream`,
 * `n_prompt == 0`), prefilling audio embedding rows directly into KV cache while the user speaks.
 * All calls must run on the speech thread (`Brain.asr`), as enforced by [dev.offlineflow.core.StreamFeed].
 */
internal class Lfm3StreamDecoder(
    private val client: Lfm3StreamClient,
    staticSystem: String,
    dynamicSystem: String = "",
    private val style: Style,
    private val maxTokens: Int = 512,
    hopMs: Int = Lfm3SpeechEngine.DEFAULT_HOP_MS,
    private val clock: () -> Long = { System.nanoTime() / 1_000_000L },
) : StreamDecoder {

    private val streamId: Long
    private val pending = ArrayList<FloatArray>()
    private var totalSamples = 0
    private var resultText = ""
    private var finished = false
    private var closed = false

    init {
        streamId = client.streamStart(staticSystem, dynamicSystem, hopMs)
        if (streamId <= 0L) {
            throw IllegalStateException("LFM3 audio stream start failed")
        }
    }

    override fun accept(samples: FloatArray) {
        if (samples.isEmpty() || finished || closed) return
        pending.add(samples)
        totalSamples += samples.size
    }

    private fun pushPending(): Pair<Int, Long> {
        if (pending.isEmpty()) return 0 to 0L
        val pcm = if (pending.size == 1) {
            pending.removeAt(0)
        } else {
            val total = pending.sumOf { it.size }
            val merged = FloatArray(total)
            var off = 0
            for (chunk in pending) {
                chunk.copyInto(merged, off)
                off += chunk.size
            }
            pending.clear()
            merged
        }
        val t0 = clock()
        val rows = client.streamPush(pcm)
        val elapsed = (clock() - t0).coerceAtLeast(0L)
        if (rows < 0) {
            throw IllegalStateException("LFM3 audio stream push failed")
        }
        return rows to elapsed
    }

    override fun decodeReady(): LongArray {
        if (finished || closed || pending.isEmpty()) return LongArray(0)
        val (rows, elapsed) = pushPending()
        return if (rows > 0) longArrayOf(elapsed) else LongArray(0)
    }

    override fun finishInput() = finishInput(null)

    override fun finishInput(onPartial: ((String) -> Unit)?) {
        if (finished || closed) return
        if (pending.isNotEmpty()) {
            pushPending()
        }
        val budget = Lfm3AudioPrompt.maxTokensFor(totalSamples).coerceAtMost(maxTokens)
        val listener = onPartial?.let { cb ->
            val sb = StringBuilder()
            var callbackFailed = false
            TokenListener { piece ->
                if (piece.isEmpty() || closed) return@TokenListener
                sb.append(piece)
                val partial = Lfm3AudioPrompt.cleanPartial(sb.toString())
                if (partial.isNotEmpty() && !callbackFailed) {
                    try {
                        cb(partial)
                    } catch (_: Throwable) {
                        callbackFailed = true
                    }
                }
            }
        }
        val raw = client.streamFinish(budget, listener)
        resultText = Lfm3AudioPrompt.postProcess(raw, style)
        finished = true
    }

    override fun text(): String = resultText

    override fun close() {
        if (closed) return
        closed = true
        pending.clear()
        client.streamCancel(streamId)
    }
}

/**
 * Single-model LFM3-Audio-2B engine (llama.cpp + libmtmd) implementing [SpeechEngine].
 * Encodes 16 kHz mono audio and decodes clean text in one pass without a separate cleanup LLM,
 * supporting both v2 live streaming prefill ([openStream]) and v1 whole-clip fallback ([transcribeClean]).
 */
class Lfm3SpeechEngine internal constructor(
    private var audio: Lfm3AudioBackend,
    private val threads: Int,
    private val cores: IntArray,
    initialGpuIntent: Boolean = false,
    private val reloadCpu: (() -> Lfm3AudioBackend)? = null,
) : SpeechEngine {

    /** Whether this engine instance was loaded with GPU requested (tracks toggle changes). */
    @Volatile var requestedGpu: Boolean = initialGpuIntent
        private set

    override val backend: String = BACKEND

    override val setup: SpeechSetup
        get() = SpeechSetup(threads, cores.toList(), audio.pinned, audio.backend)

    val usingGpu: Boolean get() = audio.usingGpu
    val lastRun: AudioRunStats? get() = audio.lastRun
    val lastStreamRun: StreamRunStats? get() = audio.lastStreamRun
    val supportsAudioStream: Boolean get() = audio.supportsAudioStream

    private fun recordGpuFailure(stage: String, error: Throwable?) {
        if (!audio.usingGpu) return
        gpuFailedAtRuntime = true
        Telemetry.problem(
            "LFM3 Vulkan GPU failed; falling back to CPU",
            error ?: IllegalStateException("LFM3 Vulkan GPU $stage failed"),
            mapOf("backend" to audio.backend, "stage" to stage),
        )
    }

    /** If a prior GPU error occurred while running on Vulkan, swaps the backend to CPU on the speech thread. */
    internal fun reloadOnCpuIfNeeded(): Boolean {
        if (!gpuFailedAtRuntime || !audio.usingGpu) return false
        val factory = reloadCpu ?: return false
        runCatching { audio.close() }
        audio = factory()
        requestedGpu = false
        return true
    }

    /** Pre-warms the in-RAM static prefix snapshot for [staticSystem] so the next [openStream] skips static prefill. */
    fun warmPrefix(staticSystem: String): Boolean {
        reloadOnCpuIfNeeded()
        return audio.warmPrefix(staticSystem)
    }

    /** Opens a live streaming prefill [StreamDecoder] using split [staticSystem]/[dynamicSystem] and [style]. Speech thread only. */
    fun openStream(
        staticSystem: String,
        dynamicSystem: String = "",
        style: Style,
        maxTokens: Int = 512,
        hopMs: Int = DEFAULT_HOP_MS,
    ): StreamDecoder {
        reloadOnCpuIfNeeded()
        return Lfm3StreamDecoder(
            client = object : Lfm3StreamClient {
                override fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Long {
                    val id = audio.streamStart(staticSystem, dynamicSystem, stepMs)
                    if (id <= 0L) recordGpuFailure("stream_start", null)
                    return id
                }
                override fun streamPush(pcm: FloatArray): Int {
                    val rows = audio.streamPush(pcm)
                    if (rows < 0) recordGpuFailure("stream_push", null)
                    return rows
                }
                override fun streamFinish(maxTokens: Int, listener: TokenListener?): String = try {
                    audio.streamFinish(maxTokens, listener)
                } catch (t: Throwable) {
                    recordGpuFailure("stream_finish", t)
                    throw t
                }
                override fun streamCancel(expectedStreamId: Long) = audio.streamCancel(expectedStreamId)
            },
            staticSystem = staticSystem,
            dynamicSystem = dynamicSystem,
            style = style,
            maxTokens = maxTokens,
            hopMs = hopMs,
        )
    }

    /** Runs single-pass whole-clip audio-to-text with [systemPrompt], [maxTokens], and optional [listener]. */
    fun transcribeClean(
        samples: FloatArray,
        systemPrompt: String,
        maxTokens: Int,
        listener: TokenListener? = null,
    ): String {
        reloadOnCpuIfNeeded()
        val wasGpu = audio.usingGpu
        val out = try {
            audio.transcribe(systemPrompt, samples, maxTokens, listener)
        } catch (t: Throwable) {
            if (!wasGpu) throw t
            recordGpuFailure("transcribe", t)
            if (!reloadOnCpuIfNeeded()) throw t
            return audio.transcribe(systemPrompt, samples, maxTokens, listener)
        }
        val emptyEvalError = wasGpu && out.isEmpty() && samples.isNotEmpty() &&
            (audio.lastRun?.let { it.encodeAndPromptMs == 0L && it.tokens == 0 } ?: true)
        if (emptyEvalError) {
            recordGpuFailure("transcribe_eval", null)
            if (reloadOnCpuIfNeeded()) {
                return audio.transcribe(systemPrompt, samples, maxTokens, listener)
            }
        }
        return out
    }

    override fun transcribe(samples: FloatArray, prompt: String?): String =
        transcribeClean(samples, prompt ?: Lfm3AudioPrompt.VERBATIM_SYSTEM, Lfm3AudioPrompt.maxTokensFor(samples.size))

    override fun close() = audio.close()

    companion object {
        const val BACKEND = "LFM3-Audio-2B (llama.cpp)"
        const val STREAMING_BACKEND = "LFM3-Audio-2B (streaming)"
        const val DEFAULT_HOP_MS = 320

        /** Process-wide A/B switch (set from Prefs.lfm3Gpu): run LFM3-Audio-2B on Vulkan GPU instead of CPU. */
        @Volatile var useGpu: Boolean = false

        /** Set after a runtime Vulkan failure so the engine automatically falls back to CPU until re-toggled. */
        @Volatile var gpuFailedAtRuntime: Boolean = false

        fun effectiveUseGpu(): Boolean = useGpu && !gpuFailedAtRuntime

        fun load(dir: File): Lfm3SpeechEngine {
            val assets = ModelManager.Model.LFM3_AUDIO_2B.assets
            val model = File(dir, assets[0].name)
            val mmproj = File(dir, assets[1].name)
            val big = CpuCores.bigCores
            val threads = if (big.isNotEmpty()) big.size else CpuCores.defaultThreads()
            val cpus = if (big.isNotEmpty()) big.toIntArray() else IntArray(0)
            val wantGpu = effectiveUseGpu()
            val loaded = NativeLfm3AudioBackend(Lfm3AudioEngine.load(model, mmproj, threads, cpus, useGpu = wantGpu))
            return Lfm3SpeechEngine(
                audio = loaded,
                threads = threads,
                cores = cpus,
                initialGpuIntent = wantGpu,
                reloadCpu = {
                    NativeLfm3AudioBackend(Lfm3AudioEngine.load(model, mmproj, threads, cpus, useGpu = false))
                },
            )
        }
    }
}
