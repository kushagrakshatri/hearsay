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
class Lfm3SpeechEngine private constructor(
    private val engine: Lfm3AudioEngine,
    private val threads: Int,
    private val cores: IntArray,
) : SpeechEngine {

    override val backend: String = BACKEND

    override val setup: SpeechSetup
        get() = SpeechSetup(threads, cores.toList(), engine.pinned, "cpu")

    val lastRun: AudioRunStats? get() = engine.lastRun
    val lastStreamRun: StreamRunStats? get() = engine.lastStreamRun
    val supportsAudioStream: Boolean get() = engine.supportsAudioStream

    /** Pre-warms the in-RAM static prefix snapshot for [staticSystem] so the next [openStream] skips static prefill. */
    fun warmPrefix(staticSystem: String): Boolean = engine.warmPrefix(staticSystem)

    /** Opens a live streaming prefill [StreamDecoder] using split [staticSystem]/[dynamicSystem] and [style]. Speech thread only. */
    fun openStream(
        staticSystem: String,
        dynamicSystem: String = "",
        style: Style,
        maxTokens: Int = 512,
        hopMs: Int = DEFAULT_HOP_MS,
    ): StreamDecoder = Lfm3StreamDecoder(
        client = object : Lfm3StreamClient {
            override fun streamStart(staticSystem: String, dynamicSystem: String, stepMs: Int): Long =
                engine.streamStartId(staticSystem, dynamicSystem, stepMs)
            override fun streamPush(pcm: FloatArray): Int = engine.streamPush(pcm)
            override fun streamFinish(maxTokens: Int, listener: TokenListener?): String =
                engine.streamFinish(maxTokens, listener)
            override fun streamCancel(expectedStreamId: Long) = engine.streamCancel(expectedStreamId)
        },
        staticSystem = staticSystem,
        dynamicSystem = dynamicSystem,
        style = style,
        maxTokens = maxTokens,
        hopMs = hopMs,
    )

    /** Runs single-pass whole-clip audio-to-text with [systemPrompt], [maxTokens], and optional [listener]. */
    fun transcribeClean(
        samples: FloatArray,
        systemPrompt: String,
        maxTokens: Int,
        listener: TokenListener? = null,
    ): String = engine.transcribe(systemPrompt, samples, maxTokens, listener)

    override fun transcribe(samples: FloatArray, prompt: String?): String =
        engine.transcribe(prompt ?: Lfm3AudioPrompt.VERBATIM_SYSTEM, samples, Lfm3AudioPrompt.maxTokensFor(samples.size))

    override fun close() = engine.close()

    companion object {
        const val BACKEND = "LFM3-Audio-2B (llama.cpp)"
        const val STREAMING_BACKEND = "LFM3-Audio-2B (streaming)"
        const val DEFAULT_HOP_MS = 320

        fun load(dir: File): Lfm3SpeechEngine {
            val assets = ModelManager.Model.LFM3_AUDIO_2B.assets
            val model = File(dir, assets[0].name)
            val mmproj = File(dir, assets[1].name)
            val big = CpuCores.bigCores
            val threads = if (big.isNotEmpty()) big.size else CpuCores.defaultThreads()
            val cpus = if (big.isNotEmpty()) big.toIntArray() else IntArray(0)
            return Lfm3SpeechEngine(Lfm3AudioEngine.load(model, mmproj, threads, cpus), threads, cpus)
        }
    }
}
