package dev.offlineflow.llm

import java.io.File

/** Timing and token counts from one whole-clip [Lfm3AudioEngine.transcribe] call (from lfm3_audio_jni.cpp). */
data class AudioRunStats(
    val encodeAndPromptMs: Long,
    val decodeMs: Long,
    val tokens: Int,
    val audioSamples: Int,
) {
    val totalMs: Long get() = encodeAndPromptMs + decodeMs
    val audioMs: Long get() = audioSamples * 1000L / 16_000L
    val tokensPerSec: Double? get() = if (tokens > 0 && decodeMs > 0) tokens * 1000.0 / decodeMs else null
}

/** Timing and token counts from one live-prefill streaming [Lfm3AudioEngine] session (from lfm3_audio_jni.cpp). */
data class StreamRunStats(
    val prefixMs: Long,
    val streamPushMs: Long,
    val flushMs: Long,
    val decodeMs: Long,
    val tokens: Int,
    val audioSamples: Int,
) {
    val postReleaseMs: Long get() = flushMs + decodeMs
    val audioMs: Long get() = audioSamples * 1000L / 16_000L
    val tokensPerSec: Double? get() = if (tokens > 0 && decodeMs > 0) tokens * 1000.0 / decodeMs else null
}

/**
 * Single-model LFM3-Audio-2B audio-to-text engine running on-device via llama.cpp + libmtmd.
 * Supports both whole-clip [transcribe] and v2 live streaming prefill ([streamStart] -> [streamPush]* -> [streamFinish]).
 * Not thread-safe: call from a single dedicated thread.
 */
class Lfm3AudioEngine private constructor(private var handle: Long) : AutoCloseable {

    /** Timing and token counts from the most recent whole-clip [transcribe] call. */
    @Volatile
    var lastRun: AudioRunStats? = null
        private set

    /** Timing and token counts from the most recent completed [streamFinish] call. */
    @Volatile
    var lastStreamRun: StreamRunStats? = null
        private set

    /** Whether native calls run pinned to their cores: true, false (kernel refused), or null (not asked / not tried yet). */
    val pinned: Boolean?
        get() = if (handle == 0L) null else when (nativePinned(handle)) {
            1 -> true
            0 -> false
            else -> null
        }

    /** Whether the loaded mmproj supports llama.cpp's `mtmd_audio_stream` API. */
    val supportsAudioStream: Boolean
        get() = handle != 0L && nativeSupportsAudioStream(handle)

    /**
     * Pre-evaluates and snapshots the ChatML system + user prefix for [systemPrompt] into RAM so
     * the next [streamStart] with the same prompt skips token prefill. No-op when a stream is active.
     */
    fun warmPrefix(systemPrompt: String): Boolean {
        if (handle == 0L) return false
        return EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 0L) {
            nativeWarmPrefix(handle, systemPrompt)
        }
    }

    /**
     * Opens a live streaming prefill session (`mtmd_audio_stream`, `n_prompt == 0`), clearing seq 0
     * and prefilling the ChatML system + user prefix into KV cache.
     * Cancels any previously open stream first.
     */
    fun streamStart(systemPrompt: String, stepMs: Int = 480): Boolean {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        return EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 0L) {
            nativeStreamStart(handle, systemPrompt, stepMs)
        }
    }

    /**
     * Pushes a 16 kHz mono float PCM hop into the active stream and prefills any ready embedding rows
     * into the decoder's KV cache. Returns `>= 0` rows prefilled, or `-1` on error / context overflow.
     */
    fun streamPush(pcm: FloatArray): Int {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        val audioMs = pcm.size * 1000L / 16_000L
        return EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = audioMs) {
            nativeStreamPush(handle, pcm)
        }
    }

    /**
     * Flushes the audio tail + `<|audio_end|>`, prefills the assistant turn suffix, runs greedy decode
     * up to [maxTokens], records [lastStreamRun], and frees the stream.
     */
    fun streamFinish(maxTokens: Int = 512): String {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        val out = EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 0L) {
            nativeStreamFinish(handle, maxTokens)
        } ?: throw IllegalStateException("LFM3 audio stream finish failed")
        lastStreamRun = runCatching {
            val a = nativeLastStreamRun(handle)
            StreamRunStats(
                prefixMs = a[0].toLong(),
                streamPushMs = a[1].toLong(),
                flushMs = a[2].toLong(),
                decodeMs = a[3].toLong(),
                tokens = a[4],
                audioSamples = a[5],
            )
        }.getOrNull()
        return out
    }

    /** Cancels and frees any active stream, clearing seq 0 memory safely. Idempotent. */
    fun streamCancel() {
        if (handle != 0L) nativeStreamCancel(handle)
    }

    /**
     * Runs one whole-clip audio-to-text pass with [systemPrompt] on 16 kHz mono [pcm].
     * Blocking; call off the main thread.
     */
    fun transcribe(systemPrompt: String, pcm: FloatArray, maxTokens: Int = 512): String {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        val audioMs = pcm.size * 1000L / 16_000L
        val out = EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = audioMs) {
            nativeTranscribe(handle, systemPrompt, pcm, maxTokens)
        }
        lastRun = runCatching {
            val a = nativeLastRun(handle)
            AudioRunStats(
                encodeAndPromptMs = a[0].toLong(),
                decodeMs = a[1].toLong(),
                tokens = a[2],
                audioSamples = a[3],
            )
        }.getOrNull()
        return out
    }

    override fun close() {
        if (handle != 0L) nativeFree(handle)
        handle = 0L
    }

    private external fun nativeWarmPrefix(handle: Long, systemPrompt: String): Boolean
    private external fun nativeStreamStart(handle: Long, systemPrompt: String, stepMs: Int): Boolean
    private external fun nativeStreamPush(handle: Long, pcm16k: FloatArray): Int
    private external fun nativeStreamFinish(handle: Long, maxTokens: Int): String?
    private external fun nativeStreamCancel(handle: Long)
    private external fun nativeTranscribe(handle: Long, systemPrompt: String, pcm: FloatArray, maxTokens: Int): String
    private external fun nativeLastRun(handle: Long): IntArray
    private external fun nativeLastStreamRun(handle: Long): IntArray
    private external fun nativeSupportsAudioStream(handle: Long): Boolean
    private external fun nativePinned(handle: Long): Int
    private external fun nativeFree(handle: Long)

    companion object {
        init { System.loadLibrary("hearsayllm") }

        fun load(
            model: File,
            mmproj: File,
            threads: Int = CpuCores.defaultThreads(),
            cpus: IntArray = IntArray(0),
        ): Lfm3AudioEngine {
            require(model.exists()) { "Model not found: ${model.path}" }
            require(mmproj.exists()) { "Audio projector not found: ${mmproj.path}" }
            val h = nativeInit(model.absolutePath, mmproj.absolutePath, threads, cpus)
            check(h != 0L) { "Failed to load ${model.name} + ${mmproj.name}" }
            return Lfm3AudioEngine(h)
        }

        @JvmStatic
        private external fun nativeInit(modelPath: String, mmprojPath: String, threads: Int, cpus: IntArray): Long
    }
}
