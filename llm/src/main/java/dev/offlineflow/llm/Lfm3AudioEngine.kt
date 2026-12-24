package dev.offlineflow.llm

import java.io.File

/** Receives decoded UTF-8 token pieces synchronously from the speech thread during generation. */
fun interface TokenListener {
    fun onToken(piece: String)
}

/** Timing and token counts from one whole-clip [Lfm3AudioEngine.transcribe] call (from lfm3_audio_jni.cpp). */
data class AudioRunStats(
    val encodeAndPromptMs: Long,
    val decodeMs: Long,
    val tokens: Int,
    val audioSamples: Int,
    val firstTokenMs: Long = -1L,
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
    val firstTokenMs: Long = -1L,
    val prefixCacheHit: Boolean = false,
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

    /** Active native backend descriptor (e.g. `"cpu"`, `"vulkan (Mali-G715)"`, `"cpu (vulkan init fallback)"`). */
    val backend: String
        get() = if (handle == 0L) "cpu" else nativeBackend(handle)

    /** True when the decoder is actively running on Vulkan GPU. */
    val usingGpu: Boolean
        get() = backend.startsWith("vulkan")

    /**
     * Pre-evaluates and snapshots the cacheable static ChatML system prefix (`<|im_start|>system\n`
     * + [staticSystem]) into RAM so subsequent [streamStart] calls with the same [staticSystem]
     * restore in ~0 ms even when per-screen dynamic names change. No-op when a stream is active.
     */
    fun warmPrefix(staticSystem: String): Boolean {
        if (handle == 0L) return false
        return EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 0L) {
            nativeWarmPrefix(handle, staticSystem)
        }
    }

    /**
     * Opens a live streaming prefill session (`mtmd_audio_stream`, `n_prompt == 0`), restoring or
     * snapshotting [staticSystem] and appending the dynamic tail ([dynamicSystem] + turn boundary)
     * into KV cache. Cancels any previously open stream first.
     * Returns a positive monotonic stream ID on success, or `0L` on failure.
     */
    fun streamStartId(staticSystem: String, dynamicSystem: String = "", stepMs: Int = 480): Long {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        return EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 0L) {
            nativeStreamStart(handle, staticSystem, dynamicSystem, stepMs)
        }
    }

    /**
     * Opens a live streaming prefill session (`mtmd_audio_stream`, `n_prompt == 0`), restoring or
     * snapshotting [staticSystem] and appending the dynamic tail ([dynamicSystem] + turn boundary)
     * into KV cache. Cancels any previously open stream first.
     */
    fun streamStart(staticSystem: String, dynamicSystem: String = "", stepMs: Int = 480): Boolean =
        streamStartId(staticSystem, dynamicSystem, stepMs) > 0L

    /** Backwards-compatible overload delegating with an empty dynamic tail. */
    fun streamStart(systemPrompt: String, stepMs: Int): Boolean =
        streamStart(staticSystem = systemPrompt, dynamicSystem = "", stepMs = stepMs)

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
     * up to [maxTokens] (emitting decoded pieces to [listener] when non-null), records [lastStreamRun],
     * and frees the stream.
     */
    fun streamFinish(maxTokens: Int = 512, listener: TokenListener? = null): String {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        val out = EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = 0L) {
            nativeStreamFinish(handle, maxTokens, listener)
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
                firstTokenMs = if (a.size > 6) a[6].toLong() else -1L,
                prefixCacheHit = a.size > 7 && a[7] != 0,
            )
        }.getOrNull()
        return out
    }

    /**
     * Cancels and frees the active stream, clearing seq 0 memory safely. Idempotent.
     * When [expectedStreamId] > 0, becomes a no-op if a newer stream is currently active.
     */
    fun streamCancel(expectedStreamId: Long = 0L) {
        if (handle != 0L) nativeStreamCancelIf(handle, expectedStreamId)
    }

    /**
     * Runs one whole-clip audio-to-text pass with [systemPrompt] on 16 kHz mono [pcm], optionally
     * streaming decoded pieces to [listener]. Blocking; call off the main thread.
     */
    fun transcribe(
        systemPrompt: String,
        pcm: FloatArray,
        maxTokens: Int = 512,
        listener: TokenListener? = null,
    ): String {
        check(handle != 0L) { "Lfm3AudioEngine is closed" }
        val audioMs = pcm.size * 1000L / 16_000L
        val out = EngineOverlap.run(EngineOverlap.Engine.SPEECH, audioMs = audioMs) {
            nativeTranscribe(handle, systemPrompt, pcm, maxTokens, listener)
        }
        lastRun = runCatching {
            val a = nativeLastRun(handle)
            AudioRunStats(
                encodeAndPromptMs = a[0].toLong(),
                decodeMs = a[1].toLong(),
                tokens = a[2],
                audioSamples = a[3],
                firstTokenMs = if (a.size > 4) a[4].toLong() else -1L,
            )
        }.getOrNull()
        return out
    }

    override fun close() {
        if (handle != 0L) nativeFree(handle)
        handle = 0L
    }

    private external fun nativeWarmPrefix(handle: Long, staticSystem: String): Boolean
    private external fun nativeStreamStart(handle: Long, staticSystem: String, dynamicSystem: String, stepMs: Int): Long
    private external fun nativeStreamPush(handle: Long, pcm16k: FloatArray): Int
    private external fun nativeStreamFinish(handle: Long, maxTokens: Int, listener: TokenListener?): String?
    private external fun nativeStreamCancelIf(handle: Long, expectedStreamId: Long)
    private external fun nativeTranscribe(handle: Long, systemPrompt: String, pcm: FloatArray, maxTokens: Int, listener: TokenListener?): String
    private external fun nativeLastRun(handle: Long): IntArray
    private external fun nativeLastStreamRun(handle: Long): IntArray
    private external fun nativeBackend(handle: Long): String
    private external fun nativeSupportsAudioStream(handle: Long): Boolean
    private external fun nativePinned(handle: Long): Int
    private external fun nativeFree(handle: Long)

    companion object {
        @Volatile private var libLoaded = false

        private fun ensureLoaded() {
            if (!libLoaded) {
                System.loadLibrary("hearsayllm")
                libLoaded = true
            }
        }

        /** Returns true when a Vulkan GPU backend device is available in this native build. */
        fun hasVulkanGpu(): Boolean = try {
            ensureLoaded()
            nativeHasVulkanGpu()
        } catch (_: UnsatisfiedLinkError) {
            false
        }

        fun load(
            model: File,
            mmproj: File,
            threads: Int = CpuCores.defaultThreads(),
            cpus: IntArray = IntArray(0),
            useGpu: Boolean = false,
        ): Lfm3AudioEngine {
            ensureLoaded()
            require(model.exists()) { "Model not found: ${model.path}" }
            require(mmproj.exists()) { "Audio projector not found: ${mmproj.path}" }
            val h = nativeInit(model.absolutePath, mmproj.absolutePath, threads, cpus, useGpu)
            check(h != 0L) { "Failed to load ${model.name} + ${mmproj.name}" }
            return Lfm3AudioEngine(h)
        }

        @JvmStatic
        private external fun nativeHasVulkanGpu(): Boolean

        @JvmStatic
        private external fun nativeInit(modelPath: String, mmprojPath: String, threads: Int, cpus: IntArray, useGpu: Boolean): Long
    }
}
