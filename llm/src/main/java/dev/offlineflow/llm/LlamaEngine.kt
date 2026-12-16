package dev.offlineflow.llm

import java.io.File
import kotlin.math.roundToInt

/**
 * A small instruction-tuned LLM (GGUF) running on-device through llama.cpp.
 * Fixed prompt prefixes (already chat-formatted) are evaluated once with [addPrefix] and
 * snapshotted, so each [complete] call only pays for its own suffix. Not thread-safe.
 */
class LlamaEngine private constructor(private var handle: Long) : AutoCloseable {

    /** How many prefixes have been cached; each keeps a state snapshot in memory. */
    var prefixCount = 0
        private set

    /**
     * Decodes and caches [prefix]; returns its id for [complete]. With a [cache] file, the
     * evaluated state is read from it when it holds exactly this prefix, and saved to it otherwise,
     * so the next process doesn't decode the prefix again.
     */
    fun addPrefix(prefix: String, cache: File? = null): Int {
        check(handle != 0L) { "LlamaEngine is closed" }
        cache?.parentFile?.mkdirs()
        val id = nativeAddPrefix(handle, prefix, cache?.absolutePath ?: "")
        check(id >= 0) { "Failed to evaluate prompt prefix" }
        prefixCount++
        return id
    }

    /**
     * Incrementally prefills [partialSuffix] after cached prefix [prefixId] into sequence 0's KV cache
     * while the user is still speaking (zero decoding). A subsequent [complete] whose suffix starts with
     * the same tokens reuses this KV state and only decodes the new tail tokens.
     * Returns the number of suffix tokens currently cached, or -1 on error / skip.
     */
    fun prefill(prefixId: Int, partialSuffix: String): Int {
        check(handle != 0L) { "LlamaEngine is closed" }
        if (partialSuffix.isEmpty()) return 0
        return EngineOverlap.run(EngineOverlap.Engine.CLEANUP, record = false) {
            nativePrefill(handle, prefixId, partialSuffix)
        }
    }

    /**
     * Greedy completion after restoring cached prefix [prefixId]. Blocking; off the main thread.
     * [speculative]: prompt-lookup drafts from the suffix and prefix (same output, fewer decode
     * passes); falls back to plain decoding on any error.
     */
    fun complete(prefixId: Int, suffix: String, maxTokens: Int, speculative: Boolean = Speculation.draftFromTranscript): String {
        check(handle != 0L) { "LlamaEngine is closed" }
        val t0 = System.nanoTime()
        val out = EngineOverlap.run(EngineOverlap.Engine.CLEANUP) { nativeComplete(handle, prefixId, suffix, maxTokens, speculative) }
        val ms = (System.nanoTime() - t0) / 1_000_000
        lastRun = runCatching { stats(nativeLastRun(handle), ms) }.getOrNull()
        return out
    }

    /** What the last [complete] did, for the app's "Last cleanup" readout. */
    var lastRun: RunStats? = null
        private set

    /** Whether the context runs pinned to its cores: true, false (the kernel refused), null (not asked or not tried yet). */
    val pinned: Boolean? get() = if (handle == 0L) null else when (nativePinned(handle)) { 1 -> true; 0 -> false; else -> null }

    /** [a]: mode, tokens, drafted, accepted, generation ms, prompt tokens, prompt read ms (see llama_jni.cpp). */
    private fun stats(a: IntArray, ms: Long): RunStats {
        val (mode, tokens, drafted, accepted) = a
        val genMs = a[4]
        val promptTokens = a.getOrNull(5)
        val promptMs = a.getOrNull(6)
        val speedup = when (mode) {
            1 -> if (drafted > 0) "Faster cleanup on, ${(100.0 * accepted / drafted).roundToInt()}% guesses accepted"
                 else "Faster cleanup on, no guesses this time"
            2, 3 -> "Faster cleanup fell back to normal"
            4 -> "Faster cleanup not available for this model"
            else -> "Faster cleanup off"
        }
        return RunStats(
            engine = "llama.cpp processor",
            speedup = speedup,
            ms = ms,
            tokens = tokens,
            tokensPerSec = if (tokens > 0 && genMs > 0) tokens * 1000.0 / genMs else null,
            // Prefill / decode split for telemetry (test-102): the new turn's prompt read, then writing.
            promptTokens = promptTokens,
            promptMs = promptMs?.toLong(),
            decodeMs = genMs.toLong(),
        )
    }

    override fun close() {
        if (handle != 0L) nativeFree(handle)
        handle = 0L
    }

    private external fun nativeAddPrefix(handle: Long, prefix: String, cache: String): Int
    private external fun nativePrefill(handle: Long, prefix: Int, partialSuffix: String): Int
    private external fun nativeComplete(handle: Long, prefix: Int, suffix: String, maxTokens: Int, speculative: Boolean): String
    private external fun nativeFree(handle: Long)
    private external fun nativeLastRun(handle: Long): IntArray
    private external fun nativePinned(handle: Long): Int

    companion object {
        init { System.loadLibrary("hearsayllm") }

        /**
         * [specDraft]: draft length speculative decoding is set up for (0 = never use it). [cpus]: cores to pin every call
         * to ([CpuCores]); empty = unpinned, as before.
         */
        fun load(model: File, threads: Int, specDraft: Int = Speculation.LLAMA_DRAFT, cpus: IntArray = IntArray(0)): LlamaEngine {
            require(model.exists()) { "Model not found: ${model.path}" }
            val h = nativeInit(model.absolutePath, threads, specDraft, cpus)
            check(h != 0L) { "Failed to load ${model.name}" }
            return LlamaEngine(h)
        }

        @JvmStatic private external fun nativeInit(path: String, threads: Int, specDraft: Int, cpus: IntArray): Long
    }
}
