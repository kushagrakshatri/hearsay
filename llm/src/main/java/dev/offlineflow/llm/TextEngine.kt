package dev.offlineflow.llm

/**
 * A loaded on-device language model that answers chat-style prompts: a fixed system prompt
 * with few-shot pairs (prepared once and cached), then one short user turn per call.
 * Implemented by llama.cpp (CPU, GGUF) and LiteRT-LM (GPU or CPU, .litertlm). Not thread-safe.
 */
interface TextEngine : AutoCloseable {
    /** Runtime and processor in use, e.g. "LiteRT-LM GPU" or "llama.cpp CPU". */
    val backend: String

    /** How many prompts have been prepared; each holds cached model state in memory. */
    val preparedCount: Int

    /** Evaluates [system] plus [examples] (user, assistant, user, assistant, …) once; returns a handle. */
    fun prepare(system: String, examples: List<String>): Int

    /**
     * Greedy completion of [user] after prepared prompt [handle]. [note] is an extra system note
     * for this call only (e.g. names to spell exactly). Blocking; call off the main thread.
     */
    fun complete(handle: Int, note: String?, user: String, maxTokens: Int): String

    /**
     * Incrementally prefills [userPrefix] (after prepared prompt [handle] and optional [note]) into the
     * model's KV cache while the user is still talking, without generating any output tokens. A following
     * [complete] whose full user turn extends [userPrefix] skips re-reading those tokens. No-op where
     * unsupported. Returns true when tokens were cached.
     */
    fun prefill(handle: Int, note: String?, userPrefix: String): Boolean = false

    /**
     * Makes prepared prompt [handle] ready now, for engines that keep only some prompts ready
     * (LiteRT-LM keeps one); a no-op elsewhere. Blocking; call off the main thread.
     */
    fun warm(handle: Int) {}

    /**
     * Whether [continueAnswer] works here: the model's answer can be started with given words, so
     * only the rest is written (LiteRT-LM with Gemma 4; built from upstream main).
     */
    val canPrefillAnswer: Boolean get() = false

    /**
     * Like [complete] with no note, but the model's answer already begins with [answerStart]: those
     * words are read, not written again. Returns only what the model writes after them (often
     * starting with a space). Throws when [canPrefillAnswer] is false or the call fails.
     */
    fun continueAnswer(handle: Int, user: String, answerStart: String, maxTokens: Int): String =
        throw UnsupportedOperationException("answer prefill not supported by $backend")

    /** Like [warm], for prompts used with [continueAnswer]. */
    fun warmForAnswer(handle: Int) = warm(handle)

    /**
     * Gets the next [continueAnswer] on [handle] ready ahead of time (a copy of the prefilled
     * prompt with its first reads already done), so the call that someone waits on skips that work.
     * A no-op where not supported. Blocking; call off the main thread, between calls.
     */
    fun prepareAnswer(handle: Int) {}

    /** What the last [complete] did (chip, speed-up, timing); null before the first call. */
    val lastRun: RunStats? get() = null
}
