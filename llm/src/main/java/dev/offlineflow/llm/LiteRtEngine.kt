package dev.offlineflow.llm

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.Session
import com.google.ai.edge.litertlm.SessionConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingMode
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File

/**
 * A .litertlm model running through Google's LiteRT-LM, on the GPU (OpenCL) when the phone
 * supports it, else on the CPU (XNNPACK).
 *
 * One prepared prompt at a time is kept as a [Conversation] whose system prompt and few-shot
 * examples are prefilled ([ConversationConfig.prefillPrefaceOnInit]); each call clones it, so only
 * the new turn is read. Switching prompts (another style, command mode) closes it and prefills the
 * new one on first use or [warm]. A failed copy prepares the prompt again next time; copying stops
 * for good only after a few failures in a row ([ClonePolicy]). A call that can't copy (a names
 * note, copying off) opens a fresh conversation and reads the whole prompt (slower).
 */
class LiteRtEngine private constructor(
    private val engine: Engine,
    override val backend: String,
    /** The model's multi-token-prediction drafter is on (speculative decoding). */
    val mtp: Boolean,
    /** MTP state in plain words: "MTP on", "MTP off (PowerVR GPU)", … */
    val mtpStatus: String,
    /** The model is Gemma 4, whose chat format [continueAnswer] writes out by hand. */
    private val gemma: Boolean,
) : TextEngine {
    private var last: RunStats? = null
    override val lastRun: RunStats? get() = last
    private var benchmark = true

    private class Prompt(val system: String, val examples: List<String>)

    private val prompts = ArrayList<Prompt>()

    /** The one prefilled conversation, and the prompt it holds (-1: none). */
    private var base: Conversation? = null
    private var baseHandle = -1
    private val policy = ClonePolicy()

    /** The base's own first read of its prompt (tokens, ms): the cost of reading with no copy around it. */
    private var baseRead: Pair<Int, Long>? = null

    override val preparedCount: Int get() = prompts.size

    override fun prepare(system: String, examples: List<String>): Int {
        prompts += Prompt(system, examples)
        val handle = prompts.size - 1
        warm(handle) // prefill now, so the first call doesn't pay for it
        return handle
    }

    /** Warms the kind of prefilled prompt the last call used (conversation, or session for answer prefill). */
    override fun warm(handle: Int) {
        if (lastUsedSession && canPrefillAnswer) runCatching { sessionFor(handle) }.onFailure { Log.w(TAG, "warming the answer-prefill session failed", it) }
        else baseFor(handle)
    }
    private var lastUsedSession = false

    override fun warmForAnswer(handle: Int) {
        if (!canPrefillAnswer) return warm(handle)
        lastUsedSession = true
        runCatching { sessionFor(handle) }.onFailure { Log.w(TAG, "warming the answer-prefill session failed", it) }
        prepareAnswer(handle)
    }

    /**
     * A copy of the session prompt made ahead of time with the user-turn header already read.
     * Phone logs (Dec 4-9) show a call on a fresh copy pays ~1.5 s outside reading and writing
     * whenever the copy itself returned at once (copy_ms 0), and ~0 when copying took real time:
     * the copy's work seems to land later. Making the copy between calls moves that off the wait.
     */
    private var spare: Session? = null
    private var spareHandle = -1
    private var spareMakeMs: Long? = null
    private var spareFailures = 0
    private val userHeader = "<|turn>user\n"

    override fun prepareAnswer(handle: Int) {
        if (!canPrefillAnswer || spareFailures >= 3) return
        if (spareHandle == handle && spare != null) return
        closeSpare()
        try {
            val t0 = System.nanoTime()
            val copy = sessionFor(handle).clone()
            try { copy.runPrefill(listOf(InputData.Text(userHeader))) } catch (t: Throwable) { runCatching { copy.close() }; throw t }
            spare = copy; spareHandle = handle
            spareMakeMs = (System.nanoTime() - t0) / 1_000_000
            Log.i(TAG, "spare copy ready in $spareMakeMs ms")
        } catch (t: Throwable) {
            spareFailures++
            Log.w(TAG, "making a spare copy failed ($spareFailures in a row)", t)
            Diagnostics.problem("litert: spare copy failed", t, mapOf("backend" to backend, "failures" to "$spareFailures"))
        }
    }

    private fun takeSpare(handle: Int): Session? {
        val s = spare?.takeIf { spareHandle == handle } ?: return null
        spare = null; spareHandle = -1
        return s
    }

    private fun closeSpare() {
        spare?.let { runCatching { it.close() } }
        spare = null; spareHandle = -1
    }

    /**
     * The prefilled conversation for [handle], replacing the one kept for another prompt; null
     * when copying is off or the prompt couldn't be prefilled.
     */
    private fun baseFor(handle: Int): Conversation? {
        if (!policy.on) return null
        if (baseHandle == handle) base?.let { return it }
        closeBase() // the answer-prefill session stays: both kinds are kept (Dec 5, switching re-read ~400 tokens)
        val p = prompts[handle]
        return try {
            val t0 = System.nanoTime()
            open(p.system, p.examples, prefill = true).also {
                base = it; baseHandle = handle
                baseRead = firstRead(it, (System.nanoTime() - t0) / 1_000_000)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "can't prefill the prompt; this call reads it whole", t)
            Diagnostics.problem("litert: prefill failed", t, mapOf("backend" to backend))
            failed(FullPromptWhy.NO_BASE)
            null
        }
    }

    override fun complete(handle: Int, note: String?, user: String, maxTokens: Int): String {
        lastUsedSession = false
        val p = prompts[handle]
        // The note changes the system prompt, so it can't reuse the prefilled one. It's rare:
        // only when a name on screen or a newly learned word sounds like something in the transcript.
        var why: FullPromptWhy? = if (note != null) FullPromptWhy.NAMES_NOTE else null
        var copy: Conversation? = null
        var copyMs: Long? = null
        if (note == null) {
            val b = baseFor(handle)
            if (b == null) why = if (policy.on) FullPromptWhy.NO_BASE else policy.lastFailure ?: FullPromptWhy.NO_BASE
            else try {
                val t0 = System.nanoTime()
                copy = b.clone()
                copyMs = (System.nanoTime() - t0) / 1_000_000
            } catch (t: Throwable) {
                Log.w(TAG, "copying the prefilled prompt failed; preparing it again next call", t)
                Diagnostics.problem("litert: prompt copy failed", t, mapOf("backend" to backend))
                closeBase()
                failed(FullPromptWhy.CLONE_ERROR)
                why = FullPromptWhy.CLONE_ERROR
            }
        }
        if (copy != null) {
            try {
                return send(copy, user, maxTokens, why = null, retried = false, copyMs = copyMs).also { policy.succeeded() }
            } catch (t: Throwable) {
                // Seen with MTP on a copy ("Failed to register input tensor buffer"), now and then:
                // redo the call once on a fresh conversation before the caller falls back to rules.
                Log.w(TAG, "writing on the copied prompt failed; retrying once with the whole prompt", t)
                Diagnostics.problem("litert: write on copied prompt failed, retrying whole prompt", t, mapOf("backend" to backend))
                failed(FullPromptWhy.CLONE_ERROR)
                return send(fresh(p, null), user, maxTokens, FullPromptWhy.CLONE_ERROR, retried = true)
            }
        }
        return send(fresh(p, note), user, maxTokens, why ?: FullPromptWhy.NO_BASE, retried = false)
    }

    /**
     * Answer prefill (Session API, prompt template off): one session per prepared prompt holds the
     * system prompt and examples, written out in Gemma 4's chat format; each call copies it, reads
     * the user's turn plus the start of the answer, and writes only the rest. Only one prefilled
     * prompt of each kind is kept (one conversation, one session), so switching between them costs nothing.
     */
    private var sessionBase: Session? = null
    private var sessionHandle = -1
    private var answerFailures = 0

    override val canPrefillAnswer: Boolean get() = gemma && answerFailures < 3

    private fun sessionFor(handle: Int): Session {
        if (sessionHandle == handle) sessionBase?.let { return it }
        closeSessionBase() // the conversation base stays: both kinds are kept
        val p = prompts[handle]
        fun create() = engine.createSession(SessionConfig(
            samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
            maxOutputTokens = 512,
            applyPromptTemplate = false,
        ))
        val s = try { create() } catch (t: Throwable) {
            // A build that allows one prefilled prompt at a time: drop the conversation one and retry.
            if (base == null) throw t
            Log.w(TAG, "can't open a session beside the prefilled conversation; closing it and retrying", t)
            Diagnostics.problem("litert: session beside conversation refused", t, mapOf("backend" to backend))
            closeBase(); create()
        }
        try {
            // BOS is added by the session on its first read.
            s.runPrefill(listOf(InputData.Text(gemmaPrefix(p.system, p.examples))))
        } catch (t: Throwable) {
            runCatching { s.close() }; throw t
        }
        sessionBase = s; sessionHandle = handle
        return s
    }

    @OptIn(ExperimentalApi::class)
    override fun continueAnswer(handle: Int, user: String, answerStart: String, maxTokens: Int): String {
        check(canPrefillAnswer) { "answer prefill off" }
        val t0 = System.nanoTime()
        try {
            val made = takeSpare(handle)
            val madeMs = spareMakeMs.takeIf { made != null }
            val c0 = System.nanoTime()
            val copy = made ?: sessionFor(handle).clone()
            val copyMs = (System.nanoTime() - c0) / 1_000_000
            try {
                val rest = "$user<turn|>\n<|turn>model\n$answerStart"
                val p0 = System.nanoTime()
                copy.runPrefill(listOf(InputData.Text(if (made != null) rest else userHeader + rest)))
                val d0 = System.nanoTime()
                val out = copy.runDecode().substringBefore("<turn|>").substringBefore("<|turn>")
                val d1 = System.nanoTime()
                val ms = (d1 - t0) / 1_000_000
                val s = stats({ copy.getBenchmarkInfo() }, out, ms, why = null, retried = false, copyMs = copyMs)
                last = s.copy(answerStartWords = answerStart.split(' ').count { it.isNotBlank() },
                    prefillWallMs = (d0 - p0) / 1_000_000, decodeWallMs = (d1 - d0) / 1_000_000,
                    spareUsed = made != null, spareMakeMs = madeMs)
                if (made != null) spareFailures = 0
                answerFailures = 0; lastUsedSession = true
                Log.i(TAG, "continueAnswer: ${answerStart.length} chars given, wrote ${s.tokens} tokens in ${s.decodeMs ?: "?"} ms, " +
                    "read ${s.promptTokens ?: "?"} tokens in ${s.promptMs ?: "?"} ms, $ms ms total")
                return out
            } finally {
                runCatching { copy.close() }
            }
        } catch (t: Throwable) {
            answerFailures++
            Log.w(TAG, "answer prefill failed ($answerFailures in a row)", t)
            Diagnostics.problem("litert: answer prefill failed", t, mapOf("backend" to backend, "failures" to "$answerFailures"))
            closeSessionBase()
            throw t
        }
    }

    private fun closeSessionBase() {
        closeSpare()
        sessionBase?.let { runCatching { it.close() } }
        sessionBase = null; sessionHandle = -1
    }

    /** A new conversation that reads the whole prompt (plus [note]) on its first message. */
    private fun fresh(p: Prompt, note: String?): Conversation {
        val system = if (note == null) p.system else p.system + "\n" + note
        return try {
            open(system, p.examples, prefill = false)
        } catch (t: Throwable) {
            // Some builds allow one conversation at a time: drop the prefilled one and retry.
            if (base == null) throw t
            Log.w(TAG, "can't open a conversation beside the prefilled one; closing it and retrying", t)
            Diagnostics.problem("litert: second conversation refused", t, mapOf("backend" to backend))
            closeBase()
            failed(FullPromptWhy.OPEN_FAILED)
            open(system, p.examples, prefill = false)
        }
    }

    /** Sends [user] on [conv] (closing it after), recording what the call did. */
    @OptIn(ExperimentalApi::class)
    private fun send(conv: Conversation, user: String, maxTokens: Int, why: FullPromptWhy?, retried: Boolean, copyMs: Long? = null): String {
        try {
            val t0 = System.nanoTime()
            val out = conv.sendMessage(Message.user(user), maxOutputToken = maxTokens).toString()
            val ms = (System.nanoTime() - t0) / 1_000_000
            val s = stats({ conv.getBenchmarkInfo() }, out, ms, why, retried, copyMs)
            last = s
            Log.i(TAG, "complete: ${out.length} chars in $ms ms ($backend, MTP ${if (mtp) "on" else "off"}); " +
                (if (why == null) "copied prompt in ${copyMs ?: "?"} ms" else "whole prompt (${why.words}" + (if (!policy.on) ", copying off" else "") + ")") +
                (if (retried) ", retried" else "") +
                ", read ${s.promptTokens ?: "?"} tokens in ${s.promptMs ?: "?"} ms (${s.promptPasses ?: "?"} passes" +
                (s.passMs?.let { ", a pass took $it ms on the first read of ${s.firstReadTokens} tokens in ${s.firstReadMs} ms" } ?: "") + ")" +
                ", wrote ${s.tokens} tokens in ${s.decodeMs ?: "?"} ms at ${s.tokensPerSec?.let { "%.1f".format(it) } ?: "?"} tok/s" + (if (s.approx) " (estimated)" else "") +
                ", ${s.aroundMs ?: "?"} ms outside reading and writing")
            return out
        } finally {
            runCatching { conv.close() }
        }
    }

    /**
     * Token counts from LiteRT-LM's benchmark info when the runtime reports them; otherwise an
     * estimate from the text (~4 characters a token) over the whole call, marked approximate.
     */
    @OptIn(ExperimentalApi::class)
    private fun stats(benchInfo: () -> com.google.ai.edge.litertlm.BenchmarkInfo, out: String, ms: Long, why: FullPromptWhy?, retried: Boolean, copyMs: Long?): RunStats {
        val engineName = if (gpu) "LiteRT-LM graphics chip" else "LiteRT-LM processor"
        // Benchmark info is off unless the runtime collects it: after one failure, don't ask again.
        val bench = if (!benchmark) null else runCatching { benchInfo() }
            .onFailure { benchmark = false; Log.w(TAG, "no benchmark info from LiteRT-LM; speeds are estimates", it) }.getOrNull()
        val promptTokens = bench?.lastPrefillTokenCount?.takeIf { it > 0 }
        val prefillTps = bench?.lastPrefillTokensPerSecond ?: 0.0
        val promptMs = when {
            promptTokens != null && prefillTps > 0.0 -> (promptTokens * 1000.0 / prefillTps).toLong()
            bench != null && bench.timeToFirstTokenInSecond > 0.0 -> (bench.timeToFirstTokenInSecond * 1000).toLong()
            else -> null
        }
        val n = bench?.lastDecodeTokenCount ?: 0
        val tps = bench?.lastDecodeTokensPerSecond ?: 0.0
        val r = if (n > 0 && tps > 0.0) RunStats(engineName, mtpStatus, ms, n, tps)
        else {
            val est = (out.length + 3) / 4
            RunStats(engineName, mtpStatus, ms, est, if (est > 0 && ms > 0) est * 1000.0 / ms else null, approx = true)
        }
        val passes = promptTokens?.let { PrefillPasses.count(it, greedy = !gpu) }
        val decodeMs = if (n > 0 && tps > 0.0) (n * 1000.0 / tps).toLong() else null
        val first = baseRead?.takeIf { why == null }
        return r.copy(
            promptTokens = promptTokens, promptMs = promptMs,
            reusedPrompt = why == null, fullPromptWhy = why,
            copyingOff = !policy.on, retried = retried,
            copyMs = copyMs, promptPasses = passes, decodeMs = decodeMs,
            aroundMs = if (promptMs != null && decodeMs != null) (ms - promptMs - decodeMs).coerceAtLeast(0) else null,
            passMs = first?.let { (tok, t) -> PrefillPasses.count(tok, greedy = !gpu).takeIf { it > 0 }?.let { t / it } },
            firstReadTokens = first?.first, firstReadMs = first?.second,
        )
    }

    private val gpu: Boolean get() = backend.endsWith("GPU")

    /**
     * The prefilled conversation's own read of its prompt: tokens and time from benchmark info
     * when the runtime reports them, else the token count over the wall time of opening it.
     */
    @OptIn(ExperimentalApi::class)
    private fun firstRead(conv: Conversation, wallMs: Long): Pair<Int, Long>? {
        val bench = if (benchmark) runCatching { conv.getBenchmarkInfo() }.getOrNull() else null
        val tokens = bench?.lastPrefillTokenCount?.takeIf { it > 0 }
            ?: runCatching { conv.getTokenCount() }.getOrNull()?.takeIf { it > 0 } ?: return null
        val tps = bench?.lastPrefillTokensPerSecond ?: 0.0
        val ms = if (bench?.lastPrefillTokenCount == tokens && tps > 0.0) (tokens * 1000.0 / tps).toLong() else wallMs
        Log.i(TAG, "prompt prefilled: $tokens tokens in $ms ms (${PrefillPasses.count(tokens, greedy = !gpu)} passes; opening took $wallMs ms)")
        return tokens to ms
    }

    private fun open(system: String, examples: List<String>, prefill: Boolean): Conversation =
        engine.createConversation(
            ConversationConfig(
                systemInstruction = Contents.of(system),
                initialMessages = examples.chunked(2).flatMap { (u, a) -> listOf(Message.user(u), Message.model(a)) },
                samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
                prefillPrefaceOnInit = prefill,
                thinkingConfig = ThinkingConfig(enableThinking = false),
            )
        )

    /** Records a copying failure; after a few in a row, copying is off for the engine's life. */
    private fun failed(why: FullPromptWhy) {
        if (policy.failed(why)) {
            Log.w(TAG, "copying the prefilled prompt is off for good: ${policy.failuresInARow} failures in a row (last: ${why.words})")
            Diagnostics.step("litert: prompt copying off for good", mapOf("failures" to "${policy.failuresInARow}", "last" to why.words))
            closeBase()
        }
    }

    private fun closeBase() {
        base?.let { runCatching { it.close() } }
        base = null; baseHandle = -1; baseRead = null
    }

    override fun close() {
        closeBase(); closeSessionBase()
        runCatching { engine.close() }
    }

    companion object {
        private const val TAG = "hearsay-litert"

        /** Whether the .litertlm file carries an MTP drafter section; null when it can't be read. */
        private fun hasDrafter(model: File): Boolean? = try {
            ModelInfo.from(model.absolutePath).use { info ->
                (info as? ModelInfo.Llm)?.hasSpeculativeDecodingSupport()
            }.also { Log.i(TAG, "${model.name}: MTP drafter in model: ${it ?: "?"}") }
        } catch (t: Throwable) {
            Log.w(TAG, "couldn't read model info for ${model.name}", t); null
        }
        /**
         * Asks LiteRT-LM to measure each call (prompt tokens read, decode speed) for the "Last
         * cleanup" readout. Process-wide; read when engines and conversations are made.
         */
        @OptIn(ExperimentalApi::class)
        private fun enableBenchmark() {
            runCatching { ExperimentalFlags.enableBenchmark = true }
                .onFailure { Log.w(TAG, "couldn't turn on LiteRT-LM benchmark info", it) }
        }

        /** Bumped with the LiteRT-LM version so a newer runtime gets to try the GPU again. */
        private const val RUNTIME = "main-54d04ba"

        /** Gemma 4's chat format (as LiteRT-LM renders it, thinking off): system prompt, then example turns. */
        fun gemmaPrefix(system: String, examples: List<String>): String = buildString {
            append("<|turn>system\n").append(system).append("<turn|>\n")
            examples.chunked(2).forEach { (u, a) ->
                append("<|turn>user\n").append(u).append("<turn|>\n")
                append("<|turn>model\n").append(a).append("<turn|>\n")
            }
        }

        /**
         * Loads [model] on the GPU, falling back to the CPU. [cacheDir] lets LiteRT-LM keep
         * compiled kernels and weight layouts, which speeds up later loads. [stateDir] remembers
         * a backend that failed or crashed the process while starting, so it isn't tried again.
         */
        fun load(model: File, cacheDir: File, stateDir: File, threads: Int): LiteRtEngine {
            require(model.exists()) { "Model not found: ${model.path}" }
            cacheDir.mkdirs(); stateDir.mkdirs()
            val drafter = hasDrafter(model)
            var first: Throwable? = null
            for (gpu in listOf(true, false)) {
                val name = if (gpu) "GPU" else "CPU"
                val tag = "litertlm-$RUNTIME-${model.name}-$name"
                val bad = File(stateDir, "$tag.bad")
                val trying = File(stateDir, "$tag.trying")
                if (bad.exists()) continue
                // A start that never finished: the process died in it (likely a driver crash).
                // Twice in a row and this backend is skipped from now on.
                val unfinished = runCatching { trying.readText().trim().toInt() }.getOrDefault(0)
                if (unfinished >= 2) {
                    bad.writeText("crashed while starting"); trying.delete()
                    Diagnostics.problem("litert: $name crashed the process while starting twice; skipping it",
                        IllegalStateException("$name crashed while starting twice"), mapOf("model" to model.name, "backend" to name))
                    continue
                }
                trying.writeText((unfinished + 1).toString())
                // MTP: on for GPUs except PowerVR (it slows decode there), on the CPU per the setting.
                // An MTP start that fails is retried once without it before giving up on this backend.
                val wantMtp = drafter != false && (if (gpu) !Speculation.powerVrGpu else Speculation.mtpOnCpu)
                val why = when {
                    drafter == false -> "no drafter in model"
                    gpu && Speculation.powerVrGpu -> "PowerVR GPU"
                    !gpu && !Speculation.mtpOnCpu -> "turned off for processor"
                    else -> ""
                }
                for (mtp in if (wantMtp) listOf(true, false) else listOf(false)) {
                    var engine: Engine? = null
                    try {
                        enableBenchmark()
                        engine = Engine(
                            EngineConfig(
                                modelPath = model.absolutePath,
                                backend = if (gpu) Backend.GPU() else Backend.CPU(threadCount = threads),
                                maxNumTokens = 2048,
                                cacheDir = cacheDir.absolutePath,
                                speculativeDecodingConfig = SpeculativeDecodingConfig(
                                    if (mtp) SpeculativeDecodingMode.ON else SpeculativeDecodingMode.OFF
                                ),
                            )
                        )
                        engine.initialize()
                        trying.delete()
                        Diagnostics.step("litert: loaded", mapOf("model" to model.name, "backend" to name, "mtp" to "$mtp"))
                        Log.i(TAG, "${model.name} loaded on $name, MTP ${if (mtp) "on" else "off"}" +
                            (if (!mtp && why.isNotEmpty()) " ($why)" else if (!mtp && wantMtp) " (MTP start failed)" else ""))
                        val status = when {
                            mtp -> "MTP on"
                            why.isNotEmpty() -> "MTP off ($why)"
                            wantMtp -> "MTP off (didn't start)"
                            else -> "MTP off"
                        }
                        return LiteRtEngine(engine, "LiteRT-LM $name", mtp, status, gemma = model.name.startsWith("gemma-4", ignoreCase = true))
                    } catch (t: Throwable) {
                        runCatching { engine?.close() }
                        if (mtp) {
                            Log.w(TAG, "${model.name} failed to start on $name with MTP; retrying without", t)
                            Diagnostics.problem("litert: MTP start failed, retrying without", t, mapOf("model" to model.name, "backend" to name))
                            continue
                        }
                        trying.delete()
                        Log.w(TAG, "${model.name} failed to start on $name", t)
                        Diagnostics.problem(if (gpu) "litert: GPU start failed, trying CPU" else "litert: CPU start failed", t,
                            mapOf("model" to model.name, "backend" to name))
                        if (gpu) bad.writeText(t.toString().take(500)) // no usable GPU here: go straight to CPU next time
                        if (first == null) first = t
                    }
                }
            }
            throw IllegalStateException("LiteRT-LM couldn't start ${model.name}", first)
        }
    }
}
