package dev.offlineflow.core

import android.content.Context
import android.util.Log
import dev.offlineflow.asr.Engines
import dev.offlineflow.asr.Lfm3SpeechEngine
import dev.offlineflow.asr.SpeechEngine
import dev.offlineflow.cleanup.Cleaner
import dev.offlineflow.cleanup.CleanupStatus
import dev.offlineflow.cleanup.Dictionary
import dev.offlineflow.cleanup.Lfm3AudioPrompt
import dev.offlineflow.cleanup.Lfm3Vocab
import dev.offlineflow.cleanup.LlmCleaner
import dev.offlineflow.cleanup.RulesCleaner
import dev.offlineflow.cleanup.SoundAlike
import dev.offlineflow.cleanup.Words
import dev.offlineflow.cleanup.Style
import dev.offlineflow.cloud.CloudClient
import dev.offlineflow.cloud.CloudText
import dev.offlineflow.model.ModelManager
import dev.offlineflow.telemetry.Telemetry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * The models, shared by the keyboard and the floating mic so the phone only ever holds one copy.
 * Speech and the LLM each run on their own single thread.
 */
object Brain {
    private const val TAG = "HearsayBrain"
    val asr = Dispatchers.Default.limitedParallelism(1)
    val llm = Dispatchers.Default.limitedParallelism(1)

    private var engine: SpeechEngine? = null
    private var engineModel: ModelManager.Model? = null
    private var engineOnSherpa = false
    private var cleaner: LlmCleaner? = null
    private var cleanerModel: ModelManager.Model? = null
    // test-104: the streaming recognizer (Settings → Testing → Speech engine), loaded only when it is picked.
    private var streamer: dev.offlineflow.asr.NemotronStreaming? = null
    private var streamerModel: ModelManager.Model? = null
    /** The dictation feeding the streaming recognizer now; a new mic press drops one that was never finished. */
    private var currentFeed: StreamFeed? = null

    fun engineLoaded(m: ModelManager.Model) = engine != null && engineModel == m

    /** Which runtime the loaded speech engine runs on, for the "Last dictation" line (null: none / not applicable). */
    val speechBackend: String? get() = engine?.backend
    /** The loaded speech engine's threads, cores and encoder EP (testing telemetry); null when none / not known. */
    val speechSetup: dev.offlineflow.asr.SpeechSetup? get() = engine?.setup

    /** The engine for the selected model, (re)loading it if the choice changed. [asr] thread only. */
    fun engine(models: ModelManager): SpeechEngine {
        val want = models.selected
        val onSherpa = models.speechOnSherpa
        engine?.let { if (engineModel == want && engineOnSherpa == onSherpa) return it }
        engine?.close(); engine = null; engineModel = null
        val t = Timing.now()
        return Engines.load(models, want).also {
            engine = it; engineModel = want; engineOnSherpa = onSherpa; asrLoadMs = Timing.now() - t
            val info = linkedMapOf("model" to want.name, "engine" to (it.backend ?: "whisper"), "ms" to "$asrLoadMs")
            it.setup?.ep?.let { ep -> info["ep"] = ep }
            Telemetry.step("speech", "speech model loaded", info)
        }
    }

    /** The selected cleanup LLM, or RulesCleaner when off / not downloaded. [llm] thread only. */
    fun cleaner(models: ModelManager, dictionary: Dictionary): Cleaner {
        val want = models.selectedCleanup?.takeIf { models.isReady(it) }
        if (want == null) {
            cleaner?.close(); cleaner = null; cleanerModel = null
            return RulesCleaner
        }
        // The dictionary is part of the cached prompt. A few newly learned words ride in the
        // per-dictation note instead, so learning a word doesn't re-evaluate the whole prompt.
        cleaner?.takeIf { cleanerModel == want }?.let { c ->
            if (c.adopt(dictionary)) return c
            // A word was removed or many piled up: rebuild the prompts, keeping the loaded weights.
            c.withDictionary(dictionary)?.let { cleaner = it; return it }
        }
        cleaner?.close(); cleaner = null; cleanerModel = null
        if (want == failedModel) return RulesCleaner
        fun load(m: ModelManager.Model) = LlmCleaner.load(
            m, models.usableFile(m), dictionary, models.prefixCacheDir, models.engineCacheDir, models.engineStateDir,
            retriever = models.retrieverFor(m),
        )
        val loadStart = Timing.now()
        val loaded = try {
            load(want)
        } catch (t: Throwable) {
            // LiteRT-LM couldn't start on GPU or CPU here: use a downloaded GGUF model on llama.cpp.
            val fallback = models.fallbackCleanup()?.takeIf { want.engine == ModelManager.Engine.LITERT }
            Log.e(TAG, "${want.name} failed to load" + (fallback?.let { ", using ${it.name}" } ?: ""), t)
            Telemetry.problem("cleanup model load failed", t, mapOf("model" to want.name, "fallback" to (fallback?.name ?: "rules")))
            try {
                fallback?.let(::load)
            } catch (t2: Throwable) {
                Log.e(TAG, "${fallback?.name} failed to load too", t2)
                Telemetry.problem("fallback cleanup model load failed", t2, mapOf("model" to "${fallback?.name}"), Telemetry.Level.ERROR)
                null
            } ?: run { failedModel = want; return RulesCleaner }
        }
        llmLoadMs = Timing.now() - loadStart
        Log.i(TAG, "cleanup model ${want.name} on ${loaded.backend} in ${llmLoadMs} ms")
        Telemetry.step("cleanup", "cleanup model loaded", mapOf("model" to want.name, "backend" to loaded.backend, "ms" to "$llmLoadMs"))
        cleaner = loaded; cleanerModel = want
        return loaded
    }

    // Load time of the model the current [onAsr] / [onLlm] block loaded (0 when it was already in memory).
    @Volatile private var asrLoadMs = 0L
    @Volatile private var llmLoadMs = 0L

    /** The streaming recognizer for [m], (re)loading it if the choice changed. [asr] thread only. */
    fun streamEngine(models: ModelManager, m: ModelManager.Model): dev.offlineflow.asr.NemotronStreaming {
        streamer?.let { if (streamerModel == m) return it }
        streamer?.close(); streamer = null; streamerModel = null
        val t = Timing.now()
        return dev.offlineflow.asr.NemotronStreaming.load(models.dir(m), m.chunkMs).also {
            streamer = it; streamerModel = m
            Telemetry.step("speech", "streaming model loaded", mapOf("model" to m.name, "ms" to "${Timing.now() - t}"))
        }
    }

    /** Runs [block] on the speech thread, filling [t]'s wait / load / run times. */
    suspend fun <T> onAsr(t: Timing?, block: () -> T): T {
        val asked = Timing.now()
        return withContext(asr) {
            val began = Timing.now(); asrLoadMs = 0
            val before = engine?.lastSplit
            try { block() } finally {
                t?.apply {
                    asrWait = began - asked; asrLoad = asrLoadMs; asr = Timing.now() - began - asrLoadMs; speechEngine = engine?.backend
                    speechSetup = engine?.setup
                    engine?.lastSplit?.takeIf { it !== before }?.let { speechSplit = it }
                    engine?.takeWarm()?.let { speechWarm = it }
                }
            }
        }
    }

    /** Runs [block] on the LLM thread, filling [t]'s wait / load / prompt setup / cleanup times. */
    suspend fun <T> onLlm(t: Timing?, block: () -> T): T {
        val asked = Timing.now()
        return withContext(llm) {
            val began = Timing.now(); llmLoadMs = 0; cleaner?.lastPrefixMs = 0
            try { block() } finally {
                t?.apply {
                    llmWait = began - asked; llmLoad = llmLoadMs
                    ranLlm = cleaner != null; prompt = cleaner?.lastPrefixMs ?: 0
                    llm = Timing.now() - began - llmLoad - prompt
                }
            }
        }
    }

    /** A cleanup model that failed to load in this process; not retried until another is picked. */
    private var failedModel: ModelManager.Model? = null

    /** Where the loaded cleanup model runs ("LiteRT-LM GPU", "llama.cpp CPU"), or null when none is loaded. */
    val cleanerBackend: String? get() = cleaner?.backend

    /** The selected cleanup model is in memory (or none is needed, e.g. single-pass LFM3-Audio). */
    fun cleanerLoaded(models: ModelManager) =
        models.selected.singlePassCleanup || models.selectedCleanup.let { it == null || (cleaner != null && cleanerModel == it) }

    /**
     * Cloud speech / cloud cleanup, unless this dictation is [localOnly] (Home's practice box, which is never
     * sent anywhere whatever the settings say).
     */
    fun cloudSpeech(ctx: Context, localOnly: Boolean) = !localOnly && CloudClient.speechOn(ctx)

    fun cloudText(ctx: Context, localOnly: Boolean) = !localOnly && CloudText.on(ctx)

    /** True when local speech uses a single-pass audio-to-clean-text model (LFM3-Audio-2B). */
    fun isSinglePassSpeech(ctx: Context, models: ModelManager, localOnly: Boolean = false): Boolean =
        !cloudSpeech(ctx, localOnly) && models.selected.singlePassCleanup && models.isReady(models.selected)

    /**
     * Preloads the selected speech engine, and for single-pass LFM3-Audio-2B warms its in-RAM static
     * prefix snapshot for [style] + saved dictionary (independent of screen names) so the first
     * dictation avoids cold load and full prefix prefill. [asr] thread only.
     */
    fun warmSpeech(ctx: Context, models: ModelManager, style: Style, localOnly: Boolean = false) {
        if (cloudSpeech(ctx, localOnly) || !models.isReady(models.selected)) return
        val eng = engine(models)
        if (eng is Lfm3SpeechEngine) {
            val split = Lfm3AudioPrompt.splitSystemPrompt(style, Dictionary.load(ctx).spellings)
            eng.warmPrefix(split.staticSystem)
        }
    }

    suspend fun releaseLlm() = withContext(llm) {
        editor?.close(); editor = null; editorModel = null
        cleaner?.close(); cleaner = null; cleanerModel = null
    }

    suspend fun releaseAsr() = withContext(asr) {
        // Not under a dictation that is still streaming (its stream lives in engine or streamer); freed at the next release.
        if (synchronized(this@Brain) { currentFeed?.busy } == true) return@withContext
        engine?.close(); engine = null; engineModel = null
        streamer?.close(); streamer = null; streamerModel = null
    }

    // ------------------------------------------------------------------ one-call helpers (floating mic)

    /** Audio → text: cloud speech when turned on (falling back to local), single-pass LFM3-Audio, else local ASR. */
    suspend fun transcribe(
        ctx: Context, models: ModelManager, audio: FloatArray, t: Timing? = null,
        live: LiveSpeech? = null, tail: FloatArray = audio,
        style: Style = Style.POLISHED, names: List<String> = emptyList(),
        onPartial: ((String) -> Unit)? = null, localOnly: Boolean = false,
    ): String {
        t?.audioMs = audio.size * 1000L / dev.offlineflow.audio.Recorder.SAMPLE_RATE
        val cloud = CloudClient.from(ctx)?.takeIf { cloudSpeech(ctx, localOnly) }
        if (cloud != null) {
            val began = Timing.now()
            try {
                return withContext(Dispatchers.IO) { cloud.transcribe(audio, dev.offlineflow.Prefs.cloudSpeechModel(ctx)) }
                    .also { t?.asr = Timing.now() - began }
            } catch (t: Throwable) {
                if (!models.isReady(models.selected)) throw t
                Log.w(TAG, "cloud transcription failed, using on-device", t)
                Telemetry.problem("cloud transcription failed, using on-device", t)
            }
        }
        if (models.selected.singlePassCleanup) {
            val streamed = live?.takeIf { it.streaming }?.finish(tail, t, onPartial)
            if (streamed != null) {
                val st = withContext(asr) { (engine as? Lfm3SpeechEngine)?.lastStreamRun }
                t?.apply {
                    cleanVocab = lfm3Vocab
                    speechEngine = Lfm3SpeechEngine.STREAMING_BACKEND
                    ranLlm = true
                    cleanModel = models.selected.shortName
                    cleanBackend = Lfm3SpeechEngine.STREAMING_BACKEND
                    st?.let { stats ->
                        asr = stats.flushMs
                        llm = stats.decodeMs
                        streaming = (streaming ?: emptyMap()) + linkedMapOf<String, Any>(
                            "prefix_ms" to stats.prefixMs,
                            "prefix_cache_hit" to stats.prefixCacheHit,
                            "first_word_ms" to stats.firstTokenMs,
                        )
                        val run = dev.offlineflow.llm.RunStats(
                            engine = Lfm3SpeechEngine.STREAMING_BACKEND,
                            speedup = "Streaming prefill (${stats.postReleaseMs} ms post-release)",
                            ms = stats.postReleaseMs,
                            tokens = stats.tokens,
                            tokensPerSec = stats.tokensPerSec,
                            promptMs = stats.flushMs,
                            decodeMs = stats.decodeMs,
                        )
                        cleanRun = run
                        cleanLine = CleanupStatus.line(models.selected.shortName, run)
                        dev.offlineflow.Prefs.recordCleanup(ctx, cleanLine)
                    }
                }
                return streamed
            }
            val saved = Dictionary.load(ctx)
            val systemPrompt = Lfm3AudioPrompt.systemPrompt(style, saved.spellings, names)
            t?.cleanVocab = Lfm3AudioPrompt.vocabReport(
                saved.spellings, names, Lfm3AudioPrompt.splitSystemPrompt(style, saved.spellings, names),
            )
            val maxTokens = Lfm3AudioPrompt.maxTokensFor(audio.size)
            val listener = onPartial?.let { cb ->
                val sb = StringBuilder()
                var callbackFailed = false
                dev.offlineflow.llm.TokenListener { piece ->
                    if (piece.isEmpty()) return@TokenListener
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
            var stats: dev.offlineflow.llm.AudioRunStats? = null
            val raw = onAsr(t) {
                val eng = engine(models) as Lfm3SpeechEngine
                eng.transcribeClean(audio, systemPrompt, maxTokens, listener).also { stats = eng.lastRun }
            }
            val cleaned = Lfm3AudioPrompt.postProcess(raw, style)
            t?.apply {
                speechEngine = Lfm3SpeechEngine.BACKEND
                ranLlm = true
                stats?.let { st ->
                    asr = st.encodeAndPromptMs
                    llm = st.decodeMs
                    cleanModel = models.selected.shortName
                    cleanBackend = Lfm3SpeechEngine.BACKEND
                    val run = dev.offlineflow.llm.RunStats(
                        engine = Lfm3SpeechEngine.BACKEND,
                        speedup = "Single-pass audio-to-text",
                        ms = st.totalMs,
                        tokens = st.tokens,
                        tokensPerSec = st.tokensPerSec,
                        promptMs = st.encodeAndPromptMs,
                        decodeMs = st.decodeMs,
                    )
                    cleanRun = run
                    cleanLine = CleanupStatus.line(models.selected.shortName, run)
                    dev.offlineflow.Prefs.recordCleanup(ctx, cleanLine)
                }
            }
            return cleaned
        }
        live?.finish(tail, t)?.let { return it }
        return onAsr(t) { engine(models).transcribe(audio) }
    }

    /**
     * Live transcription for a dictation about to start (mic press), or null when speech runs in the cloud.
     * Also queues a speech warm-up ahead of any live piece, so a short clip with no pause doesn't run cold.
     */
    fun liveSpeech(
        ctx: Context, models: ModelManager, scope: kotlinx.coroutines.CoroutineScope, style: Style = Style.POLISHED,
        names: kotlinx.coroutines.Deferred<List<String>>? = null,
        cachedNames: List<String> = emptyList(), localOnly: Boolean = false,
    ): LiveSpeech? {
        synchronized(aheadSkips) { aheadSkips.clear() }
        dev.offlineflow.llm.EngineOverlap.reset()
        synchronized(this) { currentFeed?.cancel(); currentFeed = null }
        if (cloudSpeech(ctx, localOnly) || !models.isReady(models.selected)) return null
        // Single-pass audio-to-clean-text (LFM3-Audio-2B): stream 100 ms mic reads in 320 ms hops
        // directly into the causal audio encoder + KV cache while speaking; whole-clip is the fallback.
        if (models.selected.singlePassCleanup) {
            val saved = Dictionary.load(ctx)
            val namesReady = java.util.concurrent.CountDownLatch(if (names != null) 1 else 0)
            val screen = java.util.concurrent.atomic.AtomicReference<List<String>>(emptyList())
            names?.let { d ->
                scope.launch(Dispatchers.Default) {
                    try { screen.set(runCatching { d.await() }.getOrDefault(emptyList())) } finally { namesReady.countDown() }
                }
            }
            val feed = StreamFeed(scope, asr, {
                // Wait briefly for on-screen names: the dynamic tail is baked into the Level-2 prefix.
                // No pending read → wait 0. If the fresh read is late, use last-known names for this
                // same screen only. Audio hops queue until the stream opens.
                var late = false
                var fromCache = false
                if (names != null) {
                    val arrived = runCatching {
                        namesReady.await(Lfm3Vocab.SCREEN_NAMES_WAIT_MS, java.util.concurrent.TimeUnit.MILLISECONDS)
                    }.getOrDefault(false)
                    if (!arrived) {
                        late = true
                        if (cachedNames.isNotEmpty() && screen.get().isEmpty()) {
                            screen.set(cachedNames)
                            fromCache = true
                        }
                    }
                }
                val eng = engine(models) as Lfm3SpeechEngine
                val split = Lfm3AudioPrompt.splitSystemPrompt(style, saved.spellings, screen.get())
                lfm3Vocab = Lfm3AudioPrompt.vocabReport(
                    saved.spellings, screen.get(), split, screenNamesLate = late, screenNamesFromCache = fromCache,
                )
                eng.openStream(
                    staticSystem = split.staticSystem,
                    dynamicSystem = split.dynamicSystem,
                    style = style,
                    maxTokens = 1024,
                    hopMs = Lfm3SpeechEngine.DEFAULT_HOP_MS,
                )
            }, Lfm3SpeechEngine.DEFAULT_HOP_MS, eagerOpen = true)
            synchronized(this) { currentFeed = feed }
            return LiveSpeech(scope, { engine(models).transcribe(it) }, stream = feed, streamInfo = {
                Triple(Lfm3SpeechEngine.STREAMING_BACKEND, engine?.setup, models.selected.name)
            })
        }
        // test-104: streaming picked and downloaded. No pieces and no live cleanup: one text at release, one cleanup pass.
        // Parakeet stays the fallback for a failed stream (the whole recording, as before).
        models.streaming?.takeIf { models.isReady(it) }?.let { m ->
            scope.launch(asr) { runCatching { streamEngine(models, m).warmUp() }.onFailure { Log.w(TAG, "streaming warm-up failed", it) } }
            val feed = StreamFeed(scope, asr, { streamEngine(models, m).begin() }, m.chunkMs)
            synchronized(this) { currentFeed = feed }
            return LiveSpeech(scope, { engine(models).transcribe(it) }, stream = feed, streamInfo = {
                Triple(streamer?.label, streamer?.setup, m.name)
            })
        }
        scope.launch(asr) { runCatching { engine(models).warmUp() }.onFailure { Log.w(TAG, "speech warm-up failed", it) } }
        var self: LiveSpeech? = null
        // On-screen names read at mic press, for Hearsay Clean + names' live stretches (the final pass reads them again).
        val screen = java.util.concurrent.atomic.AtomicReference<List<String>>(emptyList())
        names?.let { d -> scope.launch { screen.set(runCatching { d.await() }.getOrDefault(emptyList())) } }
        return LiveSpeech(scope, { engine(models).transcribe(it) }, onText = { soFar ->
            scope.launch(llm) { cleanAhead(ctx, soFar, style, screen.get(), localOnly) { self?.finishing != true } }
        }).also { self = it }
    }

    /** Counts of dictionary / on-screen names that reached the newest LFM3 prompt (no name strings). */
    @Volatile private var lfm3Vocab: Map<String, Any>? = null

    /** Live pieces not cleaned ahead since the last [liveSpeech], by reason (testing telemetry: counts only). */
    private val aheadSkips = LinkedHashMap<String, Int>()

    private fun skipAhead(reason: String) {
        synchronized(aheadSkips) { aheadSkips[reason] = (aheadSkips[reason] ?: 0) + 1 }
    }

    /** The skips since the last [liveSpeech], for the dictation's report; null when none. */
    fun takeAheadSkips(): Map<String, Int>? = synchronized(aheadSkips) { aheadSkips.toMap().takeIf { it.isNotEmpty() }.also { aheadSkips.clear() } }

    /** Live cleanup: cleans the newest piece while the user keeps talking, if the model is already loaded. [llm] thread. */
    private fun cleanAhead(
        ctx: Context, soFar: List<String>, style: Style, names: List<String>, localOnly: Boolean,
        stillTalking: () -> Boolean = { true },
    ) {
        val c = cleaner ?: return skipAhead("model_not_loaded")
        if (!c.cleansLive) return skipAhead("model_not_live")
        if (style == Style.VERBATIM) return skipAhead("verbatim")
        if (cloudText(ctx, localOnly)) return skipAhead("cloud_text")
        c.openTailOn = dev.offlineflow.Prefs.openTailCleanup(ctx)
        val d = Dictionary.load(ctx)
        runCatching { c.cleanAhead(soFar.map { d.apply(it) }, style, stillTalking, names) }.onFailure {
            skipAhead("failed")
            Log.e(TAG, "live cleanup failed", it)
            Telemetry.problem("live cleanup piece failed", it, mapOf("backend" to c.backend))
        }
    }

    class Cleaned(val text: String, val usedLlm: Boolean, val cloudNote: String?)

    /**
     * Raw text → cleaned text in [style]: ChatGPT / own key first when on, then the local LLM, then rules.
     * [names] are names seen on screen for this dictation: exact sound-alike fixes plus a hint to the LLM.
     */
    suspend fun clean(
        ctx: Context, models: ModelManager, raw: String, style: Style, names: List<String> = emptyList(), t: Timing? = null,
        pieces: List<String>? = null, localOnly: Boolean = false,
    ): Cleaned {
        val saved = Dictionary.load(ctx)
        val screen = Dictionary.exact(names)
        fun fix(t: String) = screen.apply(saved.apply(t))
        val heard = fix(raw)
        if (style == Style.VERBATIM) return Cleaned(RulesCleaner.verbatim(heard), false, null)
        // LFM3-Audio-2B already cleaned from audio with the dictionary / on-screen names in its prompt.
        // Dictionary exact/case fixes ran above. Fuzzy SoundAlike is off by default until measured:
        // with the real common-word list, "mug" and "the" are everyday words, so "mug the" is not
        // rewritten to "Mugdha".
        if (isSinglePassSpeech(ctx, models, localOnly)) {
            if (!dev.offlineflow.Prefs.lfm3SoundAlike(ctx)) return Cleaned(heard, true, null)
            val spelled = runCatching {
                SoundAlike.fix(heard, saved.spellings + names, { Words.isCommon(ctx, it) }, max = 10)
            }.getOrDefault(heard)
            return Cleaned(spelled, true, null)
        }
        var note: String? = null
        suspend fun local() = onLlm(t) {
            when (val c = cleaner(models, saved)) {
                // Live pieces were cleaned with the saved dictionary only (cleanAhead), so the final
                // pass matches them in that form; on-screen names are fixed on the output. Applying the
                // names first changed word counts ("on device" -> "On-Device"), broke the match and
                // replayed every piece at release (Dec 5: 31 s for 9 pieces).
                is LlmCleaner -> {
                    c.openTailOn = dev.offlineflow.Prefs.openTailCleanup(ctx)
                    val got = if (pieces != null) c.clean(saved.apply(raw), style, names, pieces.map { saved.apply(it) })
                              else c.clean(heard, style, names)
                    respell(ctx, c, fix(got), saved, names)
                        .also { dev.offlineflow.Prefs.recordCleanup(ctx, c.lastStatus); t?.livePieces(c) }
                }
                else -> fix(rules(heard, style))
            }
        }
        val usedLlm = models.selectedCleanup?.let { models.isReady(it) } == true || cloudText(ctx, localOnly)
        val text = try {
            if (cloudText(ctx, localOnly)) try {
                val began = Timing.now()
                withContext(Dispatchers.IO) {
                    fix(LlmCleaner.cleanWithOrThrow(heard, style) { input, words ->
                        CloudText.chat(ctx, LlmCleaner.cleanupMessages(style, saved.spellings, input, names), words * 2 + 32)
                    })
                }.also { t?.apply { cloud = true; llm = Timing.now() - began } }
            } catch (t: Throwable) {
                Log.w(TAG, "cloud cleanup failed, using on-device", t)
                Telemetry.problem("cloud cleanup failed, using on-device", t)
                note = t.message
                local()
            } else local()
        } catch (t: Throwable) {
            Log.e(TAG, "cleanup failed, using rules", t)
            Telemetry.problem("cleanup failed, using rules", t, mapOf("model" to "${models.selectedCleanup?.name}"), Telemetry.Level.ERROR)
            fix(rules(heard, style))
        }
        return Cleaned(text, usedLlm, note)
    }

    /**
     * After a model that ignores spelling hints (Emberon-2): respell sound-alikes of the
     * dictionary and on-screen names ("cash agra" → "Kushagra"). Not after Hearsay Clean + names, which was shown the
     * names its retriever picked and spells them itself.
     */
    fun respell(ctx: Context, c: LlmCleaner, text: String, saved: Dictionary, names: List<String>): String =
        if (!c.zeroShot || c.usesNames) text
        else runCatching { SoundAlike.fix(text, saved.spellings + names, { w -> Words.isCommon(ctx, w) }) }.getOrDefault(text)

    // Voice edits when the cleanup model can't do them (Emberon-2): a downloaded instruction model.
    private var editor: LlmCleaner? = null
    private var editorModel: ModelManager.Model? = null

    /** The model that applies voice edits, or null when none can. [llm] thread only. */
    private fun editorFor(models: ModelManager, dictionary: Dictionary): LlmCleaner? {
        val c = cleaner(models, dictionary) as? LlmCleaner ?: return null
        if (!c.zeroShot) { editor?.close(); editor = null; editorModel = null; return c }
        val want = models.editFallback() ?: return null
        editor?.takeIf { editorModel == want }?.let { return it }
        editor?.close(); editor = null; editorModel = null
        return runCatching {
            LlmCleaner.load(want, models.usableFile(want), dictionary, models.prefixCacheDir, models.engineCacheDir, models.engineStateDir)
        }.onFailure { Log.e(TAG, "edit model ${want.name} failed to load", it); Telemetry.problem("edit model load failed", it, mapOf("model" to want.name)) }.getOrNull()
            ?.also { editor = it; editorModel = want }
    }

    /** On-device voice edit with the selected model, or the edit fallback when it can't edit. */
    suspend fun editLocal(ctx: Context, models: ModelManager, target: String, instruction: String): String? = withContext(llm) {
        editorFor(models, Dictionary.load(ctx))?.edit(target.trim(), instruction)
    }

    /** A zero-shot model (Fast/Emberon-2, Hearsay Clean) is picked, ChatGPT is off, and no model that can do voice edits is downloaded. */
    fun editsNeedBiggerModel(ctx: Context, models: ModelManager) =
        models.selectedCleanup?.let { models.isReady(it) && it.zeroShot } == true &&
            models.editFallback() == null && !CloudText.on(ctx)

    /** Applies a spoken edit to [target]; null when it couldn't. */
    suspend fun edit(ctx: Context, models: ModelManager, target: String, instruction: String): String? {
        suspend fun local() = editLocal(ctx, models, target, instruction)
        return try {
            if (CloudText.on(ctx)) try {
                withContext(Dispatchers.IO) {
                    LlmCleaner.editWith(target.trim()) { max -> CloudText.chat(ctx, LlmCleaner.editMessages(target.trim(), instruction), max) }
                        ?: error("cloud edit returned nothing usable")
                }
            } catch (t: Throwable) {
                Log.w(TAG, "cloud command failed, using on-device", t); local()
            } else local()
        } catch (t: Throwable) {
            Log.e(TAG, "command failed", t); Telemetry.problem("voice edit failed", t, level = Telemetry.Level.ERROR); null
        }
    }

    fun cleanupAvailable(ctx: Context, models: ModelManager) =
        models.selectedCleanup?.let { models.isReady(it) } == true || CloudText.on(ctx)

    fun rules(text: String, s: Style): String {
        val t = RulesCleaner.clean(text)
        return if (s == Style.CASUAL && t.endsWith(".") && t.count { it in ".!?" } == 1) t.dropLast(1) else t
    }
}
