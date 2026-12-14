package dev.offlineflow.core

import android.os.SystemClock

/**
 * Where one dictation's time went, from mic release to text in the field: waiting for a model
 * that was still busy (usually a warm-up still loading it), loading a model, speech recognition,
 * the first-use prompt setup, and the cleanup itself. Shown in Settings as "Last dictation" so
 * people can see the slow part without adb.
 */
class Timing {
    val start = now()
    var audioMs = 0L
    var asrWait = 0L; var asrLoad = 0L; var asr = 0L
    var llmWait = 0L; var llmLoad = 0L; var prompt = 0L; var llm = 0L
    /** Speech transcribed while the user was still talking, and the wait for its last piece. */
    var liveAudioMs = 0L; var liveWait = 0L
    /** Live cleanup: stretches cleaned while the user talked, of how many. */
    var cleanReused = 0; var cleanPieces = 0
    /** Pieces handed over at pauses while talking (-1: live speech off), retried at the end, or given up on. */
    var livePauses = -1; var liveRedone = 0; var liveFailed = false
    /** What cut those pieces, indexed by PauseCutter.Kind (VAD pause, volume dip, forced). */
    var liveCuts = IntArray(0)
    /** Live cleanup: whether the newest piece reused the prefilled prompt, in plain words. */
    var piecePrompt: String? = null
    /** For testing diagnostics: the cleanup model's numbers and where it ran (see telemetry.DictationReport). */
    var cleanRun: dev.offlineflow.llm.RunStats? = null
    var cleanPieceRun: dev.offlineflow.llm.RunStats? = null
    var cleanModel: String? = null
    var cleanBackend: String? = null
    var cleanLine: String? = null
    /** Sentence-by-sentence live cleanup's numbers (open words at release, …); null when it didn't run. */
    var cleanLive: Map<String, Any>? = null
    /** Hearsay Clean + names: retriever time and how many names were shown (counts only); null for other models. */
    var cleanVocab: Map<String, Any>? = null
    fun livePieces(c: dev.offlineflow.cleanup.LlmCleaner) {
        cleanVocab = c.lastVocab
        cleanRun = c.lastRun; cleanPieceRun = c.lastPieceRun?.takeIf { c.lastPieces > 0 }
        cleanModel = c.modelName; cleanBackend = c.backend; cleanLine = c.lastStatus; cleanPinned = c.pinned
        cleanReused = c.lastReused; cleanPieces = c.lastPieces; cleanLive = c.lastLive
        // Live pieces Brain didn't hand to the model while talking, by reason (model not loaded yet, …).
        Brain.takeAheadSkips()?.let { skips -> cleanLive = (cleanLive ?: emptyMap()) + skips.mapKeys { "ahead_skipped_${it.key}" } }
        piecePrompt = c.lastPieceRun?.takeIf { cleanPieces > 0 }?.let(dev.offlineflow.cleanup.CleanupStatus::prompt)
    }
    /** Which runtime ran speech ("own engine", "sherpa (…)"), from the engine; null for Whisper or cloud speech. */
    @Volatile var speechEngine: String? = null
    /** The final speech run's split (features / encoder / decoder, idle before it) and this dictation's warm-up. */
    var speechSplit: dev.offlineflow.asr.SpeechSplit? = null
    var speechWarm: dev.offlineflow.asr.SpeechWarm? = null
    var ranLlm = false
    var cloud = false

    // ---- Per-stage times from mic release (testing telemetry, test-102), in ms after [upAt].
    /** When the mic was let go (elapsed realtime); 0 = unknown, and the stages aren't reported. */
    var upAt = 0L
    /** Stage → ms after [upAt]: audio_flushed, speech_done, cleanup_done, inserted. */
    val stages = LinkedHashMap<String, Long>()
    fun mark(stage: String) { if (upAt > 0) stages[stage] = now() - upAt }

    /** How speech was set up (threads, pinned cores, encoder EP), and whether cleanup's calls ran pinned. */
    @Volatile var speechSetup: dev.offlineflow.asr.SpeechSetup? = null
    var cleanPinned: Boolean? = null
    /** Press/release clipping: loudness of the recording's first and last 300 ms against its speech (audio.EdgeEnergy). */
    var edges: dev.offlineflow.audio.EdgeEnergy.Edges? = null
    /** Live speech falling behind: max backlog / queue wait while talking, backlog at release, tail ms (+ tail_skipped_ms). */
    var speechQueue: Map<String, Long>? = null
    /** Mic release to Recorder.stop() returning: worker join, mic teardown, final VAD work (not in total_ms). */
    var recorderDrainMs = -1L
    /**
     * test-104 streaming speech (StreamFeed stats: chunk_ms, per-chunk compute p50/max, rtf, backlog, flush_ms, …);
     * null when Parakeet's chunk-and-stitch ran.
     */
    var streaming: Map<String, Any>? = null
    /** The streaming model's enum name when it ran (the test logs' asr_model); null otherwise. */
    var streamModel: String? = null

    /** The numbers, for a kept recording's metadata (recordings/Recordings): ms and counts only. */
    fun toMap(totalMs: Long): Map<String, Any?> = linkedMapOf(
        "total_ms" to totalMs, "audio_ms" to audioMs,
        "speech_wait_ms" to asrWait, "speech_load_ms" to asrLoad, "speech_ms" to asr,
        "live_audio_ms" to liveAudioMs, "live_wait_ms" to liveWait, "live_pieces" to livePauses,
        "cleanup_wait_ms" to llmWait, "cleanup_load_ms" to llmLoad, "first_use_prompt_ms" to prompt, "cleanup_ms" to llm,
        "clean_pieces" to cleanPieces, "clean_pieces_done_live" to cleanReused,
        "stages" to LinkedHashMap(stages), "recorder_drain_ms" to recorderDrainMs, "speech_queue" to speechQueue,
        "encoder_ms" to speechSplit?.encoderMs, "encoder_audio_ms" to speechSplit?.audioMs,
        "streaming" to streaming,
    )

    /** e.g. "2.4 s total · speech 0.3 s for 4.2 s of audio · loading cleanup model 1.1 s · cleanup 0.8 s" */
    fun line(totalMs: Long = now() - start): String = buildList {
        add("${secs(totalMs)} total")
        if (asrWait >= MIN) add("waiting for speech model ${secs(asrWait)}")
        if (asrLoad >= MIN) add("loading speech model ${secs(asrLoad)}")
        if (liveWait >= MIN) add("finishing speech from before the last pause ${secs(liveWait)}")
        add("speech ${secs(asr)}" + (if (audioMs > 0) " for ${secs(audioMs)} of audio" else "") +
            (if (liveAudioMs > 0) " (${secs(liveAudioMs)} done while you talked)" else "") +
            (speechEngine?.let { " on $it" } ?: ""))
        speechWarm?.takeIf { it.ms >= MIN }?.let { add("speech warm-up at mic press ${secs(it.ms)}") }
        when {
            streaming != null && liveFailed -> add("streaming failed, redid the whole recording")
            streaming != null -> add("streamed in ${streaming!!["chunk_ms"]} ms chunks, flush ${secs((streaming!!["flush_ms"] as? Long) ?: 0)}")
            liveFailed -> add("live speech failed, redid the whole recording")
            livePauses == 0 -> add("no pause caught while talking")
            liveRedone > 0 -> add("redid $liveRedone live pieces")
        }
        if (streaming == null && livePauses > 0 && !liveFailed) dev.offlineflow.audio.PauseCutter.describe(liveCuts).takeIf { it.isNotEmpty() }?.let { add("pieces: $it") }
        if (llmWait >= MIN) add("waiting for cleanup model ${secs(llmWait)}")
        if (llmLoad >= MIN) add("loading cleanup model ${secs(llmLoad)}")
        if (prompt >= MIN) add("first-use prompt setup ${secs(prompt)}")
        add(when {
            cloud -> "cleanup ${secs(llm)} (ChatGPT)"
            ranLlm -> "cleanup ${secs(llm)}" + if (cleanReused > 0) " ($cleanReused of $cleanPieces pieces done while you talked)" else ""
            else -> "no cleanup model ran"
        })
        if (ranLlm && !cloud) piecePrompt?.let { add("last piece $it") }
        val other = totalMs - (liveWait + asrWait + asrLoad + asr + llmWait + llmLoad + prompt + llm)
        if (other >= MIN) add("other ${secs(other)}")
    }.joinToString(" \u00b7 ")

    companion object {
        private const val MIN = 50L
        fun now() = SystemClock.elapsedRealtime()
        fun secs(ms: Long) = if (ms < 1000) "$ms ms" else "%.1f s".format(ms / 1000f)
    }
}
