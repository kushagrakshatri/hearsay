package dev.offlineflow

import android.content.Context

/** Small user settings, all on-device in the "hearsay" preferences. */
object Prefs {
    private const val NAME = "hearsay"
    private const val PAUSE = "pause_ms"
    private const val HAPTICS = "haptics"
    const val STYLE_PREFIX = "style:"

    /** Hands-free auto-stop choices: (milliseconds of silence after speech, label). */
    val PAUSES = listOf(1000 to "Short · 1 s", 1500 to "Normal · 1.5 s", 2500 to "Long · 2.5 s")

    private fun p(c: Context) = c.getSharedPreferences(NAME, Context.MODE_PRIVATE)

    fun pauseMs(c: Context): Int = p(c).getInt(PAUSE, 1500).takeIf { ms -> PAUSES.any { it.first == ms } } ?: 1500
    fun setPauseMs(c: Context, ms: Int) = p(c).edit().putInt(PAUSE, ms).apply()

    fun haptics(c: Context): Boolean = p(c).getBoolean(HAPTICS, true)
    fun setHaptics(c: Context, on: Boolean) = p(c).edit().putBoolean(HAPTICS, on).apply()

    // Opt-in cloud mode (user's own key). Stored in private app storage, never logged or synced.
    fun cloudUrl(c: Context): String = p(c).getString("cloud_url", null) ?: "https://api.openai.com/v1"
    fun cloudKey(c: Context): String = p(c).getString("cloud_key", null) ?: ""
    fun cloudSpeechModel(c: Context): String = p(c).getString("cloud_asr_model", null) ?: "whisper-1"
    fun cloudCleanupModel(c: Context): String = p(c).getString("cloud_llm_model", null) ?: "gpt-4o-mini"
    fun cloudSpeech(c: Context): Boolean = p(c).getBoolean("cloud_speech", false)
    fun cloudCleanup(c: Context): Boolean = p(c).getBoolean("cloud_cleanup", false)

    fun saveCloud(c: Context, url: String, key: String, asrModel: String, llmModel: String, speech: Boolean, cleanup: Boolean) =
        p(c).edit()
            .putString("cloud_url", url.trim().ifEmpty { "https://api.openai.com/v1" })
            .putString("cloud_key", key.trim())
            .putString("cloud_asr_model", asrModel.trim().ifEmpty { "whisper-1" })
            .putString("cloud_llm_model", llmModel.trim().ifEmpty { "gpt-4o-mini" })
            .putBoolean("cloud_speech", speech)
            .putBoolean("cloud_cleanup", cleanup)
            .apply()

    // Sign in with ChatGPT: cleanup and commands on the user's ChatGPT plan (tokens live in ChatGptPlan's file).
    fun chatGptCleanup(c: Context): Boolean = p(c).getBoolean("chatgpt_cleanup", true)
    fun setChatGptCleanup(c: Context, on: Boolean) = p(c).edit().putBoolean("chatgpt_cleanup", on).apply()
    fun chatGptModel(c: Context): String = p(c).getString("chatgpt_model", null) ?: "gpt-6-luna"
    fun setChatGptModel(c: Context, m: String) = p(c).edit().putString("chatgpt_model", m.trim().ifEmpty { "gpt-6-luna" }).apply()
    fun chatGptWelcomed(c: Context): Boolean = p(c).getBoolean("chatgpt_welcomed", false)
    fun setChatGptWelcomed(c: Context) = p(c).edit().putBoolean("chatgpt_welcomed", true).apply()

    /** The guided first-run setup was finished or skipped. */
    // Floating mic: shown when its accessibility service is on and this is true; position is
    // which side it is docked to and y relative to the keyboard's top (MIN_VALUE = default).
    fun bubbleOn(c: Context): Boolean = p(c).getBoolean("bubble_on", true)
    fun setBubbleOn(c: Context, on: Boolean) = p(c).edit().putBoolean("bubble_on", on).apply()
    /** Docked on the left edge. Before the side was stored, the spot was "bubble_x" pixels from the right. */
    fun bubbleLeft(c: Context, screenW: Int): Boolean =
        if (p(c).contains("bubble_left")) p(c).getBoolean("bubble_left", false) else p(c).getInt("bubble_x", 0) > screenW / 2
    fun bubbleDy(c: Context): Int = p(c).getInt("bubble_dy", Int.MIN_VALUE)
    fun setBubblePos(c: Context, left: Boolean, dy: Int) =
        p(c).edit().putBoolean("bubble_left", left).putInt("bubble_dy", dy).remove("bubble_x").apply()
    /** "package|reason" from the floating mic's last check (empty reason = it showed). */
    fun bubbleWhy(c: Context): String = p(c).getString("bubble_why", null) ?: ""
    fun setBubbleWhy(c: Context, v: String) = p(c).edit().putString("bubble_why", v).apply()
    fun resetBubblePos(c: Context) = p(c).edit().remove("bubble_x").remove("bubble_left").remove("bubble_dy").apply()

    /** Learn names and terms from the user's fixes to dictated text. */
    fun learnWords(c: Context): Boolean = p(c).getBoolean("learn_words", true)
    fun setLearnWords(c: Context, on: Boolean) = p(c).edit().putBoolean("learn_words", on).apply()

    /** Floating mic: read names visible on screen (for that one dictation, never stored) to spell them right. */
    fun screenContext(c: Context): Boolean = p(c).getBoolean("screen_context", true)
    fun setScreenContext(c: Context, on: Boolean) = p(c).edit().putBoolean("screen_context", on).apply()

    /**
     * Single-pass LFM3: fuzzy SoundAlike respelling after decode. Off by default until measured;
     * dictionary exact/case fixes still run.
     */
    fun lfm3SoundAlike(c: Context): Boolean = p(c).getBoolean("lfm3_soundalike", false)
    fun setLfm3SoundAlike(c: Context, on: Boolean) = p(c).edit().putBoolean("lfm3_soundalike", on).apply()

    /** llama.cpp cleanup: draft tokens from the transcript and verify them in one pass (same text, faster). */
    fun fastDecoding(c: Context): Boolean = p(c).getBoolean("fast_decoding", true)
    fun setFastDecoding(c: Context, on: Boolean) = p(c).edit().putBoolean("fast_decoding", on).apply().also { applySpeculation(c) }

    /** Gemma on the processor: use the model's multi-token prediction (GPU uses it automatically, except PowerVR). */
    fun mtpOnCpu(c: Context): Boolean = p(c).getBoolean("mtp_cpu", true)
    fun setMtpOnCpu(c: Context, on: Boolean) = p(c).edit().putBoolean("mtp_cpu", on).apply().also { applySpeculation(c) }

    /** Pushes the speculative decoding settings to the LLM module (process-wide). */
    fun applySpeculation(c: Context) {
        dev.offlineflow.llm.Speculation.draftFromTranscript = fastDecoding(c)
        dev.offlineflow.llm.Speculation.mtpOnCpu = mtpOnCpu(c)
    }

    /** The "Last cleanup" readout (see CleanupStatus), updated after each on-device cleanup. */
    fun lastCleanup(c: Context): String = p(c).getString("last_cleanup", null) ?: ""
    /** The "Last dictation" readout (see core.Timing): where the last dictation's time went. */
    fun lastTiming(c: Context): String = p(c).getString("last_timing", null) ?: ""
    fun recordTiming(c: Context, line: String) = p(c).edit().putString("last_timing", line).apply()

    /** The GPU's GL renderer, once Hearsay has looked it up (when Gemma loads on the graphics chip). */
    fun gpuRenderer(c: Context): String = p(c).getString("gpu_renderer", null) ?: ""

    /** Saves [status] (null = this dictation didn't run the model; keep the last one) and the GPU name once known. */
    fun recordCleanup(c: Context, status: String?) {
        val e = p(c).edit()
        if (status != null) e.putString("last_cleanup", status)
        dev.offlineflow.llm.Speculation.detectedRenderer?.let { e.putString("gpu_renderer", it) }
        e.apply()
    }

    /**
     * Testing: sentence-by-sentence live cleanup (cleanup/OpenTail) for Gemma on the graphics chip.
     * On by default in testing builds; public builds keep today's piece-by-piece cleanup.
     */
    fun openTailCleanup(c: Context): Boolean =
        dev.offlineflow.telemetry.Telemetry.available && p(c).getBoolean("open_tail_cleanup", true)
    fun setOpenTailCleanup(c: Context, on: Boolean) = p(c).edit().putBoolean("open_tail_cleanup", on).apply()

    /**
     * Testing builds: send diagnostics (crashes, engine fallbacks, each dictation's timings and
     * text) to the developer's Sentry. On by default when the build has a DSN; absent from public builds.
     */
    fun sendTestLogs(c: Context): Boolean = p(c).getBoolean("send_test_logs", true)
    fun setSendTestLogs(c: Context, on: Boolean) {
        p(c).edit().putBoolean("send_test_logs", on).apply()
        dev.offlineflow.telemetry.Telemetry.setEnabled(on)
    }

    /**
     * Testing (test-102): speech and cleanup each on their own big cores (llm/CpuCores), an A/B measured in the test
     * logs (cores, overlap). Off by default = the old 4 threads each, unpinned. Applies when the models load next.
     */
    fun splitCores(c: Context): Boolean = p(c).getBoolean("split_cores", false)
    fun setSplitCores(c: Context, on: Boolean) = p(c).edit().putBoolean("split_cores", on).apply().also { applyEngines(c) }

    /** Testing benchmark hook: the Parakeet encoder's execution provider (NativeParakeet.EP_*); CPU by default. */
    fun encoderEp(c: Context): Int = p(c).getInt("encoder_ep", dev.offlineflow.asr.NativeParakeet.EP_CPU)
    fun setEncoderEp(c: Context, ep: Int) = p(c).edit().putInt("encoder_ep", ep).apply().also { applyEngines(c) }

    /** Pushes the engine switches above to the engines (process-wide; they apply at the next model load). */
    fun applyEngines(c: Context) {
        dev.offlineflow.llm.CpuCores.enabled = splitCores(c)
        dev.offlineflow.asr.ParakeetEngine.encoderEp = if (dev.offlineflow.telemetry.Telemetry.available) encoderEp(c)
            else dev.offlineflow.asr.NativeParakeet.EP_CPU
    }

    /**
     * Keep recordings on this phone to improve accuracy (recordings/Recordings): the last 100 dictations' audio and
     * text in private app storage, for labeling and export. Off by default; never uploaded.
     */
    fun keepRecordings(c: Context): Boolean = p(c).getBoolean("keep_recordings", false)
    fun setKeepRecordings(c: Context, on: Boolean) = p(c).edit().putBoolean("keep_recordings", on).apply()

    /**
     * Testing builds (recordings/DriveBackend; compiled out with -PnoTelemetry): also back the kept recordings up to the
     * user's own Google Drive ("Hearsay recordings" folder), on Wi-Fi, in the background. Off by default; only acts while
     * Keep recordings is on. [driveBackupUsed]: it was ever turned on, so the app starts WorkManager for pending runs.
     */
    fun driveBackup(c: Context): Boolean = p(c).getBoolean("drive_backup", false)
    fun setDriveBackup(c: Context, on: Boolean) {
        val e = p(c).edit().putBoolean("drive_backup", on)
        if (on) e.putBoolean("drive_backup_used", true)
        e.apply()
    }
    fun driveBackupUsed(c: Context): Boolean = p(c).getBoolean("drive_backup_used", false)

    fun setupDone(c: Context): Boolean = p(c).getBoolean("setup_done", false)
    fun setSetupDone(c: Context) = p(c).edit().putBoolean("setup_done", true).apply()

    /** Apps where the user picked a style with the keyboard chip. */
    fun styleOverrides(c: Context): Int = p(c).all.keys.count { it.startsWith(STYLE_PREFIX) }

    fun resetStyleOverrides(c: Context) {
        val e = p(c).edit()
        p(c).all.keys.filter { it.startsWith(STYLE_PREFIX) }.forEach { e.remove(it) }
        e.apply()
    }
}
