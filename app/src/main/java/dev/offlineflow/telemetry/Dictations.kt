package dev.offlineflow.telemetry

import android.content.Context
import dev.offlineflow.BuildConfig
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.Timing
import dev.offlineflow.model.ModelManager

/** Turns a finished dictation into [DictationFacts] and queues its event. Cheap; returns at once. */
object Dictations {
    /** Testing diagnostics are compiled in and switched on: worth measuring extra things for the report. */
    fun wanted(c: Context): Boolean = Telemetry.available && dev.offlineflow.Prefs.sendTestLogs(c)

    /** The core split and what each engine actually got (counts and core ids only). */
    fun cores(t: Timing): Map<String, Any> {
        val m = linkedMapOf<String, Any>()
        val plan = dev.offlineflow.llm.CpuCores.detected
        m["split_on"] = dev.offlineflow.llm.CpuCores.enabled
        m["plan"] = plan?.toString() ?: "none"
        t.speechSetup?.let { s ->
            m["speech_threads"] = s.threads
            m["speech_cores"] = s.cores.joinToString(",").ifEmpty { "unpinned" }
            s.pinned?.let { m["speech_pinned"] = it }
            m["encoder_ep"] = s.ep
        }
        t.cleanPinned?.let { m["cleanup_pinned"] = it }
        return m
    }

    /** Returns the dictation's id (for the undo / edit follow-ups), or null when diagnostics are off. */
    fun report(
        c: Context, surface: String, t: Timing, totalMs: Long, models: ModelManager, style: Style, app: String?,
        raw: String, final: String, cloudSpeech: Boolean, line: String,
    ): String? {
        // Testing telemetry is the only place these go; Keep recordings stays on the phone either way.
        if (!Telemetry.available || !dev.offlineflow.Prefs.sendTestLogs(c)) return null
        return runCatching {
            val id = Telemetry.newId()
            Telemetry.dictation(DictationFacts(
                id = id, surface = surface,
                appVersion = BuildConfig.VERSION_NAME, build = BuildConfig.VERSION_CODE,
                device = Telemetry.device(), soc = Telemetry.soc(), gpu = Telemetry.gpu(c),
                speechModel = t.streamModel ?: models.selected.name, speechRuntime = t.speechEngine, cloudSpeech = cloudSpeech,
                cleanupModel = t.cleanModel ?: models.selectedCleanup?.shortName, cleanupBackend = t.cleanBackend,
                cloudCleanup = t.cloud, style = style.name, app = app,
                totalMs = totalMs, audioMs = t.audioMs, asrWaitMs = t.asrWait, asrLoadMs = t.asrLoad, asrMs = t.asr,
                liveAudioMs = t.liveAudioMs, liveWaitMs = t.liveWait,
                livePauses = t.livePauses, liveRedone = t.liveRedone, liveFailed = t.liveFailed, liveCuts = t.liveCuts.toList(),
                llmWaitMs = t.llmWait, llmLoadMs = t.llmLoad, promptSetupMs = t.prompt, cleanupMs = t.llm,
                cleanPieces = t.cleanPieces, cleanReused = t.cleanReused, ranLlm = t.ranLlm,
                run = t.cleanRun, pieceRun = t.cleanPieceRun,
                dictationLine = line, cleanupLine = t.cleanLine,
                raw = raw, final = final,
                speechSplit = t.speechSplit, speechWarm = t.speechWarm, cleanLive = t.cleanLive, cleanVocab = t.cleanVocab,
                stages = LinkedHashMap(t.stages), recorderDrainMs = t.recorderDrainMs,
                edges = t.edges?.toMap(), cores = cores(t),
                overlap = dev.offlineflow.llm.EngineOverlap.take(), speechQueue = t.speechQueue,
                recordingsOn = dev.offlineflow.Prefs.keepRecordings(c), streaming = t.streaming,
            ))
            id
        }.getOrNull()
    }
}
