package dev.offlineflow.telemetry

import dev.offlineflow.llm.FullPromptWhy
import dev.offlineflow.llm.RunStats
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DictationReportTest {
    private val piece = RunStats(
        engine = "LiteRT-LM graphics chip", speedup = "MTP on", ms = 900, tokens = 24, tokensPerSec = 31.25,
        promptTokens = 40, promptMs = 967, reusedPrompt = true, copyMs = 12, promptPasses = 1, passMs = 240,
        decodeMs = 700, aroundMs = 80, firstReadTokens = 403, firstReadMs = 1000,
    )

    private fun facts(
        runtime: String? = "own engine", model: String = "PARAKEET_V2", cloudSpeech: Boolean = false,
        style: String = "POLISHED", ranLlm: Boolean = true, cloudCleanup: Boolean = false, livePauses: Int = 2,
        run: RunStats? = null, pieceRun: RunStats? = piece, raw: String = "um so hear say works", final: String = "So Hearsay works.",
    ) = DictationFacts(
        id = "abc12345", surface = "keyboard", appVersion = "0.1.0-build.86", build = 86,
        device = "Google Pixel 9", soc = "Google Tensor G4", gpu = "Mali-G715",
        speechModel = model, speechRuntime = runtime, cloudSpeech = cloudSpeech,
        cleanupModel = "Gemma 4 E2B", cleanupBackend = "LiteRT-LM GPU", cloudCleanup = cloudCleanup,
        style = style, app = "com.whatsapp",
        totalMs = 2400, audioMs = 4200, asrWaitMs = 0, asrLoadMs = 0, asrMs = 300, liveAudioMs = 3000, liveWaitMs = 100,
        livePauses = livePauses, liveRedone = 0, liveFailed = false, liveCuts = listOf(1, 0, 1),
        llmWaitMs = 0, llmLoadMs = 0, promptSetupMs = 0, cleanupMs = 1900, cleanPieces = 3, cleanReused = 2, ranLlm = ranLlm,
        run = run, pieceRun = pieceRun, dictationLine = "2.4 s total", cleanupLine = "Gemma 4 E2B · LiteRT-LM GPU",
        raw = raw, final = final,
    )

    @Test fun tagsNameTheEnginesAndTheApp() {
        val t = DictationReport.fields(facts()).tags
        assertEquals("own", t["asr_engine"])
        assertEquals("none", t["asr_fallback"])
        assertEquals("LiteRT-LM GPU", t["cleanup_backend"])
        assertEquals("Gemma 4 E2B", t["cleanup_model"])
        assertEquals("used", t["live_speech"])
        assertEquals("build-86", t["build"])
        assertEquals("com.whatsapp", t["app"])
        assertEquals("polished", t["style"])
        assertEquals("abc12345", t["dictation_id"])
    }

    @Test fun sherpaFallbackKeepsItsReason() {
        val (e, why) = DictationReport.asrEngine(facts(runtime = "sherpa (own engine failed: bad tensor)"))
        assertEquals("sherpa", e)
        assertEquals("own engine failed: bad tensor", why)
        assertEquals("whisper" to null, DictationReport.asrEngine(facts(runtime = null, model = "WHISPER_BASE_EN")))
        assertEquals("cloud" to null, DictationReport.asrEngine(facts(cloudSpeech = true)))
    }

    @Test fun cleanupBackendWhenNoModelRan() {
        assertEquals("rules", DictationReport.cleanupBackend(facts(ranLlm = false)))
        assertEquals("verbatim", DictationReport.cleanupBackend(facts(style = "VERBATIM")))
        assertEquals("chatgpt", DictationReport.cleanupBackend(facts(cloudCleanup = true)))
        assertEquals("none", DictationReport.fields(facts(ranLlm = false)).tags["cleanup_model"])
        assertEquals("off", DictationReport.liveSpeech(facts(livePauses = -1)))
    }

    @Test fun dictationContextCarriesEveryNumber() {
        val d = DictationReport.fields(facts()).contexts.getValue("dictation")
        assertEquals(2400L, d["total_ms"])
        assertEquals(4200L, d["audio_ms"])
        assertEquals(300L, d["speech_ms"])
        assertEquals(2, d["live_pieces"])
        assertEquals(1, d["live_cuts_forced"])
        assertEquals(1900L, d["cleanup_ms"])
        assertEquals(2, d["clean_pieces_done_live"])
        assertEquals(100L, d["other_ms"]) // 2400 - (100 + 300 + 1900)
    }

    @Test fun pieceRunSplitsPromptReadIntoSetupAndPasses() {
        val c = DictationReport.fields(facts()).contexts.getValue("cleanup_last_piece")
        assertEquals(727L, c["prompt_setup_ms"])
        assertEquals(240L, c["prompt_passes_ms"])
        assertEquals(31.3, c["tokens_per_sec"])
        assertEquals(true, c["mtp"])
        assertEquals(80L, c["outside_ms"])
        assertFalse(c.containsKey("spec_accept_pct"))
        assertFalse(DictationReport.fields(facts()).contexts.containsKey("cleanup"))
    }

    @Test fun wholeTextRunAndAcceptance() {
        val run = RunStats(engine = "llama.cpp processor", speedup = "Faster cleanup on, 78% guesses accepted", ms = 640, tokens = 21,
            tokensPerSec = 21.0, reusedPrompt = false, fullPromptWhy = FullPromptWhy.NAMES_NOTE)
        val c = DictationReport.fields(facts(run = run, pieceRun = null)).contexts.getValue("cleanup")
        assertEquals(78, c["spec_accept_pct"])
        assertEquals("names note", c["full_prompt_why"])
        assertEquals("Gemma 4 E2B · LiteRT-LM GPU", c["line"])
        assertNull(c["prompt_setup_ms"])
        assertNull(DictationReport.acceptedPct("Faster cleanup off"))
    }

    @Test fun extrasHoldBothTextsCappedAndTagsCapped() {
        val x = DictationReport.fields(facts()).extras
        assertEquals("um so hear say works", x["raw_transcript"])
        assertEquals("So Hearsay works.", x["final_text"])
        val long = "a".repeat(DictationReport.TEXT_MAX + 50)
        val f = DictationReport.fields(facts(raw = long, runtime = "sherpa (" + "x".repeat(300) + ")"))
        assertEquals(DictationReport.TEXT_MAX, (f.extras["raw_transcript"] as String).length)
        assertEquals(DictationReport.TEXT_MAX + 50, f.contexts.getValue("dictation")["raw_chars"])
        assertTrue(f.tags.values.all { it.length <= 200 })
    }

    @Test fun speechSplitAndWarmUpGoInTheirOwnContext() {
        val f = facts().copy(
            speechSplit = dev.offlineflow.asr.SpeechSplit(fbankMs = 12, encoderMs = 380, decodeMs = 40, idleMs = 1500, audioMs = 4200),
            speechWarm = dev.offlineflow.asr.SpeechWarm(ms = 1400, idleMs = 600_000),
        )
        val s = DictationReport.fields(f).contexts["speech"]!!
        assertEquals(380L, s["encoder_ms"])
        assertEquals(1500L, s["idle_before_ms"])
        assertEquals(1400L, s["warmup_ms"])
        assertEquals(600_000L, s["idle_before_warmup_ms"])
        assertNull(DictationReport.fields(facts()).contexts["speech"])
    }

    @Test fun namesLineCountsOnlyWhenPresent() {
        val v = mapOf<String, Any>("retriever_ms" to 3.2, "retriever_live_ms" to 6.5, "candidates_shown" to 2, "stretches" to 3,
            "stretches_with_list" to 1, "pool" to 41)
        val c = DictationReport.fields(facts().copy(cleanVocab = v)).contexts["names_vocab"]!!
        assertEquals(3.2, c["retriever_ms"])
        assertEquals(2, c["candidates_shown"])
        assertNull(DictationReport.fields(facts()).contexts["names_vocab"])
    }

    @Test fun stagesEdgesAndCoresGoInTheirOwnContexts() {
        val f = facts().copy(
            stages = linkedMapOf("audio_flushed" to 12L, "speech_done" to 610L, "cleanup_done" to 1400L, "inserted" to 1420L),
            edges = mapOf("clipped_end" to true),
            cores = mapOf("speech_cores" to "7,6", "cleanup_pinned" to true),
            speechSplit = dev.offlineflow.asr.SpeechSplit(10, 200, 30, 5000, 1000),
            recordingsOn = true, recorderDrainMs = 12,
            speechQueue = mapOf("max_backlog_ms" to 4000L, "tail_skipped_ms" to 40L),
            overlap = mapOf("speech_alone_n" to 3),
        )
        val e = DictationReport.fields(f)
        assertEquals(mapOf("recorder_drain_ms" to 12L, "up_to_audio_flushed_ms" to 12L, "up_to_speech_done_ms" to 610L,
            "up_to_cleanup_done_ms" to 1400L, "up_to_inserted_ms" to 1420L, "insert_confirmed" to false), e.contexts["stages"])
        assertEquals(40L, e.contexts["speech_queue"]?.get("tail_skipped_ms"))
        assertEquals(3, e.contexts["overlap"]?.get("speech_alone_n"))
        assertEquals(true, e.contexts["audio_edges"]?.get("clipped_end"))
        assertEquals("7,6", e.contexts["cores"]?.get("speech_cores"))
        assertEquals(200.0, e.contexts["cores"]?.get("encoder_ms_per_audio_s"))
        assertEquals("true", e.tags["recordings_on"])
        // Never any audio or recording content in the event.
        assertFalse(e.extras.keys.any { "audio" in it || "wav" in it })
    }

    @Test fun streamingIsTaggedAndItsNumbersGoInTheirOwnContext() {
        val stats = linkedMapOf<String, Any>("chunk_ms" to 560, "hop_compute_p50_ms" to 120L, "hop_compute_max_ms" to 210L,
            "rtf" to 0.21, "max_backlog_ms" to 1120L, "backlog_at_release_ms" to 300L, "flush_ms" to 180L, "pnc_in_output" to true)
        val f = facts(runtime = "nemotron streaming 560 ms", model = "NEMOTRON_STREAM_560", livePauses = 0).copy(streaming = stats)
        val e = DictationReport.fields(f)
        assertEquals("nemotron_streaming", e.tags["asr_engine"])
        assertEquals("NEMOTRON_STREAM_560", e.tags["asr_model"])
        assertEquals("streaming", e.tags["live_speech"])
        assertEquals("streaming", e.tags["speech_mode"])
        assertEquals("560", e.tags["stream_chunk_ms"])
        assertEquals(stats, e.contexts["streaming"])
        // Ms and counts only: no new text in the event.
        assertEquals(setOf("raw_transcript", "final_text"), e.extras.keys)
        assertTrue(e.contexts["streaming"]!!.values.none { it is String })
        // Parakeet as before: no streaming context, chunked mode.
        val p = DictationReport.fields(facts())
        assertNull(p.contexts["streaming"])
        assertEquals("chunked", p.tags["speech_mode"])
        assertEquals("none", p.tags["stream_chunk_ms"])
        assertEquals("streaming_failed", DictationReport.liveSpeech(f.copy(liveFailed = true)))
    }
}
