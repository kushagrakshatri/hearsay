package dev.offlineflow.core

import android.util.Log
import dev.offlineflow.audio.Recorder
import dev.offlineflow.cleanup.Joins
import dev.offlineflow.telemetry.Telemetry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.async
import kotlinx.coroutines.withContext

/**
 * Speech recognition while the user is still talking. The recorder hands over each finished
 * stretch of speech at a pause ([add]); it is transcribed on the speech thread right away, so
 * when the mic is released only the last stretch is left to do ([finish]).
 *
 * With [stream] (test-104, Settings → Testing → Speech engine → Streaming) there are no pieces: the recorder feeds
 * every read to [feed], the streaming recognizer decodes it in hops while the user talks, and [finish] flushes the tail
 * and returns the whole transcript as one text ([pieces] null, so cleanup does one whole pass).
 */
class LiveSpeech(
    private val scope: CoroutineScope,
    private val transcribe: (FloatArray) -> String,
    /** Speech thread: the transcript so far, one entry per piece, after each piece is done. */
    private val onText: (List<String>) -> Unit = {},
    private val stream: StreamFeed? = null,
    /** Streaming only: the engine's label and setup and the model's name, for the timing line and test logs. */
    private val streamInfo: (() -> Triple<String?, dev.offlineflow.asr.SpeechSetup?, String>)? = null,
) {
    /** Streaming recognizer on: the recorder should call [feed] with every read and hand over no pieces. */
    val streaming: Boolean get() = stream != null

    /** Mic thread, streaming only: every read, in order. */
    fun feed(samples: FloatArray) { stream?.feed(samples) }

    /** The dictation was dropped (cancelled, too short, a new one started): frees the streaming decoder. */
    fun cancel() { stream?.cancel() }
    private val parts = ArrayList<Deferred<String?>>()
    private val partMs = ArrayList<Long>()
    // Testing telemetry: how far speech fell behind while the user talked.
    @Volatile private var maxQueueWaitMs = 0L
    @Volatile private var maxBacklogMs = 0L
    private val chunks = ArrayList<FloatArray>()
    private val texts = ArrayList<String>()

    /**
     * The transcript in pieces (one per pause, then the tail), as transcribed; [finish] joins them with [Joins].
     * Null when streaming: one text, cleaned in one pass.
     */
    var pieces: List<String>? = emptyList()
        private set
    @Volatile private var audioMs = 0L

    /** The mic was released: [finish] has started. Work that only pays off while talking should stop. */
    @Volatile var finishing = false
        private set

    val started: Boolean get() = synchronized(parts) { parts.isNotEmpty() }

    /** Mic thread. Starts transcribing [chunk] on the speech thread. */
    fun add(chunk: FloatArray) {
        val ms = chunk.size * 1000L / Recorder.SAMPLE_RATE
        audioMs += ms
        val handed = Timing.now()
        // Audio handed over but not transcribed yet, this piece included.
        val backlog = ms + synchronized(parts) { parts.indices.filter { !parts[it].isCompleted }.sumOf { partMs[it] } }
        if (backlog > maxBacklogMs) maxBacklogMs = backlog
        val d = scope.async(Brain.asr) {
            (Timing.now() - handed).let { if (it > maxQueueWaitMs) maxQueueWaitMs = it }
            runCatching { transcribe(chunk) }.onFailure {
                Log.e(TAG, "live chunk failed", it)
                Telemetry.problem("live speech piece failed", it, mapOf("engine" to "${Brain.speechBackend}"))
            }.getOrNull()
                ?.also { text ->
                    val soFar = synchronized(texts) { texts += text.trim(); texts.filter { it.isNotEmpty() } }
                    runCatching { onText(soFar) }
                }
        }
        synchronized(parts) { parts += d; chunks += chunk; partMs += ms }
    }

    /**
     * The whole transcript: the stretches done while talking plus [tail], the speech after the
     * last pause. Null when a stretch failed, so the caller transcribes the recording in one go.
     */
    suspend fun finish(tail: FloatArray, t: Timing?, onPartial: ((String) -> Unit)? = null): String? {
        stream?.let { return finishStream(it, t, onPartial) }
        finishing = true
        val waitFrom = Timing.now()
        val backlogAtRelease = synchronized(parts) { parts.indices.filter { !parts[it].isCompleted }.sumOf { partMs[it] } }
        t?.speechQueue = linkedMapOf(
            "max_backlog_ms" to maxBacklogMs, "max_queue_wait_ms" to maxQueueWaitMs, "backlog_at_release_ms" to backlogAtRelease,
            "tail_ms" to tail.size * 1000L / Recorder.SAMPLE_RATE,
        )
        val (ds, cs) = synchronized(parts) { parts.toList() to chunks.toList() }
        var redone = 0
        // A piece that failed while talking gets one more try on its own before giving up on all of it.
        val done = ds.mapIndexed { i, d ->
            d.await() ?: withContext(Brain.asr) { runCatching { transcribe(cs[i]) }.getOrNull() }
                ?.also { redone++; Telemetry.step("speech", "live piece redone", mapOf("piece" to "$i")) }
                ?: run {
                    t?.liveFailed = true
                    Telemetry.problem("live speech failed, redoing whole recording", IllegalStateException("live piece $i failed twice"),
                        mapOf("engine" to "${Brain.speechBackend}"))
                    return null
                }
        }
        t?.apply { liveWait = Timing.now() - waitFrom; liveAudioMs = audioMs; liveRedone = redone; speechEngine = Brain.speechBackend; speechSetup = Brain.speechSetup }
        val last = if (tail.size >= Recorder.SAMPLE_RATE / 4) Brain.onAsr(t) { transcribe(tail) } else ""
        // A tail under 250 ms is not transcribed on its own (its words, if any, are lost): log it.
        if (tail.isNotEmpty() && tail.size < Recorder.SAMPLE_RATE / 4) {
            t?.speechQueue = (t?.speechQueue ?: emptyMap()) + ("tail_skipped_ms" to tail.size * 1000L / Recorder.SAMPLE_RATE)
            Telemetry.step("speech", "short tail not transcribed", mapOf("ms" to "${tail.size * 1000L / Recorder.SAMPLE_RATE}"))
        }
        val ps = (done + last).map { it.trim() }.filter { it.isNotEmpty() }
        pieces = ps
        // Each piece was transcribed alone and ends like a sentence; mend the seams that don't end one.
        return Joins.join(ps)
    }

    /** Streaming: flushes the tail and returns the whole transcript; null (whole-recording fallback) when it failed. */
    private suspend fun finishStream(feed: StreamFeed, t: Timing?, onPartial: ((String) -> Unit)?): String? {
        finishing = true
        pieces = null
        val r = feed.finish(onPartial)
        val (label, setup, model) = streamInfo?.invoke() ?: Triple(null, null, "")
        t?.apply {
            speechEngine = label; speechSetup = setup; streamModel = model
            if (r == null) {
                liveFailed = true
                streaming = linkedMapOf("chunk_ms" to feed.hopMs, "failed" to true, "hops_sent" to feed.hopsSent)
            } else {
                streaming = r.stats
                // The same keys as chunk-and-stitch, so the two read side by side.
                speechQueue = linkedMapOf(
                    "max_backlog_ms" to (r.stats["max_backlog_ms"] as Long),
                    "backlog_at_release_ms" to (r.stats["backlog_at_release_ms"] as Long),
                )
                asr = r.stats["flush_ms"] as Long
                liveAudioMs = (r.stats["audio_ms"] as Long) - (r.stats["backlog_at_release_ms"] as Long)
            }
        }
        if (r == null) {
            Log.e(TAG, "streaming speech failed", feed.error)
            Telemetry.problem("streaming speech failed, redoing whole recording", feed.error ?: IllegalStateException("stream failed"),
                mapOf("engine" to (label ?: "nemotron")))
        }
        return r?.text
    }

    private companion object { const val TAG = "HearsayLive" }
}
