package dev.offlineflow.core

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong

/**
 * One dictation's streaming recognizer, as the feeder sees it (test-104). The decoder keeps the encoder caches and the
 * RNN-T decoder state between calls, so audio is fed once, in order, and never re-read. Every call is on one thread.
 */
interface StreamDecoder : AutoCloseable {
    /** Appends 16 kHz mono samples. */
    fun accept(samples: FloatArray)
    /** Runs every encoder chunk that has enough audio now; the compute ms of each chunk run, in order (empty: none ready). */
    fun decodeReady(): LongArray
    /** No more audio: pads the tail so the last partial chunk is run, and marks the input finished. */
    fun finishInput()
    /** Optional variant that streams accumulated partial text as tokens are decoded. */
    fun finishInput(onPartial: ((String) -> Unit)?) = finishInput()
    /** The transcript so far (all of it after [finishInput] + [decodeReady]). */
    fun text(): String
}

/**
 * Feeds mic audio continuously into a [StreamDecoder] (test-104, Settings → Testing → Speech engine → Streaming).
 *
 * The mic thread calls [feed] with each 100 ms read. Audio is framed into hops of [hopMs] (the model's chunk) and each
 * full hop is handed to one consumer on [dispatcher] (the speech thread), which appends it and runs whatever chunks
 * are ready, carrying the decoder's state from hop to hop. At release [finish] hands over the partial hop, waits for
 * the hops still queued, flushes the tail and returns the whole transcript as one text (no pieces, no stitching).
 *
 * Measures (ms and counts only): per-chunk compute (p50 / max), real-time factor, backlog (audio handed over but not
 * decoded yet) while talking and at release, and the flush time after release.
 */
class StreamFeed(
    private val scope: CoroutineScope,
    private val dispatcher: CoroutineDispatcher,
    /** Opens the decoder for this dictation, on [dispatcher] (may load the model the first time). */
    private val open: () -> StreamDecoder,
    val hopMs: Int,
    val sampleRate: Int = 16_000,
    private val clock: () -> Long = { System.nanoTime() / 1_000_000 },
    private val eagerOpen: Boolean = false,
) {
    /** The finished transcript and its numbers. */
    class Result(val text: String, val stats: Map<String, Any>)

    val hopSamples = hopMs * sampleRate / 1000
    private val hops = Channel<FloatArray>(Channel.UNLIMITED)
    private val pending = FloatArray(hopSamples)
    private var pendingN = 0
    private val receivedSamples = AtomicLong(0)
    private val sentSamples = AtomicLong(0)
    private val doneSamples = AtomicLong(0)
    @Volatile private var maxBacklogMs = 0L
    @Volatile private var failure: Throwable? = null
    @Volatile private var openMs = -1L
    @Volatile private var finished = false
    @Volatile private var cancelled = false
    private var consumerExited = false
    private val chunkMs = ArrayList<Long>()
    private var decoder: StreamDecoder? = null
    private val consumer: Job

    /** Hops handed over so far (for tests and telemetry). */
    val hopsSent: Int get() = (sentSamples.get() / hopSamples.coerceAtLeast(1)).toInt()

    init {
        require(hopSamples > 0) { "hop must be at least one sample" }
        consumer = scope.launch(dispatcher) {
            try {
                if (eagerOpen && !cancelled) {
                    try {
                        val t0 = clock()
                        decoder = open()
                        openMs = clock() - t0
                    } catch (t: Throwable) {
                        failure = t
                    }
                }
                for (first in hops) {
                    if (cancelled) break
                    if (failure != null) continue
                    try {
                        val d = decoder ?: run { val t0 = clock(); open().also { decoder = it; openMs = clock() - t0 } }
                        d.accept(first)
                        var acceptedSamples = first.size.toLong()
                        var coalesced = 1
                        while (coalesced < MAX_COALESCE_HOPS && !cancelled) {
                            val next = hops.tryReceive().getOrNull() ?: break
                            d.accept(next)
                            acceptedSamples += next.size.toLong()
                            coalesced++
                        }
                        if (cancelled) break
                        val ran = d.decodeReady()
                        synchronized(chunkMs) { ran.forEach { chunkMs += it } }
                        doneSamples.addAndGet(acceptedSamples)
                    } catch (t: Throwable) {
                        failure = t
                    }
                }
            } finally {
                val shouldClose = synchronized(pending) {
                    consumerExited = true
                    cancelled && !closed
                }
                if (shouldClose) {
                    runCatching { decoder?.close() }
                    decoder = null
                    closed = true
                }
            }
        }
    }

    /** Mic thread. Appends [samples]; each completed hop goes to the speech thread at once. */
    fun feed(samples: FloatArray) { synchronized(pending) {
        if (finished) return
        receivedSamples.addAndGet(samples.size.toLong())
        var i = 0
        while (i < samples.size) {
            val n = minOf(hopSamples - pendingN, samples.size - i)
            samples.copyInto(pending, pendingN, i, i + n)
            pendingN += n; i += n
            if (pendingN == hopSamples) {
                send(pending.copyOf())
                pendingN = 0
            }
        }
    } }

    private fun send(hop: FloatArray) {
        sentSamples.addAndGet(hop.size.toLong())
        hops.trySend(hop)
        val backlog = ms(sentSamples.get() - doneSamples.get())
        if (backlog > maxBacklogMs) maxBacklogMs = backlog
    }

    /**
     * The mic was released (call after the recorder stopped, so every read was fed). Hands over the partial hop, waits
     * for the queued hops, flushes the tail. Null when the decoder failed (the caller transcribes the recording whole).
     */
    suspend fun finish(onPartial: ((String) -> Unit)? = null): Result? {
        val t0 = clock()
        val received: Long
        val backlogAtRelease: Long
        val partialMs: Long
        synchronized(pending) {
            if (finished) return null
            finished = true
            received = receivedSamples.get()
            backlogAtRelease = ms(received - doneSamples.get())
            partialMs = ms(pendingN.toLong())
            if (pendingN > 0) { sentSamples.addAndGet(pendingN.toLong()); hops.trySend(pending.copyOf(pendingN)); pendingN = 0 }
            hops.close()
        }
        consumer.join()
        val waitedMs = clock() - t0
        return withContext(dispatcher) {
            val failed = failure
            try {
                if (failed != null) return@withContext null
                val d = decoder ?: run { val t = clock(); open().also { decoder = it; openMs = clock() - t } }
                val f0 = clock()
                if (onPartial != null) d.finishInput(onPartial) else d.finishInput()
                val tailChunks = d.decodeReady()
                val text = d.text().trim()
                val flushComputeMs = clock() - f0
                val flushMs = clock() - t0
                val all = synchronized(chunkMs) { chunkMs.toLongArray() }
                Result(text, stats(all, tailChunks, received, backlogAtRelease, partialMs, waitedMs, flushComputeMs, flushMs, text))
            } catch (t: Throwable) {
                failure = t
                null
            } finally {
                runCatching { decoder?.close() }; decoder = null; closed = true
            }
        }
    }

    @Volatile private var closed = false
    /** The decoder may still be in use (the dictation hasn't finished or been dropped): don't free the model under it. */
    val busy: Boolean get() = !closed

    /** The error that stopped the decoder, if any (for telemetry). */
    val error: Throwable? get() = failure

    /** Drops the dictation (cancelled, too short, superseded): stops the consumer and frees the decoder. */
    fun cancel() {
        val alreadyExited: Boolean
        synchronized(pending) {
            if (finished) return
            finished = true
            cancelled = true
            hops.close()
            alreadyExited = consumerExited
        }
        if (alreadyExited || consumer.isCompleted) {
            scope.launch(dispatcher) {
                if (!closed) {
                    runCatching { decoder?.close() }
                    decoder = null
                    closed = true
                }
            }
        }
    }

    private fun ms(samples: Long) = samples * 1000L / sampleRate

    private fun stats(
        talking: LongArray, tail: LongArray, received: Long, backlogAtRelease: Long, partialMs: Long, waitedMs: Long,
        flushComputeMs: Long, flushMs: Long, text: String,
    ): Map<String, Any> {
        val every = talking + tail
        val compute = every.sum()
        val audio = ms(received)
        val m = linkedMapOf<String, Any>(
            "chunk_ms" to hopMs,
            "audio_ms" to audio,
            "hops" to (received / hopSamples).toInt() + if (received % hopSamples != 0L) 1 else 0,
            "chunks_run" to every.size,
            "chunks_run_at_release" to tail.size,
            "hop_compute_p50_ms" to p50(talking.takeIf { it.isNotEmpty() } ?: every),
            "hop_compute_max_ms" to (every.maxOrNull() ?: 0L),
            "compute_ms" to compute,
            "max_backlog_ms" to maxBacklogMs,
            "backlog_at_release_ms" to backlogAtRelease,
            "partial_hop_ms" to partialMs,
            "release_wait_ms" to waitedMs,
            "flush_compute_ms" to flushComputeMs,
            "flush_ms" to flushMs,
            "open_ms" to openMs,
            "pnc_in_output" to hasPnc(text),
        )
        if (audio > 0) m["rtf"] = Math.round(compute * 10000.0 / audio) / 10000.0
        return m
    }

    companion object {
        /** Max queued hops drained into a single [StreamDecoder.decodeReady] batch when catching up on backlog. */
        const val MAX_COALESCE_HOPS = 16

        fun p50(xs: LongArray): Long = if (xs.isEmpty()) 0 else xs.sortedArray()[(xs.size - 1) / 2]

        /** Whether the model's own punctuation or capitals came through (Nemotron emits both): a yes/no, no text. */
        fun hasPnc(text: String): Boolean = text.any { it in ".,?!;:" || it.isUpperCase() }
    }
}
