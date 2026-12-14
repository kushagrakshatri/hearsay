package dev.offlineflow.llm

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * Whether speech and cleanup ran at the same time (testing telemetry for the core-split A/B, test-102). Each native
 * model call (a Parakeet run, a llama.cpp completion) goes through [run]; a call counts as concurrent when the other
 * engine was busy when it started or started during it. Per dictation the alone / concurrent time and count of each
 * engine is reported, and for speech also the audio it covered, so ms per audio second can be compared alone vs
 * concurrent and split on vs off. Counts and ms only.
 */
object EngineOverlap {
    enum class Engine { SPEECH, CLEANUP }

    private val busy = Array(2) { AtomicInteger(0) }
    private val starts = Array(2) { AtomicLong(0) }

    private class Stat { var aloneMs = 0L; var aloneN = 0; var concMs = 0L; var concN = 0; var aloneAudioMs = 0L; var concAudioMs = 0L }
    private val stats = Array(2) { Stat() }

    /** Runs [block] as one call of [engine]; [audioMs]: audio it transcribes (speech). [record] false: only marks busy (warm-ups). */
    fun <T> run(engine: Engine, audioMs: Long = 0, record: Boolean = true, block: () -> T): T {
        val me = engine.ordinal
        val other = 1 - me
        val otherBusyAtStart = busy[other].get() > 0
        val otherStartsBefore = starts[other].get()
        busy[me].incrementAndGet(); starts[me].incrementAndGet()
        val t0 = System.nanoTime()
        try {
            return block()
        } finally {
            busy[me].decrementAndGet()
            if (record) {
                val ms = (System.nanoTime() - t0) / 1_000_000
                val conc = otherBusyAtStart || starts[other].get() != otherStartsBefore || busy[other].get() > 0
                synchronized(stats) {
                    val s = stats[me]
                    if (conc) { s.concMs += ms; s.concN++; s.concAudioMs += audioMs } else { s.aloneMs += ms; s.aloneN++; s.aloneAudioMs += audioMs }
                }
            }
        }
    }

    /** Starts a new dictation's tally (mic press). */
    fun reset() = synchronized(stats) { for (i in stats.indices) stats[i] = Stat() }

    /** This dictation's tally, then a fresh one. Keys like speech_alone_ms, speech_concurrent_n, cleanup_alone_ms. */
    fun take(): Map<String, Any> = synchronized(stats) {
        val m = linkedMapOf<String, Any>()
        for (e in Engine.entries) {
            val s = stats[e.ordinal]
            val k = e.name.lowercase()
            m["${k}_alone_ms"] = s.aloneMs; m["${k}_alone_n"] = s.aloneN
            m["${k}_concurrent_ms"] = s.concMs; m["${k}_concurrent_n"] = s.concN
            if (e == Engine.SPEECH) {
                perSec(s.aloneMs, s.aloneAudioMs)?.let { m["speech_alone_ms_per_audio_s"] = it }
                perSec(s.concMs, s.concAudioMs)?.let { m["speech_concurrent_ms_per_audio_s"] = it }
            }
        }
        reset()
        m
    }

    private fun perSec(ms: Long, audioMs: Long) = if (audioMs > 0) Math.round(ms * 10000.0 / audioMs) / 10.0 else null
}
