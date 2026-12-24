package dev.offlineflow.core

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class StreamFeedTest {
    private val pool = Executors.newSingleThreadExecutor { r -> Thread(r, "speech") }
    private val speech = pool.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + speech)

    @After fun tearDown() { pool.shutdownNow() }

    /**
     * Stands in for the streaming recognizer: keeps its own buffer and emits one word per full chunk of [chunk] samples,
     * numbered from the start of the dictation, so a lost or re-read sample (state not carried) shows in the text.
     */
    private class FakeDecoder(val chunk: Int, val failAt: Int = -1) : StreamDecoder {
        val accepted = ArrayList<Int>()
        var buffered = 0
        var chunksRun = 0
        var finished = 0
        var closed = false
        val thread = ArrayList<String>()
        val words = ArrayList<String>()
        override fun accept(samples: FloatArray) {
            thread += Thread.currentThread().name
            if (accepted.size == failAt) error("decoder blew up")
            accepted += samples.size
            buffered += samples.size
        }
        override fun decodeReady(): LongArray {
            var out = LongArray(0)
            while (buffered >= chunk) { buffered -= chunk; words += "w$chunksRun"; chunksRun++; out += 7L }
            return out
        }
        override fun finishInput() {
            finished++
            // Like padding the tail: the partial chunk becomes a whole one.
            if (buffered > 0) buffered = chunk
        }
        override fun text() = words.joinToString(" ")
        override fun close() { closed = true }
    }

    private fun feedOf(d: FakeDecoder, hopMs: Int = 560) = StreamFeed(scope, speech, { d }, hopMs)

    /** 100 ms mic reads, like the recorder. */
    private fun StreamFeed.talk(ms: Int) { repeat(ms / 100) { feed(FloatArray(1600) { 0.1f }) } }

    @Test fun framesMicReadsIntoWholeHopsAndTheRestAtRelease() {
        val d = FakeDecoder(chunk = 8960)
        val f = feedOf(d)
        assertEquals(8960, f.hopSamples)
        f.talk(2000) // 2.0 s: three 560 ms hops (1.68 s), 320 ms left over
        val r = runBlocking { f.finish() }!!
        assertEquals(listOf(8960, 8960, 8960, 5120), d.accepted)
        assertEquals(1, d.finished)
        assertTrue(d.closed)
        // Every hop was accepted on the speech thread.
        // (Coroutine debug mode, on with -ea, appends " @coroutine#N" to the name.)
        assertTrue(d.thread.all { it.startsWith("speech") })
        assertEquals(4, r.stats["hops"])
        assertEquals(2000L, r.stats["audio_ms"])
        assertEquals(320L, r.stats["partial_hop_ms"])
    }

    @Test fun decoderStateCarriesAcrossHopsAndTheTailIsFlushed() {
        // A chunk that doesn't line up with the hop: words only come out right if nothing is dropped or re-read.
        val d = FakeDecoder(chunk = 6000)
        val f = feedOf(d)
        f.talk(3000) // 48 000 samples = 8 whole chunks exactly
        val r = runBlocking { f.finish() }!!
        assertEquals((0 until 8).joinToString(" ") { "w$it" }, r.text)
        assertEquals(48_000, d.accepted.sum())

        val d2 = FakeDecoder(chunk = 6000)
        val f2 = feedOf(d2)
        f2.talk(3100) // 49 600: 8 chunks while talking/at release + a partial one the flush pads and runs
        val r2 = runBlocking { f2.finish() }!!
        assertEquals((0 until 9).joinToString(" ") { "w$it" }, r2.text)
        assertTrue((r2.stats["chunks_run_at_release"] as Int) >= 1)
        assertEquals(9, r2.stats["chunks_run"])
    }

    @Test fun reportsComputeRtfAndBacklog() {
        val d = FakeDecoder(chunk = 8960)
        val f = feedOf(d)
        f.talk(5600) // 10 hops, 10 chunks of 7 ms
        val r = runBlocking { f.finish() }!!
        assertEquals(7L, r.stats["hop_compute_p50_ms"])
        assertEquals(7L, r.stats["hop_compute_max_ms"])
        assertEquals(70L, r.stats["compute_ms"])
        assertEquals(0.0125, r.stats["rtf"] as Double, 1e-9)
        // At least the hop just handed over is in the backlog when it is sent.
        assertTrue((r.stats["max_backlog_ms"] as Long) >= 560)
        assertTrue((r.stats["flush_ms"] as Long) >= 0)
        assertEquals(560, r.stats["chunk_ms"])
        assertFalse(r.stats["pnc_in_output"] as Boolean)
    }

    @Test fun backlogBuildsWhenTheSpeechThreadIsBusy() {
        val d = FakeDecoder(chunk = 8960)
        val f = feedOf(d)
        // Hold the speech thread, as a cleanup or warm-up run would.
        val hold = CountDownLatch(1)
        val held = CountDownLatch(1)
        pool.execute { held.countDown(); hold.await(5, TimeUnit.SECONDS) }
        held.await()
        f.talk(2300) // 4 hops queued (2.24 s), none decoded; 60 ms left over
        hold.countDown()
        val r = runBlocking { f.finish() }!!
        assertEquals(2240L, r.stats["max_backlog_ms"])
        assertEquals(5, d.chunksRun) // 4 hops + the padded tail
    }

    @Test fun aFailedDecoderGivesNullSoTheRecordingIsRedone() {
        val d = FakeDecoder(chunk = 8960, failAt = 1)
        val f = feedOf(d)
        f.talk(2000)
        assertNull(runBlocking { f.finish() })
        assertTrue(f.error?.message == "decoder blew up")
        assertTrue(d.closed)
        assertFalse(f.busy)
    }

    @Test fun cancelFreesTheDecoderAndIgnoresLaterReads() {
        val d = FakeDecoder(chunk = 8960)
        val f = feedOf(d)
        f.talk(1200)
        assertTrue(f.busy)
        f.cancel()
        f.talk(1200)
        runBlocking { kotlinx.coroutines.withContext(speech) {} }
        runBlocking { kotlinx.coroutines.withContext(speech) {} }
        assertTrue(d.closed)
        assertFalse(f.busy)
        assertEquals(2, d.accepted.size)
        assertNull(runBlocking { f.finish() })
    }

    @Test fun shortDictationUnderOneHopStillTranscribes() {
        val d = FakeDecoder(chunk = 8960)
        val f = feedOf(d)
        f.talk(300)
        val r = runBlocking { f.finish() }!!
        assertEquals(listOf(4800), d.accepted)
        assertEquals("w0", r.text)
        assertEquals(1, r.stats["hops"])
    }

    @Test fun pncCheckIsAYesNo() {
        assertTrue(StreamFeed.hasPnc("Hello there."))
        assertFalse(StreamFeed.hasPnc("hello there"))
        assertEquals(5L, StreamFeed.p50(longArrayOf(9, 1, 5)))
        assertEquals(0L, StreamFeed.p50(LongArray(0)))
    }

    @Test fun oneHundredSixtyMsHops() {
        val d = FakeDecoder(chunk = 2560)
        val f = feedOf(d, hopMs = 160)
        f.talk(1000) // 6 hops of 160 ms + 40 ms
        val r = runBlocking { f.finish() }!!
        assertEquals(List(6) { 2560 } + 640, d.accepted)
        assertEquals(7, r.stats["hops"])
    }

    @Test fun eagerOpenInvokesOpenBeforeAnyFeedAndRecordsOpenMs() {
        val d = FakeDecoder(chunk = 5120)
        val opened = CountDownLatch(1)
        var openCalls = 0
        val now = java.util.concurrent.atomic.AtomicLong(100L)
        val f = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = {
                openCalls++
                now.addAndGet(25L)
                opened.countDown()
                d
            },
            hopMs = 320,
            clock = { now.get() },
            eagerOpen = true,
        )
        assertTrue("open() should run eagerly before any feed()", opened.await(5, TimeUnit.SECONDS))
        runBlocking { kotlinx.coroutines.withContext(speech) {} }
        assertEquals(1, openCalls)
        assertEquals(0, d.accepted.size)

        f.talk(600) // 1 full 320 ms hop (5120) + 280 ms tail (4480)
        val r = runBlocking { f.finish() }!!
        assertEquals(1, openCalls)
        assertEquals(25L, r.stats["open_ms"])
        assertEquals(listOf(5120, 4480), d.accepted)
        assertTrue(d.closed)
        assertFalse(f.busy)
    }

    @Test fun cancelAfterEagerOpenWithZeroHopsClosesDecoder() {
        val d = FakeDecoder(chunk = 5120)
        val opened = CountDownLatch(1)
        val f = StreamFeed(
            scope = scope,
            dispatcher = speech,
            open = { opened.countDown(); d },
            hopMs = 320,
            eagerOpen = true,
        )
        assertTrue(opened.await(5, TimeUnit.SECONDS))
        runBlocking { kotlinx.coroutines.withContext(speech) {} }
        assertTrue(f.busy)
        assertFalse(d.closed)

        f.cancel()
        runBlocking { kotlinx.coroutines.withContext(speech) {} }
        runBlocking { kotlinx.coroutines.withContext(speech) {} }

        assertTrue(d.closed)
        assertFalse(f.busy)
        assertEquals(0, d.accepted.size)
        assertEquals(0, d.finished)
        assertNull(runBlocking { f.finish() })
    }
}
