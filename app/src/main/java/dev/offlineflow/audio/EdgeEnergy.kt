package dev.offlineflow.audio

import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Whether the mic press or release cut into speech (testing telemetry, counts only): the loudness of the first and
 * last 300 ms of the whole recording against the recording's own speech level. A recording that starts or ends
 * within [CLIP_DB] of its speech level was probably still being spoken over when the mic opened or closed.
 * Plain signal levels, no words involved.
 */
object EdgeEnergy {
    const val EDGE_MS = 300
    const val FRAME_MS = 20
    /** An edge this close (dB) to the speech level counts as speech at the edge. */
    const val CLIP_DB = 10.0

    data class Edges(val firstDb: Double, val lastDb: Double, val speechDb: Double, val clippedStart: Boolean, val clippedEnd: Boolean) {
        fun toMap(): Map<String, Any> = linkedMapOf(
            "first_300ms_dbfs" to round1(firstDb), "last_300ms_dbfs" to round1(lastDb), "speech_dbfs" to round1(speechDb),
            "clipped_start" to clippedStart, "clipped_end" to clippedEnd,
        )
    }

    /** Null for recordings shorter than two edges. [rate]: samples per second. */
    fun measure(x: FloatArray, rate: Int = 16_000): Edges? {
        val edge = rate * EDGE_MS / 1000
        if (x.size < edge * 2) return null
        val frame = rate * FRAME_MS / 1000
        val frames = (0 until x.size / frame).map { db(x, it * frame, frame) }.sorted()
        if (frames.isEmpty()) return null
        // Speech level: the 90th percentile frame, so a few clicks don't set it and pauses don't drag it down.
        val speech = frames[((frames.size - 1) * 0.9).toInt()]
        val first = db(x, 0, edge)
        val last = db(x, x.size - edge, edge)
        // A near-silent recording has nothing to clip.
        val audible = speech > -50.0
        return Edges(first, last, speech, audible && first >= speech - CLIP_DB, audible && last >= speech - CLIP_DB)
    }

    private fun db(x: FloatArray, from: Int, n: Int): Double {
        var s = 0.0
        for (i in from until from + n) s += x[i].toDouble() * x[i]
        return 20 * log10(max(sqrt(s / n), 1e-6))
    }

    private fun round1(v: Double) = Math.round(v * 10) / 10.0
}
