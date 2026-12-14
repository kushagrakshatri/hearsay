package dev.offlineflow.recordings

import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Opt-in on-device recordings for real ground truth (Settings → Recordings, off by default; never uploaded, never in
 * telemetry). Each dictation keeps `<id>.wav` (16 kHz 16-bit mono, the whole recording from mic press to release) and
 * `<id>.json` (what speech heard, what Hearsay typed, the user's "what I actually said" once saved, models and timing).
 *
 * A ring of the newest [max] dictations: when a new one goes over, the oldest unlabeled clip goes first, so labels the
 * user typed survive; only when every older clip is labeled does the oldest labeled one go. The new clip always stays.
 *
 * Plain JVM code (files only), so its rules are unit-tested; the Android parts are in [Recordings].
 */
class RecordingStore(val dir: File, val max: Int = MAX) {
    /** One kept dictation. [gold] is the user's "what I actually said", null until they save one. */
    data class Clip(
        val id: String,
        val createdMs: Long,
        val audioMs: Long,
        val raw: String,
        val typed: String,
        val gold: String?,
        val meta: Map<String, Any?>,
    ) {
        val labeled: Boolean get() = gold != null
    }

    fun wav(id: String) = File(dir, "$id.wav")
    private fun json(id: String) = File(dir, "$id.json")

    /** Saves one dictation, then trims the ring. [audio]: 16 kHz float PCM in [-1, 1]. */
    @Synchronized
    fun save(audio: FloatArray, raw: String, typed: String, meta: Map<String, Any?>, nowMs: Long = System.currentTimeMillis()): Clip {
        dir.mkdirs()
        var id = nowMs.toString()
        var n = 1
        while (json(id).exists()) id = "$nowMs-${n++}"
        writeWav(wav(id), audio)
        val clip = Clip(id, nowMs, audio.size * 1000L / SAMPLE_RATE, raw, typed, null, meta)
        writeJson(clip)
        prune(keep = id)
        return clip
    }

    /** Every kept clip, newest first. Clips whose files are broken are skipped. */
    @Synchronized
    fun list(): List<Clip> = (dir.listFiles { f -> f.name.endsWith(".json") } ?: emptyArray())
        .mapNotNull { f -> runCatching { read(f) }.getOrNull()?.takeIf { wav(it.id).exists() } }
        .sortedWith(compareByDescending<Clip> { it.createdMs }.thenByDescending { it.id })

    fun count(): Int = list().size
    fun labeledCount(): Int = list().count { it.labeled }

    /** Saves [text] as what the user actually said for clip [id] (trimmed; empty clears the label). False if it is gone. */
    @Synchronized
    fun setGold(id: String, text: String): Boolean {
        val f = json(id)
        if (!f.exists()) return false
        val c = read(f)
        writeJson(c.copy(gold = text.trim().ifEmpty { null }))
        return true
    }

    @Synchronized
    fun delete(id: String) { wav(id).delete(); json(id).delete() }

    @Synchronized
    fun deleteAll() { dir.listFiles()?.forEach { if (it.name.endsWith(".wav") || it.name.endsWith(".json")) it.delete() } }

    /**
     * Writes the labeled clips to [out]: `clips/<id>.wav` plus `manifest.jsonl`, one line per clip (oldest first).
     * Returns how many went in.
     */
    @Synchronized
    fun exportLabeled(out: OutputStream): Int {
        val clips = list().filter { it.labeled }.reversed()
        ZipOutputStream(out).use { zip ->
            val manifest = StringBuilder()
            for (c in clips) {
                val name = "clips/${c.id}.wav"
                zip.putNextEntry(ZipEntry(name))
                wav(c.id).inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
                manifest.append(MiniJson.write(manifestLine(c, name))).append('\n')
            }
            zip.putNextEntry(ZipEntry("manifest.jsonl"))
            zip.write(manifest.toString().toByteArray(Charsets.UTF_8))
            zip.closeEntry()
            zip.putNextEntry(ZipEntry("README.txt"))
            zip.write(README.toByteArray(Charsets.UTF_8))
            zip.closeEntry()
        }
        return clips.size
    }

    private fun manifestLine(c: Clip, audio: String) = linkedMapOf(
        "id" to c.id, "audio" to audio, "sample_rate" to SAMPLE_RATE, "audio_ms" to c.audioMs, "created_ms" to c.createdMs,
        "gold" to c.gold, "raw_asr" to c.raw, "typed" to c.typed, "meta" to c.meta,
    )

    /** Trims to [max]; never the clip just saved ([keep]). */
    private fun prune(keep: String) {
        val all = list()
        if (all.size <= max) return
        val oldestFirst = all.reversed().filter { it.id != keep }
        val drop = ArrayList<Clip>()
        var over = all.size - max
        for (c in oldestFirst) { if (over == 0) break; if (!c.labeled) { drop += c; over-- } }
        for (c in oldestFirst) { if (over == 0) break; if (c.labeled) { drop += c; over-- } }
        drop.forEach { delete(it.id) }
    }

    private fun writeJson(c: Clip) {
        val tmp = File(dir, "${c.id}.json.tmp")
        tmp.writeText(MiniJson.write(linkedMapOf(
            "v" to 1, "id" to c.id, "created_ms" to c.createdMs, "audio_ms" to c.audioMs,
            "raw_asr" to c.raw, "typed" to c.typed, "gold" to c.gold, "meta" to c.meta,
        )), Charsets.UTF_8)
        if (!tmp.renameTo(json(c.id))) { json(c.id).delete(); tmp.renameTo(json(c.id)) }
    }

    @Suppress("UNCHECKED_CAST")
    private fun read(f: File): Clip {
        val m = MiniJson.parse(f.readText(Charsets.UTF_8)) as Map<String, Any?>
        return Clip(
            id = m["id"] as String,
            createdMs = (m["created_ms"] as Number).toLong(),
            audioMs = (m["audio_ms"] as? Number)?.toLong() ?: 0L,
            raw = m["raw_asr"] as? String ?: "",
            typed = m["typed"] as? String ?: "",
            gold = m["gold"] as? String,
            meta = m["meta"] as? Map<String, Any?> ?: emptyMap(),
        )
    }

    companion object {
        const val MAX = 100
        const val SAMPLE_RATE = 16_000

        /** 16-bit PCM WAV, mono, 16 kHz. */
        fun writeWav(f: File, audio: FloatArray) {
            val data = ByteBuffer.allocate(audio.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            for (v in audio) data.putShort((v.coerceIn(-1f, 1f) * 32767f).toInt().toShort())
            val h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            h.put("RIFF".toByteArray()).putInt(36 + audio.size * 2).put("WAVE".toByteArray())
            h.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(SAMPLE_RATE).putInt(SAMPLE_RATE * 2)
                .putShort(2).putShort(16)
            h.put("data".toByteArray()).putInt(audio.size * 2)
            val tmp = File(f.path + ".tmp")
            FileOutputStream(tmp).use { it.write(h.array()); it.write(data.array()) }
            if (!tmp.renameTo(f)) { f.delete(); tmp.renameTo(f) }
        }

        private const val README = "Hearsay labeled recordings.\n" +
            "clips/<id>.wav: 16 kHz 16-bit mono, the whole recording from mic press to release.\n" +
            "manifest.jsonl: one JSON object per clip: gold (what the speaker actually said, typed by them), raw_asr (what " +
            "speech recognition heard), typed (what Hearsay typed), meta (models, engines, timing in ms).\n"
    }
}
