package dev.offlineflow.recordings

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.zip.ZipInputStream

class RecordingStoreTest {
    private fun tmp(): File = Files.createTempDirectory("rec").toFile()
    private val second = FloatArray(16_000) { (it % 100) / 200f - 0.25f }

    @Test fun savesWavAndTextAndReadsThemBack() {
        val s = RecordingStore(tmp())
        val c = s.save(second, "hey cash agra", "Hey Kushagra.", mapOf("surface" to "keyboard", "timing" to mapOf("total_ms" to 812L)), nowMs = 1000)
        val wav = s.wav(c.id)
        assertEquals(44 + 16_000 * 2, wav.length().toInt())
        assertEquals("RIFF", String(wav.readBytes().copyOfRange(0, 4)))
        val back = s.list().single()
        assertEquals("hey cash agra", back.raw)
        assertEquals("Hey Kushagra.", back.typed)
        assertEquals(1000L, back.audioMs)
        assertNull(back.gold)
        @Suppress("UNCHECKED_CAST")
        assertEquals(812L, (back.meta["timing"] as Map<String, Any?>)["total_ms"])
    }

    @Test fun goldIsSavedAndEmptyClearsIt() {
        val s = RecordingStore(tmp())
        val c = s.save(second, "a", "A.", emptyMap(), nowMs = 1)
        assertTrue(s.setGold(c.id, "  Hey, Kushagra \"quoted\"\nnew line "))
        assertEquals("Hey, Kushagra \"quoted\"\nnew line", s.list().single().gold)
        assertEquals(1, s.labeledCount())
        s.setGold(c.id, "  ")
        assertEquals(0, s.labeledCount())
        assertFalse(s.setGold("missing", "x"))
    }

    @Test fun ringDropsOldestUnlabeledFirst() {
        val s = RecordingStore(tmp(), max = 3)
        val first = s.save(second, "1", "1", emptyMap(), nowMs = 1)
        s.setGold(first.id, "one")
        s.save(second, "2", "2", emptyMap(), nowMs = 2)
        s.save(second, "3", "3", emptyMap(), nowMs = 3)
        s.save(second, "4", "4", emptyMap(), nowMs = 4)
        // Over by one: "2" (oldest unlabeled) goes, the labeled "1" stays.
        assertEquals(listOf("4", "3", "1"), s.list().map { it.raw })
        assertFalse(s.wav("2").exists())
    }

    @Test fun ringDropsOldestLabeledWhenAllAreLabeled() {
        val s = RecordingStore(tmp(), max = 2)
        for (i in 1..2) s.setGold(s.save(second, "$i", "$i", emptyMap(), nowMs = i.toLong()).id, "g$i")
        val third = s.save(second, "3", "3", emptyMap(), nowMs = 3)
        assertEquals(listOf("3", "2"), s.list().map { it.raw })
        assertNull(s.list().first { it.id == third.id }.gold)
    }

    @Test fun exportHasLabeledClipsAndAManifestLineEach() {
        val s = RecordingStore(tmp())
        val a = s.save(second, "raw a", "Typed a.", mapOf("surface" to "floating mic"), nowMs = 10)
        s.save(second, "raw b", "Typed b.", emptyMap(), nowMs = 20)
        s.setGold(a.id, "What I said")
        val bytes = ByteArrayOutputStream().also { assertEquals(1, s.exportLabeled(it)) }.toByteArray()
        val entries = LinkedHashMap<String, ByteArray>()
        ZipInputStream(bytes.inputStream()).use { z -> while (true) { val e = z.nextEntry ?: break; entries[e.name] = z.readBytes() } }
        assertTrue("clips/${a.id}.wav" in entries)
        val lines = String(entries.getValue("manifest.jsonl")).trim().lines()
        assertEquals(1, lines.size)
        @Suppress("UNCHECKED_CAST")
        val m = MiniJson.parse(lines[0]) as Map<String, Any?>
        assertEquals("What I said", m["gold"])
        assertEquals("raw a", m["raw_asr"])
        assertEquals("clips/${a.id}.wav", m["audio"])
    }

    @Test fun deleteAndDeleteAll() {
        val s = RecordingStore(tmp())
        val a = s.save(second, "a", "a", emptyMap(), nowMs = 1)
        s.save(second, "b", "b", emptyMap(), nowMs = 2)
        s.delete(a.id)
        assertEquals(1, s.count())
        s.deleteAll()
        assertEquals(0, s.count())
    }

    @Test fun jsonRoundTrips() {
        val v = linkedMapOf("s" to "a\"b\\c\n\u0001é", "n" to 3L, "d" to 1.5, "b" to true, "z" to null, "l" to listOf(1L, "x"))
        assertEquals(v, MiniJson.parse(MiniJson.write(v)))
    }
}
