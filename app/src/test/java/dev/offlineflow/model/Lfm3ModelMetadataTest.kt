package dev.offlineflow.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files

class Lfm3ModelMetadataTest {

    @Test fun lfm3AudioMetadataMatchesPinnedAssets() {
        val m = ModelManager.Model.LFM3_AUDIO_2B
        assertEquals(ModelManager.Kind.SPEECH, m.kind)
        assertEquals(ModelManager.Engine.LFM3_AUDIO, m.engine)
        assertEquals("lfm3-audio-2b", m.subdir)
        assertTrue(m.singlePassCleanup)
        assertEquals(
            "LFM3-Audio 2B Hearsay Cleanup v2 (Liquid AI, LFM Open License) · single-model speech + cleanup",
            m.label,
        )
        assertTrue(m.label.contains("LFM Open License"))
        assertTrue(m.blurb.contains("LFM Open License v1.0"))

        assertEquals(2, m.assets.size)

        val backbone = m.assets[0]
        assertEquals("hearsay-lfm3-audio-2b-cleanup-v2-Q4_0.gguf", backbone.name)
        assertEquals(
            "https://github.com/kushagrakshatri/hearsay/releases/download/model-hearsay-lfm3-audio-2b-cleanup-v2/hearsay-lfm3-audio-2b-cleanup-v2-Q4_0.gguf",
            backbone.url,
        )
        assertEquals(1_049_618_816L, backbone.bytes)
        assertEquals("9bc29d00bcd6050f2d6a51a0501b23032bf2f756c0fa1366a946caa3fb18c8b5", backbone.sha256)

        val mmproj = m.assets[1]
        assertEquals("mmproj-LFM3-Audio-2B-Q4_K_M.gguf", mmproj.name)
        assertEquals(
            "https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main/mmproj-LFM3-Audio-2B-Q4_K_M.gguf",
            mmproj.url,
        )
        assertEquals(172_418_048L, mmproj.bytes)
        assertEquals("1a3a895160aad17c1f52117a6ee4cea8e68988651ea5a33c5b990539e8eae81d", mmproj.sha256)

        val hex64 = Regex("^[0-9a-f]{64}$")
        assertTrue(m.assets.all { hex64.matches(it.sha256) })
    }

    @Test fun existingSpeechModelsRemainUnchanged() {
        assertFalse(ModelManager.Model.PARAKEET_V2.singlePassCleanup)
        assertFalse(ModelManager.Model.WHISPER_BASE_EN.singlePassCleanup)
    }

    @Test fun multiAssetReadinessRequiresBothCompleteFiles() {
        val m = ModelManager.Model.LFM3_AUDIO_2B
        val tmp = Files.createTempDirectory("lfm3-meta-test").toFile()
        try {
            val f0 = File(tmp, m.assets[0].name)
            val f1 = File(tmp, m.assets[1].name)

            assertFalse(m.assets.all { it.complete(File(tmp, it.name)) })

            // Only backbone present with exact size: still not ready without mmproj.
            RandomAccessFile(f0, "rw").use { it.setLength(m.assets[0].bytes) }
            assertTrue(m.assets[0].complete(f0))
            assertFalse(m.assets.all { it.complete(File(tmp, it.name)) })

            // Wrong-size mmproj: still not ready.
            RandomAccessFile(f1, "rw").use { it.setLength(1024L) }
            assertFalse(m.assets[1].complete(f1))
            assertFalse(m.assets.all { it.complete(File(tmp, it.name)) })

            // Both exact sizes: ready.
            RandomAccessFile(f1, "rw").use { it.setLength(m.assets[1].bytes) }
            assertTrue(m.assets.all { it.complete(File(tmp, it.name)) })
        } finally {
            tmp.deleteRecursively()
        }
    }
}
