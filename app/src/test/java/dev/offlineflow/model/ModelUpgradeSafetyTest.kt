package dev.offlineflow.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files

/** The working model must survive an interrupted upgrade: the old version is kept until the new one is verified. */
class ModelUpgradeSafetyTest {
    private val m = ModelManager.Model.LFM3_AUDIO_2B
    private val asset = m.assets[0]

    @Test fun supersededNamesAreNewestFirst() {
        assertEquals(
            listOf("hearsay-lfm3-audio-2b-cleanup-v1-Q4_0.gguf", "LFM3-Audio-2B-Q4_0.gguf"),
            ModelManager.supersededNames(m),
        )
        assertTrue(ModelManager.supersededNames(ModelManager.Model.PARAKEET_V2).isEmpty())
    }

    @Test fun keepsOldVersionWhileNewIsMissingOrPartial() {
        val tmp = Files.createTempDirectory("upgrade-safety").toFile()
        try {
            val current = File(tmp, asset.name)
            val v1 = File(tmp, "hearsay-lfm3-audio-2b-cleanup-v1-Q4_0.gguf").apply { writeText("old") }
            // New version not started: load the kept v1.
            assertEquals(v1, ModelManager.pickUsable(asset, current, listOf(v1)))
            // Interrupted download (only a .part, or a wrong-size file): still v1.
            File(current.path + ".part").writeText("half")
            assertEquals(v1, ModelManager.pickUsable(asset, current, listOf(v1)))
            RandomAccessFile(current, "rw").use { it.setLength(1024L) }
            assertEquals(v1, ModelManager.pickUsable(asset, current, listOf(v1)))
            // New version complete: switch to it.
            RandomAccessFile(current, "rw").use { it.setLength(asset.bytes) }
            assertEquals(current, ModelManager.pickUsable(asset, current, listOf(v1)))
        } finally { tmp.deleteRecursively() }
    }

    @Test fun noOldVersionMeansCurrentPath() {
        val tmp = Files.createTempDirectory("upgrade-safety").toFile()
        try {
            val current = File(tmp, asset.name)
            assertEquals(current, ModelManager.pickUsable(asset, current, emptyList()))
            assertEquals(current, ModelManager.pickUsable(asset, current, listOf(File(tmp, "gone.gguf"))))
        } finally { tmp.deleteRecursively() }
    }

    @Test fun upgradeNeedsRoomForBothVersions() {
        val gb = 1_000_000_000L
        assertTrue(ModelManager.hasRoomFor(0, 0))
        assertTrue(ModelManager.hasRoomFor(gb, gb + ModelManager.UPGRADE_MARGIN_BYTES))
        assertFalse(ModelManager.hasRoomFor(gb, gb + ModelManager.UPGRADE_MARGIN_BYTES - 1))
        assertFalse(ModelManager.hasRoomFor(gb, gb / 2))
    }
}
