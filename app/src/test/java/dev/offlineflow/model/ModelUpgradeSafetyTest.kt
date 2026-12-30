package dev.offlineflow.model

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import java.security.MessageDigest

/** The working model must survive an interrupted upgrade: the old version is kept until the new one is verified. */
class ModelUpgradeSafetyTest {
    private val m = ModelManager.Model.LFM3_AUDIO_2B
    private val asset = m.assets[0]

    @Test fun supersededNamesAreNewestFirst() {
        assertEquals(
            listOf(
                "hearsay-lfm3-audio-2b-cleanup-v2-Q4_0.gguf",
                "hearsay-lfm3-audio-2b-cleanup-v1-Q4_0.gguf",
                "LFM3-Audio-2B-Q4_0.gguf",
            ),
            ModelManager.supersededNames(m),
        )
        assertTrue(ModelManager.supersededNames(ModelManager.Model.PARAKEET_V2).isEmpty())
    }

    @Test fun keepsOldVersionWhileNewIsMissingOrPartial() {
        val tmp = Files.createTempDirectory("upgrade-safety").toFile()
        try {
            val current = File(tmp, asset.name)
            val v2 = File(tmp, "hearsay-lfm3-audio-2b-cleanup-v2-Q4_0.gguf").apply { writeText("old") }
            // New version not started: load the kept v2.
            assertEquals(v2, ModelManager.pickUsable(asset, current, listOf(v2)))
            // Interrupted download (only a .part, or a wrong-size file): still v2.
            File(current.path + ".part").writeText("half")
            assertEquals(v2, ModelManager.pickUsable(asset, current, listOf(v2)))
            RandomAccessFile(current, "rw").use { it.setLength(1024L) }
            assertEquals(v2, ModelManager.pickUsable(asset, current, listOf(v2)))
        } finally { tmp.deleteRecursively() }
    }

    @Test fun sameSizeCorruptReplacementKeepsOldWorkingModel() {
        val tmp = Files.createTempDirectory("upgrade-sha").toFile()
        try {
            val (small, good) = smallAsset()
            val current = File(tmp, small.name).apply { writeBytes(ByteArray(good.size) { 0x5a }) }
            val old = File(tmp, "old.gguf").apply { writeText("working-model") }
            assertEquals(good.size.toLong(), current.length())
            assertTrue(small.complete(current))
            assertFalse(ModelManager.verified(small, current))
            assertEquals(old, ModelManager.pickUsable(small, current, listOf(old)))
            assertFalse(ModelManager.markerValid(small, current))
            // dropSuperseded uses the same verified() gate: the old file must still be here.
            assertFalse(ModelManager.verified(small, current))
            assertTrue(old.exists())
            assertEquals("working-model", old.readText())
            // Failed verification leaves the replacement retryable: delete it and a later good file can take over.
            current.delete()
            ModelManager.forgetVerified(current)
            current.writeBytes(good)
            assertTrue(ModelManager.verified(small, current))
            assertEquals(current, ModelManager.pickUsable(small, current, listOf(old)))
        } finally { tmp.deleteRecursively() }
    }

    @Test fun successfulVerifiedUpgradeTrustsReplacementAndAllowsDroppingOld() {
        val tmp = Files.createTempDirectory("upgrade-sha-ok").toFile()
        try {
            val (small, good) = smallAsset()
            val current = File(tmp, small.name).apply { writeBytes(good) }
            val old = File(tmp, "old.gguf").apply { writeText("working-model") }
            assertTrue(ModelManager.verified(small, current))
            assertTrue(ModelManager.markerValid(small, current))
            assertEquals(current, ModelManager.pickUsable(small, current, listOf(old)))
            // Same gate dropSuperseded uses: every current asset verified, then the old file may go.
            assertTrue(ModelManager.verified(small, current))
            assertTrue(old.delete())
            ModelManager.forgetVerified(old)
            assertFalse(old.exists())
            assertEquals(current, ModelManager.pickUsable(small, current, emptyList()))
        } finally { tmp.deleteRecursively() }
    }

    @Test fun existingVerifiedFileWithoutMarkerIsHashedOnceThenRemembered() {
        val tmp = Files.createTempDirectory("upgrade-legacy").toFile()
        try {
            val (small, good) = smallAsset()
            val current = File(tmp, small.name).apply { writeBytes(good) }
            assertFalse(ModelManager.markerValid(small, current))
            var hashes = 0
            val hasher: (File) -> String = { hashes++; ModelManager.sha256(it) }
            assertTrue(ModelManager.verified(small, current, hasher))
            assertEquals(1, hashes)
            assertTrue(ModelManager.markerValid(small, current))
            assertTrue(ModelManager.verified(small, current, hasher))
            assertEquals(1, hashes) // marker hit: no second hash
        } finally { tmp.deleteRecursively() }
    }

    @Test fun verifiedFileStillTrustedWhenMarkerCannotBeWritten() {
        val tmp = Files.createTempDirectory("upgrade-marker-fail").toFile()
        try {
            val (small, good) = smallAsset()
            val current = File(tmp, small.name).apply { writeBytes(good) }
            // Marker path occupied by a directory: writeText fails, but the hash still matches.
            assertTrue(ModelManager.verifyMarkerFile(current).mkdirs())
            assertTrue(ModelManager.verified(small, current))
            assertFalse(ModelManager.markerValid(small, current))
            assertEquals(current, ModelManager.pickUsable(small, current, emptyList()))
        } finally { tmp.deleteRecursively() }
    }

    @Test fun markerInvalidatesWhenTheFileChanges() {
        val tmp = Files.createTempDirectory("upgrade-marker").toFile()
        try {
            val (small, good) = smallAsset()
            val current = File(tmp, small.name).apply { writeBytes(good) }
            assertTrue(ModelManager.verified(small, current))
            assertTrue(ModelManager.markerValid(small, current))
            current.writeBytes(ByteArray(good.size) { 0x11 })
            assertFalse(ModelManager.markerValid(small, current))
            assertFalse(ModelManager.verified(small, current))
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

    private fun smallAsset(): Pair<ModelManager.Asset, ByteArray> {
        val good = "pinned-model-bytes".toByteArray()
        val sha = MessageDigest.getInstance("SHA-256").digest(good).joinToString("") { "%02x".format(it) }
        return ModelManager.Asset("model.gguf", "https://example.invalid/model.gguf", good.size.toLong(), sha) to good
    }
}
