package dev.offlineflow.recordings

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class DriveSyncTest {
    private fun tmp(): File = Files.createTempDirectory("drive").toFile()
    private val audio = FloatArray(1600) { 0.1f }
    private val meta = linkedMapOf<String, Any?>(
        "surface" to "keyboard", "app" to "com.example.chat", "style" to "casual", "build" to 103L, "version" to "0.1.0-build.103",
        "speech_model" to "PARAKEET", "speech_engine" to "native", "cleanup_model" to "Hearsay Clean", "cleanup_backend" to "cpu",
        "cloud_cleanup" to false, "timing" to linkedMapOf("total_ms" to 640L, "speech_ms" to 210L),
    )

    /** An in-memory Drive: files by id, with optional failures and a hook that runs while a WAV streams. */
    private class FakeDrive : DriveApi {
        val files = LinkedHashMap<String, Pair<String, ByteArray>>() // id -> (name, content)
        val folders = LinkedHashMap<String, String>()
        var calls = 0
        var failNext: DriveException? = null
        var whileStreaming: () -> Unit = {}
        private var n = 0
        private fun maybeFail() { calls++; failNext?.let { failNext = null; throw it } }

        override fun ensureFolder(name: String, knownId: String?): String {
            maybeFail()
            if (knownId != null && folders.containsKey(knownId)) return knownId
            folders.entries.firstOrNull { it.value == name }?.let { return it.key }
            return "folder${++n}".also { folders[it] = name }
        }
        override fun createFile(folderId: String, name: String, mime: String, file: File, stop: () -> Boolean): String {
            maybeFail()
            whileStreaming()
            if (stop()) throw DriveSync.MicOpened()
            return "f${++n}".also { files[it] = name to file.readBytes() }
        }
        override fun createBytes(folderId: String, name: String, mime: String, bytes: ByteArray): String {
            maybeFail()
            return "f${++n}".also { files[it] = name to bytes }
        }
        override fun updateBytes(fileId: String, mime: String, bytes: ByteArray) {
            maybeFail()
            val f = files[fileId] ?: throw DriveException.of(404)
            files[fileId] = f.first to bytes
        }
        fun named(name: String) = files.values.filter { it.first == name }
        @Suppress("UNCHECKED_CAST")
        fun json(name: String) = MiniJson.parse(named(name).single().second.toString(Charsets.UTF_8)) as Map<String, Any?>
    }

    private fun run(store: RecordingStore, state: DriveState, api: DriveApi, mic: () -> Boolean = { false }) =
        DriveSync.run(store, state, api, mic) { 5_000L }

    @Test fun uploadsWavThenJsonPerClipAndRemembersIt() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        val a = store.save(audio, "hey cash agra", "Hey Kushagra.", meta, nowMs = 1)
        val b = store.save(audio, "second", "Second.", meta, nowMs = 2)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        assertEquals(DriveSync.Outcome.Done(4), run(store, state, drive))
        assertEquals(listOf("${a.id}.wav", "${a.id}.json", "${b.id}.wav", "${b.id}.json"), drive.files.values.map { it.first })
        assertEquals(store.wav(a.id).readBytes().toList(), drive.named("${a.id}.wav").single().second.toList())
        assertEquals(2, DriveSync.backedUp(store.list(), state))
        assertEquals(5_000L, state.lastSyncMs)
        // Saved state survives a reload, and a second run has nothing to do.
        val again = DriveState(File(dir, "drive.json"))
        assertEquals("folder1", again.folderId)
        assertEquals(DriveSync.Outcome.Done(0), run(store, again, drive))
        assertEquals(4, drive.files.size)
    }

    @Test fun clipJsonCarriesTextLabelTimingModelsAndBuild() {
        val store = RecordingStore(tmp())
        val c = store.save(audio, "raw words", "Typed words.", meta, nowMs = 7)
        val j = DriveSync.clipJson(c)
        assertEquals("raw words", j["raw_asr"]); assertEquals("Typed words.", j["typed"])
        assertNull(j["label"]); assertEquals(false, j["labeled"])
        assertEquals("${c.id}.wav", j["audio"]); assertEquals(16_000, j["sample_rate"])
        @Suppress("UNCHECKED_CAST") val models = j["models"] as Map<String, Any?>
        assertEquals("PARAKEET", models["speech_model"]); assertEquals("Hearsay Clean", models["cleanup_model"])
        @Suppress("UNCHECKED_CAST") val build = j["app_build"] as Map<String, Any?>
        assertEquals(103L, build["build"])
        @Suppress("UNCHECKED_CAST") assertEquals(640L, (j["timing"] as Map<String, Any?>)["total_ms"])
        // Round-trips as JSON.
        @Suppress("UNCHECKED_CAST")
        val back = MiniJson.parse(DriveSync.clipJsonBytes(c).toString(Charsets.UTF_8)) as Map<String, Any?>
        assertEquals("Typed words.", back["typed"])
    }

    @Test fun aLabelLaterUpdatesOnlyThatClipsJson() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        val a = store.save(audio, "a", "A.", meta, nowMs = 1)
        val b = store.save(audio, "b", "B.", meta, nowMs = 2)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        run(store, state, drive)
        store.setGold(a.id, "What I said")
        assertEquals(1, DriveSync.backedUp(store.list(), state))
        val plan = DriveSync.plan(store.list(), state)
        assertEquals(1, plan.size)
        assertTrue(plan.single() is DriveSync.Step.UpdateJson)
        assertEquals(DriveSync.Outcome.Done(1), run(store, state, drive))
        assertEquals("What I said", drive.json("${a.id}.json")["label"])
        assertEquals(true, drive.json("${a.id}.json")["labeled"])
        assertEquals(false, drive.json("${b.id}.json")["labeled"])
        assertEquals(4, drive.files.size) // updated in place, nothing new
    }

    @Test fun jsonDeletedInDriveIsPutBack() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        val a = store.save(audio, "a", "A.", meta, nowMs = 1)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        run(store, state, drive)
        drive.files.remove(state.entries[a.id]!!.jsonId)
        store.setGold(a.id, "fixed")
        assertEquals(DriveSync.Outcome.Done(1), run(store, state, drive))
        assertEquals("fixed", drive.json("${a.id}.json")["label"])
    }

    @Test fun deletingOnThePhoneLeavesDriveAlone() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        val a = store.save(audio, "a", "A.", meta, nowMs = 1)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        run(store, state, drive)
        store.delete(a.id)
        assertEquals(DriveSync.Outcome.Done(0), run(store, state, drive))
        assertEquals(2, drive.files.size)
        assertFalse(state.entries.containsKey(a.id))
    }

    @Test fun micActiveDefersBeforeAndDuringAnUpload() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        store.save(audio, "a", "A.", meta, nowMs = 1)
        store.save(audio, "b", "B.", meta, nowMs = 2)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        // Mic already open: no Drive call at all.
        assertEquals(DriveSync.Outcome.Deferred(0), run(store, state, drive) { true })
        assertEquals(0, drive.calls)
        // Mic opens while the second WAV streams: the first clip stays done, the second is redone later.
        var mic = false
        var wavs = 0
        drive.whileStreaming = { if (++wavs == 2) mic = true }
        assertEquals(DriveSync.Outcome.Deferred(2), run(store, state, drive) { mic })
        assertEquals(1, DriveSync.backedUp(store.list(), state))
        mic = false; drive.whileStreaming = {}
        assertEquals(DriveSync.Outcome.Done(2), run(store, state, drive))
        assertEquals(2, DriveSync.backedUp(store.list(), state))
        assertEquals(4, drive.files.size)
    }

    @Test fun errorsAreSavedInPlainWordsAndClearedOnSuccess() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        store.save(audio, "secret words", "Secret words.", meta, nowMs = 1)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        drive.failNext = DriveException.of(503)
        val failed = run(store, state, drive) as DriveSync.Outcome.Failed
        assertTrue(failed.retry)
        assertEquals("Google Drive is having trouble. It will try again.", state.lastError)
        assertFalse(state.lastError!!.contains("ecret"))
        assertTrue(state.statusLine(0, 1) { "now" }.contains("trouble"))
        drive.failNext = DriveException.of(401)
        val expired = run(store, state, drive) as DriveSync.Outcome.Failed
        assertFalse(expired.retry); assertTrue(expired.needsSignIn)
        assertEquals(DriveSync.Outcome.Done(2), run(store, state, drive))
        assertNull(state.lastError)
        assertEquals("1 backed up \u00b7 last sync now", state.statusLine(1, 1) { "now" })
        assertEquals("1 backed up \u00b7 last sync now \u00b7 2 waiting", state.statusLine(1, 3) { "now" })
    }

    @Test fun quotaAndNetworkErrorsAreRetried() {
        assertTrue(DriveException.of(403, "storageQuotaExceeded").retryable)
        assertTrue(DriveException.of(403, "storageQuotaExceeded").plain.contains("full"))
        assertTrue(DriveException.of(429).retryable)
        assertFalse(DriveException.of(403, "insufficientPermissions").retryable)
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        store.save(audio, "a", "A.", meta, nowMs = 1)
        val state = DriveState(File(dir, "drive.json"))
        val offline = object : DriveApi {
            override fun ensureFolder(name: String, knownId: String?): String = throw java.net.UnknownHostException("www.googleapis.com")
            override fun createFile(folderId: String, name: String, mime: String, file: File, stop: () -> Boolean): String = error("unused")
            override fun createBytes(folderId: String, name: String, mime: String, bytes: ByteArray): String = error("unused")
            override fun updateBytes(fileId: String, mime: String, bytes: ByteArray): Unit = error("unused")
        }
        assertTrue((run(store, state, offline) as DriveSync.Outcome.Failed).retry)
    }

    @Test fun aNewFolderMeansEverythingGoesUpAgain() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        store.save(audio, "a", "A.", meta, nowMs = 1)
        val state = DriveState(File(dir, "drive.json"))
        val drive = FakeDrive()
        run(store, state, drive)
        drive.folders.clear() // the user deleted the folder in Drive
        drive.files.clear()
        assertEquals(DriveSync.Outcome.Done(2), run(store, state, drive))
        assertEquals(2, drive.files.size)
        assertTrue(state.folderId != "folder1")
    }

    @Test fun stateFileIsNotARecording() {
        val dir = tmp()
        val store = RecordingStore(File(dir, "rec"))
        store.save(audio, "a", "A.", meta, nowMs = 1)
        val state = DriveState(File(dir, "drive.json"))
        run(store, state, FakeDrive())
        assertEquals(1, store.list().size)
        state.clear()
        assertFalse(File(dir, "drive.json").exists())
        assertNull(DriveState(File(dir, "drive.json")).folderId)
    }
}
