package dev.offlineflow.recordings

import java.io.File
import java.security.MessageDigest

/**
 * Back up to my Google Drive (testing builds, Settings → Recordings, off by default): the plain-JVM half, so its rules
 * are unit-tested. Works out what still has to go up (each kept clip's WAV, then its JSON; the JSON again whenever its
 * label changes), does it through a [DriveApi], and keeps what went up in a [DriveState] file. The Android half (Google
 * sign-in, the HTTP client, the WorkManager job) is in src/telemetry's DriveBackend and is compiled out with -PnoTelemetry.
 *
 * Deleting a clip on the phone leaves its copy in Drive; clips are only ever added or their JSON updated.
 */
object DriveSync {
    const val FOLDER = "Hearsay recordings"
    const val WAV_MIME = "audio/wav"
    const val JSON_MIME = "application/json"

    /** The per-clip JSON stored next to `<id>.wav` in Drive. Only the clip's own data, so it changes only when the clip does. */
    fun clipJson(c: RecordingStore.Clip): Map<String, Any?> {
        val m = c.meta
        return linkedMapOf(
            "v" to 1,
            "id" to c.id,
            "audio" to "${c.id}.wav",
            "sample_rate" to RecordingStore.SAMPLE_RATE,
            "audio_ms" to c.audioMs,
            "created_ms" to c.createdMs,
            "raw_asr" to c.raw,
            "typed" to c.typed,
            "label" to c.gold,
            "labeled" to c.labeled,
            "timing" to m["timing"],
            "edges" to m["edges"],
            "models" to linkedMapOf(
                "speech_model" to m["speech_model"], "speech_engine" to m["speech_engine"], "speech_setup" to m["speech_setup"],
                "cleanup_model" to m["cleanup_model"], "cleanup_backend" to m["cleanup_backend"], "cloud_cleanup" to m["cloud_cleanup"],
            ),
            "app_build" to linkedMapOf("build" to m["build"], "version" to m["version"]),
            "context" to linkedMapOf("surface" to m["surface"], "app" to m["app"], "style" to m["style"]),
        )
    }

    fun clipJsonBytes(c: RecordingStore.Clip): ByteArray = MiniJson.write(clipJson(c)).toByteArray(Charsets.UTF_8)

    fun sha256(b: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

    /** One step still to do for a clip. */
    sealed class Step(val clipId: String) {
        class UploadWav(clipId: String) : Step(clipId)
        class CreateJson(clipId: String) : Step(clipId)
        class UpdateJson(clipId: String, val fileId: String) : Step(clipId)
    }

    /** What's left to back up, oldest clip first; a clip's WAV always before its JSON. */
    fun plan(clips: List<RecordingStore.Clip>, state: DriveState): List<Step> {
        val out = ArrayList<Step>()
        for (c in clips.sortedWith(compareBy<RecordingStore.Clip> { it.createdMs }.thenBy { it.id })) {
            val e = state.entries[c.id]
            if (e?.wavId == null) { out += Step.UploadWav(c.id); out += Step.CreateJson(c.id); continue }
            val jsonId = e.jsonId
            when {
                jsonId == null -> out += Step.CreateJson(c.id)
                e.jsonHash != sha256(clipJsonBytes(c)) -> out += Step.UpdateJson(c.id, jsonId)
            }
        }
        return out
    }

    /** How many kept clips are fully backed up (WAV and current JSON). */
    fun backedUp(clips: List<RecordingStore.Clip>, state: DriveState): Int = clips.count { c ->
        val e = state.entries[c.id]
        e?.wavId != null && e.jsonId != null && e.jsonHash == sha256(clipJsonBytes(c))
    }

    sealed class Outcome {
        /** Everything is up to date; [uploaded] steps done this run. */
        data class Done(val uploaded: Int) : Outcome()
        /** The mic opened (a dictation started): stopped early, try again later. */
        data class Deferred(val uploaded: Int) : Outcome()
        /** Failed; [retry] = worth trying again later (network, server), false = the user has to act (sign in again). */
        data class Failed(val message: String, val retry: Boolean, val needsSignIn: Boolean = false) : Outcome()
    }

    /**
     * Runs the plan once. [micActive] is checked before every request and while a file streams, so a dictation that starts
     * mid-upload stops it. State is saved after every finished step, so a stop or a crash loses at most one step.
     */
    fun run(store: RecordingStore, state: DriveState, api: DriveApi, micActive: () -> Boolean, nowMs: () -> Long): Outcome {
        var done = 0
        try {
            if (micActive()) return Outcome.Deferred(0)
            val clips = store.list()
            val folder = api.ensureFolder(FOLDER, state.folderId)
            if (folder != state.folderId) {
                // A new folder (first run, or the old one was deleted or trashed): everything goes up again into it.
                state.folderId = folder
                state.entries.clear()
            }
            // Clips deleted on the phone: forget them here (their Drive copies stay).
            state.entries.keys.retainAll(clips.map { it.id }.toSet())
            state.save()
            val byId = clips.associateBy { it.id }
            for (step in plan(clips, state)) {
                if (micActive()) { state.save(); return Outcome.Deferred(done) }
                val c = byId[step.clipId] ?: continue
                val e = state.entries.getOrPut(c.id) { DriveState.Entry() }
                when (step) {
                    is Step.UploadWav -> {
                        val wav = store.wav(c.id)
                        if (!wav.exists()) continue
                        e.wavId = api.createFile(folder, "${c.id}.wav", WAV_MIME, wav, micActive)
                    }
                    is Step.CreateJson -> {
                        val bytes = clipJsonBytes(c)
                        e.jsonId = api.createBytes(folder, "${c.id}.json", JSON_MIME, bytes)
                        e.jsonHash = sha256(bytes)
                    }
                    is Step.UpdateJson -> {
                        val bytes = clipJsonBytes(c)
                        try {
                            api.updateBytes(step.fileId, JSON_MIME, bytes)
                        } catch (x: DriveException) {
                            if (x.code != 404) throw x
                            // The user deleted that JSON in Drive: put a new one up.
                            e.jsonId = api.createBytes(folder, "${c.id}.json", JSON_MIME, bytes)
                        }
                        e.jsonHash = sha256(bytes)
                    }
                }
                done++
                state.save()
            }
            state.lastSyncMs = nowMs()
            state.lastError = null
            state.save()
            return Outcome.Done(done)
        } catch (x: MicOpened) {
            state.save()
            return Outcome.Deferred(done)
        } catch (x: DriveException) {
            state.lastError = x.plain
            state.save()
            return Outcome.Failed(x.plain, retry = x.retryable, needsSignIn = x.needsSignIn)
        } catch (x: java.io.IOException) {
            state.lastError = "Couldn't reach Google Drive. It will try again on Wi-Fi."
            state.save()
            return Outcome.Failed(state.lastError!!, retry = true)
        }
    }

    /** Thrown by a [DriveApi] streaming a file when the mic opens. */
    class MicOpened : RuntimeException("mic opened")
}

/** The Drive calls the backup needs. Each returns the Drive file id; failures are [DriveException]s or IOExceptions. */
interface DriveApi {
    /** The id of our folder: [knownId] if it still exists and isn't trashed, else one found by [name], else a new one. */
    fun ensureFolder(name: String, knownId: String?): String
    /** Uploads [file] into [folderId]; streams it and throws [DriveSync.MicOpened] if [stop] turns true. */
    fun createFile(folderId: String, name: String, mime: String, file: File, stop: () -> Boolean): String
    fun createBytes(folderId: String, name: String, mime: String, bytes: ByteArray): String
    /** Replaces file [fileId]'s content. A 404 means it is gone. */
    fun updateBytes(fileId: String, mime: String, bytes: ByteArray)
}

/** A failed Drive call. [plain] is what the user sees, in plain words; never carries any dictated text. */
class DriveException(
    val code: Int, val plain: String, val retryable: Boolean, val needsSignIn: Boolean = false,
) : Exception("Drive HTTP $code: $plain") {
    companion object {
        /** Maps an HTTP status from Drive to a plain-words error. */
        fun of(code: Int, reason: String? = null): DriveException = when {
            code == 401 -> DriveException(code, "Google sign-in expired. Turn backup off and on again to sign in.", retryable = false, needsSignIn = true)
            code == 403 && reason == "storageQuotaExceeded" -> DriveException(code, "Your Google Drive is full. Free up space and it will try again.", retryable = true)
            code == 403 && (reason == "userRateLimitExceeded" || reason == "rateLimitExceeded") -> DriveException(code, "Google Drive asked to slow down. It will try again shortly.", retryable = true)
            code == 403 -> DriveException(code, "Google Drive refused the upload (access not allowed). Turn backup off and on again to sign in.", retryable = false, needsSignIn = true)
            code == 404 -> DriveException(code, "A file in the Hearsay recordings folder is gone. It will upload it again.", retryable = true)
            code == 429 -> DriveException(code, "Google Drive asked to slow down. It will try again shortly.", retryable = true)
            code >= 500 -> DriveException(code, "Google Drive is having trouble. It will try again.", retryable = true)
            else -> DriveException(code, "Google Drive said no (error $code). It will try again.", retryable = true)
        }
    }
}

/**
 * What has gone up to Drive, in one small JSON file (app-private, outside the recordings folder): the folder's id and,
 * per clip, its WAV and JSON file ids and the hash of the JSON last uploaded. Plus the sheet's status line.
 */
class DriveState(private val file: File) {
    class Entry(var wavId: String? = null, var jsonId: String? = null, var jsonHash: String? = null)

    var folderId: String? = null
    var lastSyncMs: Long = 0L
    var lastError: String? = null
    val entries = LinkedHashMap<String, Entry>()

    init { load() }

    @Synchronized
    @Suppress("UNCHECKED_CAST")
    private fun load() {
        if (!file.exists()) return
        val m = runCatching { MiniJson.parse(file.readText(Charsets.UTF_8)) as Map<String, Any?> }.getOrNull() ?: return
        folderId = m["folder"] as? String
        lastSyncMs = (m["last_sync_ms"] as? Number)?.toLong() ?: 0L
        lastError = m["last_error"] as? String
        (m["clips"] as? Map<String, Any?>)?.forEach { (id, v) ->
            val e = v as? Map<String, Any?> ?: return@forEach
            entries[id] = Entry(e["wav"] as? String, e["json"] as? String, e["json_sha256"] as? String)
        }
    }

    @Synchronized
    fun save() {
        file.parentFile?.mkdirs()
        val tmp = File(file.path + ".tmp")
        tmp.writeText(MiniJson.write(linkedMapOf(
            "v" to 1, "folder" to folderId, "last_sync_ms" to lastSyncMs, "last_error" to lastError,
            "clips" to entries.mapValues { (_, e) -> linkedMapOf("wav" to e.wavId, "json" to e.jsonId, "json_sha256" to e.jsonHash) },
        )), Charsets.UTF_8)
        if (!tmp.renameTo(file)) { file.delete(); tmp.renameTo(file) }
    }

    /** Forgets everything (backup turned off): a later turn-on starts a fresh check against Drive. */
    @Synchronized
    fun clear() {
        folderId = null; lastSyncMs = 0L; lastError = null; entries.clear()
        file.delete()
    }

    /** The sheet's status line: "N backed up · last sync <when>", or the last error in plain words. */
    fun statusLine(backedUp: Int, total: Int, whenText: (Long) -> String): String {
        val sync = if (lastSyncMs > 0) " \u00b7 last sync ${whenText(lastSyncMs)}" else " \u00b7 not synced yet"
        val waiting = (total - backedUp).takeIf { it > 0 }?.let { " \u00b7 $it waiting" } ?: ""
        val base = "$backedUp backed up$sync$waiting"
        return lastError?.let { "$base\n$it" } ?: base
    }
}
