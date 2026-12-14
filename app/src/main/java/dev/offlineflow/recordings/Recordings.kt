package dev.offlineflow.recordings

import android.content.Context
import android.content.Intent
import android.util.Log
import androidx.core.content.FileProvider
import dev.offlineflow.BuildConfig
import dev.offlineflow.Prefs
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.Timing
import dev.offlineflow.model.ModelManager
import java.io.File

/**
 * Keep recordings (Settings → Recordings): Android glue around [RecordingStore]. Off by default. The files live in the
 * app's private storage (`files/recordings`) and never go into telemetry; they leave the phone only when the user taps
 * Export and picks where to send the zip, or (testing builds) turns on Back up to my Google Drive ([DriveBackend]).
 */
object Recordings {
    private const val TAG = "HearsayRecordings"

    fun store(c: Context) = RecordingStore(File(c.filesDir, "recordings"))

    /**
     * Keeps one finished dictation when the switch is on: [full] is the whole recording (mic press to release). Runs on a
     * background thread and returns at once; a failure is only logged (it never touches the dictation).
     */
    fun keep(
        c: Context, surface: String, full: FloatArray, raw: String, typed: String, t: Timing, totalMs: Long,
        models: ModelManager, style: Style, app: String?,
    ) {
        if (!Prefs.keepRecordings(c) || full.isEmpty() || typed.isBlank()) return
        val ctx = c.applicationContext
        val meta = linkedMapOf<String, Any?>(
            "surface" to surface, "app" to app, "style" to style.name.lowercase(),
            "build" to BuildConfig.VERSION_CODE, "version" to BuildConfig.VERSION_NAME,
            "speech_model" to models.selected.name, "speech_engine" to t.speechEngine,
            "speech_setup" to t.speechSetup?.let { mapOf("threads" to it.threads, "cores" to it.cores, "pinned" to it.pinned, "ep" to it.ep) },
            "cleanup_model" to (t.cleanModel ?: models.selectedCleanup?.shortName), "cleanup_backend" to t.cleanBackend,
            "cloud_cleanup" to t.cloud,
            "timing" to t.toMap(totalMs),
            "edges" to t.edges?.toMap(),
        )
        Thread({
            runCatching { store(ctx).save(full, raw, typed, meta) }.onFailure { Log.w(TAG, "couldn't keep the recording", it) }
            // Back up to my Google Drive (testing builds, off by default): only queues a background job, after the save.
            if (Prefs.driveBackup(ctx)) runCatching { DriveBackend.schedule(ctx) }
        }, "hearsay-keep-recording").start()
    }

    /** Zips the labeled clips into the app's cache and returns a share sheet for it, or null when none are labeled. */
    fun exportIntent(c: Context): Pair<Intent, Int>? {
        val dir = File(c.cacheDir, "exports").apply { mkdirs(); listFiles()?.forEach { it.delete() } }
        val out = File(dir, "hearsay-labeled-${System.currentTimeMillis()}.zip")
        val n = out.outputStream().use { store(c).exportLabeled(it) }
        if (n == 0) { out.delete(); return null }
        val uri = FileProvider.getUriForFile(c, "${c.packageName}.recordings", out)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "application/zip"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "Hearsay labeled recordings ($n)")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(send, "Export labeled clips") to n
    }
}
