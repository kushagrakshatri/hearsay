package dev.offlineflow.recordings

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.IntentSender
import android.media.AudioManager
import android.os.Process
import android.os.SystemClock
import android.util.Log
import androidx.work.BackoffPolicy
import androidx.work.Configuration
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequest
import androidx.work.WorkManager
import androidx.work.Worker
import androidx.work.WorkerParameters
import com.google.android.gms.auth.GoogleAuthUtil
import com.google.android.gms.auth.api.identity.AuthorizationRequest
import com.google.android.gms.auth.api.identity.AuthorizationResult
import com.google.android.gms.auth.api.identity.Identity
import com.google.android.gms.common.api.ApiException
import com.google.android.gms.common.api.Scope
import com.google.android.gms.tasks.Tasks
import dev.offlineflow.Prefs
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

/**
 * Back up to my Google Drive, the Android half (testing builds only; -PnoTelemetry builds use the no-op twin in
 * src/notelemetry and carry neither Google sign-in nor WorkManager). Signs in with Google Identity Services'
 * AuthorizationClient for the drive.file scope only (Hearsay sees just the files it made), and uploads in a WorkManager
 * job on unmetered networks, off the dictation path: the job runs at background priority and stops as soon as any mic
 * recording is active, resuming later. The Android OAuth clients (dev.hearsay, dev.hearsay.debug) live in the "Hearsay"
 * Google Cloud project and are matched by package name and signing certificate, so the app holds no client id or secret.
 * Nothing here goes to telemetry except counts and HTTP status codes.
 */
object DriveBackend {
    const val COMPILED_IN = true
    private const val TAG = "HearsayDrive"
    private const val WORK = "hearsay-drive-backup"
    private val SCOPE = Scope("https://www.googleapis.com/auth/drive.file")

    fun state(c: Context) = DriveState(File(c.applicationContext.filesDir, "drive-backup.json"))

    private fun request() = AuthorizationRequest.builder().setRequestedScopes(listOf(SCOPE)).build()

    /** WorkManager, started on demand (its startup initializer is removed in the manifest so other users pay nothing). */
    @Synchronized
    fun init(c: Context) {
        if (WorkManager.isInitialized()) return
        runCatching { WorkManager.initialize(c.applicationContext, Configuration.Builder().setMinimumLoggingLevel(Log.WARN).build()) }
            .onFailure { Log.w(TAG, "WorkManager init", it) }
    }

    /**
     * Asks Google for drive.file. [launch] shows Google's account and consent screen when needed (its result goes to
     * [onSignInResult]); [done] gets null once access is granted, or a plain-words error.
     */
    fun signIn(activity: Activity, launch: (IntentSender) -> Unit, done: (String?) -> Unit) {
        Identity.getAuthorizationClient(activity).authorize(request())
            .addOnSuccessListener { r: AuthorizationResult ->
                val pi = r.pendingIntent
                if (r.hasResolution() && pi != null) runCatching { launch(pi.intentSender) }.onFailure { done("Couldn't open Google sign-in.") }
                else if (r.accessToken != null) done(null)
                else done("Google didn't grant Drive access.")
            }
            .addOnFailureListener { e -> Log.w(TAG, "authorize", e); done(signInError(e)) }
    }

    fun onSignInResult(c: Context, data: Intent?, done: (String?) -> Unit) {
        val r = runCatching { Identity.getAuthorizationClient(c).getAuthorizationResultFromIntent(data ?: Intent()) }
        r.onFailure { Log.w(TAG, "sign-in result", it) }
        val token = r.getOrNull()?.accessToken
        done(if (token != null) null else r.exceptionOrNull()?.let { signInError(it) } ?: "Sign-in was cancelled.")
    }

    private fun signInError(e: Throwable): String = when ((e as? ApiException)?.statusCode) {
        16 -> "Sign-in was cancelled." // CommonStatusCodes.CANCELED
        7 -> "No internet connection. Try again on Wi-Fi." // NETWORK_ERROR
        10 -> "This build isn't registered with Google yet (developer error)." // DEVELOPER_ERROR: package/SHA-1 not in the OAuth clients
        else -> "Couldn't sign in to Google."
    }

    /** A fresh access token, silently (no UI); [stale] is one Drive just refused, cleared first. Worker thread only. */
    internal fun token(c: Context, stale: String?): String {
        if (stale != null) runCatching { GoogleAuthUtil.clearToken(c, stale) }
        val r = try {
            Tasks.await(Identity.getAuthorizationClient(c).authorize(request()), 30, TimeUnit.SECONDS)
        } catch (e: Exception) {
            Log.w(TAG, "silent authorize", e)
            throw DriveException(0, "Couldn't sign in to Google. It will try again.", retryable = true)
        }
        if (r.hasResolution() || r.accessToken == null) {
            throw DriveException(401, "Google sign-in expired. Turn backup off and on again to sign in.", retryable = false, needsSignIn = true)
        }
        return r.accessToken!!
    }

    /** Queues a backup run. [now]: replace any waiting run (switch turned on, Back up now); else keep a waiting one. */
    fun schedule(c: Context, now: Boolean = false) {
        if (!Prefs.keepRecordings(c) || !Prefs.driveBackup(c)) return
        init(c)
        val req = OneTimeWorkRequest.Builder(DriveBackupWorker::class.java)
            .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.UNMETERED).build())
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 30, TimeUnit.SECONDS)
            .apply { if (!now) setInitialDelay(10, TimeUnit.SECONDS) }
            .build()
        runCatching {
            WorkManager.getInstance(c.applicationContext)
                .enqueueUniqueWork(WORK, if (now) ExistingWorkPolicy.REPLACE else ExistingWorkPolicy.KEEP, req)
        }.onFailure { Log.w(TAG, "enqueue", it) }
    }

    /** Backup turned off: drop any waiting run. What's in Drive stays there; the record of it stays too. */
    fun stop(c: Context) {
        if (!WorkManager.isInitialized()) return
        runCatching { WorkManager.getInstance(c.applicationContext).cancelUniqueWork(WORK) }
    }

    /** Any app (Hearsay included) recording from the mic right now. Checked at most every 250 ms. */
    internal class MicCheck(c: Context) {
        private val am = c.getSystemService(AudioManager::class.java)
        private var at = 0L
        private var last = false
        fun active(): Boolean {
            val now = SystemClock.elapsedRealtime()
            if (now - at >= 250) {
                at = now
                last = runCatching { am?.activeRecordingConfigurations?.isNotEmpty() == true }.getOrDefault(false)
            }
            return last
        }
    }
}

/** One backup run (WorkManager). Never on the dictation path: background priority, defers while the mic is in use. */
class DriveBackupWorker(context: Context, params: WorkerParameters) : Worker(context, params) {
    override fun doWork(): Result {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        val c = applicationContext
        if (!Prefs.keepRecordings(c) || !Prefs.driveBackup(c)) return Result.success()
        val state = DriveBackend.state(c)
        val mic = DriveBackend.MicCheck(c)
        val api = DriveHttp { stale -> DriveBackend.token(c, stale) }
        return try {
            var out: DriveSync.Outcome
            var rounds = 0
            // Clips kept or labeled while this ran: go round again (a few times at most).
            do {
                out = DriveSync.run(Recordings.store(c), state, api, { isStopped || mic.active() }, System::currentTimeMillis)
                rounds++
            } while (out is DriveSync.Outcome.Done && out.uploaded > 0 && rounds < 3)
            dev.offlineflow.telemetry.Telemetry.step("drive", "backup run", mapOf(
                "outcome" to (out::class.simpleName ?: ""), "attempt" to "$runAttemptCount",
                "uploaded" to "${(out as? DriveSync.Outcome.Done)?.uploaded ?: (out as? DriveSync.Outcome.Deferred)?.uploaded ?: 0}",
            ))
            when (out) {
                is DriveSync.Outcome.Done -> Result.success()
                is DriveSync.Outcome.Deferred -> Result.retry()
                is DriveSync.Outcome.Failed -> if (out.retry) Result.retry() else Result.failure()
            }
        } catch (t: Throwable) {
            Log.w("HearsayDrive", "backup run failed", t)
            state.lastError = "Backup hit a problem. It will try again."
            state.save()
            Result.retry()
        }
    }
}

/** The four Drive v3 REST calls, on HttpURLConnection (no Google API client library). [token] gets a fresh access token. */
internal class DriveHttp(private val token: (stale: String?) -> String) : DriveApi {
    private var current: String? = null

    private fun auth(): String = current ?: token(null).also { current = it }

    /** Runs [call] with the token; on a 401 clears it, gets a new one and tries once more. */
    private fun <T> authed(call: (String) -> T): T = try {
        call(auth())
    } catch (e: DriveException) {
        if (e.code != 401) throw e
        current = token(current)
        call(current!!)
    }

    override fun ensureFolder(name: String, knownId: String?): String = authed { t ->
        if (knownId != null) {
            val got = request("GET", "$API/files/${enc(knownId)}?fields=id,trashed", t, null, null, allow404 = true)
            if (got != null && got["trashed"] != true) return@authed knownId
        }
        val q = "name = '${name.replace("'", "\\'")}' and mimeType = '$FOLDER_MIME' and trashed = false"
        val found = request("GET", "$API/files?spaces=drive&fields=files(id)&q=${enc(q)}", t, null, null)
        @Suppress("UNCHECKED_CAST")
        ((found?.get("files") as? List<Map<String, Any?>>)?.firstOrNull()?.get("id") as? String)?.let { return@authed it }
        val made = request("POST", "$API/files?fields=id", t, "application/json; charset=UTF-8",
            MiniJson.write(linkedMapOf("name" to name, "mimeType" to FOLDER_MIME)).toByteArray(Charsets.UTF_8))
        made?.get("id") as? String ?: throw DriveException(0, "Google Drive didn't make the folder. It will try again.", retryable = true)
    }

    override fun createFile(folderId: String, name: String, mime: String, file: File, stop: () -> Boolean): String = authed { t ->
        // Resumable upload: start a session with the metadata, then stream the bytes (no 5 MB cap, mic-aware).
        val len = file.length()
        val start = open("POST", "$UPLOAD/files?uploadType=resumable&fields=id", t).apply {
            setRequestProperty("Content-Type", "application/json; charset=UTF-8")
            setRequestProperty("X-Upload-Content-Type", mime)
            setRequestProperty("X-Upload-Content-Length", "$len")
            doOutput = true
        }
        val meta = MiniJson.write(linkedMapOf("name" to name, "parents" to listOf(folderId))).toByteArray(Charsets.UTF_8)
        start.setFixedLengthStreamingMode(meta.size)
        start.outputStream.use { it.write(meta) }
        val session = try {
            check(start)
            start.getHeaderField("Location") ?: throw DriveException(0, "Google Drive didn't start the upload. It will try again.", retryable = true)
        } finally { start.disconnect() }
        val put = (URL(session).openConnection() as HttpURLConnection).apply {
            requestMethod = "PUT"; connectTimeout = 15_000; readTimeout = 60_000
            setRequestProperty("Content-Type", mime)
            doOutput = true
            setFixedLengthStreamingMode(len)
        }
        try {
            put.outputStream.use { out ->
                file.inputStream().use { input ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        if (stop()) throw DriveSync.MicOpened()
                        val n = input.read(buf); if (n < 0) break
                        out.write(buf, 0, n)
                    }
                }
            }
            idOf(check(put))
        } finally { put.disconnect() }
    }

    override fun createBytes(folderId: String, name: String, mime: String, bytes: ByteArray): String = authed { t ->
        val b = "hearsay${System.nanoTime()}"
        val meta = MiniJson.write(linkedMapOf("name" to name, "parents" to listOf(folderId)))
        val body = java.io.ByteArrayOutputStream().apply {
            write("--$b\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n$meta\r\n--$b\r\nContent-Type: $mime\r\n\r\n".toByteArray(Charsets.UTF_8))
            write(bytes)
            write("\r\n--$b--\r\n".toByteArray(Charsets.UTF_8))
        }.toByteArray()
        idOf(request("POST", "$UPLOAD/files?uploadType=multipart&fields=id", t, "multipart/related; boundary=$b", body))
    }

    override fun updateBytes(fileId: String, mime: String, bytes: ByteArray) {
        authed { t ->
            // HttpURLConnection has no PATCH; Google APIs take the override header.
            request("POST", "$UPLOAD/files/${enc(fileId)}?uploadType=media&fields=id", t, mime, bytes, override = "PATCH")
        }
    }

    private fun open(method: String, url: String, t: String) = (URL(url).openConnection() as HttpURLConnection).apply {
        requestMethod = method; connectTimeout = 15_000; readTimeout = 60_000
        setRequestProperty("Authorization", "Bearer $t")
    }

    /** One JSON request; returns the parsed response object (null for a 404 when [allow404]). */
    private fun request(
        method: String, url: String, t: String, type: String?, body: ByteArray?,
        allow404: Boolean = false, override: String? = null,
    ): Map<String, Any?>? {
        val h = open(method, url, t)
        try {
            if (override != null) h.setRequestProperty("X-HTTP-Method-Override", override)
            if (body != null) {
                h.doOutput = true
                type?.let { h.setRequestProperty("Content-Type", it) }
                h.setFixedLengthStreamingMode(body.size)
                h.outputStream.use { it.write(body) }
            }
            if (allow404 && h.responseCode == 404) return null
            return check(h)
        } finally { h.disconnect() }
    }

    /** The response body as JSON when the status is 2xx; else a [DriveException] from the status and Drive's reason. */
    @Suppress("UNCHECKED_CAST")
    private fun check(h: HttpURLConnection): Map<String, Any?>? {
        val code = h.responseCode
        if (code in 200..299) {
            val text = runCatching { h.inputStream.use { it.readBytes().toString(Charsets.UTF_8) } }.getOrDefault("")
            return if (text.isBlank()) null else runCatching { MiniJson.parse(text) as? Map<String, Any?> }.getOrNull()
        }
        val err = runCatching { h.errorStream?.use { it.readBytes().toString(Charsets.UTF_8) } }.getOrNull()
        val reason = err?.let { runCatching {
            val m = MiniJson.parse(it) as Map<String, Any?>
            ((m["error"] as? Map<String, Any?>)?.get("errors") as? List<Map<String, Any?>>)?.firstOrNull()?.get("reason") as? String
        }.getOrNull() }
        Log.w("HearsayDrive", "Drive HTTP $code ${reason ?: ""}")
        throw DriveException.of(code, reason)
    }

    private fun idOf(m: Map<String, Any?>?): String =
        m?.get("id") as? String ?: throw DriveException(0, "Google Drive didn't confirm the upload. It will try again.", retryable = true)

    private fun enc(s: String) = URLEncoder.encode(s, "UTF-8").replace("+", "%20")

    companion object {
        const val API = "https://www.googleapis.com/drive/v3"
        const val UPLOAD = "https://www.googleapis.com/upload/drive/v3"
        const val FOLDER_MIME = "application/vnd.google-apps.folder"
    }
}
