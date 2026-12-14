package dev.offlineflow.recordings

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.IntentSender
import java.io.File

/**
 * Public builds (-PnoTelemetry): Back up to my Google Drive is compiled out (no Google sign-in, no WorkManager, no
 * Drive calls) and Settings doesn't show it. Same shape as src/telemetry's DriveBackend.
 */
@Suppress("UNUSED_PARAMETER")
object DriveBackend {
    const val COMPILED_IN = false
    fun state(c: Context) = DriveState(File(c.applicationContext.filesDir, "drive-backup.json"))
    fun init(c: Context) {}
    fun signIn(activity: Activity, launch: (IntentSender) -> Unit, done: (String?) -> Unit) = done("Not in this build.")
    fun onSignInResult(c: Context, data: Intent?, done: (String?) -> Unit) = done("Not in this build.")
    fun schedule(c: Context, now: Boolean = false) {}
    fun stop(c: Context) {}
}
