package dev.offlineflow

import android.app.Application
import com.google.android.material.color.DynamicColors

/** Starts testing diagnostics when compiled in, and applies wallpaper-based Material You colors on Android 12+; the brand indigo theme otherwise. */
class HearsayApp : Application() {
    override fun onCreate() {
        super.onCreate()
        // First, so a crash anywhere after this is reported (testing builds with the switch on).
        dev.offlineflow.telemetry.Telemetry.init(this)
        DynamicColors.applyToActivitiesIfAvailable(this)
        Prefs.applySpeculation(this)
        Prefs.applyEngines(this)
        // A model replaced by a new version (e.g. Hearsay Clean v1 to v2): fetch the new one in the background.
        Thread({ dev.offlineflow.model.ModelManager(this).downloadUpgrades() }, "model-upgrade").start()
        // Drive backup (testing builds): WorkManager is started on demand, and here only if backup was ever turned on,
        // so a run waiting on Wi-Fi can start when Android wakes the app for it.
        if (Prefs.driveBackupUsed(this)) dev.offlineflow.recordings.DriveBackend.init(this)
        if (BuildConfig.DEBUG) dev.offlineflow.audio.Recorder.demoDir = getExternalFilesDir("demo")
    }
}
