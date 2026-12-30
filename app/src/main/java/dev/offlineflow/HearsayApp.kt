package dev.offlineflow

import android.app.Application

/** Starts testing diagnostics when compiled in. Colors are the fixed Field Recorder theme: no wallpaper colors. */
class HearsayApp : Application() {
    override fun onCreate() {
        super.onCreate()
        // First, so a crash anywhere after this is reported (testing builds with the switch on).
        dev.offlineflow.telemetry.Telemetry.init(this)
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
