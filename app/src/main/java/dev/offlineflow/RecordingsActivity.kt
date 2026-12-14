package dev.offlineflow

import android.media.MediaPlayer
import android.os.Bundle
import android.text.format.DateUtils
import android.view.View
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import dev.offlineflow.recordings.RecordingStore
import dev.offlineflow.recordings.Recordings
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Settings → Recordings → Review clips: the dictations kept on this phone (Keep recordings), newest first. Each one
 * plays, shows what Hearsay typed, and has a "What I actually said" box (prefilled with the typed text) that is saved
 * as its label. Labeled clips can be exported as a zip through the share sheet. Nothing here is uploaded unless the
 * user turned on Back up to my Google Drive (testing builds), which then also updates a clip's label in Drive.
 */
class RecordingsActivity : AppCompatActivity() {
    private lateinit var ui: Ui
    private lateinit var store: RecordingStore
    private lateinit var list: LinearLayout
    private lateinit var counts: TextView
    private var player: MediaPlayer? = null
    private var playing: MaterialButton? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = Ui(this)
        store = Recordings.store(this)
        counts = ui.hint("")
        list = ui.column()
        val content = ui.column(ui.dp(16), 0).apply {
            setPadding(ui.dp(16), ui.dp(20), ui.dp(16), ui.dp(32))
            addView(ui.title("Recordings", 26f))
            addView(ui.hint((if (dev.offlineflow.recordings.DriveBackend.COMPILED_IN && Prefs.driveBackup(this@RecordingsActivity))
                "Kept on this phone and backed up to your Google Drive. " else "Kept on this phone only. ") +
                "Fix \u201cWhat I actually said\u201d and save it, then export the labeled clips to send them for accuracy testing."))
            addView(ui.space(8))
            addView(counts)
            addView(ui.row().apply {
                addView(ui.filled("Export labeled clips") { export() })
                addView(ui.space(0).apply { layoutParams = LinearLayout.LayoutParams(ui.dp(8), 1) })
                addView(ui.text("Delete all") { confirmDeleteAll() })
            })
            addView(ui.space(8))
            addView(list)
        }
        val scroll = ScrollView(this).apply { clipToPadding = false; addView(content) }
        val frame = android.widget.FrameLayout(this).apply { addView(scroll) }
        Ui.edgeToEdgeScroll(this, frame, scroll)
        setContentView(frame)
        reload()
    }

    override fun onStop() {
        super.onStop()
        stopPlaying()
    }

    private fun reload() {
        lifecycleScope.launch {
            val clips = withContext(Dispatchers.IO) { store.list() }
            list.removeAllViews()
            counts.text = "${clips.size} of ${RecordingStore.MAX} kept \u00b7 ${clips.count { it.labeled }} labeled" +
                if (!Prefs.keepRecordings(this@RecordingsActivity)) " \u00b7 Keep recordings is off" else ""
            if (clips.isEmpty()) list.addView(ui.body("No recordings yet. Turn on Keep recordings, then dictate as usual."))
            clips.forEach { list.addView(row(it)) }
        }
    }

    private fun row(c: RecordingStore.Clip): View {
        val (box, field) = ui.field(c.gold ?: c.typed, "What I actually said", multiline = 3)
        val when_ = DateUtils.getRelativeTimeSpanString(c.createdMs, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS)
        val label = ui.hint("")
        fun showLabel(gold: String?) { label.text = if (gold != null) "Labeled \u2713" else "Not labeled yet" }
        showLabel(c.gold)
        lateinit var play: MaterialButton
        play = ui.tonal("Play") { toggle(c, play) }
        return ui.card(
            ui.hint("$when_ \u00b7 ${"%.1f".format(c.audioMs / 1000f)} s \u00b7 ${c.meta["surface"] ?: ""}"),
            ui.space(4),
            ui.hint("Hearsay typed:"),
            ui.body(c.typed).apply { setTextIsSelectable(true) },
            ui.space(8),
            box,
            label,
            ui.row().apply {
                addView(play)
                addView(ui.text("Save") {
                    val text = field.text.toString()
                    lifecycleScope.launch {
                        withContext(Dispatchers.IO) { store.setGold(c.id, text) }
                        // Drive backup on: the clip's JSON in Drive gets the new label in the background.
                        dev.offlineflow.recordings.DriveBackend.schedule(this@RecordingsActivity)
                        showLabel(text.trim().ifEmpty { null })
                        refreshCounts()
                        toast("Saved")
                    }
                })
                addView(ui.text("Delete") {
                    lifecycleScope.launch { withContext(Dispatchers.IO) { store.delete(c.id) }; stopPlaying(); reload() }
                })
            },
        ).apply {
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
                .apply { topMargin = ui.dp(12) }
        }
    }

    private fun refreshCounts() {
        lifecycleScope.launch {
            val clips = withContext(Dispatchers.IO) { store.list() }
            counts.text = "${clips.size} of ${RecordingStore.MAX} kept \u00b7 ${clips.count { it.labeled }} labeled"
        }
    }

    private fun toggle(c: RecordingStore.Clip, button: MaterialButton) {
        val wasThis = playing === button
        stopPlaying()
        if (wasThis) return
        runCatching {
            player = MediaPlayer().apply {
                setDataSource(store.wav(c.id).absolutePath)
                setOnCompletionListener { stopPlaying() }
                prepare(); start()
            }
            playing = button; button.text = "Stop"
        }.onFailure { toast("Couldn't play this clip") }
    }

    private fun stopPlaying() {
        runCatching { player?.stop() }
        player?.release(); player = null
        playing?.text = "Play"; playing = null
    }

    private fun export() {
        lifecycleScope.launch {
            val got = withContext(Dispatchers.IO) { runCatching { Recordings.exportIntent(this@RecordingsActivity) }.getOrNull() }
            if (got == null) { toast("Label a clip first: fix what you said and tap Save"); return@launch }
            startActivity(got.first)
        }
    }

    private fun confirmDeleteAll() {
        MaterialAlertDialogBuilder(this)
            .setMessage("Delete every kept recording and its label from this phone?")
            .setPositiveButton("Delete all") { _, _ ->
                lifecycleScope.launch { stopPlaying(); withContext(Dispatchers.IO) { store.deleteAll() }; reload() }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}
