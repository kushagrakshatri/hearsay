package dev.offlineflow

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.SystemClock
import android.util.Log
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.widget.EditText
import dev.offlineflow.audio.Recorder
import dev.offlineflow.audio.SpeechGate
import dev.offlineflow.cleanup.Continuity
import dev.offlineflow.cleanup.Snippets
import dev.offlineflow.cleanup.Style
import dev.offlineflow.core.Brain
import dev.offlineflow.core.Landing
import dev.offlineflow.core.LiveSpeech
import dev.offlineflow.ime.MicButton
import dev.offlineflow.ime.MicDock
import dev.offlineflow.model.ModelManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

/**
 * Home's practice box: the same key and level strip as the keyboard and the floating mic, typing into a
 * box that is never saved or sent anywhere: on-device whatever the cloud settings say, and never recorded or
 * put in test logs. [status] shows one short line; [offerUndo] shows the Undo chip (with the action that puts
 * the words back as heard), and is called with null to take it away.
 */
class SandboxDictation(
    private val activity: Activity,
    private val scope: CoroutineScope,
    private val models: ModelManager,
    private val box: EditText,
    private val dock: MicDock,
    private val status: (String) -> Unit,
    private val offerUndo: ((() -> Unit)?) -> Unit,
) {
    private var recorder: Recorder? = null
    private var live: LiveSpeech? = null
    private var handsFree = false
    private var busy = false
    private var downAt = 0L
    private val expireUndo = Runnable { offerUndo(null) }

    init {
        dock.onPress(::onTouch)
        dock.onAccessibilityTap = ::accessibilityTap
    }

    private fun onTouch(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                // The page must not scroll the key out from under a held finger.
                dock.parent?.requestDisallowInterceptTouchEvent(true)
                if (busy) return true
                if (handsFree) { finish(); return true }
                downAt = SystemClock.elapsedRealtime()
                start()
            }
            MotionEvent.ACTION_UP -> {
                if (recorder == null || handsFree) return true
                if (SystemClock.elapsedRealtime() - downAt < TAP_MS) goHandsFree() else finish()
            }
            MotionEvent.ACTION_CANCEL -> if (!handsFree) finish()
        }
        return true
    }

    private fun accessibilityTap() {
        if (busy) return
        if (recorder != null) { finish(); return }
        start()
        if (recorder != null) goHandsFree()
    }

    private fun goHandsFree() {
        handsFree = true
        dock.state = MicButton.State.HANDS_FREE
        status("Pause or tap to stop")
    }

    private fun start() {
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            status("Allow the microphone first")
            activity.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
            return
        }
        if (!models.isReady(models.selected)) {
            // Cloud speech may be on for other apps; this box never uses it.
            status("Download the voice model to try it here")
            return
        }
        clearUndo()
        dock.state = MicButton.State.LISTENING
        status("Let go when done")
        buzz()
        val liveNow = Brain.liveSpeech(activity, models, scope, Style.fallback(activity), localOnly = true).also { live = it }
        recorder = Recorder(SpeechGate.create(activity.assets), endSilenceMs = Prefs.pauseMs(activity),
            onSpeechEnd = { dock.post { if (handsFree) finish() } },
            onLevel = { level -> dock.post { dock.push(level) } },
            onChunk = liveNow?.takeIf { !it.streaming }?.let { l -> { chunk: FloatArray -> l.add(chunk) } },
            endsOnPause = { handsFree },
            onAudio = liveNow?.takeIf { it.streaming }?.let { l -> { c: FloatArray -> l.feed(c) } }).also { it.start() }
    }

    private fun finish() {
        val rec = recorder ?: return
        recorder = null
        handsFree = false
        buzz()
        val audio = rec.stop()
        val liveNow = live?.takeIf { rec.chunksSent > 0 || it.streaming }
        live = null
        val tail = rec.tail
        if (!rec.heardSpeech || audio.size < Recorder.SAMPLE_RATE / 4) {
            liveNow?.cancel()
            dock.state = MicButton.State.IDLE
            status(if (!rec.heardSpeech) "Didn't catch that" else "Hold the mic while you talk")
            return
        }
        busy = true
        dock.state = MicButton.State.BUSY
        status("")
        val style = Style.fallback(activity)
        scope.launch {
            try {
                val raw = Brain.transcribe(activity, models, audio, live = liveNow, tail = tail, style = style, localOnly = true)
                val snippet = Snippets.load(activity).match(raw)
                val words = snippet ?: Brain.clean(activity, models, raw, style, localOnly = true).text
                if (words.isBlank()) status("Didn't catch any words")
                else insert(words, raw.trim().takeIf { snippet == null && style != Style.VERBATIM })
            } catch (t: kotlinx.coroutines.CancellationException) {
                throw t
            } catch (t: Throwable) {
                Log.e(TAG, "sandbox dictation failed", t)
                status("Couldn't write that down")
            } finally {
                busy = false
                if (dock.state == MicButton.State.BUSY) dock.state = MicButton.State.IDLE
            }
        }
    }

    /** Puts [words] over the selection; [heard] is what Undo gives back when cleanup changed it. */
    private fun insert(words: String, heard: String?) {
        val text = box.text
        val start = minOf(box.selectionStart, box.selectionEnd).coerceAtLeast(0)
        val end = maxOf(box.selectionStart, box.selectionEnd).coerceAtLeast(0)
        val before = text.substring(0, start)
        val space = if (before.isNotEmpty() && !before.last().isWhitespace()) " " else ""
        val piece = space + Continuity.apply(words, before.takeLast(2))
        text.replace(start, end, piece)
        box.setSelection(start + piece.length)
        dock.land()
        status("")
        if (heard == null || !Landing.cleanupChanged(heard, piece)) return
        val after = text.toString()
        val back = space + Continuity.apply(heard, before.takeLast(2))
        offerUndo {
            clearUndo()
            // Only while the box still reads as it did right after the insert.
            if (box.text.toString() == after) {
                box.text.replace(start, start + piece.length, back)
                box.setSelection(start + back.length)
            } else status("The text changed, so Hearsay left it alone")
        }
        dock.postDelayed(expireUndo, UNDO_MS)
    }

    private fun clearUndo() {
        dock.removeCallbacks(expireUndo)
        offerUndo(null)
    }

    private fun buzz() {
        if (Prefs.haptics(activity)) dock.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
    }

    /** Leaving the screen: drop the recording. */
    fun stop() {
        recorder?.stop(); recorder = null
        live?.cancel(); live = null
        handsFree = false
        if (!busy) dock.state = MicButton.State.IDLE
        clearUndo()
    }

    companion object {
        /** Set as the practice box's private IME option, so the Hearsay keyboard treats it the same way. */
        const val IME_OPTION = "dev.offlineflow.practice_box"
        private const val TAG = "Sandbox"
        private const val TAP_MS = 350L
        private const val UNDO_MS = 5_000L
    }
}
