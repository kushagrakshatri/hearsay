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
        previewOpen = true
        dock.state = MicButton.State.BUSY
        status("Writing it down\u2026")
        val style = Style.fallback(activity)
        scope.launch {
            try {
                val raw = Brain.transcribe(activity, models, audio, live = liveNow, tail = tail, style = style, localOnly = true,
                    onPartial = { partial -> box.post { preview(partial) } })
                previewOpen = false; clearPreview()
                val snippet = Snippets.load(activity).match(raw)
                val words = snippet ?: Brain.clean(activity, models, raw, style, localOnly = true).text
                if (words.isBlank()) status("Didn't catch any words")
                else insert(words, raw.trim().takeIf { snippet == null && style != Style.VERBATIM })
            } catch (t: kotlinx.coroutines.CancellationException) {
                previewOpen = false; clearPreview()
                throw t
            } catch (t: Throwable) {
                previewOpen = false; clearPreview()
                Log.e(TAG, "sandbox dictation failed", t)
                status("Couldn't write that down")
            } finally {
                busy = false
                if (dock.state == MicButton.State.BUSY) dock.state = MicButton.State.IDLE
            }
        }
    }

    // ------------------------------------------------------------------ live words while it writes
    // The practice box is the one place Hearsay draws the words as they arrive: JetBrains Mono, the newest piece in
    // ink 60, a vermilion cursor after it. The finished words then replace the preview in the normal face.

    @Volatile private var previewOpen = false
    private var previewAt = -1
    private var previewLen = 0
    private var lastPartial = ""

    private fun preview(partial: String) {
        if (!previewOpen || !busy || partial.isBlank()) return
        val text = box.text
        if (previewAt < 0) {
            val start = minOf(box.selectionStart, box.selectionEnd).coerceAtLeast(0)
            val end = maxOf(box.selectionStart, box.selectionEnd).coerceAtLeast(0)
            if (end > start) return // words replacing a selection: no preview over it
            previewAt = start; previewLen = 0; lastPartial = ""
            box.isCursorVisible = false
        }
        if (previewAt + previewLen > text.length) { clearPreview(); return }
        val before = text.substring(0, previewAt)
        val space = if (before.isNotEmpty() && !before.last().isWhitespace()) " " else ""
        val words = Continuity.apply(partial.trim(), before.takeLast(2))
        // The newest piece: what this partial added to the last one (or its last word when it was rewritten).
        val prev = Continuity.apply(lastPartial.trim(), before.takeLast(2))
        val settled = if (prev.isNotEmpty() && words.startsWith(prev)) prev.length
            else words.lastIndexOf(' ').let { if (it < 0) 0 else it + 1 }
        lastPartial = partial
        val ink = box.currentTextColor
        val sb = android.text.SpannableStringBuilder(space + words + CURSOR)
        val mono = Type.mono(activity)
        val end = sb.length - CURSOR.length
        sb.setSpan(android.text.style.TypefaceSpan(mono), 0, end, android.text.Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
        sb.setSpan(android.text.style.RelativeSizeSpan(0.8f), 0, end, android.text.Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
        val newest = space.length + settled
        if (newest < end) sb.setSpan(android.text.style.ForegroundColorSpan(androidx.core.graphics.ColorUtils.setAlphaComponent(ink, 153)),
            newest, end, android.text.Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
        sb.setSpan(CursorSpan(Hardware.vermilion(activity), activity.resources.displayMetrics.density), end, sb.length,
            android.text.Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
        text.replace(previewAt, previewAt + previewLen, sb)
        previewLen = sb.length
    }

    /** Takes the preview out (the finished words go in its place). Main thread or not. */
    private fun clearPreview() {
        if (android.os.Looper.myLooper() != android.os.Looper.getMainLooper()) { box.post { clearPreview() }; return }
        if (previewAt >= 0) {
            val text = box.text
            if (previewAt + previewLen <= text.length) {
                text.replace(previewAt, previewAt + previewLen, "")
                box.setSelection(previewAt)
            }
        }
        previewAt = -1; previewLen = 0; lastPartial = ""
        box.isCursorVisible = true
    }

    /** A 2dp vermilion bar the height of the line, drawn in place of one space. */
    private class CursorSpan(private val color: Int, private val d: Float) : android.text.style.ReplacementSpan() {
        override fun getSize(paint: android.graphics.Paint, text: CharSequence?, start: Int, end: Int,
                             fm: android.graphics.Paint.FontMetricsInt?): Int = (4 * d).toInt()
        override fun draw(canvas: android.graphics.Canvas, text: CharSequence?, start: Int, end: Int, x: Float,
                          top: Int, y: Int, bottom: Int, paint: android.graphics.Paint) {
            val old = paint.color
            paint.color = color
            val fm = paint.fontMetrics
            canvas.drawRect(x + d, y + fm.ascent * 0.9f, x + 3 * d, y + fm.descent * 0.6f, paint)
            paint.color = old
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
        private const val CURSOR = " "
    }
}
