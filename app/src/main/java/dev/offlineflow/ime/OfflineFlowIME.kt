package dev.offlineflow.ime

import android.Manifest
import android.annotation.SuppressLint
import android.content.ComponentCallbacks2
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.drawable.RippleDrawable
import android.text.TextUtils
import android.view.ContextThemeWrapper
import android.widget.ImageView
import androidx.core.graphics.ColorUtils
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import dev.offlineflow.R
import dev.offlineflow.Ui
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.SystemClock
import android.util.Log
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.widget.LinearLayout
import android.widget.TextView
import dev.offlineflow.Prefs
import dev.offlineflow.SandboxDictation
import dev.offlineflow.core.Brain
import dev.offlineflow.asr.Engines
import dev.offlineflow.asr.SpeechEngine
import dev.offlineflow.audio.Recorder
import dev.offlineflow.audio.SpeechGate
import dev.offlineflow.cleanup.Cleaner
import dev.offlineflow.cleanup.Continuity
import dev.offlineflow.cleanup.CorrectionWatch
import dev.offlineflow.cleanup.ScreenNameCache
import dev.offlineflow.cleanup.ScreenNames
import dev.offlineflow.cleanup.Words
import dev.offlineflow.core.Landing
import dev.offlineflow.core.Learning
import android.view.inputmethod.ExtractedTextRequest
import dev.offlineflow.cloud.CloudClient
import dev.offlineflow.cloud.CloudText
import dev.offlineflow.cleanup.Dictionary
import dev.offlineflow.cleanup.LlmCleaner
import dev.offlineflow.cleanup.RulesCleaner
import dev.offlineflow.cleanup.Snippets
import dev.offlineflow.cleanup.Style
import dev.offlineflow.model.ModelManager
import kotlinx.coroutines.*

/**
 * Keyboard: hold the Hearsay key and talk, or tap it for hands-free (stops on its own when you pause,
 * or tap again). The cleaned text is committed at the cursor; the undo key swaps the last insert back
 * to the words as heard, when cleanup changed them.
 */
class OfflineFlowIME : InputMethodService() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    // Models live in Brain, shared with the floating mic.
    private val asrDispatcher = Brain.asr
    private val llmDispatcher = Brain.llm
    private lateinit var models: ModelManager
    private var recorder: Recorder? = null
    private var live: dev.offlineflow.core.LiveSpeech? = null
    private var micDownAt = 0L
    private var handsFree = false
    /** Which box the keyboard is serving; a dictation only ever reaches the one it began in. */
    private val sessions = EditorSessions { currentInputConnection }
    private val practice get() = sessions.current.practice
    private var recordingIn: EditorSessions<InputConnection>.Session? = null
    /** The boxes [lastInserted] and [watch] belong to. */
    private var insertedIn: EditorSessions<InputConnection>.Session? = null
    private var watchedIn: EditorSessions<InputConnection>.Session? = null

    private lateinit var status: TextView
    private lateinit var dock: MicDock
    private lateinit var micHint: TextView
    private lateinit var undoKey: ImageView
    private var style = Style.POLISHED
    private var editorPkg: String? = null
    private val nameCache = ScreenNameCache()
    private var lastRaw: String? = null
    /** Why the last cloud call fell back to on-device, shown once in the status line. */
    private var cloudNote: String? = null
    private var lastInserted: String? = null
    private val watch = CorrectionWatch()
    private var fieldKey: String? = null
    // Testing diagnostics: the last dictation's id, and the one CorrectionWatch is watching (null: diagnostics off).
    private var lastDictationId: String? = null
    private var watchedId: String? = null

    override fun onCreate() {
        super.onCreate()
        models = ModelManager(this)
    }

    override fun onCreateInputView(): View {
        // Tape, following dark mode (no wallpaper colors). A fresh wrapper each time, so a theme switch while the
        // keyboard was away is read now rather than from the old configuration.
        val t = ContextThemeWrapper(this, R.style.Theme_Hearsay)
        val ui = Ui(t)
        fun px(v: Int) = ui.dp(v)
        val ink = ui.onSurface
        val ink60 = ui.onSurfaceVariant
        val ripple = ColorStateList.valueOf(ColorUtils.setAlphaComponent(ink, 40))

        // Status: one sentence with a fixed icon slot, left-aligned with the style words.
        statusIcon = ImageView(t).apply {
            imageTintList = ColorStateList.valueOf(ink60)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        status = TextView(t).apply {
            textSize = 14f; typeface = ui.font(); setTextColor(ink60); maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            accessibilityLiveRegion = View.ACCESSIBILITY_LIVE_REGION_POLITE
        }
        val statusRow = LinearLayout(t).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            setPadding(px(16), 0, px(16), 0)
            addView(statusIcon, LinearLayout.LayoutParams(px(17), px(17)).apply { marginEnd = px(8) })
            addView(status, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
        styleWords = LinearLayout(t).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }
        styleUi = ui
        dock = MicDock(t, dev.offlineflow.Hardware.Size.KEYBOARD).apply {
            onPress(::onMicTouch)
            onAccessibilityTap = ::accessibilityTap
        }
        micHint = TextView(t).apply {
            textSize = 14f; typeface = ui.font(); setTextColor(ink60); gravity = Gravity.CENTER
        }
        fun key(icon: Int, desc: String) = ImageView(t).apply {
            setImageResource(icon); imageTintList = ColorStateList.valueOf(ink)
            scaleType = ImageView.ScaleType.FIT_CENTER; contentDescription = desc
            val pad = px(13); setPadding(pad, pad, pad, pad)
            background = RippleDrawable(ripple, null, ui.box(Color.WHITE, 26))
            isClickable = true
            // 52dp each, shrinking evenly on a narrow screen rather than pushing into the housing.
            layoutParams = LinearLayout.LayoutParams(0, px(52), 1f)
        }
        val switchKey = key(R.drawable.ic_keyboard, "Switch keyboard").apply {
            setOnClickListener { tap(it); if (Build.VERSION.SDK_INT >= 28) switchToPreviousInputMethod() }
            setOnLongClickListener {
                getSystemService(android.view.inputmethod.InputMethodManager::class.java).showInputMethodPicker(); true
            }
        }
        undoKey = key(R.drawable.ic_undo, "Undo cleanup").apply { setOnClickListener { tap(it); swapToRaw() } }
        val backKey = key(R.drawable.ic_backspace, "Delete").apply { setOnTouchListener(Repeater { deleteOne() }) }
        val enterKey = key(R.drawable.ic_return, "Enter").apply { setOnClickListener { tap(it); enter() } }
        updateUndo()

        val gear = ImageView(t).apply {
            setImageResource(R.drawable.ic_settings); imageTintList = ColorStateList.valueOf(ink)
            scaleType = ImageView.ScaleType.CENTER; contentDescription = "Hearsay settings"
            background = RippleDrawable(ripple, null, ui.box(Color.WHITE, 24))
            setOnClickListener {
                tap(it)
                startActivity(android.content.Intent(this@OfflineFlowIME, dev.offlineflow.SettingsActivity::class.java)
                    .putExtra(dev.offlineflow.SettingsActivity.EXTRA_TAB, dev.offlineflow.SettingsActivity.TAB_SETTINGS)
                    .addFlags(android.content.Intent.FLAG_ACTIVITY_NEW_TASK))
            }
        }
        val side = { LinearLayout(t).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL; weightSum = 2f } }
        val left = side().apply { addView(switchKey); addView(undoKey) }
        val right = side().apply { gravity = Gravity.CENTER_VERTICAL or Gravity.END; addView(backKey); addView(enterKey) }
        val main = LinearLayout(t).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            setPadding(px(10), 0, px(10), 0)
            clipChildren = false; clipToPadding = false
            addView(left, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(dock, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT))
            addView(right, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
        val hairline = View(t).apply { setBackgroundColor(ui.hairline) }
        return LinearLayout(t).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ui.canvas)
            clipChildren = false
            addView(hairline, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, maxOf(1, px(1))))
            // Top: the style words on the left, settings on the right.
            addView(LinearLayout(t).apply {
                orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
                setPadding(px(16), 0, px(8), 0)
                addView(styleWords)
                addView(View(t), LinearLayout.LayoutParams(0, 1, 1f))
                addView(gear, LinearLayout.LayoutParams(px(48), px(48)))
            }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(50)))
            addView(statusRow, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(24)))
            addView(main, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(96)))
            addView(micHint, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(28)))
            setMic(MicButton.State.IDLE)
            drawStyleWords()
            // Android 15 draws the keyboard edge to edge: keep the hint clear of the gesture bar and the system's
            // back / switch-keyboard buttons. Start from the insets the window has now (or the usual navigation
            // bar), so the first layout is already the right height, and lay out again whenever they change: the
            // first show after a dark-mode switch used to keep the shorter height and clip the key row.
            val base = px(6)
            setPadding(0, 0, 0, base + currentNavInset())
            ViewCompat.setOnApplyWindowInsetsListener(this) { v, insets ->
                val nav = insets.getInsets(WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.mandatorySystemGestures())
                val bottom = base + nav.bottom
                if (v.paddingBottom != bottom) {
                    v.setPadding(v.paddingLeft, v.paddingTop, v.paddingRight, bottom)
                    v.post { v.requestLayout(); v.rootView?.requestLayout() }
                }
                insets
            }
        }
    }

    /** The bottom inset the keyboard's window has right now, or the system's navigation bar height. */
    private fun currentNavInset(): Int {
        val live = window?.window?.decorView?.rootWindowInsets?.let {
            WindowInsetsCompat.toWindowInsetsCompat(it)
                .getInsets(WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.mandatorySystemGestures()).bottom
        }
        if (live != null && live > 0) return live
        val id = resources.getIdentifier("navigation_bar_height", "dimen", "android")
        return if (id > 0) resources.getDimensionPixelSize(id) else 0
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        // The service rebuilds the view for the new configuration; make sure it is measured again once shown.
        window?.window?.decorView?.let { dv -> dv.post { ViewCompat.requestApplyInsets(dv); dv.requestLayout() } }
    }

    private lateinit var statusIcon: ImageView
    private lateinit var styleWords: LinearLayout
    private var styleUi: Ui? = null

    /** "Casual · Polished · Verbatim": the style for this app in bold ink; tap another word to change it here. */
    private fun drawStyleWords() {
        if (!::styleWords.isInitialized) return
        val ui = styleUi ?: return
        styleWords.removeAllViews()
        styleWords.addView(ui.words(Style.entries.map { it to it.label }, style, 15f) { picked ->
            if (picked == style) return@words
            style = picked
            editorPkg?.let { Style.save(this@OfflineFlowIME, it, style) }
            styleWords.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
            drawStyleWords()
            say(when (style) {
                Style.CASUAL -> "Casual here \u00b7 relaxed, like you talk"
                Style.POLISHED -> "Polished here \u00b7 clean and complete"
                Style.VERBATIM -> "Verbatim here \u00b7 exactly what you say"
            }, R.drawable.ic_edit)
            warmStyle()
        })
    }

    /** Puts [text] in the status line, with [icon] in the fixed icon slot (empty when null, so text never moves). */
    private fun say(text: String, icon: Int? = null) {
        if (!::status.isInitialized) return
        status.text = text
        if (icon != null) statusIcon.setImageResource(icon) else statusIcon.setImageDrawable(null)
    }

    private fun secs(ms: Long) = if (ms < 1000) "$ms ms" else "%.1f s".format(ms / 1000f)

    /** Sets the dock's look and the hint under it. */
    private fun setMic(state: MicButton.State) {
        if (!::dock.isInitialized) return
        dock.state = state
        micHint.text = when (state) {
            MicButton.State.IDLE -> "Hold to speak \u00b7 tap for hands-free"
            MicButton.State.LISTENING -> "Let go when done"
            MicButton.State.HANDS_FREE -> "Pause or tap to stop"
            MicButton.State.BUSY -> ""
        }
    }

    private fun updateUndo() {
        if (!::undoKey.isInitialized) return
        val raw = lastRaw
        val inserted = lastInserted
        val on = raw != null && inserted != null && Landing.cleanupChanged(raw, inserted)
        undoKey.alpha = if (on) 1f else 0.35f; undoKey.isEnabled = on
    }

    private fun tap(v: View) { v.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP) }

    private fun deleteOne() {
        val ic = currentInputConnection ?: return
        val sel = ic.getSelectedText(0)
        if (!sel.isNullOrEmpty()) ic.commitText("", 1) else ic.deleteSurroundingText(1, 0)
    }

    private fun enter() {
        snapshotField() // the send key may empty the box
        val info = currentInputEditorInfo
        val action = (info?.imeOptions ?: 0) and EditorInfo.IME_MASK_ACTION
        val multiLine = ((info?.inputType ?: 0) and android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE) != 0
        val noEnterAction = ((info?.imeOptions ?: 0) and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
        if (!multiLine && !noEnterAction && action != EditorInfo.IME_ACTION_NONE && action != EditorInfo.IME_ACTION_UNSPECIFIED) {
            currentInputConnection?.performEditorAction(action)
        } else sendKeyChar('\n')
    }

    /** Fires once on press, then repeats while held (backspace). */
    private inner class Repeater(private val action: () -> Unit) : View.OnTouchListener {
        private val handler = android.os.Handler(android.os.Looper.getMainLooper())
        private var view: View? = null
        private val tick = object : Runnable {
            override fun run() { action(); handler.postDelayed(this, 50) }
        }
        @SuppressLint("ClickableViewAccessibility")
        override fun onTouch(v: View, e: MotionEvent): Boolean {
            when (e.action) {
                MotionEvent.ACTION_DOWN -> { view = v; v.isPressed = true; tap(v); action(); handler.postDelayed(tick, 400) }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> { v.isPressed = false; handler.removeCallbacks(tick) }
            }
            return true
        }
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        val practiceBox = attribute?.packageName == packageName && attribute?.privateImeOptions == SandboxDictation.IME_OPTION
        val box = attribute?.let {
            listOf(it.packageName, it.fieldId, it.fieldName, it.inputType, it.privateImeOptions, it.hintText?.toString())
        }
        if (sessions.start(box, practiceBox, restarting)) abandonRecording()
    }

    override fun onFinishInput() {
        sessions.end()
        abandonRecording()
        super.onFinishInput()
    }

    /** Drops a recording still running, live pieces and all: it belongs to a box we've left. */
    private fun abandonRecording() {
        val rec = recorder ?: return
        recorder = null
        rec.stop()
        live?.cancel(); live = null
        handsFree = false
        setMic(MicButton.State.IDLE)
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        // Dark system-bar icons on the light keyboard (the keyboard has its own window).
        window?.window?.let {
            androidx.core.view.WindowCompat.getInsetsController(it, it.decorView).isAppearanceLightNavigationBars =
                !Ui(ContextThemeWrapper(this, R.style.Theme_Hearsay)).dark
        }
        // Back in a field we dictated into (e.g. after fixing a word with another keyboard): learn from it.
        val key = info?.let { "${it.packageName}:${it.fieldId}" }
        learnFrom(key)
        fieldKey = key
        lastRaw = null; lastInserted = null
        setMic(MicButton.State.IDLE); updateUndo()
        editorPkg = info?.packageName
        fieldKey?.let { key ->
            nameCache.put(key, runCatching { namesNearCursor() }.getOrDefault(emptyList()), SystemClock.elapsedRealtime())
        }
        style = Style.forEditor(this, info)
        drawStyleWords()
        when {
            !hasMicPermission() -> say("Open Hearsay to allow the microphone")
            !speechAvailable() -> say("Open Hearsay to download a voice model")
            practice -> say("Practice box. Nothing here is saved or sent.", R.drawable.ic_lock)
            CloudClient.speechOn(this) -> say("Cloud speech is on")
            // The one-pass voice model cleans up by itself; cloud cleanup only applies to a lab engine.
            !models.selected.singlePassCleanup && CloudText.usingPlan(this) -> say("Voice on this phone \u00b7 cleanup by ChatGPT", R.drawable.ic_sparkle)
            !models.selected.singlePassCleanup && CloudText.on(this) -> say("Voice on this phone \u00b7 cloud cleanup")
            else -> say("Ready. Everything stays on this phone.", R.drawable.ic_lock)
        }
        warmUp()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        snapshotField()
        super.onFinishInputView(finishingInput)
        recorder?.stop(); recorder = null
        live?.cancel(); live = null
        nameCache.clear()
        handsFree = false
        setMic(MicButton.State.IDLE)
        // Models stay loaded while the keyboard is hidden: their weights are memory-mapped file
        // pages the system can drop on its own, and reloading made the next dictation slow.
        // Real memory pressure frees them in onTrimMemory.
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (recorder != null) return
        // Only real pressure: UI_HIDDEN and friends are also >= RUNNING_CRITICAL numerically.
        if (level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL || level >= ComponentCallbacks2.TRIM_MEMORY_COMPLETE) {
            Log.i(TAG, "trim memory level=$level, releasing models")
            scope.launch { releaseLlm(); releaseAsr() }
        }
    }

    private suspend fun releaseLlm() = Brain.releaseLlm()

    private suspend fun releaseAsr() = Brain.releaseAsr()

    /** Local model downloaded, or cloud speech configured (which the practice box never uses). */
    private fun speechAvailable() = models.isReady(models.selected) || Brain.cloudSpeech(this, practice)

    /** Local cleanup model downloaded, or cloud cleanup configured. */
    private fun cleanupAvailable(localOnly: Boolean) =
        models.selectedCleanup?.let { models.isReady(it) } == true || Brain.cloudText(this, localOnly)

    override fun onDestroy() {
        scope.cancel()
        super.onDestroy()
    }

    private fun engineForSelected(): SpeechEngine = Brain.engine(models)

    private fun cleanerForSelected(dictionary: Dictionary = Dictionary.load(this)): Cleaner = Brain.cleaner(models, dictionary)

    private fun warmUp() {
        val s = style
        val local = practice
        if (models.isReady(models.selected) && !Brain.cloudSpeech(this, local)) scope.launch(asrDispatcher) {
            runCatching { Brain.warmSpeech(this@OfflineFlowIME, models, s, local) }.onFailure { Log.e(TAG, "speech model load failed", it) }
        }
        if (!Brain.isSinglePassSpeech(this, models, local)) warmStyle()
    }

    /** Loads the cleanup model and evaluates the current style's prompt ahead of use. */
    private fun warmStyle() {
        val s = style
        val local = practice
        if (Brain.isSinglePassSpeech(this, models, local)) {
            scope.launch(asrDispatcher) {
                runCatching { Brain.warmSpeech(this@OfflineFlowIME, models, s, local) }.onFailure { Log.e(TAG, "speech prefix warm failed", it) }
            }
            return
        }
        if (Brain.cloudText(this, local)) return // cloud cleanup: keep the separate local LLM unloaded
        scope.launch(llmDispatcher) {
            runCatching { (cleanerForSelected() as? LlmCleaner)?.apply { openTailOn = dev.offlineflow.Prefs.openTailCleanup(this@OfflineFlowIME) }?.warm(s) }
                .onFailure { Log.e(TAG, "cleanup model load failed", it) }
        }
    }

    private fun onMicTouch(e: MotionEvent): Boolean {
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (dock.state == MicButton.State.BUSY) return true
                if (handsFree) { finishDictation(); return true } // second tap ends hands-free
                micDownAt = SystemClock.elapsedRealtime()
                startDictation()
            }
            MotionEvent.ACTION_UP -> {
                if (recorder == null || handsFree) return true
                if (SystemClock.elapsedRealtime() - micDownAt < TAP_MS) {
                    handsFree = true
                    setMic(MicButton.State.HANDS_FREE)
                } else finishDictation()
            }
            MotionEvent.ACTION_CANCEL -> if (!handsFree) finishDictation()
        }
        return true
    }

    /** TalkBack's double tap can't hold: it starts hands-free, and the next one stops. */
    private fun accessibilityTap() {
        if (dock.state == MicButton.State.BUSY) return
        if (recorder != null) { finishDictation(); return }
        startDictation()
        if (recorder != null) { handsFree = true; setMic(MicButton.State.HANDS_FREE) }
    }

    private fun startDictation() {
        if (!hasMicPermission() || !speechAvailable()) return
        // Models dropped under memory pressure: start loading now, while the user talks.
        val local = practice
        recordingIn = sessions.current
        if (!Brain.isSinglePassSpeech(this, models, local) && (!Brain.engineLoaded(models.selected) || !Brain.cleanerLoaded(models))) warmUp()
        setMic(MicButton.State.LISTENING)
        say("Listening\u2026", R.drawable.ic_mic_line)
        val gate = SpeechGate.create(assets)
        buzz()
        // Names already in the field, for the cleanup model's live stretches (Hearsay Clean + names); the text before the
        // cursor doesn't change while the user talks, so the final pass reads the same names.
        val liveNames = kotlinx.coroutines.CompletableDeferred(runCatching { namesNearCursor() }.getOrDefault(emptyList()))
        val liveNow = Brain.liveSpeech(this, models, scope, style, liveNames, nameCache.get(fieldKey, SystemClock.elapsedRealtime()), local)
            .also { live = it }
        recorder = Recorder(gate, endSilenceMs = Prefs.pauseMs(this), onSpeechEnd = {
            // Mic thread → main. Only hands-free ends on a pause; holding keeps listening.
            dock.post { if (handsFree) finishDictation() }
        }, onLevel = { level -> dock.post { dock.push(level) } },
            onChunk = liveNow?.takeIf { !it.streaming }?.let { l -> { chunk: FloatArray -> l.add(chunk) } },
            endsOnPause = { handsFree },
            onAudio = liveNow?.takeIf { it.streaming }?.let { l -> { c: FloatArray -> l.feed(c) } }).also { it.start() }
    }

    private fun finishDictation() {
        val rec = recorder ?: return
        recorder = null
        handsFree = false
        setMic(MicButton.State.IDLE)
        buzz()
        val upAt = SystemClock.elapsedRealtime()
        val audio = rec.stop()
        val drainMs = SystemClock.elapsedRealtime() - upAt
        val full = rec.full
        val livePauses = if (live != null) rec.chunksSent else -1
        // Streaming (test-104) hands over no pieces: its text comes from the stream itself.
        val liveNow = live?.takeIf { rec.chunksSent > 0 || it.streaming }
        live = null
        val tail = rec.tail
        // Everything below reads and writes the box the recording began in, or nothing.
        val origin = recordingIn?.takeIf { it.here } ?: run { liveNow?.cancel(); return }
        // Captured now: with text selected the dictation replaces it, so nothing is previewed over it.
        val selected = origin.connection()?.getSelectedText(0)?.toString()?.takeIf { it.isNotEmpty() }
        if (!rec.heardSpeech) { liveNow?.cancel(); say("Didn't catch that. Try again a little closer."); return }
        if (audio.size < Recorder.SAMPLE_RATE / 4) { liveNow?.cancel(); say("Too quick. Hold the mic while you talk."); return }
        // Words from the practice box: nothing leaves the phone or is kept.
        val local = origin.practice
        val cloud = CloudClient.from(this)?.takeIf { Brain.cloudSpeech(this, local) }
        say(when {
            !Brain.engineLoaded(models.selected) -> "Warming up\u2026"
            else -> "Writing it down\u2026"
        }, R.drawable.ic_edit)
        val t0 = SystemClock.elapsedRealtime()
        val timing = dev.offlineflow.core.Timing().apply { this.livePauses = livePauses; liveCuts = rec.cutCounts; audioMs = audio.size * 1000L / Recorder.SAMPLE_RATE
            this.upAt = upAt; recorderDrainMs = drainMs; stages["audio_flushed"] = drainMs }
        val cloudAsrModel = Prefs.cloudSpeechModel(this)
        val singlePass = cloud == null && Brain.isSinglePassSpeech(this, models, local)
        // Read once, now, for whichever pass uses them: later the cursor may be in another box.
        val names = runCatching { namesNearCursor() }.getOrDefault(emptyList())
        val preStyle = style
        val pkg = editorPkg
        setMic(MicButton.State.BUSY)
        scope.launch {
          val streamBefore = if (singlePass && selected == null) origin.connection()?.getTextBeforeCursor(2, 0) else null
          var streamedComposing = false
          var streamDone = false
          val firstTokenAt = java.util.concurrent.atomic.AtomicLong(-1L)
          val latestPartial = java.util.concurrent.atomic.AtomicReference<String?>(null)
          val mainHandler = android.os.Handler(android.os.Looper.getMainLooper())
          // The keyboard has moved to another box: this dictation is dropped, not written there.
          fun discard() {
              streamedComposing = false
              say("You left that box, so nothing was inserted")
          }
          val applyPartial = Runnable {
              val ic = origin.connection()
              if (streamDone || ic == null) return@Runnable
              val partial = latestPartial.get() ?: return@Runnable
              if (partial.isEmpty()) return@Runnable
              if ("first_word" !in timing.stages && timing.upAt > 0) {
                  val at = firstTokenAt.get()
                  timing.stages["first_word"] = if (at > 0) at - timing.upAt else (dev.offlineflow.core.Timing.now() - timing.upAt)
              }
              val formatted = withLeadingSpace(
                  if (preStyle == Style.VERBATIM) partial else Continuity.apply(partial, streamBefore),
                  streamBefore,
              )
              ic.setComposingText(formatted, 1)
              streamedComposing = true
          }
          fun stopPartialUpdates() {
              streamDone = true
              mainHandler.removeCallbacks(applyPartial)
              if ("first_word" !in timing.stages && timing.upAt > 0) {
                  val at = firstTokenAt.get()
                  if (at > 0) timing.stages["first_word"] = at - timing.upAt
              }
          }
          fun clearComposingIfStreamed() {
              stopPartialUpdates()
              val ic = origin.connection()
              if (streamedComposing && ic != null) {
                  ic.setComposingText("", 1)
                  ic.finishComposingText()
                  streamedComposing = false
              }
          }
          val onPartial: ((String) -> Unit)? = if (singlePass) { accumulated ->
              if (accumulated.isNotEmpty()) {
                  firstTokenAt.compareAndSet(-1L, dev.offlineflow.core.Timing.now())
                  if (selected == null) {
                      latestPartial.set(accumulated)
                      mainHandler.post(applyPartial)
                  }
              }
          } else null
          try {
            if (!origin.here) { liveNow?.cancel(); discard(); return@launch }
            val raw = try {
                if (cloud != null) {
                    try {
                        withContext(Dispatchers.IO) { cloud.transcribe(audio, cloudAsrModel) }
                    } catch (t: Throwable) {
                        // Cloud failed: fall back to the on-device model when there is one.
                        if (!models.isReady(models.selected)) throw t
                        Log.w(TAG, "cloud transcription failed, using on-device", t)
                        dev.offlineflow.telemetry.Telemetry.problem("cloud transcription failed, using on-device", t)
                        Brain.onAsr(timing) { engineForSelected().transcribe(audio) }
                    }.also { if (timing.asr == 0L) timing.asr = SystemClock.elapsedRealtime() - t0 }
                } else if (singlePass) {
                    Brain.transcribe(
                        this@OfflineFlowIME, models, audio, timing,
                        live = liveNow, tail = tail, style = preStyle, names = names,
                        onPartial = onPartial, localOnly = local,
                    )
                } else liveNow?.finish(tail, timing) ?: Brain.onAsr(timing) {
                    engineForSelected().transcribe(audio)
                }
            } catch (t: Throwable) {
                clearComposingIfStreamed()
                Log.e(TAG, "transcription failed", t)
                if (!local) dev.offlineflow.telemetry.Telemetry.problem("transcription failed", t, mapOf("surface" to "keyboard"), dev.offlineflow.telemetry.Telemetry.Level.ERROR)
                say("Couldn't write that down. ${t.message ?: t.javaClass.simpleName}")
                return@launch
            }
            stopPartialUpdates()
            val asrMs = SystemClock.elapsedRealtime() - t0
            timing.mark("speech_done")
            if (!origin.here) { discard(); return@launch }
            // A snippet trigger on its own inserts the saved text exactly, skipping cleanup.
            Snippets.load(this@OfflineFlowIME).match(raw)?.let { snippet ->
                clearComposingIfStreamed()
                val ic = origin.connection() ?: run { discard(); return@launch }
                val before = ic.getTextBeforeCursor(1, 0)
                val text = withLeadingSpace(snippet, before)
                if (ic.commitText(text, 1)) dock.land()
                lastRaw = withLeadingSpace(raw.trim(), before); lastInserted = text; insertedIn = origin
                say("Snippet added", R.drawable.ic_bolt)
                return@launch
            }
            val s = preStyle
            val useLlm = if (singlePass) s != Style.VERBATIM else (s != Style.VERBATIM && cleanupAvailable(local) && raw.isNotBlank())
            if (!singlePass && useLlm) say("Polishing\u2026", R.drawable.ic_sparkle)
            val t1 = SystemClock.elapsedRealtime()
            val saved = Dictionary.load(this@OfflineFlowIME)
            val screen = Dictionary.exact(names)
            fun fixWords(t: String) = screen.apply(saved.apply(t))
            val heard = fixWords(raw)
            val ctx = this@OfflineFlowIME
            suspend fun local() = Brain.onLlm(timing) {
                when (val c = cleanerForSelected(saved)) {
                    // Live pieces were cleaned with the saved dictionary only (Brain.cleanAhead): match them in that form and
                    // fix on-screen names on the output, as Brain.clean does, so an exact screen-name fix doesn't make every
                    // piece clean again at release.
                    is LlmCleaner -> {
                        val p = liveNow?.pieces
                        val got = if (p != null) c.clean(saved.apply(raw), s, names, p.map { saved.apply(it) }) else c.clean(heard, s, names)
                        Brain.respell(ctx, c, fixWords(got), saved, names)
                            .also { Prefs.recordCleanup(ctx, c.lastStatus); timing.livePieces(c) }
                    }
                    else -> fixWords(rulesFor(heard, s))
                }
            }
            val cleaned = if (singlePass) {
                Brain.clean(ctx, models, raw, s, names, timing, localOnly = local).text
            } else if (s == Style.VERBATIM) RulesCleaner.verbatim(heard) else try {
                if (Brain.cloudText(ctx, local)) try {
                    val began = SystemClock.elapsedRealtime()
                    withContext(Dispatchers.IO) {
                        fixWords(LlmCleaner.cleanWithOrThrow(heard, s) { input, words ->
                            CloudText.chat(ctx, LlmCleaner.cleanupMessages(s, saved.spellings, input, names), words * 2 + 32)
                        })
                    }.also { timing.cloud = true; timing.llm = SystemClock.elapsedRealtime() - began }
                } catch (t: Throwable) {
                    // Offline, plan limit, signed out: fall back to the on-device model (or rules).
                    Log.w(TAG, "cloud cleanup failed, using on-device", t)
                    dev.offlineflow.telemetry.Telemetry.problem("cloud cleanup failed, using on-device", t)
                    cloudNote = t.message
                    local()
                } else local()
            } catch (t: Throwable) {
                Log.e(TAG, "cleanup failed, using rules", t)
                if (!local) dev.offlineflow.telemetry.Telemetry.problem("cleanup failed, using rules", t, mapOf("surface" to "keyboard"), dev.offlineflow.telemetry.Telemetry.Level.ERROR)
                fixWords(rulesFor(heard, s))
            }
            val cleanMs = SystemClock.elapsedRealtime() - t1
            timing.mark("cleanup_done")
            val ms = SystemClock.elapsedRealtime() - t0
            val ic = origin.connection() ?: run { discard(); return@launch }
            // Kept in a local: by the time the logging below runs, [lastInserted] may be another box's.
            var inserted: String? = null
            if (cleaned.isNotEmpty()) {
                val before = if (streamedComposing) streamBefore else ic.getTextBeforeCursor(2, 0)
                val text = withLeadingSpace(if (s == Style.VERBATIM) cleaned else Continuity.apply(cleaned, before), before)
                val committed = ic.commitText(text, 1)
                streamedComposing = false
                timing.mark("inserted")
                lastRaw = withLeadingSpace(if (s == Style.VERBATIM) raw.trim() else Continuity.apply(raw.trim(), before), before)
                lastInserted = text
                insertedIn = origin
                inserted = text
                if (local) { lastDictationId = null; watchedId = null } else startWatch(text)
                if (committed) dock.land()
            } else {
                clearComposingIfStreamed()
            }
            if (cleaned.isEmpty()) say("Didn't catch any words")
            else if (cloudNote != null) say("Done \u00b7 ${secs(ms)} \u00b7 ChatGPT unavailable, cleaned on this phone", R.drawable.ic_check)
            else say("Done \u00b7 ${secs(ms)}" + if (useLlm || s == Style.VERBATIM) "" else " \u00b7 basic cleanup", R.drawable.ic_check)
            cloudNote = null
            Log.i(TAG, "latency=${ms}ms asr=${asrMs}ms cleanup=${cleanMs}ms audio=${audio.size}samples")
            val ins = inserted
            if (ins != null && !local) {
                timing.edges = dev.offlineflow.audio.EdgeEnergy.measure(full)
                // Insert confirmed: the text before the cursor now ends with what was committed.
                if (dev.offlineflow.telemetry.Dictations.wanted(ctx)) for (i in 0 until 6) {
                    val box = origin.connection() ?: break
                    val landed = runCatching { box.getTextBeforeCursor(ins.length, 0)?.toString() == ins }.getOrDefault(false)
                    if (landed) { timing.mark("insert_confirmed"); break }
                    kotlinx.coroutines.delay(30)
                }
                val line = timing.line(ms)
                Prefs.recordTiming(ctx, line)
                val id = dev.offlineflow.telemetry.Dictations.report(ctx, "keyboard", timing, ms, models, s, pkg,
                    raw, ins, cloudSpeech = cloud != null, line = line)
                if (origin.here) { lastDictationId = id; watchedId = id }
                dev.offlineflow.recordings.Recordings.keep(ctx, "keyboard", full, raw, ins, timing, ms, models, s, pkg)
            }
          } finally {
            clearComposingIfStreamed()
            if (recorder == null && dock.state == MicButton.State.BUSY) setMic(MicButton.State.IDLE)
            updateUndo()
          }
        }
    }

    /** The field's whole text (as far as the app shares it) and where the cursor is. */
    private fun fieldText(): Pair<String, Int>? {
        val et = currentInputConnection?.getExtractedText(ExtractedTextRequest(), 0) ?: return null
        val t = et.text?.toString() ?: return null
        return t to et.selectionEnd
    }

    /** Remembers what was just inserted, so a fix the user makes to it later can be learned. */
    private fun startWatch(piece: String) {
        val key = fieldKey ?: return
        val (text, cursor) = fieldText() ?: return
        watchedId = null
        watchedIn = sessions.current
        watch.begin(key, text, cursor - piece.length, piece, SystemClock.elapsedRealtime())
    }

    /** Looks at the watched field as it is now, so a fix is seen before the message is sent and the box empties. */
    private fun snapshotField() {
        val w = watch.watching ?: return
        // [fieldKey] only follows while the keyboard is showing, so also ask whether this is still that box.
        if (fieldKey == null || fieldKey != w || watchedIn?.here != true) return
        val now = fieldText()?.first ?: return
        watch.observe(w, now, SystemClock.elapsedRealtime())
    }

    private fun learnFrom(key: String?) {
        val w = watch.watching ?: return
        // Another field: whatever was seen in the watched one before leaving it still counts.
        val change = if (key == null || key != w) watch.edited(w, null, SystemClock.elapsedRealtime())
            else watch.edited(key, fieldText()?.first, SystemClock.elapsedRealtime())
        watch.clear()
        val id = watchedId
        watchedId = null
        if (change == null) return
        scope.launch {
            val added = withContext(Dispatchers.IO) { runCatching { Learning.learn(this@OfflineFlowIME, change.typed, change.now) }.getOrDefault(emptyList()) }
            id?.let { dev.offlineflow.telemetry.Telemetry.edited(it, change, added) }
            if (added.isNotEmpty()) say(Learning.message(added), R.drawable.ic_book)
        }
    }

    /** Names in the text already in the field (a reply thread, an email you're writing), for spelling. */
    private fun namesNearCursor(): List<String> {
        val before = currentInputConnection?.getTextBeforeCursor(1500, 0)?.toString().orEmpty()
        if (before.isBlank()) return emptyList()
        val common = Words.common(this)
        return ScreenNames.from(listOf(before), { w -> w.lowercase().replace('\u2019', '\'') in common }, limit = 15)
    }

    override fun onUpdateSelection(oldSelStart: Int, oldSelEnd: Int, newSelStart: Int, newSelEnd: Int, candidatesStart: Int, candidatesEnd: Int) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        if (recorder == null && watch.watching != null) snapshotField()
    }

    private fun rulesFor(text: String, s: Style): String {
        val t = RulesCleaner.clean(text)
        return if (s == Style.CASUAL && t.endsWith(".") && t.count { it in ".!?" } == 1) t.dropLast(1) else t
    }

    private fun swapToRaw() {
        val ic = currentInputConnection ?: return
        val ins = lastInserted ?: return
        val raw = lastRaw ?: return
        if (insertedIn?.here == true && ic.getTextBeforeCursor(ins.length, 0)?.toString() == ins) {
            ic.deleteSurroundingText(ins.length, 0)
            ic.commitText(raw, 1)
            lastInserted = raw
            if (!practice) lastDictationId?.let { dev.offlineflow.telemetry.Telemetry.followUp(it, "undo to raw", ins, raw) }
        } else say("The text changed, so I left it alone")
        updateUndo()
    }

    private fun withLeadingSpace(s: String, before: CharSequence?): String =
        if (!before.isNullOrEmpty() && !before.last().isWhitespace()) " $s" else s

    private fun buzz() {
        if (Prefs.haptics(this)) dock.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
    }

    private fun hasMicPermission() =
        checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    companion object {
        private const val TAG = "OfflineFlowIME"
        private const val TAP_MS = 350L
    }
}
