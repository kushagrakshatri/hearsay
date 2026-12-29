package dev.offlineflow.bubble

import android.Manifest
import android.accessibilityservice.AccessibilityService
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.text.TextUtils
import android.util.Log
import android.view.ContextThemeWrapper
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import android.widget.LinearLayout
import android.widget.TextView
import com.google.android.material.color.DynamicColors
import com.google.android.material.color.MaterialColors
import com.google.android.material.R as M
import dev.offlineflow.Prefs
import dev.offlineflow.R
import dev.offlineflow.audio.Recorder
import dev.offlineflow.audio.SpeechGate
import dev.offlineflow.cleanup.Commands
import dev.offlineflow.cleanup.Continuity
import dev.offlineflow.cleanup.CorrectionWatch
import dev.offlineflow.cleanup.ScreenNameCache
import dev.offlineflow.cleanup.ScreenNames
import dev.offlineflow.cleanup.Words
import dev.offlineflow.cleanup.LlmCleaner
import dev.offlineflow.cleanup.Snippets
import dev.offlineflow.cleanup.Style
import dev.offlineflow.cloud.CloudClient
import dev.offlineflow.cloud.CloudText
import dev.offlineflow.core.Brain
import dev.offlineflow.core.Learning
import dev.offlineflow.ime.MicButton
import dev.offlineflow.model.ModelManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.withContext
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.abs

/**
 * The floating mic. When a text field is focused and a keyboard (any keyboard but Hearsay's)
 * is up, a round mic floats just above it. Hold to talk, tap for hands-free, drag to move.
 * Text goes into the focused field through accessibility (set text, or paste as a fallback).
 *
 * It reads the focused field (its app, input type, text and selection) to insert at the cursor
 * and pick the writing style. When "names on screen" is on, it also reads the visible text of
 * the app you're dictating into at the moment you stop talking, keeps only the names in it, and
 * uses them for that one dictation. It watches the field after inserting so a word you fix
 * can be learned. Nothing it reads is stored except the learned word.
 */
class BubbleService : AccessibilityService() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val main = Handler(Looper.getMainLooper())
    private lateinit var models: ModelManager
    private lateinit var wm: WindowManager

    private var root: LinearLayout? = null
    private lateinit var mic: MicButton
    private lateinit var pill: TextView
    private var params: WindowManager.LayoutParams? = null
    private var imeTop = 0

    private var recorder: Recorder? = null

    private var live: dev.offlineflow.core.LiveSpeech? = null
    private var handsFree = false
    private var busy = false
    private var downAt = 0L
    private var downX = 0f; private var downY = 0f
    private var startX = 0; private var startY = 0
    private var dragging = false
    private var lastInserted: String? = null
    private var warmedFor: String? = null
    private var lastEditable: AccessibilityNodeInfo? = null
    // Undo to what you actually said: the raw words for the last cleaned insert.
    private var lastRaw: String? = null
    // Testing diagnostics: the last dictation's id, and the one CorrectionWatch is watching (null: diagnostics off).
    private var lastDictationId: String? = null
    private var watchedId: String? = null
    // Set in onDestroy: a check still queued on the main thread must not put up a bubble nobody owns.
    private var destroyed = false
    private var undoable = false
    // A voice-activity gate made ahead of time, so pressing the mic doesn't stall on loading it.
    @Volatile private var spareGate: SpeechGate? = null
    private var pendingX = 0; private var pendingY = 0
    private var framePosted = false
    private var snap: android.animation.ValueAnimator? = null
    private var lastWhy: String? = null
    private var checkRetriesUsed = 0
    private val nameCache = ScreenNameCache()
    private var prefetchKey: String? = null
    private var nameContentChanged = false
    private val watch = CorrectionWatch()

    override fun onServiceConnected() {
        super.onServiceConnected()
        Log.i(TAG, "connected ${System.identityHashCode(this)}")
        models = ModelManager(this)
        wm = getSystemService(WindowManager::class.java)
        check()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val type = event?.eventType ?: return
        val src = runCatching { event.source }.getOrNull()

        if (type == AccessibilityEvent.TYPE_VIEW_TEXT_CHANGED) {
            // The user typing in the field we just dictated into: note it, learn once they've paused.
            val w = watch.watching
            if (w != null && src != null && src == w && !TargetFinder.isPasswordField(AndroidNodeHandle(src))) {
                // Every change is looked at as it happens, so a fix made right before sending is kept
                // even though the box is empty by the time the user pauses.
                watch.observe(w, current(src).first, SystemClock.elapsedRealtime())
                main.removeCallbacks(learnRunnable)
                main.postDelayed(learnRunnable, LEARN_AFTER_MS)
            }
            val captured = captureLastEditable(src)
            if (root?.visibility != View.VISIBLE || captured == TargetFinder.CaptureResult.Password) {
                scheduleCheck(resetRetries = true)
            }
            return
        }

        // Remember the last text box the user tapped, focused, or moved cursor in, for apps that don't report input focus.
        if (type == AccessibilityEvent.TYPE_VIEW_FOCUSED ||
            type == AccessibilityEvent.TYPE_VIEW_CLICKED ||
            type == AccessibilityEvent.TYPE_VIEW_TEXT_SELECTION_CHANGED
        ) {
            captureLastEditable(src)
        }

        // A new message or a scroll can change the visible names without changing the header sample.
        if (type == AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED ||
            type == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED
        ) {
            nameContentChanged = true
        }

        // Coalesce bursts of focus / window events into one check.
        scheduleCheck(resetRetries = true)
    }

    override fun onInterrupt() {}

    private val checkRunnable = Runnable { check() }
    private val retryRunnable = Runnable { check() }
    private val learnRunnable = Runnable { learnNow() }

    private fun cancelRetries() {
        main.removeCallbacks(retryRunnable)
        checkRetriesUsed = 0
    }

    private fun scheduleCheck(delayMs: Long = CHECK_DEBOUNCE_MS, resetRetries: Boolean = true) {
        if (destroyed) return
        if (resetRetries) cancelRetries()
        main.removeCallbacks(checkRunnable)
        main.postDelayed(checkRunnable, delayMs)
    }

    private fun captureLastEditable(src: AccessibilityNodeInfo?): TargetFinder.CaptureResult<AccessibilityNodeInfo> {
        val result = TargetFinder.findEditableForCapture(src?.let(::AndroidNodeHandle))
        when (result) {
            is TargetFinder.CaptureResult.Editable -> lastEditable = result.node
            TargetFinder.CaptureResult.Password -> lastEditable = null
            TargetFinder.CaptureResult.None -> Unit
        }
        return result
    }

    /** Compares what we inserted with what the user left there, and learns any fixed names. */
    private fun learnNow() {
        main.removeCallbacks(learnRunnable)
        val w = watch.watching ?: return
        val change = watch.edited(w, null, SystemClock.elapsedRealtime())
        watch.clear()
        val id = watchedId
        watchedId = null
        if (change == null) return
        scope.launch {
            val added = withContext(Dispatchers.IO) { runCatching { Learning.learn(this@BubbleService, change.typed, change.now) }.getOrDefault(emptyList()) }
            id?.let { dev.offlineflow.telemetry.Telemetry.edited(it, change, added) }
            if (added.isEmpty()) return@launch
            val msg = Learning.message(added)
            if (root?.visibility == View.VISIBLE) say(msg)
            else android.widget.Toast.makeText(this@BubbleService, "Hearsay: $msg", android.widget.Toast.LENGTH_SHORT).show()
        }
    }

    /** Names and jargon visible in the app being dictated into; empty when the user turned it off. */
    private fun screenNames(node: AccessibilityNodeInfo): List<String> {
        if (!Prefs.screenContext(this)) return emptyList()
        val root = runCatching { node.window?.root }.getOrNull() ?: rootInActiveWindow ?: return emptyList()
        val texts = ArrayList<String>()
        var seen = 0
        fun walk(n: AccessibilityNodeInfo, depth: Int) {
            if (seen++ > 800 || depth > 30) return
            if (TargetFinder.isPasswordField(AndroidNodeHandle(n))) return
            if (n.isVisibleToUser) {
                n.text?.toString()?.takeIf { it.isNotBlank() }?.let { texts += it }
                n.contentDescription?.toString()?.takeIf { it.isNotBlank() && it.length < 120 }?.let { texts += it }
            }
            for (i in 0 until minOf(n.childCount, 80)) n.getChild(i)?.let { walk(it, depth + 1) }
        }
        walk(root, 0)
        val common = Words.common(this)
        return ScreenNames.from(texts, { w -> w.lowercase().replace('\u2019', '\'') in common })
    }

    /** Shows the bubble above the keyboard when there's a field to dictate into, hides it otherwise. */
    private fun check() {
        if (destroyed || recorder != null || busy || dragging) return
        val ime = findImeWindow()
        val resolved = runCatching { resolveTarget(imeVisible = ime != null) }
            .getOrDefault(TargetFinder.ResolveResult.none())
        val target = resolved.target
        if (watch.watching != null && target != watch.watching) learnNow()
        val bubbleOn = Prefs.bubbleOn(this)
        val hearsayIme = hearsayKeyboardActive()
        val micAllowed = hasMic()
        val speechReady = models.isReady(models.selected) || CloudClient.speechOn(this)
        val why = when {
            ime == null -> null // no keyboard up: nothing to explain
            !bubbleOn -> "the floating mic is switched off"
            hearsayIme -> "the Hearsay keyboard is in use, so its own mic shows instead"
            !micAllowed -> "the microphone isn't allowed yet"
            !speechReady -> "no voice model is downloaded"
            target == null -> "the app didn't report a text box it lets Hearsay type into" +
                (if (resolved.passwordBlocked) " (it's a password box)" else "")
            else -> ""
        }
        if (why != null) note(why)
        val preconditionsMet = bubbleOn && !hearsayIme && micAllowed && speechReady
        if (target == null || ime == null || !preconditionsMet) {
            nameCache.clear()
            prefetchKey = null
            hide()
            if (preconditionsMet) {
                val retryDelay = TargetFinder.nextRetryDelayMs(
                    imeVisible = ime != null,
                    hasTarget = target != null,
                    passwordBlocked = resolved.passwordBlocked,
                    retriesUsed = checkRetriesUsed,
                    shown = false,
                )
                if (retryDelay != null) {
                    checkRetriesUsed++
                    main.removeCallbacks(retryRunnable)
                    main.postDelayed(retryRunnable, retryDelay)
                } else {
                    main.removeCallbacks(retryRunnable)
                }
            } else {
                cancelRetries()
            }
            return
        }
        val imeRoot = runCatching { ime.window.root }.getOrNull()?.let(::AndroidNodeHandle)
        imeTop = TargetFinder.computeImeTop(ime.bounds, imeRoot, resources.displayMetrics.heightPixels)
        show()
        warm(target)
        prefetchScreenNames(target)
    }

    /**
     * Identity of the screen currently on display. Package and window id stay the same when the
     * user opens another chat in that window, so the title and a short header sample are included.
     */
    private fun screenKey(node: AccessibilityNodeInfo): String {
        val window = runCatching { node.window }.getOrNull()
        val root = runCatching { window?.root }.getOrNull()
        return ScreenNameCache.screenKey(
            packageName = node.packageName?.toString(),
            windowId = node.windowId,
            windowTitle = window?.title?.toString(),
            paneTitle = root?.paneTitle?.toString(),
            header = headerSample(root),
        )
    }

    /** First few short, non-editable labels near the top of the window. Cheap, and skips the composer. */
    private fun headerSample(root: AccessibilityNodeInfo?): String {
        if (root == null) return ""
        val bits = ArrayList<String>(6)
        fun walk(n: AccessibilityNodeInfo, depth: Int) {
            if (bits.size >= 6 || depth > 4) return
            if (!n.isEditable && n.isVisibleToUser) {
                val text = n.text?.toString()?.trim().orEmpty()
                val label = when {
                    text.length in 2..48 -> text
                    else -> n.contentDescription?.toString()?.trim().orEmpty().takeIf { it.length in 2..48 }.orEmpty()
                }
                if (label.isNotEmpty()) bits += label
            }
            for (i in 0 until minOf(n.childCount, 12)) {
                if (bits.size >= 6) return
                n.getChild(i)?.let { walk(it, depth + 1) }
            }
        }
        walk(root, 0)
        return bits.joinToString("|")
    }

    /** Pre-read names when a field is focused so mic press can use last-known names for this screen. */
    private fun prefetchScreenNames(node: AccessibilityNodeInfo) {
        if (!Prefs.screenContext(this)) {
            nameCache.clear()
            prefetchKey = null
            return
        }
        val key = screenKey(node)
        val refresh = ScreenNameCache.shouldPrefetch(
            cachedKey = prefetchKey,
            currentKey = key,
            cachedNamesEmpty = nameCache.get(key).isEmpty(),
            contentChanged = nameContentChanged,
        )
        if (!refresh) return
        if (key != prefetchKey) nameCache.clear()
        nameContentChanged = false
        prefetchKey = key
        scope.launch(Dispatchers.Default) {
            val names = runCatching { screenNames(node) }.getOrDefault(emptyList())
            if (prefetchKey == key) nameCache.put(key, names)
        }
    }

    private data class ImeWindowInfo(
        val window: AccessibilityWindowInfo,
        val bounds: TargetFinder.NodeBounds,
    )

    private fun findImeWindow(): ImeWindowInfo? = runCatching {
        for (w in windows) {
            if (w.type != AccessibilityWindowInfo.TYPE_INPUT_METHOD) continue
            val r = Rect()
            w.getBoundsInScreen(r)
            val bounds = TargetFinder.NodeBounds(r.left, r.top, r.right, r.bottom)
            if (TargetFinder.isValidImeBounds(bounds)) return@runCatching ImeWindowInfo(w, bounds)
        }
        null
    }.getOrNull()

    private fun resolveTarget(imeVisible: Boolean): TargetFinder.ResolveResult<AccessibilityNodeInfo> {
        val directFocus = runCatching { findFocus(AccessibilityNodeInfo.FOCUS_INPUT) }
            .getOrNull()?.let(::AndroidNodeHandle)
        val activeRoot = runCatching { rootInActiveWindow }.getOrNull()?.let(::AndroidNodeHandle)
        val appWindows = runCatching {
            windows.mapNotNull { w ->
                if (w.type != AccessibilityWindowInfo.TYPE_APPLICATION) return@mapNotNull null
                val windowRoot = runCatching { w.root }.getOrNull() ?: return@mapNotNull null
                TargetFinder.AppWindow(
                    windowId = w.id,
                    isActive = w.isActive,
                    root = AndroidNodeHandle(windowRoot),
                )
            }
        }.getOrDefault(emptyList())
        val last = lastEditable?.let(::AndroidNodeHandle)
        return TargetFinder.resolve(
            directInputFocus = directFocus,
            rootInActiveWindow = activeRoot,
            appWindows = appWindows,
            lastEditable = last,
            imeVisible = imeVisible,
        )
    }

    /**
     * The focused, editable, non-password field, or null. Delegates to [TargetFinder] so Compose,
     * WebView, Flutter, React Native, dialogs, and classic Views resolve consistently.
     */
    private fun target(): AccessibilityNodeInfo? =
        runCatching { resolveTarget(imeVisible = findImeWindow() != null).target }.getOrNull()

    private fun focusIsPassword(): Boolean =
        runCatching { resolveTarget(imeVisible = findImeWindow() != null).passwordBlocked }.getOrDefault(false)

    private class AndroidNodeHandle(
        override val raw: AccessibilityNodeInfo,
    ) : TargetFinder.NodeHandle<AccessibilityNodeInfo> {
        override val isEditable: Boolean get() = runCatching { raw.isEditable }.getOrDefault(false)
        override val isPassword: Boolean get() = runCatching { raw.isPassword }.getOrDefault(false)
        override val isFocused: Boolean get() = runCatching { raw.isFocused }.getOrDefault(false)
        override val isAccessibilityFocused: Boolean get() = runCatching { raw.isAccessibilityFocused }.getOrDefault(false)
        override val isFocusable: Boolean get() = runCatching { raw.isFocusable }.getOrDefault(false)
        override val isVisibleToUser: Boolean get() = runCatching { raw.isVisibleToUser }.getOrDefault(false)
        override val className: String? get() = runCatching { raw.className?.toString() }.getOrNull()
        override val inputType: Int get() = runCatching { raw.inputType }.getOrDefault(TargetFinder.TYPE_NULL)
        override val textSelectionStart: Int get() = runCatching { raw.textSelectionStart }.getOrDefault(-1)
        override val windowId: Int get() = runCatching { raw.windowId }.getOrDefault(TargetFinder.UNSET_WINDOW_ID)
        override val childCount: Int get() = runCatching { raw.childCount }.getOrDefault(0)
        override val actionIds: Set<Int>
            get() = runCatching { raw.actionList.mapTo(HashSet()) { it.id } }.getOrDefault(emptySet())

        override fun childAt(index: Int): TargetFinder.NodeHandle<AccessibilityNodeInfo>? =
            runCatching { raw.getChild(index) }.getOrNull()?.let(::AndroidNodeHandle)

        override fun parent(): TargetFinder.NodeHandle<AccessibilityNodeInfo>? =
            runCatching { raw.parent }.getOrNull()?.let(::AndroidNodeHandle)

        override fun refresh(): Boolean =
            runCatching { raw.refresh() }.getOrDefault(false)

        override fun findInputFocus(): TargetFinder.NodeHandle<AccessibilityNodeInfo>? =
            runCatching { raw.findFocus(AccessibilityNodeInfo.FOCUS_INPUT) }.getOrNull()?.let(::AndroidNodeHandle)

        override fun bounds(): TargetFinder.NodeBounds {
            val r = Rect()
            runCatching { raw.getBoundsInScreen(r) }
            return TargetFinder.NodeBounds(r.left, r.top, r.right, r.bottom)
        }

        override fun sameAs(other: TargetFinder.NodeHandle<AccessibilityNodeInfo>): Boolean =
            runCatching { raw == other.raw }.getOrDefault(false)
    }

    /** Saves why the mic did or didn't show in the app in front, for Settings to explain. */
    private fun note(why: String) {
        val pkg = runCatching { rootInActiveWindow?.packageName?.toString() }.getOrNull() ?: return
        if (pkg == packageName && why.isEmpty()) return
        val line = "$pkg|$why"
        if (line == lastWhy) return
        lastWhy = line
        Prefs.setBubbleWhy(this, line)
    }

    private fun hearsayKeyboardActive() =
        Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)?.startsWith("$packageName/") == true

    private fun hasMic() = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    // ------------------------------------------------------------------ the bubble

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    @SuppressLint("ClickableViewAccessibility")
    private fun show() {
        if (destroyed) return
        if (root == null) {
            val t = DynamicColors.wrapContextIfAvailable(ContextThemeWrapper(this, R.style.Theme_Hearsay))
            fun c(attr: Int) = MaterialColors.getColor(t, attr, Color.GRAY)
            mic = MicButton(t).apply {
                idleColor = c(M.attr.colorPrimary); iconColor = c(M.attr.colorOnPrimary)
                activeColor = c(M.attr.colorError); busyColor = c(M.attr.colorPrimary)
                elevation = dp(6).toFloat()
                setOnTouchListener(::onTouch)
            }
            pill = TextView(t).apply {
                textSize = 13f; setTextColor(c(M.attr.colorOnSurface)); maxLines = 2; ellipsize = TextUtils.TruncateAt.END
                maxWidth = dp(220); visibility = View.GONE; elevation = dp(4).toFloat()
                setPadding(dp(14), dp(8), dp(14), dp(8))
                setOnClickListener { if (undoable) undoToRaw() }
                background = GradientDrawable().apply { cornerRadius = dp(18).toFloat(); setColor(c(M.attr.colorSurfaceContainerHighest)) }
            }
            root = LinearLayout(t).apply {
                orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(6), dp(6), dp(6), dp(6))
                addView(pill, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT)
                    .apply { marginEnd = dp(8) })
                addView(mic, LinearLayout.LayoutParams(dp(SIZE_DP), dp(SIZE_DP)))
            }
            params = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT, WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT,
            ).apply { gravity = Gravity.TOP or Gravity.END }
            place()
            runCatching { wm.addView(root, params) }.onFailure { Log.e(TAG, "overlay failed", it); root = null; return }
        } else {
            place(); runCatching { wm.updateViewLayout(root, params) }
        }
        root?.visibility = View.VISIBLE
        cancelRetries()
        prepGate()
        reportMicSpot()
    }

    /** Debug builds only: where the mic sits on screen, so the launch-video script can press it. */
    private fun reportMicSpot() {
        val dir = dev.offlineflow.audio.Recorder.demoDir ?: return
        mic.postDelayed({
            val loc = IntArray(2); mic.getLocationOnScreen(loc)
            runCatching { java.io.File(dir, "bubble.txt").writeText("${loc[0] + mic.width / 2} ${loc[1] + mic.height / 2}") }
        }, 400)
    }

    private fun prepGate() {
        if (spareGate != null) return
        scope.launch(Dispatchers.Default) { if (spareGate == null) spareGate = SpeechGate.create(assets) }
    }

    /** x from the right edge; y relative to the keyboard's top so it rides above any keyboard height. */
    private fun place() {
        val p = params ?: return
        p.x = Prefs.bubbleX(this).takeIf { it >= 0 } ?: dp(8)
        val dy = Prefs.bubbleDy(this).takeIf { it != Int.MIN_VALUE } ?: -dp(SIZE_DP + 20 + TOOLBAR_DP)
        p.y = (imeTop + dy).coerceIn(dp(48), (imeTop - dp(SIZE_DP)).coerceAtLeast(dp(48)))
    }

    private fun hide() {
        val r = root ?: return
        if (r.visibility != View.VISIBLE) return
        r.visibility = View.GONE
        // Models stay loaded while hidden: their weights are memory-mapped file pages the system
        // can drop without us, and reloading them made the first dictation after a break slow.
        // Real memory pressure frees them in onTrimMemory.
    }

    private fun say(msg: String?, holdMs: Long = 2500) {
        if (root == null) return
        undoable = false
        main.removeCallbacks(clearPill)
        if (msg == null) { pill.visibility = View.GONE; return }
        pill.text = msg; pill.visibility = View.VISIBLE
        if (holdMs > 0) main.postDelayed(clearPill, holdMs)
    }
    private val clearPill = Runnable { undoable = false; if (root != null) pill.visibility = View.GONE }

    /** Swaps the last cleaned insert for the words exactly as heard (the keyboard's undo key, for the bubble). */
    private fun undoToRaw() {
        undoable = false
        val ins = lastInserted ?: return
        val raw = lastRaw ?: return
        val node = target() ?: run { say("Tap the text box first"); return }
        node.refresh()
        val (text, sel) = current(node)
        if (!text.substring(0, sel.first).endsWith(ins)) { say("The text changed, so I left it alone"); return }
        val start = sel.first - ins.length
        val piece = if (ins.startsWith(" ")) " $raw" else raw
        val ok = node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text.substring(0, start) + piece + text.substring(sel.last))
        })
        if (!ok) { say("This app won't let me swap it"); return }
        val cursor = start + piece.length
        node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, Bundle().apply {
            putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, cursor)
            putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, cursor)
        })
        lastInserted = piece; lastRaw = null; watch.clear()
        lastDictationId?.let { dev.offlineflow.telemetry.Telemetry.followUp(it, "undo to raw", ins, piece) }
        say("Back to what you said")
    }

    private fun warm(node: AccessibilityNodeInfo) {
        val pkg = node.packageName?.toString()
        if (warmedFor == pkg && Brain.engineLoaded(models.selected)) return
        warmedFor = pkg
        preload(Style.forApp(this, pkg, node.inputType))
    }

    /** Loads the speech model and the cleanup model with [style]'s prompt, if they aren't already. */
    private fun preload(style: Style) {
        if (models.isReady(models.selected) && !CloudClient.speechOn(this)) scope.launch(Brain.asr) {
            runCatching { Brain.warmSpeech(this@BubbleService, models, style) }.onFailure { Log.e(TAG, "speech warm-up failed", it) }
        }
        if (!CloudText.on(this) && style != Style.VERBATIM && !Brain.isSinglePassSpeech(this, models)) scope.launch(Brain.llm) {
            runCatching { (Brain.cleaner(models, dev.offlineflow.cleanup.Dictionary.load(this@BubbleService)) as? LlmCleaner)?.apply { openTailOn = dev.offlineflow.Prefs.openTailCleanup(this@BubbleService) }?.warm(style) }
                .onFailure { Log.e(TAG, "cleanup warm-up failed", it) }
        }
    }

    // ------------------------------------------------------------------ touch: hold, tap, drag

    private fun onTouch(v: View, e: MotionEvent): Boolean {
        val slop = ViewConfiguration.get(this).scaledTouchSlop * 2
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (busy) return true
                if (handsFree) { finish(); return true }
                downAt = SystemClock.elapsedRealtime(); downX = e.rawX; downY = e.rawY
                snap?.cancel(); snap = null
                startX = params?.x ?: 0; startY = params?.y ?: 0
                dragging = false
                startListening()
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && !handsFree && (abs(e.rawX - downX) > slop || abs(e.rawY - downY) > slop)) {
                    dragging = true; cancelListening()
                    mic.animate().scaleX(1.12f).scaleY(1.12f).setDuration(120).start()
                }
                if (dragging) {
                    // One window move per frame, however many touch events arrive.
                    pendingX = (startX - (e.rawX - downX)).toInt().coerceAtLeast(0)
                    pendingY = (startY + (e.rawY - downY)).toInt().coerceAtLeast(dp(48))
                    if (!framePosted) {
                        framePosted = true
                        android.view.Choreographer.getInstance().postFrameCallback {
                            framePosted = false
                            params?.let { p -> p.x = pendingX; p.y = pendingY; runCatching { wm.updateViewLayout(root, p) } }
                        }
                    }
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (dragging) {
                    mic.animate().scaleX(1f).scaleY(1f).setDuration(120).start()
                    params?.let { p -> p.x = pendingX; p.y = pendingY }
                    snapToEdge()
                    return true
                }
                if (recorder == null || handsFree) return true
                if (e.actionMasked == MotionEvent.ACTION_UP && SystemClock.elapsedRealtime() - downAt < TAP_MS) {
                    handsFree = true; mic.state = MicButton.State.HANDS_FREE
                    say("Listening\u2026 pause or tap to stop", 0)
                } else finish()
            }
        }
        return true
    }

    private fun startListening() {
        if (!hasMic()) { say("Open Hearsay to allow the microphone"); return }
        learnNow()
        // Models dropped under memory pressure: start loading now, while the user talks.
        if (!Brain.isSinglePassSpeech(this, models) && (!Brain.engineLoaded(models.selected) || !Brain.cleanerLoaded(models))) target()?.let { n ->
            preload(Style.forApp(this, n.packageName?.toString(), n.inputType))
        }
        mic.state = MicButton.State.LISTENING
        buzz()
        val gate = spareGate ?: SpeechGate.create(assets)
        spareGate = null; prepGate()
        val liveStyle = target()?.let { Style.forApp(this, it.packageName?.toString(), it.inputType) } ?: Style.POLISHED
        // Names on screen for the cleanup model's live stretches (Hearsay Clean + names), read off the main thread.
        val targetNode = target()
        val key = targetNode?.let { screenKey(it) }
        val cached = nameCache.get(key)
        val liveNames = targetNode?.let { n ->
            scope.async(Dispatchers.Default) {
                runCatching { screenNames(n) }.getOrDefault(emptyList()).also { if (key != null) nameCache.put(key, it) }
            }
        }
        val liveNow = Brain.liveSpeech(this, models, scope, liveStyle, liveNames, cached).also { live = it }
        recorder = Recorder(gate, endSilenceMs = Prefs.pauseMs(this), onSpeechEnd = {
            mic.post { if (handsFree) finish() }
        }, onLevel = { level -> mic.post { mic.push(level) } },
            onChunk = liveNow?.takeIf { !it.streaming }?.let { l -> { chunk: FloatArray -> l.add(chunk) } },
            endsOnPause = { handsFree },
            onAudio = liveNow?.takeIf { it.streaming }?.let { l -> { c: FloatArray -> l.feed(c) } }).also { it.start() }
    }

    /** Glides to the nearer side of the screen after a drag, then saves the spot. */
    private fun snapToEdge() {
        val p = params ?: run { dragging = false; scheduleCheck(); return }
        val w = root?.width ?: 0
        val screenW = resources.displayMetrics.widthPixels
        val margin = dp(8)
        val target = if (p.x + w / 2 > screenW / 2) (screenW - w - margin).coerceAtLeast(margin) else margin
        snap = android.animation.ValueAnimator.ofInt(p.x, target).apply {
            duration = 220
            interpolator = android.view.animation.DecelerateInterpolator()
            addUpdateListener { a -> p.x = a.animatedValue as Int; runCatching { wm.updateViewLayout(root, p) } }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) {
                    dragging = false; snap = null
                    Prefs.setBubblePos(this@BubbleService, p.x, p.y - imeTop)
                    scheduleCheck()
                }
            })
            start()
        }
    }

    private fun cancelListening() {
        // Stopping waits on the mic thread; do it off the main thread so the drag stays smooth.
        recorder?.let { r -> scope.launch(Dispatchers.Default) { r.stop() } }
        live?.cancel()
        recorder = null; handsFree = false; live = null
        mic.state = MicButton.State.IDLE; say(null)
        scheduleCheck()
    }

    private fun finish() {
        val rec = recorder ?: return
        recorder = null; handsFree = false
        val upAt = SystemClock.elapsedRealtime()
        buzz()
        val audio = rec.stop()
        val drainMs = SystemClock.elapsedRealtime() - upAt
        val full = rec.full
        val livePauses = if (live != null) rec.chunksSent else -1
        // Streaming (test-104) hands over no pieces: its text comes from the stream itself.
        val liveNow = live?.takeIf { rec.chunksSent > 0 || it.streaming }
        live = null
        val tail = rec.tail
        if (!rec.heardSpeech || audio.size < Recorder.SAMPLE_RATE / 4) {
            liveNow?.cancel()
            mic.state = MicButton.State.IDLE
            say(if (!rec.heardSpeech) "Didn't catch that" else "Hold the mic while you talk")
            scheduleCheck()
            return
        }
        busy = true; mic.state = MicButton.State.BUSY
        say(if (Brain.engineLoaded(models.selected)) "Writing it down\u2026" else "Warming up\u2026", 0)
        val t0 = SystemClock.elapsedRealtime()
        val timing = dev.offlineflow.core.Timing().apply { this.livePauses = livePauses; liveCuts = rec.cutCounts; this.upAt = upAt; recorderDrainMs = drainMs; stages["audio_flushed"] = drainMs }
        // Read the names on screen while the speech model works.
        val names = target()?.let { n -> scope.async(Dispatchers.Default) { runCatching { screenNames(n) }.getOrDefault(emptyList()) } }
        scope.launch {
            val singlePass = Brain.isSinglePassSpeech(this@BubbleService, models)
            val streamNode = if (singlePass) target()?.also { it.refresh() } else null
            val preStyle = if (singlePass) streamNode?.let { Style.forApp(this@BubbleService, it.packageName?.toString(), it.inputType) } ?: Style.POLISHED else Style.POLISHED
            val preNames = if (singlePass) names?.await().orEmpty() else emptyList()
            val baseState = streamNode?.let { current(it) }
            val canPreview = singlePass && streamNode != null && baseState != null && baseState.second.first == baseState.second.last
            val baseText = baseState?.first.orEmpty()
            val baseSel = baseState?.second ?: (0..0)
            val previewBefore = if (canPreview) baseText.substring(0, baseSel.first).takeLast(2) else ""

            var previewOk = canPreview
            var previewed = false
            var streamDone = false
            var lastPreviewAt = 0L
            var previewScheduled = false
            val firstTokenAt = java.util.concurrent.atomic.AtomicLong(-1L)
            val latestPartial = java.util.concurrent.atomic.AtomicReference<String?>(null)

            val applyPreview = object : Runnable {
                override fun run() {
                    previewScheduled = false
                    if (streamDone || !previewOk || streamNode == null) return
                    val partial = latestPartial.get() ?: return
                    if (partial.isEmpty()) return
                    if ("first_word" !in timing.stages && timing.upAt > 0) {
                        val at = firstTokenAt.get()
                        timing.stages["first_word"] = if (at > 0) at - timing.upAt else (dev.offlineflow.core.Timing.now() - timing.upAt)
                    }
                    val formatted = if (preStyle == Style.VERBATIM) partial else Continuity.apply(partial, previewBefore)
                    if (previewPut(streamNode, baseText, baseSel, formatted, spaced = true)) {
                        previewed = true
                        lastPreviewAt = SystemClock.elapsedRealtime()
                    } else {
                        previewOk = false
                    }
                }
            }
            fun stopPendingPreview() {
                streamDone = true
                main.removeCallbacks(applyPreview)
                previewScheduled = false
                if ("first_word" !in timing.stages && timing.upAt > 0) {
                    val at = firstTokenAt.get()
                    if (at > 0) timing.stages["first_word"] = at - timing.upAt
                }
            }
            fun restorePreviewIfNeeded() {
                stopPendingPreview()
                if (previewed && streamNode != null) {
                    restoreField(streamNode, baseText, baseSel)
                    previewed = false
                }
            }
            val onPartial: ((String) -> Unit)? = if (singlePass) { accumulated ->
                if (accumulated.isNotEmpty()) {
                    val isFirst = firstTokenAt.compareAndSet(-1L, dev.offlineflow.core.Timing.now())
                    if (canPreview) {
                        latestPartial.set(accumulated)
                        main.post {
                            if (streamDone || !previewOk) return@post
                            if (isFirst || lastPreviewAt == 0L) {
                                main.removeCallbacks(applyPreview)
                                previewScheduled = false
                                applyPreview.run()
                            } else {
                                val elapsed = SystemClock.elapsedRealtime() - lastPreviewAt
                                if (elapsed >= PREVIEW_THROTTLE_MS) {
                                    main.removeCallbacks(applyPreview)
                                    previewScheduled = false
                                    applyPreview.run()
                                } else if (!previewScheduled) {
                                    previewScheduled = true
                                    main.postDelayed(applyPreview, PREVIEW_THROTTLE_MS - elapsed)
                                }
                            }
                        }
                    }
                }
            } else null

            try {
                Log.i(TAG, "transcribe ${audio.size} samples on ${System.identityHashCode(this@BubbleService)}")
                val raw = try {
                    Brain.transcribe(
                        this@BubbleService, models, audio, timing, liveNow, tail, preStyle, preNames,
                        onPartial = onPartial,
                    )
                } catch (t: Throwable) {
                    restorePreviewIfNeeded()
                    Log.e(TAG, "transcription failed", t)
                    dev.offlineflow.telemetry.Telemetry.problem("transcription failed", t, mapOf("surface" to "floating mic"), dev.offlineflow.telemetry.Telemetry.Level.ERROR)
                    say("Couldn't write that down"); return@launch
                }
                stopPendingPreview()
                timing.mark("speech_done")
                val node: AccessibilityNodeInfo
                val text: String
                val sel: IntRange
                if (previewed && streamNode != null) {
                    node = streamNode
                    text = baseText
                    sel = baseSel
                } else {
                    node = target() ?: run { say("Tap a text box first"); return@launch }
                    node.refresh()
                    val cur = current(node)
                    text = cur.first
                    sel = cur.second
                }
                val selected = if (sel.first != sel.last) text.substring(sel.first, sel.last) else null

                if (selected == null && Commands.isScratch(raw)) {
                    restorePreviewIfNeeded()
                    scratch(node, text, sel)
                    return@launch
                }
                if (selected != null && Commands.forSelection(raw)) {
                    if (!Brain.cleanupAvailable(this@BubbleService, models)) { say("Voice edits need cleanup on"); return@launch }
                    if (Brain.editsNeedBiggerModel(this@BubbleService, models)) { say("Voice edits need Balanced or Best downloaded"); return@launch }
                    val instruction = Commands.instruction(raw)
                    say("${instruction.replaceFirstChar { it.uppercase() }}\u2026", 0)
                    val edited = Brain.edit(this@BubbleService, models, selected, instruction)
                        ?: run { say("Couldn't do \u201c$instruction\u201d"); return@launch }
                    put(node, text, sel, edited, spaced = false); say("Done"); return@launch
                }
                Snippets.load(this@BubbleService).match(raw)?.let { snippet ->
                    put(node, text, sel, snippet, spaced = true); previewed = false; watch.clear(); say("Snippet added"); return@launch
                }
                val style = Style.forApp(this@BubbleService, node.packageName?.toString(), node.inputType)
                if (!singlePass && style != Style.VERBATIM && Brain.cleanupAvailable(this@BubbleService, models)) say("Polishing\u2026", 0)
                val cleaned = Brain.clean(this@BubbleService, models, raw, style, if (singlePass) preNames else names?.await().orEmpty(), timing, liveNow?.pieces)
                timing.mark("cleanup_done")
                if (cleaned.text.isBlank()) {
                    restorePreviewIfNeeded()
                    say("Didn't catch any words")
                    return@launch
                }
                val before = text.substring(0, sel.first).takeLast(2)
                val out = if (style == Style.VERBATIM) cleaned.text else Continuity.apply(cleaned.text, before)
                put(node, text, sel, out, spaced = true)
                previewed = false
                timing.mark("inserted")
                val ms = SystemClock.elapsedRealtime() - t0
                timing.edges = dev.offlineflow.audio.EdgeEnergy.measure(full) // after the text is in: off the measured path
                // Insert confirmed: the field's own text now holds what was put there (set-text or the paste fallback).
                // Usually true on the first read (set-text is synchronous); waits at most ~200 ms for a paste or a slow app.
                if (dev.offlineflow.telemetry.Dictations.wanted(this@BubbleService)) for (i in 0 until 6) {
                    val landed = runCatching { node.refresh(); node.text?.toString()?.contains(out.trim()) == true }.getOrDefault(false)
                    if (landed) { timing.mark("insert_confirmed"); break }
                    kotlinx.coroutines.delay(40)
                }
                timing.line(ms).let { line ->
                    Log.i(TAG, "timing $line"); dev.offlineflow.Prefs.recordTiming(this@BubbleService, line)
                    val cloudSpeech = dev.offlineflow.cloud.CloudClient.from(this@BubbleService)
                        ?.takeIf { dev.offlineflow.cloud.CloudClient.speechOn(this@BubbleService) } != null
                    lastDictationId = dev.offlineflow.telemetry.Dictations.report(this@BubbleService, "floating mic", timing, ms, models,
                        style, node.packageName?.toString(), raw, out, cloudSpeech = cloudSpeech, line = line)
                    watchedId = lastDictationId
                    dev.offlineflow.recordings.Recordings.keep(this@BubbleService, "floating mic", full, raw, out, timing, ms, models,
                        style, node.packageName?.toString())
                }
                // Demo footage comes from a slow emulator; the edit marks the trimmed wait, so leave out its timing.
                val done = if (Recorder.demoDir != null) "Done" else "Done \u00b7 " + if (ms < 1000) "$ms ms" else "%.1f s".format(ms / 1000f)
                val rawText = raw.trim()
                if (style != Style.VERBATIM && out.trim() != rawText && rawText.isNotEmpty()) {
                    lastRaw = rawText
                    say("$done \u00b7 tap for original", 5000)
                    undoable = true
                } else { lastRaw = null; say(done) }
            } finally {
                restorePreviewIfNeeded()
                busy = false
                mic.state = MicButton.State.IDLE
                scheduleCheck()
            }
        }
    }

    // ------------------------------------------------------------------ inserting

    /** The field's real text (not its hint) and selection; no cursor means the end. */
    private fun current(node: AccessibilityNodeInfo): Pair<String, IntRange> {
        val raw = node.text?.toString().orEmpty()
        val text = if (looksLikeHint(node, raw)) "" else raw
        var s = node.textSelectionStart; var e = node.textSelectionEnd
        if (s < 0 || e < 0 || s > text.length || e > text.length) { s = text.length; e = text.length }
        return text to (minOf(s, e)..maxOf(s, e))
    }

    /**
     * Some apps (WhatsApp, for one) report an empty box's placeholder as its text without
     * flagging it as a hint, so "Message" would end up in front of what you said.
     */
    private val PLACEHOLDER = Regex("""(?i)((type|write|send|enter|add)\s+)?((a|an|your)\s+)?(message|reply|comment|caption|text|note|search)(\.\.\.|\u2026)?""")

    private fun looksLikeHint(node: AccessibilityNodeInfo, raw: String): Boolean {
        if (raw.isEmpty()) return false
        if (node.isShowingHintText) return true
        val r = raw.trim()
        if (r.equals(node.hintText?.toString()?.trim(), true)) return true
        if (r.equals(node.contentDescription?.toString()?.trim(), true)) return true
        if (r.equals(node.tooltipText?.toString()?.trim(), true)) return true
        // Cursor at the very start of a short placeholder-looking phrase, e.g. "Message", "Type a message".
        val atStart = node.textSelectionStart <= 0 && node.textSelectionEnd <= 0
        return atStart && r.length <= 40 && PLACEHOLDER.matches(r)
    }

    /** Lightweight live preview write using ONLY ACTION_SET_TEXT + ACTION_SET_SELECTION (never clipboard paste). */
    private fun previewPut(node: AccessibilityNodeInfo, baseText: String, baseSel: IntRange, ins: String, spaced: Boolean): Boolean {
        val before = baseText.substring(0, baseSel.first)
        val piece = if (spaced && before.isNotEmpty() && !before.last().isWhitespace()) " $ins" else ins
        val updated = before + piece + baseText.substring(baseSel.last)
        val ok = runCatching {
            node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, updated)
            })
        }.getOrDefault(false)
        if (ok) {
            val cursor = before.length + piece.length
            runCatching {
                node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, Bundle().apply {
                    putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, cursor)
                    putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, cursor)
                })
            }
        }
        return ok
    }

    /** Restores the field to its pre-preview text and cursor selection via ACTION_SET_TEXT. */
    private fun restoreField(node: AccessibilityNodeInfo, baseText: String, baseSel: IntRange) {
        val ok = runCatching {
            node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, baseText)
            })
        }.getOrDefault(false)
        if (ok) {
            runCatching {
                node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, Bundle().apply {
                    putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, baseSel.first)
                    putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, baseSel.last)
                })
            }
        }
    }

    /** Replaces the selection (or inserts at the cursor) with [ins]; falls back to paste when set-text is refused. */
    private fun put(node: AccessibilityNodeInfo, text: String, sel: IntRange, ins: String, spaced: Boolean) {
        val before = text.substring(0, sel.first)
        val piece = if (spaced && before.isNotEmpty() && !before.last().isWhitespace()) " $ins" else ins
        val updated = before + piece + text.substring(sel.last)
        val ok = node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, updated)
        })
        if (ok) {
            val cursor = before.length + piece.length
            node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, Bundle().apply {
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, cursor)
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, cursor)
            })
        } else paste(node, piece)
        lastInserted = piece
        watchedId = null
        watch.begin(node, updated, before.length, piece, SystemClock.elapsedRealtime())
    }

    private fun paste(node: AccessibilityNodeInfo, piece: String) {
        val cm = getSystemService(ClipboardManager::class.java)
        val old = runCatching { cm.primaryClip }.getOrNull()
        cm.setPrimaryClip(ClipData.newPlainText("Hearsay", piece))
        node.performAction(AccessibilityNodeInfo.ACTION_PASTE)
        // Put the user's clipboard back once the paste has landed.
        main.postDelayed({ runCatching { if (old != null) cm.setPrimaryClip(old) else cm.clearPrimaryClip() } }, 600)
    }

    private fun scratch(node: AccessibilityNodeInfo, text: String, sel: IntRange) {
        val ins = lastInserted
        if (ins != null && text.substring(0, sel.first).endsWith(ins)) {
            val start = sel.first - ins.length
            node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
                putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text.substring(0, start) + text.substring(sel.last))
            })
            node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, Bundle().apply {
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, start)
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, start)
            })
            lastInserted = null; watch.clear(); say("Removed what you just said")
        } else say("Nothing to remove")
    }

    private fun buzz() {
        if (Prefs.haptics(this) && root != null) mic.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // Only real pressure: UI_HIDDEN and friends are also >= RUNNING_CRITICAL numerically.
        if (recorder == null && !busy && (level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL || level >= ComponentCallbacks2.TRIM_MEMORY_COMPLETE)) {
            Log.i(TAG, "trim memory level=$level, releasing models")
            warmedFor = null
            scope.launch { Brain.releaseLlm(); Brain.releaseAsr() }
        }
    }

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        Log.i(TAG, "unbind ${System.identityHashCode(this)}")
        return super.onUnbind(intent)
    }

    override fun onDestroy() {
        Log.i(TAG, "destroy ${System.identityHashCode(this)}", Throwable("where"))
        destroyed = true
        checkRetriesUsed = 0
        main.removeCallbacksAndMessages(null)
        snap?.cancel()
        spareGate?.close(); spareGate = null
        recorder?.stop(); recorder = null
        live?.cancel(); live = null
        root?.let { runCatching { wm.removeViewImmediate(it) } }; root = null
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "HearsayBubble"
        private const val TAP_MS = 350L
        private const val CHECK_DEBOUNCE_MS = 120L
        private const val SIZE_DP = 60
        // Gboard and others report their window top below the suggestion toolbar; clear it by default.
        private const val TOOLBAR_DP = 48
        /** Learn a fix once the user has stopped typing in the field for this long. */
        private const val LEARN_AFTER_MS = 12_000L
        /** Minimum interval between progressive live-streamed preview updates via ACTION_SET_TEXT. */
        private const val PREVIEW_THROTTLE_MS = 120L

        /** Whether the user switched the floating mic on in Accessibility settings. */
        fun enabled(c: Context): Boolean {
            val am = c.getSystemService(android.view.accessibility.AccessibilityManager::class.java)
            val bound = runCatching {
                am.getEnabledAccessibilityServiceList(android.accessibilityservice.AccessibilityServiceInfo.FEEDBACK_ALL_MASK)
                    .any { it.resolveInfo?.serviceInfo?.let { s -> s.packageName == c.packageName && s.name == BubbleService::class.java.name } == true }
            }.getOrDefault(false)
            if (bound) return true
            val list = Settings.Secure.getString(c.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES) ?: return false
            return list.split(':').any {
                it.equals("${c.packageName}/${BubbleService::class.java.name}", true) ||
                    it.equals("${c.packageName}/.bubble.BubbleService", true)
            }
        }
    }
}
