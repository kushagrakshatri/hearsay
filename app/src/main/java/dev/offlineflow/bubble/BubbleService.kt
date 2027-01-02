package dev.offlineflow.bubble

import android.Manifest
import android.accessibilityservice.AccessibilityService
import android.content.ClipData
import android.content.ClipboardManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import androidx.core.content.ContextCompat
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.text.TextUtils
import android.util.DisplayMetrics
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
import android.widget.Toast
import dev.offlineflow.Hardware
import dev.offlineflow.Prefs
import dev.offlineflow.R
import dev.offlineflow.audio.Recorder
import dev.offlineflow.audio.SpeechGate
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
import dev.offlineflow.core.Delivery
import dev.offlineflow.core.TextBox
import dev.offlineflow.core.Landing
import dev.offlineflow.core.Learning
import dev.offlineflow.ime.MicButton
import dev.offlineflow.ime.MicDock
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
 * is up, the Hearsay key ([MicDock]) floats just above the row being typed in. Hold to talk, tap for
 * hands-free, drag to move. Text goes into the focused field through accessibility (set text, or paste
 * as a fallback), and the field is read back ([Delivery]): a Retry chip if the app refused it, a Copy chip if
 * it can't be told whether it arrived. It never covers the box being typed in; with no clear spot it isn't shown.
 * It never dictates into Home's practice box, which has its own on-device mic.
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

    // The overlay: the dock (key + level strip) and, only when there is something to tap, one action chip.
    private var root: LinearLayout? = null
    private lateinit var dock: MicDock
    private lateinit var chip: LinearLayout
    private lateinit var chipText: TextView
    private lateinit var chipButton: TextView
    private var params: WindowManager.LayoutParams? = null
    /** The action chip has its own window: left-aligned above the box, apart from the mic at its edge. */
    private var chipWindow: android.widget.FrameLayout? = null
    private var chipParams: WindowManager.LayoutParams? = null
    /** Room around the housing for its shadow (light mode). */
    private var shadowPad = 0
    private var imeTop = 0
    private var leftDock = false
    /** How far the system puts the window from the y asked for, measured once it is laid out. */
    private var yOffset = 0
    private var yCorrections = 0
    /** The focused text box and the band around it (with its Send button) the overlay keeps off. */
    private var editorNode: AccessibilityNodeInfo? = null
    private var editorRow: TargetFinder.NodeBounds? = null
    private var chipAction: ChipAction? = null
    /** The box this dictation is meant for, taken at mic press: nothing is typed anywhere else. */
    private var intended: Editor? = null
    /** Nowhere clear to put the overlay just now: it is invisible and lets touches through. */
    private var suppressed = false
    /** There is something to tap, but no clear spot takes it. */
    private var actionHidden = false
    private var touching = false

    private var recorder: Recorder? = null

    private var live: dev.offlineflow.core.LiveSpeech? = null
    private var handsFree = false
    private var busy = false
    private var downAt = 0L
    private var downX = 0f; private var downY = 0f
    private var startX = 0; private var startY = 0
    private var dragging = false
    private var warmedFor: String? = null
    private var lastEditable: AccessibilityNodeInfo? = null
    // Testing diagnostics: the last dictation's id, and the one CorrectionWatch is watching (null: diagnostics off).
    private var lastDictationId: String? = null
    private var watchedId: String? = null
    // Set in onDestroy: a check still queued on the main thread must not put up a bubble nobody owns.
    private var destroyed = false
    // A voice-activity gate made ahead of time, so pressing the mic doesn't stall on loading it.
    @Volatile private var spareGate: SpeechGate? = null
    private var pendingX = 0; private var pendingY = 0
    private var framePosted = false
    private var snap: android.animation.ValueAnimator? = null
    private var lastWhy: String? = null
    private var checkRetriesUsed = 0
    private val nameCache = ScreenNameCache()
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
            if (src != null) {
                checkChipStillApplies(src)
                // A growing draft moves the composer row: keep clear of it.
                if (src == editorNode) { main.removeCallbacks(repositionRunnable); main.postDelayed(repositionRunnable, REPOSITION_MS) }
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

        // Coalesce bursts of focus / window events into one check.
        scheduleCheck(resetRetries = true)
    }

    override fun onInterrupt() {}

    /** Rotation and other screen changes: place again once the windows have settled. */
    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        yOffset = 0; yCorrections = 0
        scheduleCheck(ROTATE_SETTLE_MS)
        main.postDelayed(repositionRunnable, ROTATE_SETTLE_MS)
    }

    private val checkRunnable = Runnable { check() }
    private val retryRunnable = Runnable { check() }
    private val learnRunnable = Runnable { learnNow() }
    private val repositionRunnable = Runnable { reposition() }
    private val chipTimeout = Runnable { dismissChip() }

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
            toast("Hearsay: " + Learning.message(added))
        }
    }

    /** Names and jargon visible in the app being dictated into; empty when the user turned it off. */
    private fun screenNames(node: AccessibilityNodeInfo): List<String> {
        if (!Prefs.screenContext(this)) return emptyList()
        // Only ever the box's own app: if it has gone, another app's screen is not a stand-in for it.
        val root = runCatching { node.window?.root }.getOrNull()
            ?: rootInActiveWindow?.takeIf { it.packageName == node.packageName } ?: return emptyList()
        val texts = ArrayList<String>()
        var seen = 0
        fun walk(n: AccessibilityNodeInfo, depth: Int) {
            if (seen++ > 800 || depth > 30) return
            if (TargetFinder.isPasswordField(AndroidNodeHandle(n)) || isHomeSandbox(n)) return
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
        // Home's practice box has the same mic built in; a second one on top would only confuse.
        if (target != null && isHomeSandbox(target)) {
            // Words still waiting to be copied aren't thrown away; the key itself refuses to start here.
            if (chipAction !is ChipAction.Copy) { dismissChip(); hide() }
            else if (ime == null) hide()
            else {
                imeTop = imeTopOf(ime); editorNode = target; editorRow = composerRow(target)
                show()
            }
            cancelRetries()
            return
        }
        // A password box, or another app: forget the words waiting to be inserted or undone.
        if (resolved.passwordBlocked) dismissChip()
        (chipAction as? ChipAction.Retry)?.let { r -> if (target != null && target.packageName?.toString() != r.packageName) dismissChip() }
        (chipAction as? ChipAction.Copy)?.editor?.let { e -> if (target != null && target.packageName?.toString() != e.packageName) dismissChip() }
        (chipAction as? ChipAction.Undo)?.let { u -> if (target != null && target != u.editor.node) dismissChip() }
        // Nothing to type into right now, but words are waiting: keep Retry up while the keyboard is.
        if (target == null && ime != null && preconditionsMet && !resolved.passwordBlocked && chipAction is ChipAction.Retry) {
            editorNode = null; editorRow = null
            imeTop = imeTopOf(ime)
            show()
            return
        }
        if (target == null || ime == null || !preconditionsMet) {
            nameCache.clear()
            editorNode = null; editorRow = null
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
        imeTop = imeTopOf(ime)
        editorNode = target
        editorRow = composerRow(target)
        show()
        warm(target)
        prefetchScreenNames(target)
    }

    private fun imeTopOf(ime: ImeWindowInfo): Int {
        val root = runCatching { ime.window.root }.getOrNull()
        // A full-screen keyboard (landscape) lays its own copy of the text box over the app, so all of
        // its window is off limits. Every such keyboard uses this framework id for that copy.
        val fullScreen = runCatching {
            root?.findAccessibilityNodeInfosByViewId("android:id/inputExtractEditText")?.any { it.isVisibleToUser }
        }.getOrNull() == true
        if (fullScreen) return ime.bounds.top
        return TargetFinder.computeImeTop(ime.bounds, root?.let(::AndroidNodeHandle), screenSize().second)
    }

    private fun isHomeSandbox(node: AccessibilityNodeInfo) =
        node.packageName?.toString() == packageName && node.viewIdResourceName?.endsWith(":id/home_sandbox") == true

    /** The row holding [node] (and its Send button), from its own and its parents' bounds on screen. */
    private fun composerRow(node: AccessibilityNodeInfo): TargetFinder.NodeBounds? {
        var handle: TargetFinder.NodeHandle<AccessibilityNodeInfo>? = AndroidNodeHandle(node)
        val editor = handle?.bounds() ?: return null
        val ancestors = ArrayList<TargetFinder.NodeBounds>(4)
        while (ancestors.size < 4) {
            handle = handle?.parent() ?: break
            ancestors += handle.bounds()
        }
        val w = screenSize().first
        // In split screen the other app's half stays free; anywhere else the row spans the screen.
        val window = Rect()
        runCatching { node.window?.getBoundsInScreen(window) }
        return OverlayPlacement.composerRow(editor, ancestors, w, resources.displayMetrics.density,
            window.left, if (window.isEmpty) w else window.right)
    }

    /** The draft grew, the keyboard changed or the screen turned: measure again and move if needed. */
    private fun reposition() {
        if (destroyed || dragging || root?.visibility != View.VISIBLE) return
        findImeWindow()?.let { imeTop = imeTopOf(it) }
        editorNode?.let { node ->
            if (runCatching { node.refresh() }.getOrDefault(false)) editorRow = composerRow(node)
        }
        place()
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

    /** A box and the screen it was on, so the same view showing another conversation isn't taken for it. */
    private class Editor(val node: AccessibilityNodeInfo, val packageName: String?, val screen: String) {
        /** It has reported text at least once, so reporting none later means unreadable, not empty. */
        var hadText = node.text != null
    }

    private fun editorOf(node: AccessibilityNodeInfo) = Editor(node, node.packageName?.toString(), screenIdentity(node))

    /**
     * Like [screenKey] but with only the first two header labels (the back button and the title), so a status
     * line such as "typing\u2026" doesn't read as another conversation.
     */
    private fun screenIdentity(node: AccessibilityNodeInfo): String {
        val window = runCatching { node.window }.getOrNull()
        val root = runCatching { window?.root }.getOrNull()
        return ScreenNameCache.screenKey(
            packageName = node.packageName?.toString(),
            windowId = node.windowId,
            windowTitle = window?.title?.toString(),
            paneTitle = root?.paneTitle?.toString(),
            header = headerSample(root, 2),
        )
    }

    /** First few short, non-editable labels near the top of the window. Cheap, and skips the composer. */
    private fun headerSample(root: AccessibilityNodeInfo?, labels: Int = 6): String {
        if (root == null) return ""
        val bits = ArrayList<String>(6)
        fun walk(n: AccessibilityNodeInfo, depth: Int) {
            if (bits.size >= labels || depth > 4) return
            if (!n.isEditable && n.isVisibleToUser) {
                val text = n.text?.toString()?.trim().orEmpty()
                val label = when {
                    text.length in 2..48 -> text
                    else -> n.contentDescription?.toString()?.trim().orEmpty().takeIf { it.length in 2..48 }.orEmpty()
                }
                if (label.isNotEmpty()) bits += label
            }
            for (i in 0 until minOf(n.childCount, 12)) {
                if (bits.size >= labels) return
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
            return
        }
        val key = screenKey(node)
        val now = SystemClock.elapsedRealtime()
        if (!nameCache.tryBeginPrefetch(key, now)) return
        scope.launch(Dispatchers.Default) {
            val names = runCatching { screenNames(node) }.getOrDefault(emptyList())
            nameCache.finishPrefetch(key, names, SystemClock.elapsedRealtime())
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

    private fun hearsayKeyboardActive() = dev.offlineflow.ime.Keyboards.hearsaySelected(this)

    private fun hasMic() = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    // ------------------------------------------------------------------ the bubble

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun show() {
        if (destroyed) return
        if (root == null) {
            build()
            val (w, _) = screenSize()
            leftDock = Prefs.bubbleLeft(this, w)
            arrange()
            place()
            runCatching { wm.addView(root, params) }.onFailure { Log.e(TAG, "overlay failed", it); root = null; return }
            chipWindow?.let { cw -> runCatching { wm.addView(cw, chipParams) }.onFailure { Log.e(TAG, "chip overlay failed", it) } }
        }
        root?.visibility = View.VISIBLE
        place()
        cancelRetries()
        prepGate()
        if (!suppressed) reportMicSpot()
    }

    private fun build() {
        val t = ContextThemeWrapper(this, R.style.Theme_Hearsay)
        val ui = dev.offlineflow.Ui(t)
        shadowPad = dp(10)
        dock = MicDock(t, Hardware.Size.FLOATING).apply {
            onPress(::onTouch)
            onAccessibilityTap = ::accessibilityTap
            // Squeezed to the bare key or back: check the spot is still clear.
            onWidthChanged = { main.removeCallbacks(repositionRunnable); main.post(repositionRunnable) }
        }
        chipText = TextView(t).apply {
            textSize = 15f; typeface = ui.font(); setTextColor(ui.onSurfaceVariant); maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val chipDot = TextView(t).apply {
            text = "\u00b7"; textSize = 15f; setTextColor(ui.onSurfaceVariant); setPadding(dp(6), 0, dp(4), 0)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        chipButton = TextView(t).apply {
            textSize = 15f; typeface = ui.font(600); setTextColor(ui.vermilion); gravity = Gravity.CENTER
            minWidth = dp(48); minimumWidth = dp(48); minHeight = dp(48); minimumHeight = dp(48)
            setPadding(dp(4), 0, dp(12), 0)
            isClickable = true; isFocusable = true
            setOnClickListener { onChipAction() }
        }
        chip = LinearLayout(t).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            visibility = View.GONE
            background = GradientDrawable().apply {
                cornerRadius = dp(20).toFloat(); setColor(ContextCompat.getColor(t, R.color.tape_paper))
                setStroke(maxOf(1, dp(1) / 2), ui.hairline)
            }
            outlineProvider = android.view.ViewOutlineProvider.BACKGROUND
            elevation = dp(6).toFloat()
            outlineAmbientShadowColor = Hardware.SHADOW; outlineSpotShadowColor = Hardware.SHADOW
            setPadding(dp(16), 0, dp(2), 0)
            minimumHeight = dp(40)
            addView(chipText)
            addView(chipDot)
            addView(chipButton, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, dp(40)))
        }
        chipWindow = android.widget.FrameLayout(t).apply {
            setPadding(shadowPad, shadowPad, shadowPad, shadowPad)
            clipToPadding = false
            visibility = View.GONE
            addView(chip, android.widget.FrameLayout.LayoutParams(android.widget.FrameLayout.LayoutParams.WRAP_CONTENT, dp(40)))
        }
        root = LinearLayout(t).apply {
            orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL
            layoutDirection = View.LAYOUT_DIRECTION_LTR
            setPadding(shadowPad, shadowPad, shadowPad, shadowPad)
            clipToPadding = false
            addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> measureOffset() }
        }
        fun overlayParams() = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT, WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            // Screen coordinates, the same ones the keyboard's and the text box's bounds come in.
            if (Build.VERSION.SDK_INT >= 30) fitInsetsTypes = 0
            if (Build.VERSION.SDK_INT >= 28) layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
        }
        params = overlayParams()
        chipParams = overlayParams().apply { gravity = Gravity.TOP or Gravity.LEFT }
    }

    /**
     * Bounds of the text fields and lines of text in the app's windows (not the keyboard or overlays), so the chip
     * never sits on words. Of a text box only its first 56dp count, so a tall empty editor still leaves room.
     */
    private fun textOnScreen(): List<TargetFinder.NodeBounds> {
        val out = mutableListOf<TargetFinder.NodeBounds>()
        val screenH = screenSize().second
        val roots = runCatching {
            windows.filter { it.type == AccessibilityWindowInfo.TYPE_APPLICATION }.mapNotNull { it.root }
        }.getOrDefault(emptyList())
        var budget = 400
        val r = Rect()
        fun walk(n: AccessibilityNodeInfo, depth: Int) {
            if (budget-- <= 0 || depth > 40) return
            // Hearsay's own overlays are not application windows, so no package check: an app screen of ours (the
            // home practice box, the debug demo's compose screen) has text to keep off like any other app.
            n.getBoundsInScreen(r)
            if (n.isVisibleToUser && r.width() > 0 && r.height() > 0) {
                // A tall text box (an email body) is mostly empty room: keep off its first line only.
                if (n.isEditable) out += TargetFinder.NodeBounds(r.left, r.top, r.right, minOf(r.bottom, r.top + dp(TALL_BOX_LINE_DP)))
                else if (!n.text.isNullOrBlank() && r.height() < screenH / 3) out += TargetFinder.NodeBounds(r.left, r.top, r.right, r.bottom)
            }
            for (i in 0 until n.childCount) runCatching { n.getChild(i) }.getOrNull()?.let { walk(it, depth + 1) }
        }
        roots.forEach { runCatching { walk(it, 0) } }
        return out
    }

    /** The key sits at the docked edge; the window is on its inner side. */
    private fun arrange() {
        val r = root ?: return
        dock.mirrored = leftDock
        if (r.childCount == 1 && r.getChildAt(0) === dock) return
        r.removeAllViews()
        r.addView(dock, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT))
    }

    /** Debug builds only: where the mic sits on screen, so the launch-video script can press it. */
    private fun reportMicSpot() {
        val dir = dev.offlineflow.audio.Recorder.demoDir ?: return
        dock.postDelayed({
            val loc = IntArray(2); dock.key.getLocationOnScreen(loc)
            runCatching { java.io.File(dir, "bubble.txt").writeText("${loc[0] + dock.key.width / 2} ${loc[1] + dock.key.height / 2}") }
        }, 400)
    }

    private fun prepGate() {
        if (spareGate != null) return
        scope.launch(Dispatchers.Default) { if (spareGate == null) spareGate = SpeechGate.create(assets) }
    }

    private fun screenSize(): Pair<Int, Int> {
        val m = DisplayMetrics()
        @Suppress("DEPRECATION")
        wm.defaultDisplay.getRealMetrics(m)
        return m.widthPixels to m.heightPixels
    }

    private fun statusBarHeight(): Int {
        val id = resources.getIdentifier("status_bar_height", "dimen", "android")
        return if (id > 0) resources.getDimensionPixelSize(id) else dp(24)
    }

    /**
     * Docks the overlay on its saved edge (or the other one), above the keyboard and clear of the box being
     * typed in ([OverlayPlacement]), dropping the chip's label, then the chip or strip, if that's what fits.
     * With no clear spot it is hidden until there is one.
     */
    private fun place() {
        val p = params ?: return
        val r = root ?: return
        if (dragging) return
        val (screenW, _) = screenSize()
        val preferLeft = Prefs.bubbleLeft(this, screenW)
        // Fullest first: key and window, then the bare key.
        val sizes = listOf(false, true)
        val widths = sizes.map { squeeze ->
            dock.squeezed = squeeze
            r.measure(View.MeasureSpec.UNSPECIFIED, View.MeasureSpec.UNSPECIFIED)
            r.measuredWidth
        }
        val height = r.measuredHeight
        val dy = Prefs.bubbleDy(this).takeIf { it != Int.MIN_VALUE }
        val density = resources.displayMetrics.density
        val spot = OverlayPlacement.find(widths, height, screenW, imeTop, statusBarHeight(), listOfNotNull(editorRow),
            preferLeft, dy, density, sizes.size, sidePx = dp(OverlayPlacement.SIDE_DP) - shadowPad)
        dock.squeezed = sizes[spot?.size ?: 0]
        suppress(spot == null)
        if (spot != null) {
            if (spot.left != leftDock) { leftDock = spot.left; arrange() }
            p.gravity = Gravity.TOP or if (spot.left) Gravity.LEFT else Gravity.RIGHT
            p.x = dp(OverlayPlacement.SIDE_DP) - shadowPad
            p.y = spot.y - yOffset
        }
        if (r.isAttachedToWindow) runCatching { wm.updateViewLayout(r, p) }
        placeChip(spot, widths.getOrElse(spot?.size ?: 0) { widths[0] }, height, screenW)
    }

    /**
     * The chip goes on the other side from the mic, [OverlayPlacement.SIDE_DP] from the screen edge, level with
     * the mic when that is clear of the box being typed in and of the mic itself, else the nearest clear height.
     */
    private fun placeChip(dockSpot: OverlayPlacement.Spot?, dockW: Int, dockH: Int, screenW: Int) {
        val cw = chipWindow ?: return
        val cp = chipParams ?: return
        val action = chipAction
        if (action == null || dockSpot == null || root?.visibility != View.VISIBLE) {
            actionHidden = action != null
            cw.visibility = View.GONE
            return
        }
        chip.visibility = View.VISIBLE
        val side = dp(OverlayPlacement.SIDE_DP)
        chipText.maxWidth = maxOf(dp(80), screenW - 2 * side - chipButton.paint.measureText(chipButton.text.toString()).toInt() - dp(80))
        cw.measure(View.MeasureSpec.UNSPECIFIED, View.MeasureSpec.UNSPECIFIED)
        val w = cw.measuredWidth; val h = cw.measuredHeight
        val dockX = if (dockSpot.left) side - shadowPad else screenW - side + shadowPad - dockW
        val dockBox = TargetFinder.NodeBounds(dockX + shadowPad, dockSpot.y + shadowPad, dockX + dockW - shadowPad, dockSpot.y + dockH - shadowPad)
        val level = dockSpot.y + (dockH - h) / 2
        val chipLeft = !dockSpot.left
        // A tall box being typed in (an email body) is mostly empty room: the chip keeps off its first line only,
        // as it does for other text boxes, instead of being pushed up onto the Subject and To lines.
        val row = editorRow?.let { e ->
            if (e.height > screenSize().second / 3) TargetFinder.NodeBounds(e.left, e.top, e.right, e.top + dp(TALL_BOX_LINE_DP)) else e
        }
        // Keep off the box being typed in, the mic, and any other text on screen (a Subject line, a To field).
        val keepOut = listOfNotNull(row, dockBox) + textOnScreen()
        val spot = OverlayPlacement.find(listOf(w), h, screenW, imeTop, statusBarHeight(), keepOut,
            chipLeft, level - imeTop, resources.displayMetrics.density, 1, sidePx = side - shadowPad, bothEdges = false)
            ?: OverlayPlacement.find(listOf(w), h, screenW, imeTop, statusBarHeight(), listOfNotNull(editorRow, dockBox),
                chipLeft, level - imeTop, resources.displayMetrics.density, 1, sidePx = side - shadowPad, bothEdges = false)
        actionHidden = spot == null
        if (spot == null) { cw.visibility = View.GONE; return }
        cp.gravity = Gravity.TOP or if (spot.left) Gravity.LEFT else Gravity.RIGHT
        cp.x = side - shadowPad
        cp.y = spot.y - yOffset
        cw.visibility = if (suppressed) View.GONE else View.VISIBLE
        if (cw.isAttachedToWindow) runCatching { wm.updateViewLayout(cw, cp) }
    }

    /**
     * Invisible and untouchable while there is nowhere clear for it. The window stays, so a finger already
     * holding the mic still gets its release.
     */
    private fun suppress(on: Boolean) {
        val r = root ?: return
        val p = params ?: return
        r.alpha = if (on) 0f else 1f
        r.importantForAccessibility =
            if (on) View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS else View.IMPORTANT_FOR_ACCESSIBILITY_AUTO
        val untouchable = WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
        p.flags = if (on && !touching) p.flags or untouchable else p.flags and untouchable.inv()
        if (on != suppressed) Log.i(TAG, if (on) "no clear spot, hidden" else "clear again, shown")
        suppressed = on
    }

    /** Some systems still shift the window; measure where it really landed and correct for it. */
    private fun measureOffset() {
        val r = root ?: return
        val p = params ?: return
        if (dragging || suppressed || r.visibility != View.VISIBLE || !r.isAttachedToWindow || yCorrections >= 3) return
        r.post {
            if (dragging || !r.isAttachedToWindow) return@post
            val loc = IntArray(2); r.getLocationOnScreen(loc)
            val off = loc[1] - p.y
            if (off != yOffset && abs(off) < dp(96)) { yOffset = off; yCorrections++; place() }
        }
    }

    private fun hide() {
        val r = root ?: return
        if (r.visibility != View.VISIBLE) return
        r.visibility = View.GONE
        chipWindow?.visibility = View.GONE
        // Models stay loaded while hidden: their weights are memory-mapped file pages the system
        // can drop without us, and reloading them made the first dictation after a break slow.
        // Real memory pressure frees them in onTrimMemory.
    }

    // ------------------------------------------------------------------ saying things
    // The overlay shows text only when there is something to tap. States are spoken to TalkBack instead.

    private fun announce(msg: String) {
        @Suppress("DEPRECATION")
        root?.takeIf { it.visibility == View.VISIBLE }?.announceForAccessibility(msg)
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    /** Nothing to type and nothing to tap: a "no" tick, and TalkBack hears why. */
    private fun reject(why: String) {
        announce(why)
        if (Prefs.haptics(this) && root != null) dock.performHapticFeedback(
            if (Build.VERSION.SDK_INT >= 30) HapticFeedbackConstants.REJECT else HapticFeedbackConstants.LONG_PRESS)
    }

    // ------------------------------------------------------------------ the action chip

    private sealed class ChipAction {
        /** Swap the [piece] inserted at [start] back to [raw]; only while the box still reads [after]. */
        class Undo(val editor: Editor, val after: String, val start: Int, val piece: String, val raw: String) : ChipAction()
        /**
         * Words the app refused, or that were never written: [text], for the app [packageName]. [base] is the box
         * before the try and [left] how the try left it, so a half-written preview is written over, not added to.
         */
        class Retry(val packageName: String?, val editor: Editor?, val base: TextBox.Field?, val left: String?,
                    val text: String, val raw: String?) : ChipAction()
        /**
         * Words that may or may not be there, or may still be on their way: offered to the clipboard, since typing
         * them again could double them. [sent]: the write that was made, to notice if it turns up after all.
         */
        class Copy(val editor: Editor?, val sent: Delivery.Outcome?, val text: String) : ChipAction()
    }

    private fun showChip(action: ChipAction) {
        if (root == null) return
        chipAction = action
        val (label, button, described) = when (action) {
            is ChipAction.Undo -> Triple("Cleaned", "Undo", "Undo cleanup")
            is ChipAction.Retry -> Triple("Not inserted", "Retry", "Retry inserting your dictation")
            is ChipAction.Copy ->
                Triple(if (action.sent == null) "Not inserted" else "Check text", "Copy", "Copy your dictation")
        }
        chipText.text = label
        chipButton.text = button
        chipButton.contentDescription = described
        root?.visibility = View.VISIBLE
        place()
        announce("$label. $button button")
        // Nowhere to show it: say so. It comes up as soon as there is room.
        if (actionHidden && action !is ChipAction.Undo) toast("Hearsay: ${label.lowercase()}. Make room to see $button")
        main.removeCallbacks(chipTimeout)
        main.postDelayed(chipTimeout, if (action is ChipAction.Undo) UNDO_MS else RETRY_MS)
    }

    private fun dismissChip() {
        main.removeCallbacks(chipTimeout)
        val was = chipAction ?: return
        chipAction = null
        if (root == null) return
        chip.visibility = View.GONE
        chipWindow?.visibility = View.GONE
        place()
        // A retry kept the overlay up without a text box: check again.
        if (was !is ChipAction.Undo && editorNode == null) scheduleCheck()
    }

    private fun onChipAction() {
        when (val action = chipAction) {
            is ChipAction.Undo -> undo(action)
            is ChipAction.Retry -> retry(action)
            is ChipAction.Copy -> copy(action)
            null -> dismissChip()
        }
    }

    /** The box changed under a chip: an edited field can't be undone, and words that turned up need no chip. */
    private fun checkChipStillApplies(changed: AccessibilityNodeInfo) {
        when (val action = chipAction) {
            is ChipAction.Undo ->
                if (changed == action.editor.node && current(changed).first != action.after) dismissChip()
            is ChipAction.Copy -> {
                val editor = action.editor ?: return
                if (changed == editor.node && screenIdentity(changed) == editor.screen &&
                    action.sent?.arrivedIn(current(changed).first) == true
                ) { dismissChip(); dock.land(); announce("Inserted") }
            }
            is ChipAction.Retry, null -> Unit
        }
    }

    private fun copy(action: ChipAction.Copy) {
        dismissChip()
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Hearsay", action.text))
        toast("Copied")
    }

    /** Swaps the cleaned insert for the words as heard (the keyboard's undo key, for the bubble). */
    private fun undo(action: ChipAction.Undo) {
        dismissChip()
        val node = action.editor.node
        val box = boxFor(action.editor)
        val now = if (box.intact()) box.read()?.text else null
        if (now != action.after) { toast("The text changed, so Hearsay left it alone"); return }
        val updated = now.substring(0, action.start) + action.raw + now.substring(action.start + action.piece.length)
        if (!setText(node, updated)) { toast("This app won't let Hearsay swap it"); return }
        select(node, action.start + action.raw.length)
        watch.clear()
        lastDictationId?.let { dev.offlineflow.telemetry.Telemetry.followUp(it, "undo to raw", action.piece, action.raw) }
        announce("Back to what you said")
    }

    private fun retry(action: ChipAction.Retry) {
        if (busy || recorder != null) return
        val node = target()
        if (node == null || isHomeSandbox(node)) { toast("Tap the text box first"); return }
        if (action.packageName != null && node.packageName?.toString() != action.packageName) { dismissChip(); return }
        val dest = editorOf(node)
        val same = action.editor != null && node == action.editor.node && dest.screen == action.editor.screen
        dismissChip()
        busy = true; dock.state = MicButton.State.BUSY
        scope.launch {
            try {
                val out = Delivery(boxFor(dest), ::pause).retry(action.text, same, action.base, action.left)
                report(out, dest, action.text, action.raw, action.packageName)
            } finally {
                busy = false
                if (dock.state == MicButton.State.BUSY) dock.state = MicButton.State.IDLE
                scheduleCheck()
            }
        }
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

    private fun onTouch(e: MotionEvent): Boolean {
        val slop = ViewConfiguration.get(this).scaledTouchSlop * 2
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> touching = true
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                touching = false
                if (suppressed) main.post(repositionRunnable)
            }
        }
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                if (busy) return true
                if (handsFree) { finish(); return true }
                downAt = SystemClock.elapsedRealtime(); downX = e.rawX; downY = e.rawY
                snap?.cancel(); snap = null
                // Where the resting square sits now, for a drag (read before anything changes width).
                val loc = IntArray(2); dock.getLocationOnScreen(loc)
                startX = loc[0] - shadowPad
                startY = loc[1] - shadowPad
                dragging = false
                startListening()
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && !handsFree && (abs(e.rawX - downX) > slop || abs(e.rawY - downY) > slop)) {
                    dragging = true; cancelListening(); dismissChip()
                    dock.animate().scaleX(1.08f).scaleY(1.08f).setDuration(120).start()
                    pendingX = startX; pendingY = startY - yOffset
                    moveTo(pendingX, pendingY)
                }
                if (dragging) {
                    // One window move per frame, however many touch events arrive.
                    pendingX = (startX + (e.rawX - downX)).toInt().coerceIn(-shadowPad, maxOf(0, screenSize().first - (root?.width ?: 0) + shadowPad))
                    pendingY = (startY - yOffset + (e.rawY - downY)).toInt().coerceAtLeast(statusBarHeight())
                    if (!framePosted) {
                        framePosted = true
                        android.view.Choreographer.getInstance().postFrameCallback {
                            framePosted = false
                            if (dragging) moveTo(pendingX, pendingY)
                        }
                    }
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (dragging) {
                    dock.animate().scaleX(1f).scaleY(1f).setDuration(120).start()
                    moveTo(pendingX, pendingY)
                    snapToEdge()
                    return true
                }
                if (recorder == null || handsFree) return true
                if (e.actionMasked == MotionEvent.ACTION_UP && SystemClock.elapsedRealtime() - downAt < TAP_MS) {
                    goHandsFree()
                } else finish()
            }
        }
        return true
    }

    /** TalkBack's double tap can't hold: it starts hands-free, and the next one stops. */
    private fun accessibilityTap() {
        if (busy) return
        if (recorder != null) { finish(); return }
        startListening()
        if (recorder != null) goHandsFree()
    }

    private fun goHandsFree() {
        handsFree = true; dock.state = MicButton.State.HANDS_FREE
        announce("Listening hands-free. Pause or tap to stop")
    }

    private fun moveTo(x: Int, y: Int) {
        val p = params ?: return
        p.gravity = Gravity.TOP or Gravity.LEFT
        p.x = x; p.y = y
        runCatching { wm.updateViewLayout(root, p) }
    }

    private fun startListening() {
        if (!hasMic()) { toast("Open Hearsay to allow the microphone"); return }
        // Asked now, not left to the debounced check that hides this key: nothing said over the practice box
        // may take the cloud, recording or logging routes.
        val targetNode = target()
        if (targetNode != null && isHomeSandbox(targetNode)) { intended = null; scheduleCheck(); return }
        learnNow()
        dismissChip()
        // Models dropped under memory pressure: start loading now, while the user talks.
        if (!Brain.isSinglePassSpeech(this, models) && (!Brain.engineLoaded(models.selected) || !Brain.cleanerLoaded(models))) targetNode?.let { n ->
            preload(Style.forApp(this, n.packageName?.toString(), n.inputType))
        }
        dock.state = MicButton.State.LISTENING
        announce("Listening")
        buzz()
        val gate = spareGate ?: SpeechGate.create(assets)
        spareGate = null; prepGate()
        intended = targetNode?.let(::editorOf)
        val liveStyle = targetNode?.let { Style.forApp(this, it.packageName?.toString(), it.inputType) } ?: Style.fallback(this)
        // Names on screen for the cleanup model's live stretches (Hearsay Clean + names), read off the main thread.
        val key = targetNode?.let { screenKey(it) }
        val cached = nameCache.get(key, SystemClock.elapsedRealtime())
        val liveNames = targetNode?.let { n ->
            scope.async(Dispatchers.Default) {
                runCatching { screenNames(n) }.getOrDefault(emptyList()).also {
                    if (key != null) nameCache.put(key, it, SystemClock.elapsedRealtime())
                }
            }
        }
        val liveNow = Brain.liveSpeech(this, models, scope, liveStyle, liveNames, cached).also { live = it }
        recorder = Recorder(gate, endSilenceMs = Prefs.pauseMs(this), onSpeechEnd = {
            dock.post { if (handsFree) finish() }
        }, onLevel = { level -> dock.post { dock.push(level) } },
            onChunk = liveNow?.takeIf { !it.streaming }?.let { l -> { chunk: FloatArray -> l.add(chunk) } },
            endsOnPause = { handsFree },
            onAudio = liveNow?.takeIf { it.streaming }?.let { l -> { c: FloatArray -> l.feed(c) } }).also { it.start() }
    }

    /** Glides to the nearer side of the screen after a drag, then saves the spot. */
    private fun snapToEdge() {
        val p = params ?: run { dragging = false; scheduleCheck(); return }
        val screenW = screenSize().first
        val w = root?.width ?: dp(Hardware.Size.FLOATING.width)
        val margin = dp(OverlayPlacement.SIDE_DP) - shadowPad
        val left = p.x + w / 2 < screenW / 2
        val target = if (left) margin else (screenW - w - margin).coerceAtLeast(margin)
        snap = android.animation.ValueAnimator.ofInt(p.x, target).apply {
            duration = if (android.animation.ValueAnimator.areAnimatorsEnabled()) 220 else 0
            interpolator = android.view.animation.DecelerateInterpolator()
            addUpdateListener { a -> moveTo(a.animatedValue as Int, p.y) }
            addListener(object : android.animation.AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: android.animation.Animator) {
                    dragging = false; snap = null
                    Prefs.setBubblePos(this@BubbleService, left, p.y + yOffset - imeTop)
                    place()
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
        dock.state = MicButton.State.IDLE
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
            dock.state = MicButton.State.IDLE
            reject(if (!rec.heardSpeech) "Didn't catch that" else "Hold the mic while you talk")
            scheduleCheck()
            return
        }
        // With no box at the press, the one in front now is the destination, unless that's the practice box.
        val front = if (intended == null) target() else null
        if (front != null && isHomeSandbox(front)) {
            liveNow?.cancel()
            dock.state = MicButton.State.IDLE
            scheduleCheck()
            return
        }
        busy = true; dock.state = MicButton.State.BUSY
        announce("Finishing")
        val t0 = SystemClock.elapsedRealtime()
        val timing = dev.offlineflow.core.Timing().apply { this.livePauses = livePauses; liveCuts = rec.cutCounts; this.upAt = upAt; recorderDrainMs = drainMs; stages["audio_flushed"] = drainMs }
        // The box the user was talking into (or, if none was reported at the press, the one in front now).
        val dest = intended ?: front?.let(::editorOf)
        intended = null
        // Read the names on screen while the speech model works.
        val names = dest?.node?.let { n -> scope.async(Dispatchers.Default) { runCatching { screenNames(n) }.getOrDefault(emptyList()) } }
        scope.launch {
            val singlePass = Brain.isSinglePassSpeech(this@BubbleService, models)
            val box = dest?.let(::boxFor)
            val delivery = box?.let { Delivery(it, ::pause) }
            /** The destination as it reads now, unless it has turned into something else. */
            fun destNow() = box?.takeIf { it.intact() }?.read()
            val preStyle = if (singlePass) dest?.let { Style.forApp(this@BubbleService, it.packageName, it.node.inputType) }
                ?: Style.fallback(this@BubbleService) else Style.POLISHED
            val preNames = if (singlePass) names?.await().orEmpty() else emptyList()
            val atStop = if (singlePass) destNow()?.takeIf { it.known } else null
            val canPreview = atStop != null && atStop.selStart == atStop.selEnd
            val previewBefore = if (canPreview) atStop!!.text.substring(0, atStop.selStart).takeLast(2) else ""

            var previewOk = canPreview
            var committed = false
            var streamDone = false
            var lastPreviewAt = 0L
            var previewScheduled = false
            val firstTokenAt = java.util.concurrent.atomic.AtomicLong(-1L)
            val latestPartial = java.util.concurrent.atomic.AtomicReference<String?>(null)

            val applyPreview = object : Runnable {
                override fun run() {
                    previewScheduled = false
                    if (streamDone || !previewOk || delivery == null) return
                    val partial = latestPartial.get() ?: return
                    if (partial.isEmpty()) return
                    if ("first_word" !in timing.stages && timing.upAt > 0) {
                        val at = firstTokenAt.get()
                        timing.stages["first_word"] = if (at > 0) at - timing.upAt else (dev.offlineflow.core.Timing.now() - timing.upAt)
                    }
                    val formatted = if (preStyle == Style.VERBATIM) partial else Continuity.apply(partial, previewBefore)
                    if (delivery.preview(formatted)) {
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
            // Once committed, the delivery looks after its own preview.
            fun restorePreviewIfNeeded() {
                stopPendingPreview()
                if (!committed) delivery?.restore()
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
                    toast("Hearsay couldn't write that down"); return@launch
                }
                stopPendingPreview()
                timing.mark("speech_done")
                val pkg = dest?.packageName
                suspend fun put(words: String, heard: String?, marks: dev.offlineflow.core.Timing?): Boolean {
                    // No box was ever reported: keep the words, and offer them with Retry.
                    if (dest == null || delivery == null) {
                        showChip(ChipAction.Retry(pkg, null, null, null, words, heard))
                        return false
                    }
                    committed = true
                    val out = delivery.commit(words) { marks?.mark("inserted") }
                    return report(out, dest, words, heard, pkg, timing = marks)
                }
                Snippets.load(this@BubbleService).match(raw)?.let { snippet ->
                    if (put(snippet, null, null)) watch.clear()
                    return@launch
                }
                val style = dest?.let { Style.forApp(this@BubbleService, it.packageName, it.node.inputType) }
                    ?: Style.forApp(this@BubbleService, pkg, 0)
                val cleaned = Brain.clean(this@BubbleService, models, raw, style, if (singlePass) preNames else names?.await().orEmpty(), timing, liveNow?.pieces)
                timing.mark("cleanup_done")
                if (cleaned.text.isBlank()) {
                    restorePreviewIfNeeded()
                    reject("Didn't catch any words")
                    return@launch
                }
                // Capitals and joins follow what is before the cursor (not our own preview).
                val before = if (canPreview) previewBefore
                    else destNow()?.let { it.text.substring(0, it.selStart).takeLast(2) }.orEmpty()
                val out = if (style == Style.VERBATIM) cleaned.text else Continuity.apply(cleaned.text, before)
                val heard = raw.trim().takeIf { style != Style.VERBATIM && it.isNotEmpty() }
                put(out, heard, timing)
                val ms = SystemClock.elapsedRealtime() - t0
                timing.edges = dev.offlineflow.audio.EdgeEnergy.measure(full) // after the text is in: off the measured path
                timing.line(ms).let { line ->
                    Log.i(TAG, "timing $line"); dev.offlineflow.Prefs.recordTiming(this@BubbleService, line)
                    val cloudSpeech = dev.offlineflow.cloud.CloudClient.from(this@BubbleService)
                        ?.takeIf { dev.offlineflow.cloud.CloudClient.speechOn(this@BubbleService) } != null
                    lastDictationId = dev.offlineflow.telemetry.Dictations.report(this@BubbleService, "floating mic", timing, ms, models,
                        style, pkg, raw, out, cloudSpeech = cloudSpeech, line = line)
                    watchedId = lastDictationId
                    dev.offlineflow.recordings.Recordings.keep(this@BubbleService, "floating mic", full, raw, out, timing, ms, models,
                        style, pkg)
                }
            } finally {
                restorePreviewIfNeeded()
                busy = false
                if (dock.state == MicButton.State.BUSY) dock.state = MicButton.State.IDLE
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

    /** True unless the app said no. A "no" that took seconds is a timeout: the write may still happen. */
    private fun performed(write: () -> Boolean): Boolean {
        val began = SystemClock.uptimeMillis()
        val ok = runCatching(write).getOrDefault(false)
        return ok || SystemClock.uptimeMillis() - began >= PENDING_MS
    }

    private fun setText(node: AccessibilityNodeInfo, value: String): Boolean = performed {
        node.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, value)
        })
    }

    private fun select(node: AccessibilityNodeInfo, start: Int, end: Int = start) {
        runCatching {
            node.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, Bundle().apply {
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, start)
                putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, end)
            })
        }
    }

    private suspend fun pause(ms: Long) = delay(ms)

    /** [editor] as [Delivery] sees it. */
    private fun boxFor(editor: Editor) = object : TextBox {
        private val node = editor.node

        override fun read(): TextBox.Field? {
            if (!runCatching { node.refresh() }.getOrDefault(false)) return null
            if (node.text == null && !node.isShowingHintText) {
                return TextBox.unreported(editor.hadText, node.textSelectionStart, node.textSelectionEnd)
            }
            editor.hadText = editor.hadText || node.text != null
            val (text, sel) = current(node)
            return TextBox.Field(text, sel.first, sel.last)
        }

        override fun intact() =
            runCatching { node.refresh() }.getOrDefault(false) && screenIdentity(node) == editor.screen

        override fun focused(): Boolean {
            // Nothing else claims focus (keyboard closed, say): it's still the box if it's still on screen.
            val now = target() ?: return intact() && node.isVisibleToUser
            return now == node && screenIdentity(now) == editor.screen
        }

        override fun set(value: String) = setText(node, value)
        override fun select(start: Int, end: Int) = this@BubbleService.select(node, start, end)
        override fun paste(piece: String) = this@BubbleService.paste(node, piece)
    }

    /**
     * Shows how a write went: the full stop (and Undo back to [heard], if cleanup changed it) when the box reads
     * what was meant, Retry when the app certainly got nothing, Copy when that can't be told. True if it landed.
     */
    private fun report(out: Delivery.Outcome, dest: Editor, words: String, heard: String?, pkg: String?,
                       timing: dev.offlineflow.core.Timing? = null): Boolean {
        Log.i(TAG, "insert ${out.result}")
        when (out.result) {
            Delivery.Result.LANDED -> Unit
            Delivery.Result.REJECTED, Delivery.Result.MOVED -> {
                val front = target()
                // Another app, or the practice box, is in front, where Retry can't go: hand the words over instead.
                val elsewhere = front != null && (isHomeSandbox(front) ||
                    out.result == Delivery.Result.MOVED && front.packageName?.toString() != pkg)
                showChip(
                    if (elsewhere) ChipAction.Copy(null, null, words)
                    else ChipAction.Retry(pkg, dest, out.base, out.left, words, heard)
                )
                reject("Not inserted")
                return false
            }
            Delivery.Result.UNCONFIRMED -> {
                showChip(ChipAction.Copy(dest, out, words))
                reject("Check the text")
                return false
            }
        }
        timing?.mark("insert_confirmed")
        watchedId = null
        dock.land()
        announce("Inserted")
        val after = out.after ?: return true
        watch.begin(dest.node, after, out.start, out.piece, SystemClock.elapsedRealtime())
        if (heard == null || !Landing.cleanupChanged(heard, out.piece) || !after.startsWith(out.piece, out.start)) return true
        val back = (if (out.piece.startsWith(" ")) " " else "") + Continuity.apply(heard, after.substring(0, out.start).takeLast(2))
        showChip(ChipAction.Undo(dest, after, out.start, out.piece, back))
        return true
    }

    private fun paste(node: AccessibilityNodeInfo, piece: String): Boolean {
        val cm = getSystemService(ClipboardManager::class.java)
        val old = runCatching { cm.primaryClip }.getOrNull()
        val ok = performed {
            cm.setPrimaryClip(ClipData.newPlainText("Hearsay", piece))
            node.performAction(AccessibilityNodeInfo.ACTION_PASTE)
        }
        // Put the user's clipboard back once the paste has landed.
        main.postDelayed({ runCatching { if (old != null) cm.setPrimaryClip(old) else cm.clearPrimaryClip() } }, 600)
        return ok
    }

    private fun buzz() {
        if (Prefs.haptics(this) && root != null) dock.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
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
        chipWindow?.let { runCatching { wm.removeViewImmediate(it) } }; chipWindow = null
        scope.cancel()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "HearsayBubble"
        private const val TALL_BOX_LINE_DP = 56
        private const val TAP_MS = 350L
        private const val CHECK_DEBOUNCE_MS = 120L
        /** Measure the composer row again this long after the draft changes. */
        private const val REPOSITION_MS = 80L
        private const val ROTATE_SETTLE_MS = 250L
        /** An accessibility write that fails only after this long timed out rather than being refused. */
        private const val PENDING_MS = 4_000L
        /** How long Undo, and Retry or Copy, stay up. */
        private const val UNDO_MS = 5_000L
        private const val RETRY_MS = 15_000L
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
