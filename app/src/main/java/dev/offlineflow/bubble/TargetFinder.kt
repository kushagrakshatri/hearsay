package dev.offlineflow.bubble

/**
 * Pure-Kotlin target field resolution, password detection, editable-ancestor capture,
 * IME geometry, and follow-up retry policy for [BubbleService].
 *
 * Kept free of Android framework calls so every rule can be unit-tested directly on the JVM.
 */
object TargetFinder {
    // Android InputType bitmasks / classes / password variations (android.text.InputType).
    const val TYPE_NULL = 0
    const val TYPE_MASK_CLASS = 0x0000000f
    const val TYPE_MASK_VARIATION = 0x00000ff0
    const val TYPE_CLASS_TEXT = 0x00000001
    const val TYPE_CLASS_NUMBER = 0x00000002
    const val TYPE_TEXT_VARIATION_PASSWORD = 0x00000080
    const val TYPE_TEXT_VARIATION_VISIBLE_PASSWORD = 0x00000090
    const val TYPE_TEXT_VARIATION_WEB_PASSWORD = 0x000000e0
    const val TYPE_NUMBER_VARIATION_PASSWORD = 0x00000010

    // Android AccessibilityNodeInfo action IDs (android.view.accessibility.AccessibilityNodeInfo).
    const val ACTION_PASTE = 0x00008000
    const val ACTION_SET_TEXT = 0x00200000

    // Bounded traversal limits so huge accessibility trees never stall the main thread.
    const val MAX_VISITED_NODES = 400
    const val MAX_DEPTH = 30
    const val MAX_CHILDREN_PER_NODE = 80
    const val MAX_PARENT_CAPTURE_LEVELS = 3
    const val UNSET_WINDOW_ID = -1

    /** Follow-up retry delays (ms) when IME/focus state is mid-transition. */
    val RETRY_DELAYS_MS: LongArray = longArrayOf(250L, 550L)

    data class NodeBounds(val left: Int, val top: Int, val right: Int, val bottom: Int) {
        val width: Int get() = right - left
        val height: Int get() = bottom - top
    }

    /** Thin lazy abstraction over an AccessibilityNodeInfo so tree walks only touch visited nodes. */
    interface NodeHandle<T> {
        val raw: T
        val isEditable: Boolean
        val isPassword: Boolean
        val isFocused: Boolean
        val isAccessibilityFocused: Boolean
        val isFocusable: Boolean
        val isVisibleToUser: Boolean
        val className: String?
        val inputType: Int
        val textSelectionStart: Int
        val windowId: Int
        val childCount: Int
        val actionIds: Set<Int>
        fun childAt(index: Int): NodeHandle<T>?
        fun parent(): NodeHandle<T>?
        fun refresh(): Boolean
        fun findInputFocus(): NodeHandle<T>?
        fun bounds(): NodeBounds
        fun sameAs(other: NodeHandle<T>): Boolean
    }

    data class AppWindow<T>(
        val windowId: Int,
        val isActive: Boolean,
        val root: NodeHandle<T>,
    )

    data class ResolveResult<T>(
        val target: T?,
        val passwordBlocked: Boolean,
    ) {
        companion object {
            fun <T> found(target: T) = ResolveResult(target, passwordBlocked = false)
            fun <T> blocked() = ResolveResult<T>(null, passwordBlocked = true)
            fun <T> none() = ResolveResult<T>(null, passwordBlocked = false)
        }
    }

    sealed class CaptureResult<out T> {
        data class Editable<T>(val node: T) : CaptureResult<T>()
        data object Password : CaptureResult<Nothing>()
        data object None : CaptureResult<Nothing>()
    }

    /** True if [inputType] has any Android text or numeric password variation. */
    fun isPasswordInputType(inputType: Int): Boolean {
        if (inputType == TYPE_NULL) return false
        val cls = inputType and TYPE_MASK_CLASS
        val variation = inputType and TYPE_MASK_VARIATION
        return when (cls) {
            TYPE_CLASS_TEXT -> variation == TYPE_TEXT_VARIATION_PASSWORD ||
                variation == TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
                variation == TYPE_TEXT_VARIATION_WEB_PASSWORD
            TYPE_CLASS_NUMBER -> variation == TYPE_NUMBER_VARIATION_PASSWORD
            else -> false
        }
    }

    /** True if [node] is marked as a password or has a password [NodeHandle.inputType]. */
    fun isPasswordField(node: NodeHandle<*>): Boolean =
        node.isPassword || isPasswordInputType(node.inputType)

    /**
     * Universal editable-field check across classic Views, AppCompat/Material/React Native
     * EditText subclasses, Jetpack Compose semantics nodes, WebViews, Flutter, and custom editors.
     */
    fun looksEditable(node: NodeHandle<*>): Boolean {
        if (node.isEditable) return true
        val cls = node.className
        if (cls != null && (cls.endsWith("EditText") ||
                cls.endsWith("AutoCompleteTextView") ||
                cls.endsWith("MultiAutoCompleteTextView") ||
                cls.endsWith("SearchAutoComplete"))
        ) return true
        if (node.inputType != TYPE_NULL && node.isFocusable) return true
        val actions = node.actionIds
        if (ACTION_SET_TEXT in actions) return true
        if (ACTION_PASTE in actions && (node.isFocused || node.isEditable)) return true
        return false
    }

    /**
     * Inspects [source] and up to [maxParentLevels] parent levels to capture an editable node
     * (e.g. tapping a Compose placeholder Text inside BasicTextField's decorationBox).
     * Returns [CaptureResult.Password] if [source] or any checked ancestor is a password field.
     */
    fun <T> findEditableForCapture(
        source: NodeHandle<T>?,
        maxParentLevels: Int = MAX_PARENT_CAPTURE_LEVELS,
    ): CaptureResult<T> {
        var cur = source ?: return CaptureResult.None
        for (level in 0..maxParentLevels) {
            if (isPasswordField(cur)) return CaptureResult.Password
            if (looksEditable(cur)) return CaptureResult.Editable(cur.raw)
            cur = cur.parent() ?: break
        }
        return CaptureResult.None
    }

    /**
     * Resolves the editable non-password target field in priority order:
     * 1. Direct FOCUS_INPUT (or focused editable descendant inside a non-editable container).
     * 2. Application windows (`rootInActiveWindow`, active windows, other windows, deduplicated):
     *    each window's FOCUS_INPUT, then visible focused/a11y-focused tree walk.
     * 3. `lastEditable` fallback (refreshed, visible, editable, non-password, and either focused
     *    or belonging to the active application window while the IME is visible).
     * 4. IME-up active-window fallback (active text selection preferred, or unique visible
     *    editable node when no visible password field is present).
     *
     * Security invariant: if any focused field (including a virtual child inside a focused
     * container) is a password field, returns [ResolveResult.blocked] immediately without fallback.
     */
    fun <T> resolve(
        directInputFocus: NodeHandle<T>?,
        rootInActiveWindow: NodeHandle<T>?,
        appWindows: List<AppWindow<T>>,
        lastEditable: NodeHandle<T>?,
        imeVisible: Boolean,
    ): ResolveResult<T> {
        // 1. Direct FOCUS_INPUT
        if (directInputFocus != null) {
            val res = resolveFocusedNode(directInputFocus)
            if (res.passwordBlocked || res.target != null) return res
        }

        // 2. Application windows in priority order (deduplicated)
        val orderedWindows = orderAndDeduplicateWindows(rootInActiveWindow, appWindows)
        for (window in orderedWindows) {
            val windowFocus = window.root.findInputFocus()
            if (windowFocus != null) {
                val focusedRes = resolveFocusedNode(windowFocus)
                if (focusedRes.passwordBlocked || focusedRes.target != null) return focusedRes
            }
            val treeRes = findFocusedInSubtree(window.root, allowAccessibilityFocus = true, skipRoot = false)
            if (treeRes.passwordBlocked || treeRes.target != null) return treeRes
        }

        // 3. lastEditable fallback
        val activeWindows = orderedWindows.filter { it.isActive }
        val activeWindowIds = activeWindows.mapNotNull { it.windowId.takeIf { id -> id != UNSET_WINDOW_ID } }.toSet()
        val activeRoots = activeWindows.map { it.root }

        if (lastEditable != null && lastEditable.refresh()) {
            if (isPasswordField(lastEditable)) {
                if (lastEditable.isFocused || lastEditable.isAccessibilityFocused) {
                    return ResolveResult.blocked()
                }
            } else if (lastEditable.isVisibleToUser && looksEditable(lastEditable)) {
                val inActiveWindow = belongsToActiveWindow(lastEditable, activeWindowIds, activeRoots)
                if (lastEditable.isFocused || (imeVisible && inActiveWindow)) {
                    return ResolveResult.found(lastEditable.raw)
                }
            }
        }

        // 4. IME-up active-window fallback
        if (imeVisible) {
            val activeRoot = activeRoots.firstOrNull()
            if (activeRoot != null) {
                return findImeUpFallback(activeRoot, lastEditable)
            }
        }

        return ResolveResult.none()
    }

    private fun <T> resolveFocusedNode(node: NodeHandle<T>): ResolveResult<T> {
        if (isPasswordField(node)) return ResolveResult.blocked()
        if (looksEditable(node)) return ResolveResult.found(node.raw)
        // Non-editable container (AndroidComposeView, WebView, FlutterView, ViewGroup):
        // search its visible subtree for a focused editable (or password) descendant.
        return findFocusedInSubtree(node, allowAccessibilityFocus = false, skipRoot = true)
    }

    private fun <T> findFocusedInSubtree(
        root: NodeHandle<T>,
        allowAccessibilityFocus: Boolean,
        skipRoot: Boolean,
    ): ResolveResult<T> {
        var visited = 0
        var a11yCandidate: NodeHandle<T>? = null

        fun walk(node: NodeHandle<T>, depth: Int): ResolveResult<T>? {
            if (visited >= MAX_VISITED_NODES || depth > MAX_DEPTH) return null
            visited++

            val isRoot = depth == 0
            if (!isRoot && !node.isVisibleToUser) return null

            if (!(skipRoot && isRoot) && node.isVisibleToUser) {
                val focused = node.isFocused
                val a11yFocused = allowAccessibilityFocus && node.isAccessibilityFocused
                if (focused || a11yFocused) {
                    if (isPasswordField(node)) return ResolveResult.blocked()
                    if (looksEditable(node)) {
                        if (focused) return ResolveResult.found(node.raw)
                        if (a11yCandidate == null) a11yCandidate = node
                    }
                }
            }

            val count = minOf(node.childCount, MAX_CHILDREN_PER_NODE)
            for (i in 0 until count) {
                if (visited >= MAX_VISITED_NODES) break
                val child = node.childAt(i) ?: continue
                val res = walk(child, depth + 1)
                if (res != null) return res
            }
            return null
        }

        val direct = walk(root, 0)
        if (direct != null) return direct
        return a11yCandidate?.let { ResolveResult.found(it.raw) } ?: ResolveResult.none()
    }

    private fun <T> orderAndDeduplicateWindows(
        rootInActiveWindow: NodeHandle<T>?,
        appWindows: List<AppWindow<T>>,
    ): List<AppWindow<T>> {
        val candidates = ArrayList<AppWindow<T>>(appWindows.size + 1)
        if (rootInActiveWindow != null) {
            candidates += AppWindow(rootInActiveWindow.windowId, isActive = true, root = rootInActiveWindow)
        }
        for (w in appWindows) if (w.isActive) candidates += w
        for (w in appWindows) if (!w.isActive) candidates += w

        val result = ArrayList<AppWindow<T>>(candidates.size)
        val seenIds = HashSet<Int>()
        val seenRoots = ArrayList<NodeHandle<T>>()
        for (w in candidates) {
            val effectiveId = if (w.windowId != UNSET_WINDOW_ID) w.windowId else w.root.windowId
            if (effectiveId != UNSET_WINDOW_ID && effectiveId in seenIds) continue
            if (seenRoots.any { it.sameAs(w.root) }) continue
            if (effectiveId != UNSET_WINDOW_ID) seenIds += effectiveId
            seenRoots += w.root
            result += if (effectiveId != w.windowId) w.copy(windowId = effectiveId) else w
        }
        return result
    }

    private fun <T> belongsToActiveWindow(
        node: NodeHandle<T>,
        activeWindowIds: Set<Int>,
        activeRoots: List<NodeHandle<T>>,
    ): Boolean {
        if (activeWindowIds.isNotEmpty() && node.windowId != UNSET_WINDOW_ID) {
            return node.windowId in activeWindowIds
        }
        if (activeRoots.isEmpty()) return false
        var cur: NodeHandle<T>? = node
        var depth = 0
        while (cur != null && depth <= MAX_DEPTH) {
            if (activeRoots.any { it.sameAs(cur) }) return true
            cur = cur.parent()
            depth++
        }
        return false
    }

    private fun <T> findImeUpFallback(
        activeRoot: NodeHandle<T>,
        lastEditable: NodeHandle<T>?,
    ): ResolveResult<T> {
        var visited = 0
        var sawVisiblePassword = false
        val editables = ArrayList<NodeHandle<T>>()

        fun walk(node: NodeHandle<T>, depth: Int): Boolean {
            if (visited >= MAX_VISITED_NODES || depth > MAX_DEPTH) return false
            visited++

            if (depth > 0 && !node.isVisibleToUser) return false

            if (node.isVisibleToUser) {
                if (isPasswordField(node)) {
                    if (node.isFocused || node.isAccessibilityFocused) return true
                    sawVisiblePassword = true
                } else if (looksEditable(node)) {
                    editables += node
                }
            }

            val count = minOf(node.childCount, MAX_CHILDREN_PER_NODE)
            for (i in 0 until count) {
                if (visited >= MAX_VISITED_NODES) break
                val child = node.childAt(i) ?: continue
                if (walk(child, depth + 1)) return true
            }
            return false
        }

        if (walk(activeRoot, 0)) return ResolveResult.blocked()

        val withSelection = editables.filter { it.textSelectionStart >= 0 }
        if (withSelection.isNotEmpty()) {
            if (withSelection.size == 1) return ResolveResult.found(withSelection[0].raw)
            if (lastEditable != null) {
                withSelection.firstOrNull { it.sameAs(lastEditable) }?.let { return ResolveResult.found(it.raw) }
            }
            var best = withSelection[0]
            var bestBottom = best.bounds().bottom
            for (i in 1 until withSelection.size) {
                val candidate = withSelection[i]
                val bottom = candidate.bounds().bottom
                if (bottom >= bestBottom) {
                    best = candidate
                    bestBottom = bottom
                }
            }
            return ResolveResult.found(best.raw)
        }

        if (editables.size == 1 && !sawVisiblePassword) {
            return ResolveResult.found(editables[0].raw)
        }

        return ResolveResult.none()
    }

    // ------------------------------------------------------------------ IME geometry

    /** Ignores empty-bounds TYPE_INPUT_METHOD windows left behind when the keyboard is hidden. */
    fun isValidImeBounds(bounds: NodeBounds): Boolean =
        bounds.width > 0 && bounds.height > 0

    /** Top of the keyboard's visible content (keys, toolbar), skipping full-height transparent containers. */
    fun visibleTop(root: NodeHandle<*>, screenH: Int): Int {
        if (screenH <= 0) return Int.MAX_VALUE
        var best = Int.MAX_VALUE
        var visited = 0
        fun walk(n: NodeHandle<*>, depth: Int) {
            if (visited++ >= MAX_VISITED_NODES) return
            val c = n.bounds()
            if (n.isVisibleToUser && c.height in 1 until screenH / 2 && c.top > screenH * 3 / 10) {
                best = minOf(best, c.top)
            }
            if (depth < 8) {
                val count = minOf(n.childCount, 40)
                for (i in 0 until count) {
                    n.childAt(i)?.let { walk(it, depth + 1) }
                }
            }
        }
        walk(root, 0)
        return best
    }

    /**
     * Computes the y-coordinate of the keyboard's top edge.
     * On Android 15/16 edge-to-edge, an IME may report a full-screen transparent window (`top <= 30%`
     * of `screenH`); in that case, use [visibleTop] when available rather than `minOf(0, visibleTop)`.
     */
    fun computeImeTop(windowBounds: NodeBounds, imeRoot: NodeHandle<*>?, screenH: Int): Int {
        val contentTop = imeRoot?.let { visibleTop(it, screenH) } ?: Int.MAX_VALUE
        val fullScreenContainer = screenH > 0 && windowBounds.top <= screenH * 3 / 10
        return when {
            fullScreenContainer && contentTop < Int.MAX_VALUE -> contentTop
            contentTop < Int.MAX_VALUE -> minOf(windowBounds.top, contentTop)
            else -> windowBounds.top
        }
    }

    // ------------------------------------------------------------------ follow-up retry policy

    /**
     * Decides whether to schedule a bounded follow-up retry check after hiding the bubble.
     * Retries only when one of ([imeVisible], [hasTarget]) is true and the other is false
     * (keyboard animating in or Compose/WebView semantics lagging), never for password fields,
     * never once shown, and never beyond [RETRY_DELAYS_MS].
     */
    fun nextRetryDelayMs(
        imeVisible: Boolean,
        hasTarget: Boolean,
        passwordBlocked: Boolean,
        retriesUsed: Int,
        shown: Boolean = false,
    ): Long? {
        if (shown || passwordBlocked) return null
        if (imeVisible == hasTarget) return null
        if (retriesUsed !in RETRY_DELAYS_MS.indices) return null
        return RETRY_DELAYS_MS[retriesUsed]
    }
}
