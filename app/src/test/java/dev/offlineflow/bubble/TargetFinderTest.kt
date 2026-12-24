package dev.offlineflow.bubble

import dev.offlineflow.bubble.TargetFinder.ACTION_PASTE
import dev.offlineflow.bubble.TargetFinder.ACTION_SET_TEXT
import dev.offlineflow.bubble.TargetFinder.AppWindow
import dev.offlineflow.bubble.TargetFinder.CaptureResult
import dev.offlineflow.bubble.TargetFinder.NodeBounds
import dev.offlineflow.bubble.TargetFinder.NodeHandle
import dev.offlineflow.bubble.TargetFinder.TYPE_CLASS_NUMBER
import dev.offlineflow.bubble.TargetFinder.TYPE_CLASS_TEXT
import dev.offlineflow.bubble.TargetFinder.TYPE_NULL
import dev.offlineflow.bubble.TargetFinder.TYPE_NUMBER_VARIATION_PASSWORD
import dev.offlineflow.bubble.TargetFinder.TYPE_TEXT_VARIATION_PASSWORD
import dev.offlineflow.bubble.TargetFinder.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
import dev.offlineflow.bubble.TargetFinder.TYPE_TEXT_VARIATION_WEB_PASSWORD
import dev.offlineflow.bubble.TargetFinder.UNSET_WINDOW_ID
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TargetFinderTest {

    private class FakeNode(
        val id: String,
        override val isEditable: Boolean = false,
        override val isPassword: Boolean = false,
        override val isFocused: Boolean = false,
        override val isAccessibilityFocused: Boolean = false,
        override val isFocusable: Boolean = false,
        override val isVisibleToUser: Boolean = true,
        override val className: String? = "android.view.View",
        override val inputType: Int = TYPE_NULL,
        override val textSelectionStart: Int = -1,
        override val windowId: Int = 1,
        override val actionIds: Set<Int> = emptySet(),
        val nodeBounds: NodeBounds = NodeBounds(0, 0, 1080, 100),
        var refreshOk: Boolean = true,
        var inputFocusResult: FakeNode? = null,
        children: List<FakeNode> = emptyList(),
    ) : NodeHandle<String> {
        private var parentNode: FakeNode? = null
        private val childNodes = ArrayList<FakeNode>()
        var visitCount: Int = 0

        init {
            for (c in children) addChild(c)
        }

        fun addChild(child: FakeNode): FakeNode {
            child.parentNode = this
            childNodes += child
            return this
        }

        override val raw: String get() = id
        override val childCount: Int get() = childNodes.size

        override fun childAt(index: Int): NodeHandle<String>? {
            val child = childNodes.getOrNull(index) ?: return null
            child.visitCount++
            return child
        }

        override fun parent(): NodeHandle<String>? = parentNode
        override fun refresh(): Boolean = refreshOk
        override fun findInputFocus(): NodeHandle<String>? = inputFocusResult
        override fun bounds(): NodeBounds = nodeBounds
        override fun sameAs(other: NodeHandle<String>): Boolean = raw == other.raw
    }

    // ------------------------------------------------------------------ Classic Views & looksEditable

    @Test
    fun classicEditTextDirectFocusInput() {
        val edit = FakeNode(
            id = "msg_input",
            isEditable = true,
            isFocused = true,
            className = "android.widget.EditText",
        )
        val res = TargetFinder.resolve(
            directInputFocus = edit,
            rootInActiveWindow = null,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("msg_input", res.target)
        assertFalse(res.passwordBlocked)
    }

    @Test
    fun looksEditableCoversKnownSubclassesAndSignals() {
        assertTrue(TargetFinder.looksEditable(FakeNode("a", className = "androidx.appcompat.widget.AppCompatEditText")))
        assertTrue(TargetFinder.looksEditable(FakeNode("b", className = "com.google.android.material.textfield.TextInputEditText")))
        assertTrue(TargetFinder.looksEditable(FakeNode("c", className = "com.facebook.react.views.textinput.ReactEditText")))
        assertTrue(TargetFinder.looksEditable(FakeNode("d", className = "android.widget.AutoCompleteTextView")))
        assertTrue(TargetFinder.looksEditable(FakeNode("e", className = "android.widget.MultiAutoCompleteTextView")))
        assertTrue(TargetFinder.looksEditable(FakeNode("f", className = "androidx.appcompat.widget.SearchView\$SearchAutoComplete")))
        assertTrue(TargetFinder.looksEditable(FakeNode("g", actionIds = setOf(ACTION_SET_TEXT))))
        assertTrue(TargetFinder.looksEditable(FakeNode("h", inputType = TYPE_CLASS_TEXT, isFocusable = true)))
        assertFalse(TargetFinder.looksEditable(FakeNode("i", inputType = TYPE_CLASS_TEXT, isFocusable = false)))
        assertTrue(TargetFinder.looksEditable(FakeNode("j", actionIds = setOf(ACTION_PASTE), isFocused = true)))
        assertFalse(TargetFinder.looksEditable(FakeNode("k", actionIds = setOf(ACTION_PASTE), isFocused = false, isEditable = false)))
        assertFalse(TargetFinder.looksEditable(FakeNode("l", className = "android.widget.TextView")))
    }

    // ------------------------------------------------------------------ Jetpack Compose

    @Test
    fun composeContainerFocusResolvesFocusedVirtualBasicTextFieldChild() {
        val basicTextField = FakeNode(
            id = "compose_composer",
            isEditable = true,
            isFocused = true,
            className = "android.widget.EditText",
            actionIds = setOf(ACTION_SET_TEXT),
        )
        val composeView = FakeNode(
            id = "android_compose_view",
            isEditable = false,
            isFocused = true,
            className = "androidx.compose.ui.platform.AndroidComposeView",
            children = listOf(
                FakeNode("header", className = "android.widget.TextView"),
                FakeNode("bottom_bar", children = listOf(basicTextField)),
            ),
        )

        val res = TargetFinder.resolve(
            directInputFocus = composeView,
            rootInActiveWindow = composeView,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("compose_composer", res.target)
        assertFalse(res.passwordBlocked)
    }

    @Test
    fun composePlaceholderClickCapturesEditableAncestorUpToThreeLevels() {
        val placeholder1 = FakeNode("placeholder_1", className = "android.widget.TextView")
        FakeNode("basic_field_1", isEditable = true, children = listOf(placeholder1))
        assertEquals(CaptureResult.Editable("basic_field_1"), TargetFinder.findEditableForCapture(placeholder1))

        val leaf3 = FakeNode("leaf_3")
        FakeNode(
            "basic_field_3",
            isEditable = true,
            children = listOf(FakeNode("lvl1", children = listOf(FakeNode("lvl2", children = listOf(leaf3))))),
        )
        assertEquals(CaptureResult.Editable("basic_field_3"), TargetFinder.findEditableForCapture(leaf3))

        val leaf4 = FakeNode("leaf_4")
        FakeNode(
            "basic_field_4",
            isEditable = true,
            children = listOf(
                FakeNode("l1", children = listOf(FakeNode("l2", children = listOf(FakeNode("l3", children = listOf(leaf4)))))),
            ),
        )
        assertEquals(CaptureResult.None, TargetFinder.findEditableForCapture(leaf4))

        val pwPlaceholder = FakeNode("pw_placeholder")
        FakeNode("pw_field", isEditable = true, isPassword = true, children = listOf(pwPlaceholder))
        assertEquals(CaptureResult.Password, TargetFinder.findEditableForCapture(pwPlaceholder))
    }

    @Test
    fun composeLastEditableFallbackWhenImeIsUpAndFocusLags() {
        val field = FakeNode(
            id = "compose_field",
            isEditable = true,
            isFocused = false,
            windowId = 7,
        )
        val root = FakeNode("root", windowId = 7, children = listOf(field))

        // Accepted when IME is visible and lastEditable belongs to active window.
        val withIme = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = field,
            imeVisible = true,
        )
        assertEquals("compose_field", withIme.target)

        // Rejected when IME is NOT visible and field isn't focused.
        val withoutIme = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = field,
            imeVisible = false,
        )
        assertNull(withoutIme.target)

        // Rejected when lastEditable belongs to a different window.
        val otherWindowField = FakeNode(id = "stale_other_app", isEditable = true, isFocused = false, windowId = 99)
        val otherRoot = FakeNode("root_with_two", windowId = 7, children = listOf(
            FakeNode("f1", isEditable = true, windowId = 7),
            FakeNode("f2", isEditable = true, windowId = 7),
        ))
        val wrongWin = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = otherRoot,
            appWindows = emptyList(),
            lastEditable = otherWindowField,
            imeVisible = true,
        )
        assertNull(wrongWin.target)

        // Works via parent chain when windowId is UNSET_WINDOW_ID.
        val unsetField = FakeNode(id = "unset_field", isEditable = true, isFocused = false, windowId = UNSET_WINDOW_ID)
        val unsetRoot = FakeNode("unset_root", windowId = UNSET_WINDOW_ID, children = listOf(unsetField))
        val unsetRes = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = unsetRoot,
            appWindows = listOf(AppWindow(UNSET_WINDOW_ID, isActive = true, root = unsetRoot)),
            lastEditable = unsetField,
            imeVisible = true,
        )
        assertEquals("unset_field", unsetRes.target)
    }

    @Test
    fun composeRecompositionStaleLastEditableFallsBackToUniqueVisibleEditableWhenImeUp() {
        val staleLast = FakeNode("old_recomposed_node", isEditable = true, refreshOk = false, windowId = 1)
        val liveComposer = FakeNode(
            id = "live_composer",
            isEditable = true,
            isFocused = false, // Compose focus flag lagged
            textSelectionStart = -1,
            windowId = 1,
        )
        val root = FakeNode("compose_root", windowId = 1, children = listOf(liveComposer))

        val res = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = staleLast,
            imeVisible = true,
        )
        assertEquals("live_composer", res.target)
        assertFalse(res.passwordBlocked)

        // Must NOT guess when IME is hidden.
        val hidden = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = staleLast,
            imeVisible = false,
        )
        assertNull(hidden.target)
    }

    @Test
    fun imeUpFallbackPrefersActiveSelectionAndBottomMostComposer() {
        val topSearch = FakeNode(
            id = "top_search",
            isEditable = true,
            isFocused = false,
            textSelectionStart = 0,
            nodeBounds = NodeBounds(0, 120, 1080, 220),
        )
        val bottomComposer = FakeNode(
            id = "bottom_composer",
            isEditable = true,
            isFocused = false,
            textSelectionStart = 5,
            nodeBounds = NodeBounds(0, 1380, 1080, 1500),
        )
        val root = FakeNode("chat_root", children = listOf(topSearch, bottomComposer))

        // Without lastEditable, picks bottom-most node near the keyboard.
        val bottomRes = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("bottom_composer", bottomRes.target)

        // With stale lastEditable matching topSearch identity, prefers topSearch.
        val staleTopMatch = FakeNode("top_search", isEditable = true, refreshOk = false)
        val matchedRes = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = staleTopMatch,
            imeVisible = true,
        )
        assertEquals("top_search", matchedRes.target)
    }

    @Test
    fun imeUpUniqueEditableFallbackRefusesWhenVisiblePasswordFieldExists() {
        val username = FakeNode("username", isEditable = true, isFocused = false, textSelectionStart = -1)
        val password = FakeNode("password", isEditable = true, isPassword = true, isFocused = false)
        val root = FakeNode("login_root", children = listOf(username, password))

        val res = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertNull(res.target)
        assertFalse(res.passwordBlocked)
    }

    // ------------------------------------------------------------------ WebView & Flutter

    @Test
    fun webViewContentEditableResolvedViaActionPasteOrInputType() {
        val pasteDiv = FakeNode(
            id = "web_contenteditable",
            isEditable = false,
            isFocused = true,
            className = "android.view.View",
            actionIds = setOf(ACTION_PASTE),
        )
        val webView = FakeNode(
            id = "webview",
            isEditable = false,
            isFocused = true,
            className = "android.webkit.WebView",
            children = listOf(pasteDiv),
        )
        val res1 = TargetFinder.resolve(
            directInputFocus = webView,
            rootInActiveWindow = webView,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("web_contenteditable", res1.target)

        val inputTypeDiv = FakeNode(
            id = "web_input_type",
            isEditable = false,
            isFocused = true,
            isFocusable = true,
            className = "android.view.View",
            inputType = TYPE_CLASS_TEXT,
        )
        val webView2 = FakeNode(
            id = "webview_2",
            className = "android.webkit.WebView",
            children = listOf(inputTypeDiv),
        )
        val res2 = TargetFinder.resolve(
            directInputFocus = webView2,
            rootInActiveWindow = webView2,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("web_input_type", res2.target)
    }

    @Test
    fun flutterVirtualNodeResolvedViaActionSetTextInsideNonEditableContainer() {
        val flutterInput = FakeNode(
            id = "flutter_text_field",
            isEditable = false,
            isFocused = true,
            className = "android.view.View",
            actionIds = setOf(ACTION_SET_TEXT),
        )
        val flutterView = FakeNode(
            id = "flutter_view",
            isEditable = false,
            isFocused = true,
            className = "io.flutter.embedding.android.FlutterView",
            children = listOf(FakeNode("canvas_group", children = listOf(flutterInput))),
        )

        val res = TargetFinder.resolve(
            directInputFocus = flutterView,
            rootInActiveWindow = flutterView,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("flutter_text_field", res.target)
        assertFalse(res.passwordBlocked)
    }

    // ------------------------------------------------------------------ Password blocking (security invariant)

    @Test
    fun passwordInputTypeDetectionCoversAllTextAndNumberPasswordVariations() {
        val noSuggestionsFlag = 0x00080000
        assertTrue(TargetFinder.isPasswordInputType(TYPE_CLASS_TEXT or TYPE_TEXT_VARIATION_PASSWORD))
        assertTrue(TargetFinder.isPasswordInputType(TYPE_CLASS_TEXT or TYPE_TEXT_VARIATION_PASSWORD or noSuggestionsFlag))
        assertTrue(TargetFinder.isPasswordInputType(TYPE_CLASS_TEXT or TYPE_TEXT_VARIATION_VISIBLE_PASSWORD))
        assertTrue(TargetFinder.isPasswordInputType(TYPE_CLASS_TEXT or TYPE_TEXT_VARIATION_WEB_PASSWORD))
        assertTrue(TargetFinder.isPasswordInputType(TYPE_CLASS_NUMBER or TYPE_NUMBER_VARIATION_PASSWORD))

        // Non-password input types (including TYPE_TEXT_VARIATION_URI == 0x10 which shares numeric value with NUMBER password)
        assertFalse(TargetFinder.isPasswordInputType(TYPE_NULL))
        assertFalse(TargetFinder.isPasswordInputType(TYPE_CLASS_TEXT))
        assertFalse(TargetFinder.isPasswordInputType(TYPE_CLASS_TEXT or 0x10))
        assertFalse(TargetFinder.isPasswordInputType(TYPE_CLASS_NUMBER))
    }

    @Test
    fun directPasswordFieldBlocksAndNeverFallsBackToLastEditableOrOtherField() {
        val fallback = FakeNode("prev_field", isEditable = true, isFocused = true, windowId = 1)
        val pwByFlag = FakeNode("pw_flag", isEditable = true, isPassword = true, isFocused = true)
        val pwByInputType = FakeNode(
            "pw_input_type",
            isEditable = true,
            isPassword = false,
            inputType = TYPE_CLASS_TEXT or TYPE_TEXT_VARIATION_WEB_PASSWORD,
            isFocused = true,
        )
        val activeRoot = FakeNode("root", windowId = 1, children = listOf(fallback, pwByFlag))

        val res1 = TargetFinder.resolve(
            directInputFocus = pwByFlag,
            rootInActiveWindow = activeRoot,
            appWindows = emptyList(),
            lastEditable = fallback,
            imeVisible = true,
        )
        assertNull(res1.target)
        assertTrue(res1.passwordBlocked)

        val res2 = TargetFinder.resolve(
            directInputFocus = pwByInputType,
            rootInActiveWindow = activeRoot,
            appWindows = emptyList(),
            lastEditable = fallback,
            imeVisible = true,
        )
        assertNull(res2.target)
        assertTrue(res2.passwordBlocked)
    }

    @Test
    fun composeVirtualPasswordChildBlocksAndNeverFallsBackToLastEditableOrSibling() {
        val siblingUser = FakeNode("username_field", isEditable = true, isFocused = false, windowId = 1)
        val virtualPw = FakeNode(
            id = "compose_password",
            isEditable = true,
            isFocused = true,
            isPassword = false,
            inputType = TYPE_CLASS_NUMBER or TYPE_NUMBER_VARIATION_PASSWORD,
            windowId = 1,
        )
        val composeView = FakeNode(
            id = "android_compose_view",
            className = "androidx.compose.ui.platform.AndroidComposeView",
            isFocused = true,
            windowId = 1,
            children = listOf(siblingUser, virtualPw),
        )

        // Via directInputFocus on AndroidComposeView
        val resDirect = TargetFinder.resolve(
            directInputFocus = composeView,
            rootInActiveWindow = composeView,
            appWindows = emptyList(),
            lastEditable = siblingUser,
            imeVisible = true,
        )
        assertNull(resDirect.target)
        assertTrue(resDirect.passwordBlocked)

        // Via window tree walk when directInputFocus is null
        val resTree = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = composeView,
            appWindows = emptyList(),
            lastEditable = siblingUser,
            imeVisible = true,
        )
        assertNull(resTree.target)
        assertTrue(resTree.passwordBlocked)
    }

    // ------------------------------------------------------------------ Multi-window & focus priority

    @Test
    fun activeDialogOrBottomSheetWinsOverBackgroundWindow() {
        val bgField = FakeNode("bg_edit", isEditable = true, isFocused = true, windowId = 10)
        val bgRoot = FakeNode("bg_root", windowId = 10, inputFocusResult = bgField, children = listOf(bgField))

        val dialogField = FakeNode("sheet_compose_input", isEditable = true, isFocused = true, windowId = 20)
        val dialogRoot = FakeNode("sheet_root", windowId = 20, inputFocusResult = null, children = listOf(dialogField))

        // Background window listed first in appWindows, but dialog is active -> dialog wins.
        val res = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = null,
            appWindows = listOf(
                AppWindow(windowId = 10, isActive = false, root = bgRoot),
                AppWindow(windowId = 20, isActive = true, root = dialogRoot),
            ),
            lastEditable = bgField,
            imeVisible = true,
        )
        assertEquals("sheet_compose_input", res.target)
        assertFalse(res.passwordBlocked)
    }

    @Test
    fun activeWindowFocusedPasswordBlocksBackgroundEditable() {
        val bgField = FakeNode("bg_edit", isEditable = true, isFocused = true, windowId = 10)
        val bgRoot = FakeNode("bg_root", windowId = 10, inputFocusResult = bgField, children = listOf(bgField))

        val dialogPw = FakeNode("dialog_pw", isEditable = true, isPassword = true, isFocused = true, windowId = 20)
        val dialogRoot = FakeNode("dialog_root", windowId = 20, children = listOf(dialogPw))

        val res = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = dialogRoot,
            appWindows = listOf(
                AppWindow(windowId = 20, isActive = true, root = dialogRoot),
                AppWindow(windowId = 10, isActive = false, root = bgRoot),
            ),
            lastEditable = bgField,
            imeVisible = true,
        )
        assertNull(res.target)
        assertTrue(res.passwordBlocked)
    }

    @Test
    fun treeWalkPrefersInputFocusOverAccessibilityFocus() {
        val a11yField = FakeNode("a11y_field", isEditable = true, isAccessibilityFocused = true)
        val focusedField = FakeNode("input_focused_field", isEditable = true, isFocused = true)
        val root = FakeNode("root", children = listOf(a11yField, focusedField))

        val res = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertEquals("input_focused_field", res.target)
    }

    @Test
    fun traversalRespectsNodeBudgetOnHugeTrees() {
        val children = (0 until 1000).map { idx ->
            FakeNode("n_$idx", isEditable = false, isFocused = false)
        }
        val root = FakeNode("huge_root", children = children)
        val res = TargetFinder.resolve(
            directInputFocus = null,
            rootInActiveWindow = root,
            appWindows = emptyList(),
            lastEditable = null,
            imeVisible = true,
        )
        assertNull(res.target)
        // Each node only explores up to MAX_CHILDREN_PER_NODE (80) children.
        assertEquals(0, children[90].visitCount)
        assertTrue(children[0].visitCount > 0)
    }

    // ------------------------------------------------------------------ IME geometry

    @Test
    fun imeBoundsValidationRejectsEmptyOrCollapsedWindows() {
        assertFalse(TargetFinder.isValidImeBounds(NodeBounds(0, 0, 0, 0)))
        assertFalse(TargetFinder.isValidImeBounds(NodeBounds(0, 1500, 1080, 1500)))
        assertFalse(TargetFinder.isValidImeBounds(NodeBounds(0, 1500, 0, 2400)))
        assertTrue(TargetFinder.isValidImeBounds(NodeBounds(0, 1500, 1080, 2400)))
    }

    @Test
    fun fullScreenTransparentImeUsesVisibleTopInsteadOfZero() {
        val screenH = 2400
        val fullScreenBounds = NodeBounds(0, 0, 1080, screenH)
        val toolbar = FakeNode("toolbar", nodeBounds = NodeBounds(0, 1460, 1080, 1580))
        val keys = FakeNode("keys", nodeBounds = NodeBounds(0, 1580, 1080, 2320))
        val hiddenTopOverlay = FakeNode("hidden", isVisibleToUser = false, nodeBounds = NodeBounds(0, 1200, 1080, 1300))
        val imeRoot = FakeNode(
            id = "ime_root",
            nodeBounds = fullScreenBounds,
            children = listOf(hiddenTopOverlay, toolbar, keys),
        )

        assertEquals(1460, TargetFinder.computeImeTop(fullScreenBounds, imeRoot, screenH))
    }

    @Test
    fun standardImePreservesHigherToolbarTopAndWindowTopFallback() {
        val screenH = 2400
        val windowBounds = NodeBounds(0, 1600, 1080, screenH)
        val toolbar = FakeNode("toolbar", nodeBounds = NodeBounds(0, 1480, 1080, 1600))
        val imeRoot = FakeNode("ime_root", nodeBounds = windowBounds, children = listOf(toolbar))

        assertEquals(1480, TargetFinder.computeImeTop(windowBounds, imeRoot, screenH))
        assertEquals(1600, TargetFinder.computeImeTop(windowBounds, imeRoot = null, screenH = screenH))
    }

    // ------------------------------------------------------------------ Retry policy

    @Test
    fun followUpRetryPolicyRetriesOnlyOnTransientMismatchAndStopsWhenShownOrCapped() {
        // IME up, target lagging -> retries at 250ms, 550ms, then stops.
        assertEquals(250L, TargetFinder.nextRetryDelayMs(imeVisible = true, hasTarget = false, passwordBlocked = false, retriesUsed = 0))
        assertEquals(550L, TargetFinder.nextRetryDelayMs(imeVisible = true, hasTarget = false, passwordBlocked = false, retriesUsed = 1))
        assertNull(TargetFinder.nextRetryDelayMs(imeVisible = true, hasTarget = false, passwordBlocked = false, retriesUsed = 2))

        // Target focused, IME animating in -> retries at 250ms, 550ms, then stops.
        assertEquals(250L, TargetFinder.nextRetryDelayMs(imeVisible = false, hasTarget = true, passwordBlocked = false, retriesUsed = 0))
        assertEquals(550L, TargetFinder.nextRetryDelayMs(imeVisible = false, hasTarget = true, passwordBlocked = false, retriesUsed = 1))
        assertNull(TargetFinder.nextRetryDelayMs(imeVisible = false, hasTarget = true, passwordBlocked = false, retriesUsed = 2))

        // Password blocked -> never retries.
        assertNull(TargetFinder.nextRetryDelayMs(imeVisible = true, hasTarget = false, passwordBlocked = true, retriesUsed = 0))

        // Already shown -> stops immediately.
        assertNull(TargetFinder.nextRetryDelayMs(imeVisible = true, hasTarget = false, passwordBlocked = false, retriesUsed = 0, shown = true))

        // Both true or both false -> no retry needed.
        assertNull(TargetFinder.nextRetryDelayMs(imeVisible = true, hasTarget = true, passwordBlocked = false, retriesUsed = 0))
        assertNull(TargetFinder.nextRetryDelayMs(imeVisible = false, hasTarget = false, passwordBlocked = false, retriesUsed = 0))
    }
}
