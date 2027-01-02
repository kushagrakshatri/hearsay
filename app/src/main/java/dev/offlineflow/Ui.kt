package dev.offlineflow

import android.app.Activity
import android.content.Context
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.StateListDrawable
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import androidx.annotation.AttrRes
import androidx.annotation.DrawableRes
import androidx.core.content.ContextCompat
import androidx.core.content.res.ResourcesCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.color.MaterialColors
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import com.google.android.material.R as M

/**
 * The Tape motif: the mic is the only physical object (a vermilion key in a charcoal housing); everything
 * else is paper, two inks and hairlines. The housing and key follow dark mode with the rest of the app.
 */
object Hardware {
    /** Housing sizes (dp): Home's big instrument, the keyboard's, and the floating mic's. */
    enum class Size(val width: Int, val height: Int, val keyWidth: Int, val radius: Int, val glyph: Int) {
        HOME(216, 84, 84, 29, 36),
        KEYBOARD(184, 64, 60, 22, 26),
        FLOATING(112, 52, 50, 18, 22),
    }
    const val PAD_DP = 6
    const val GAP_DP = 6

    /** The glyph on the key: warm white, both themes. */
    const val GLYPH = 0xFFFFF6F0.toInt()
    /** Warm brown shadow under the housing (light only). */
    const val SHADOW = 0x61281A0A

    fun dark(ctx: Context) =
        (ctx.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
    fun vermilion(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_vermilion)
    fun vermTop(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_verm_top)
    fun vermBottom(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_verm_bottom)
    fun housingTop(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_housing_top)
    fun housingBottom(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_housing_bottom)
    fun housingEdge(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_housing_edge)
    fun onHousing(ctx: Context) = ContextCompat.getColor(ctx, R.color.tape_on_housing)
}

/** Tape type: Inter for the UI, JetBrains Mono for words while they stream in. */
object Type {
    private var inter: Typeface? = null
    private var mono: Typeface? = null
    private fun family(ctx: Context) = inter ?: (runCatching { ResourcesCompat.getFont(ctx, R.font.inter) }.getOrNull()
        ?: Typeface.SANS_SERIF).also { inter = it }
    /** [weight]: 400 regular, 500 medium, 600 semibold. */
    fun ui(ctx: Context, weight: Int = 400): Typeface = Typeface.create(family(ctx), weight, false)
    fun mono(ctx: Context): Typeface = mono ?: (runCatching { ResourcesCompat.getFont(ctx, R.font.jetbrains_mono) }.getOrNull()
        ?: Typeface.MONOSPACE).also { mono = it }
}

/** Small view builders shared by Settings and Setup, so both screens look the same. */
class Ui(val ctx: Context) {
    val density = ctx.resources.displayMetrics.density
    fun dp(v: Number) = (v.toFloat() * density).toInt()

    fun color(@AttrRes attr: Int, view: View? = null): Int =
        if (view != null) MaterialColors.getColor(view, attr) else MaterialColors.getColor(ctx, attr, 0)

    val primary get() = color(M.attr.colorPrimary)
    val onPrimary get() = color(M.attr.colorOnPrimary)
    val onSurface get() = color(M.attr.colorOnSurface)
    val onSurfaceVariant get() = color(M.attr.colorOnSurfaceVariant)
    val surface get() = color(M.attr.colorSurface)
    val surfaceMuted get() = color(M.attr.colorSurfaceVariant)
    val canvas get() = color(android.R.attr.colorBackground)
    val hairline get() = color(M.attr.colorOutlineVariant)
    val hairlineStrong get() = color(M.attr.colorOutline)
    val error get() = color(M.attr.colorError)
    val dark get() = (ctx.resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES

    val vermilion get() = Hardware.vermilion(ctx)

    fun font(weight: Int = 400) = Type.ui(ctx, weight)

    /** A rounded rectangle with an optional 1dp border. */
    fun box(fill: Int, radiusDp: Int, stroke: Int? = null) = GradientDrawable().apply {
        cornerRadius = dp(radiusDp).toFloat(); setColor(fill)
        if (stroke != null) setStroke(maxOf(1, dp(1)), stroke)
    }

    /** The Hearsay mark: the vermilion key with the flat line and the caret. */
    fun mark(sizeDp: Int = 24) = ImageView(ctx).apply {
        setImageResource(R.drawable.ic_hearsay_mark)
        importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        layoutParams = LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp))
    }

    fun title(t: String, size: Float = 22f) = TextView(ctx).apply {
        text = t; textSize = size; typeface = font(600); setTextColor(onSurface); letterSpacing = -0.015f
    }

    fun body(t: String, size: Float = 16f) = TextView(ctx).apply {
        text = t; textSize = size; typeface = font(); setTextColor(onSurface); setLineSpacing(0f, 1.2f)
        breakStrategy = android.text.Layout.BREAK_STRATEGY_BALANCED
    }

    /** The second ink: 60% of the first. Never smaller than 13sp. */
    fun hint(t: String, size: Float = 15f) = TextView(ctx).apply {
        text = t; textSize = maxOf(13f, size); typeface = font(); setTextColor(onSurfaceVariant); setLineSpacing(0f, 1.2f)
        breakStrategy = android.text.Layout.BREAK_STRATEGY_BALANCED
    }

    /** A section label in a list: words, not caps. */
    fun overline(t: String) = TextView(ctx).apply {
        text = t; textSize = 14f; typeface = font(600); setTextColor(onSurfaceVariant)
        setPadding(0, dp(18), 0, dp(2))
    }

    fun filled(label: String, action: () -> Unit) = MaterialButton(ctx).apply {
        text = label; isAllCaps = false; minHeight = dp(48); cornerRadius = dp(9); setOnClickListener { action() }
    }

    /** Inflated from XML so it gets the real Material 3 tonal style (incl. disabled state). */
    fun tonal(label: String, action: () -> Unit) =
        (android.view.LayoutInflater.from(ctx).inflate(R.layout.btn_tonal, null, false) as MaterialButton).apply {
            text = label; cornerRadius = dp(9); setOnClickListener { action() }
        }

    fun outlined(label: String, action: () -> Unit) =
        MaterialButton(ctx, null, M.attr.materialButtonOutlinedStyle).apply {
            text = label; isAllCaps = false; cornerRadius = dp(9); setOnClickListener { action() }
        }

    fun text(label: String, action: () -> Unit) =
        MaterialButton(ctx, null, M.attr.borderlessButtonStyle).apply {
            text = label; isAllCaps = false; cornerRadius = dp(9); setOnClickListener { action() }
        }

    /** Tape has no boxed cards: a group of views on the paper, spaced from what follows. */
    fun card(vararg children: View) = flatCard().apply { children.forEach { addView(it) } }

    fun flatCard() = column().apply {
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { bottomMargin = dp(16) }
    }

    fun column(padH: Int = 0, padV: Int = 0) = LinearLayout(ctx).apply {
        orientation = LinearLayout.VERTICAL; setPadding(padH, padV, padH, padV)
    }

    fun row() = LinearLayout(ctx).apply { orientation = LinearLayout.HORIZONTAL; gravity = Gravity.CENTER_VERTICAL }

    fun icon(@DrawableRes res: Int, tint: Int, sizeDp: Int = 24) = ImageView(ctx).apply {
        setImageResource(res); imageTintList = ColorStateList.valueOf(tint)
        layoutParams = LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp))
    }

    fun field(value: String, label: String, multiline: Int = 0, secret: Boolean = false): Pair<TextInputLayout, TextInputEditText> {
        val layout = TextInputLayout(ctx).apply {
            hint = label
            boxBackgroundMode = TextInputLayout.BOX_BACKGROUND_OUTLINE
            setBoxCornerRadii(dp(10).toFloat(), dp(10).toFloat(), dp(10).toFloat(), dp(10).toFloat())
            if (secret) endIconMode = TextInputLayout.END_ICON_PASSWORD_TOGGLE
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
                .apply { topMargin = dp(12) }
        }
        val edit = TextInputEditText(layout.context).apply {
            setText(value)
            inputType = when {
                secret -> InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
                multiline > 0 -> InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
                else -> InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            }
            if (multiline > 0) { minLines = multiline; maxLines = 12; gravity = Gravity.TOP or Gravity.START }
        }
        layout.addView(edit)
        return layout to edit
    }

    private fun ripple(v: View) {
        val tv = android.util.TypedValue()
        ctx.theme.resolveAttribute(android.R.attr.selectableItemBackground, tv, true)
        v.setBackgroundResource(tv.resourceId)
    }

    private fun rowTitle(title: String) = body(title, 17f).apply { typeface = font(500); letterSpacing = -0.005f }

    private fun rowSummary(summary: TextView) = summary.apply {
        textSize = 15f; typeface = font(); setTextColor(onSurfaceVariant); setLineSpacing(0f, 1.2f)
        breakStrategy = android.text.Layout.BREAK_STRATEGY_BALANCED
        setPadding(0, dp(3), 0, 0)
    }

    private fun rowText(title: String, summary: TextView) = column().apply {
        addView(rowTitle(title))
        addView(rowSummary(summary))
    }

    /** A list row on the paper: title, live summary, chevron. [iconRes] is not drawn (Tape rows carry no icons). */
    @Suppress("UNUSED_PARAMETER")
    fun listRow(@DrawableRes iconRes: Int, title: String, summary: TextView, onClick: () -> Unit) = row().apply {
        minimumHeight = dp(64); setPadding(0, dp(13), 0, dp(13))
        isClickable = true; isFocusable = true
        ripple(this)
        setOnClickListener { onClick() }
        addView(rowText(title, summary), LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(icon(R.drawable.ic_chevron, onSurfaceVariant, 24).apply {
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        })
    }

    /** An on/off switch, vermilion when on in light and dark; off is an ink-60 outline. */
    fun switch(on: Boolean, change: (Boolean) -> Unit) = MaterialSwitch(ctx).apply {
        isChecked = on
        tapeSwitch(this)
        setOnCheckedChangeListener { _, v -> change(v) }
    }

    fun tapeSwitch(sw: MaterialSwitch) = sw.apply {
        val checked = intArrayOf(android.R.attr.state_checked)
        val states = arrayOf(checked, intArrayOf())
        trackTintList = ColorStateList(states, intArrayOf(vermilion, Color.TRANSPARENT))
        trackDecorationTintList = ColorStateList(states, intArrayOf(Color.TRANSPARENT, onSurfaceVariant))
        thumbTintList = ColorStateList(states, intArrayOf(Color.WHITE, onSurfaceVariant))
        thumbIconTintList = ColorStateList.valueOf(Color.TRANSPARENT)
    }

    /** A title and line with [control]; the whole row toggles it. TalkBack reads the switch with both lines. */
    fun switchRow(title: String, summary: String, control: MaterialSwitch) = row().apply {
        minimumHeight = dp(64); setPadding(0, dp(13), 0, dp(13))
        addView(rowText(title, TextView(ctx).apply { text = summary }).apply {
            setPadding(0, 0, dp(16), 0)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        control.contentDescription = "$title. $summary"
        addView(control)
        ripple(this)
        setOnClickListener { control.toggle() }
        isFocusable = false
    }

    /**
     * A one-of-few choice as tappable words ("Short · Normal · Long"): the selected word in bold ink, the rest in
     * ink 60. TalkBack reads each word as a radio button. [size] in sp.
     */
    fun <T> words(options: List<Pair<T, String>>, selected: T, size: Float = 17f, pick: (T) -> Unit): LinearLayout {
        val row = row().apply { gravity = Gravity.CENTER_VERTICAL or Gravity.START }
        options.forEachIndexed { i, (value, label) ->
            if (i > 0) row.addView(TextView(ctx).apply {
                text = "\u00b7"; textSize = size; typeface = font(); setTextColor(onSurfaceVariant)
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
                setPadding(dp(7), 0, dp(7), 0)
            })
            val on = value == selected
            row.addView(TextView(ctx).apply {
                text = label; textSize = size
                typeface = font(if (on) 600 else 400)
                setTextColor(if (on) onSurface else onSurfaceVariant)
                minHeight = dp(40); gravity = Gravity.CENTER_VERTICAL
                isClickable = true; isFocusable = true
                if (android.os.Build.VERSION.SDK_INT >= 30) stateDescription = if (on) "Selected" else "Not selected"
                accessibilityDelegate = object : View.AccessibilityDelegate() {
                    override fun onInitializeAccessibilityNodeInfo(host: View, info: android.view.accessibility.AccessibilityNodeInfo) {
                        super.onInitializeAccessibilityNodeInfo(host, info)
                        info.className = RadioButton::class.java.name
                        info.isCheckable = true; info.isChecked = on
                    }
                }
                setOnClickListener { pick(value) }
            })
        }
        return row
    }

    /** A title, its choice words and a one-line meaning of the current choice. */
    fun choiceRow(title: String, words: View, meaning: String) = column().apply {
        setPadding(0, dp(13), 0, dp(13))
        addView(rowTitle(title))
        addView(words, LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        addView(rowSummary(TextView(ctx).apply { text = meaning }).apply { setPadding(0, 0, 0, 0) })
    }

    /** Rows on the paper with hairlines between them (no card). */
    fun group(vararg rows: View) = column().apply {
        rows.forEachIndexed { i, r ->
            if (i > 0) addView(hairlineView())
            addView(r)
        }
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
    }

    fun hairlineView() = View(ctx).apply {
        setBackgroundColor(hairline)
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, maxOf(1, dp(1)))
    }

    /** A small word in ink 60, e.g. "Recommended". */
    fun badge(t: String) = TextView(ctx).apply {
        text = t; textSize = 13f; typeface = font(500); setTextColor(onSurfaceVariant)
        setPadding(dp(8), dp(2), dp(8), dp(2))
    }

    fun space(h: Int) = View(ctx).apply { layoutParams = LinearLayout.LayoutParams(1, dp(h)) }

    companion object {
        /** Draws behind the system bars and pads [root] so content clears them and the keyboard. */
        /**
         * For scrolling screens: [frame] takes the top/side insets (so content never slides under the
         * status bar), [scroll] takes the bottom inset and keeps drawing behind the gesture bar.
         */
        fun edgeToEdgeScroll(activity: Activity, frame: View, scroll: View) {
            WindowCompat.setDecorFitsSystemWindows(activity.window, false)
            val sb = scroll.paddingBottom
            ViewCompat.setOnApplyWindowInsetsListener(frame) { v, insets ->
                val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
                v.setPadding(bars.left, bars.top, bars.right, 0)
                scroll.setPadding(scroll.paddingLeft, scroll.paddingTop, scroll.paddingRight, sb + bars.bottom)
                insets
            }
        }

        fun edgeToEdge(activity: Activity, root: View, extraTop: Int = 0, extraBottom: Int = 0) {
            WindowCompat.setDecorFitsSystemWindows(activity.window, false)
            val l = root.paddingLeft; val t = root.paddingTop; val r = root.paddingRight; val b = root.paddingBottom
            ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
                val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.ime())
                v.setPadding(l + bars.left, t + bars.top + extraTop, r + bars.right, b + bars.bottom + extraBottom)
                insets
            }
        }
    }
}
