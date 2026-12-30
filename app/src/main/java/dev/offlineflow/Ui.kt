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
 * The Field Recorder hardware motif. Theme-independent on purpose: the floating mic sits on other apps,
 * light or dark, and Home and the keyboard repeat exactly the same object.
 */
object Hardware {
    const val CHARCOAL = 0xFF141413.toInt()
    const val RIM = 0x29FFFFFF
    const val VERMILION = 0xFFFF4D00.toInt()
    const val VERMILION_PRESSED = 0xFFE04300.toInt()
    /** Dark on vermilion: about 5.5:1. */
    const val GLYPH = CHARCOAL
    const val BONE = 0xFFF4F2ED.toInt()
    const val BAR_REST = 0xFF52504A.toInt()
    const val BUSY_KEY = 0xFF2C2C29.toInt()
    const val BUSY_TRACK = 0x33F4F2ED

    /** 48dp key + 5dp of housing each side = 58dp at rest; the strip adds 46dp = 104dp. */
    const val KEY_DP = 48
    const val HOUSING_PAD_DP = 5
    const val STRIP_DP = 46
    const val HOUSING_DP = KEY_DP + 2 * HOUSING_PAD_DP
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

    private val medium = Typeface.create("sans-serif-medium", Typeface.NORMAL)

    /** A rounded rectangle with an optional 1dp border. */
    fun box(fill: Int, radiusDp: Int, stroke: Int? = null) = GradientDrawable().apply {
        cornerRadius = dp(radiusDp).toFloat(); setColor(fill)
        if (stroke != null) setStroke(maxOf(1, dp(1)), stroke)
    }

    /** The small vermilion square that marks Hearsay. */
    fun mark(sizeDp: Int = 11) = View(ctx).apply {
        background = box(Hardware.VERMILION, maxOf(3, sizeDp / 4))
        layoutParams = LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp))
    }

    fun title(t: String, size: Float = 22f) = TextView(ctx).apply {
        text = t; textSize = size; typeface = medium; setTextColor(onSurface)
    }

    fun body(t: String, size: Float = 15f) = TextView(ctx).apply {
        text = t; textSize = size; setTextColor(onSurface); setLineSpacing(0f, 1.15f)
    }

    fun hint(t: String) = TextView(ctx).apply {
        text = t; textSize = 14f; setTextColor(onSurfaceVariant); setLineSpacing(0f, 1.15f)
    }

    fun overline(t: String) = TextView(ctx).apply {
        text = t.uppercase(); textSize = 11f; letterSpacing = 0.06f
        typeface = medium; setTextColor(onSurfaceVariant)
        setPadding(dp(2), dp(14), dp(2), dp(8))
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

    /** A flat card: surface, 12dp corners, a 1dp hairline. */
    fun card(vararg children: View) = flatCard().apply {
        addView(column(dp(14), dp(14)).apply { children.forEach { addView(it) } })
    }

    fun flatCard() = MaterialCardView(ctx).apply {
        radius = dp(12).toFloat(); cardElevation = 0f; strokeWidth = maxOf(1, dp(1)); strokeColor = hairline
        setCardBackgroundColor(surface)
        layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { bottomMargin = dp(10) }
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

    private fun rowTitle(title: String) = body(title, 14f).apply { typeface = medium }

    private fun rowText(title: String, summary: TextView) = column().apply {
        addView(rowTitle(title))
        addView(summary.apply { textSize = 12f; setTextColor(onSurfaceVariant); setPadding(0, dp(2), 0, 0) })
    }

    /** A settings row: icon in a crisp 8dp square, title, live summary, chevron. */
    fun listRow(@DrawableRes iconRes: Int, title: String, summary: TextView, onClick: () -> Unit) = row().apply {
        minimumHeight = dp(64); setPadding(dp(14), dp(10), dp(12), dp(10))
        isClickable = true; isFocusable = true
        ripple(this)
        setOnClickListener { onClick() }
        addView(FrameLayout(ctx).apply {
            background = box(surfaceMuted, 8, hairline)
            addView(icon(iconRes, onSurface, 18), FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER))
        }, LinearLayout.LayoutParams(dp(34), dp(34)))
        addView(rowText(title, summary).apply { setPadding(dp(12), 0, dp(8), 0) },
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        addView(icon(R.drawable.ic_chevron, onSurfaceVariant, 18))
    }

    /** An on/off switch: ink when on in light, vermilion in dark. */
    fun switch(on: Boolean, change: (Boolean) -> Unit) = MaterialSwitch(ctx).apply {
        isChecked = on
        val checked = intArrayOf(android.R.attr.state_checked)
        trackTintList = ColorStateList(arrayOf(checked, intArrayOf()),
            intArrayOf(if (dark) Hardware.VERMILION else onSurface, hairlineStrong))
        thumbTintList = ColorStateList.valueOf(Color.WHITE)
        trackDecorationTintList = ColorStateList.valueOf(Color.TRANSPARENT)
        setOnCheckedChangeListener { _, v -> change(v) }
    }

    /** A title and line with [control]; the whole row toggles it. TalkBack reads the switch with both lines. */
    fun switchRow(title: String, summary: String, control: MaterialSwitch) = row().apply {
        minimumHeight = dp(64); setPadding(dp(14), dp(10), dp(14), dp(10))
        addView(rowText(title, TextView(ctx).apply { text = summary }).apply {
            setPadding(0, 0, dp(12), 0)
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO_HIDE_DESCENDANTS
        }, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        control.contentDescription = "$title. $summary"
        addView(control)
        ripple(this)
        setOnClickListener { control.toggle() }
        isFocusable = false
    }

    /** A one-of-few control: radio buttons dressed as segments, so TalkBack reads them as radio buttons. */
    fun <T> segmented(options: List<Pair<T, String>>, selected: T, pick: (T) -> Unit) = RadioGroup(ctx).apply {
        orientation = RadioGroup.HORIZONTAL
        background = box(surfaceMuted, 8, hairline)
        setPadding(dp(3), dp(3), dp(3), dp(3))
        options.forEach { (value, label) ->
            val radio = RadioButton(ctx).apply {
                id = View.generateViewId()
                text = label; textSize = 12f; gravity = Gravity.CENTER; maxLines = 2
                buttonDrawable = null
                minHeight = dp(42); minimumHeight = dp(42)
                setPadding(dp(4), 0, dp(4), 0)
                setTextColor(ColorStateList(arrayOf(intArrayOf(android.R.attr.state_checked), intArrayOf()),
                    intArrayOf(onSurface, onSurfaceVariant)))
                background = StateListDrawable().apply {
                    addState(intArrayOf(android.R.attr.state_checked), box(surface, 6, hairline))
                    addState(intArrayOf(), ColorDrawable(Color.TRANSPARENT))
                }
            }
            addView(radio, RadioGroup.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            if (value == selected) check(radio.id)
            radio.setOnClickListener { pick(value) }
        }
    }

    /** A title over a segmented control, as one row of a group. */
    fun segmentedRow(title: String, control: View) = column(dp(14), dp(12)).apply {
        addView(rowTitle(title))
        addView(control, LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
            .apply { topMargin = dp(8) })
    }

    /** A card holding rows with hairlines between them. */
    fun group(vararg rows: View) = flatCard().apply {
        addView(column().apply {
            rows.forEachIndexed { i, r ->
                if (i > 0) addView(View(ctx).apply { setBackgroundColor(hairline) },
                    LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, maxOf(1, dp(1))))
                addView(r)
            }
        })
    }

    /** A small filled pill, e.g. "Recommended". */
    fun badge(t: String) = TextView(ctx).apply {
        text = t; textSize = 11f; setTextColor(onSurface)
        setPadding(dp(8), dp(2), dp(8), dp(2))
        background = box(surfaceMuted, 8, hairline)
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
