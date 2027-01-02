package dev.offlineflow.ime

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Outline
import android.graphics.drawable.GradientDrawable
import android.view.MotionEvent
import android.view.View
import android.view.ViewOutlineProvider
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.LinearLayout
import dev.offlineflow.Hardware

/**
 * The one Hearsay instrument on Home, the keyboard and the floating mic: the [MicButton] key and the
 * [LevelView] window in a charcoal housing, sized by [size]. In light mode it casts a soft warm shadow; in dark
 * it has a hairline lighter edge instead. The floating mic ([Hardware.Size.FLOATING]) can drop the window when
 * there is only room for the key ([squeezed]).
 *
 * Touch: set [onPress] for hold-to-talk; the whole housing is the target. TalkBack's double tap can't
 * hold, so it calls [onAccessibilityTap] instead.
 */
class MicDock(context: Context, val size: Hardware.Size = Hardware.Size.KEYBOARD) : LinearLayout(context) {
    private val d = resources.displayMetrics.density
    val key = MicButton(context, size)
    private val window = LevelView(context).apply { radiusPx = (size.radius - Hardware.PAD_DP) * d }
    private var listening = false

    var onAccessibilityTap: (() -> Unit)? = null

    /** Kept for callers; the housing's width no longer changes with its state. */
    var onWidthChanged: (() -> Unit)? = null

    /** Docked on the left: the key goes on the left (the screen edge) and the window inside it. */
    var mirrored = false
        set(v) { if (field != v) { field = v; window.keyOnLeft = v; arrange() } }

    /** Floating mic only: just the key, when there's only room for that. */
    var squeezed = false
        set(v) {
            if (field != v) {
                field = v
                window.visibility = if (v) View.GONE else View.VISIBLE
                requestLayout()
            }
        }

    var state: MicButton.State
        get() = key.state
        set(v) {
            key.state = v
            val nowListening = v == MicButton.State.LISTENING || v == MicButton.State.HANDS_FREE
            if (nowListening != listening) window.clear()
            listening = nowListening
            window.mode = when (v) {
                MicButton.State.LISTENING, MicButton.State.HANDS_FREE -> LevelView.Mode.WAVE
                MicButton.State.BUSY -> LevelView.Mode.CARET
                MicButton.State.IDLE -> LevelView.Mode.LINE
            }
            contentDescription = describe(v)
        }

    init {
        orientation = HORIZONTAL
        layoutDirection = View.LAYOUT_DIRECTION_LTR
        val pad = (Hardware.PAD_DP * d).toInt()
        setPadding(pad, pad, pad, pad)
        val dark = Hardware.dark(context)
        background = GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM,
            intArrayOf(Hardware.housingTop(context), Hardware.housingBottom(context))).apply {
            cornerRadius = size.radius * d
            if (dark) setStroke(maxOf(1, d.toInt()), Hardware.housingEdge(context))
        }
        outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) =
                outline.setRoundRect(0, 0, view.width, view.height, size.radius * d)
        }
        if (!dark) {
            elevation = (if (size == Hardware.Size.FLOATING) 6 else 10) * d
            outlineAmbientShadowColor = Hardware.SHADOW
            outlineSpotShadowColor = Hardware.SHADOW
        }
        arrange()
        isClickable = true
        isFocusable = true
        contentDescription = describe(MicButton.State.IDLE)
        setOnClickListener { onAccessibilityTap?.invoke() }
    }

    private fun arrange() {
        removeAllViews()
        val gap = (Hardware.GAP_DP * d).toInt()
        val windowLp = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
        val keyLp = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.MATCH_PARENT)
        if (mirrored) { keyLp.marginEnd = gap; addView(key, keyLp); addView(window, windowLp) }
        else { keyLp.marginStart = gap; addView(window, windowLp); addView(key, keyLp) }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = if (squeezed) size.keyWidth + 2 * Hardware.PAD_DP else size.width
        super.onMeasure(MeasureSpec.makeMeasureSpec((w * d).toInt(), MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec((size.height * d).toInt(), MeasureSpec.EXACTLY))
    }

    /** One mic RMS reading (0..1) while listening. */
    fun push(rms: Float) { if (listening) window.push(rms) }

    /** Text landed: back to the flat line. */
    @Suppress("UNUSED_PARAMETER")
    fun land(holdMs: Long = 900) {
        state = MicButton.State.IDLE
    }

    /** Forwards raw touches, keeping the key's pressed look in step. */
    @SuppressLint("ClickableViewAccessibility")
    fun onPress(listener: (MotionEvent) -> Boolean) {
        setOnTouchListener { _, e ->
            when (e.actionMasked) {
                MotionEvent.ACTION_DOWN -> isPressed = true
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> isPressed = false
            }
            listener(e)
        }
    }

    override fun onInitializeAccessibilityNodeInfo(info: AccessibilityNodeInfo) {
        super.onInitializeAccessibilityNodeInfo(info)
        info.className = android.widget.Button::class.java.name
    }

    private fun describe(s: MicButton.State) = when (s) {
        MicButton.State.IDLE -> "Microphone. Hold to talk, tap for hands-free"
        MicButton.State.LISTENING -> "Listening"
        MicButton.State.HANDS_FREE -> "Listening hands-free. Tap to stop"
        MicButton.State.BUSY -> "Writing it down"
    }
}
