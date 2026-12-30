package dev.offlineflow.ime

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.LinearLayout
import dev.offlineflow.Hardware

/**
 * The one Hearsay instrument on Home, the keyboard and the floating mic: the [MicButton] key and the
 * [LevelView] strip in an opaque charcoal housing with a light rim, 58dp tall. [compact] (the floating
 * mic) shows the strip only while there is something to show, so at rest it is a 58dp square.
 *
 * Touch: set [onPress] for hold-to-talk; the whole housing is the target. TalkBack's double tap can't
 * hold, so it calls [onAccessibilityTap] instead.
 */
class MicDock(context: Context, private val compact: Boolean = false) : LinearLayout(context) {
    private val d = resources.displayMetrics.density
    val key = MicButton(context)
    private val strip = LevelView(context)
    private var listening = false
    private var landed = false

    var onAccessibilityTap: (() -> Unit)? = null

    /** Docked on the left: the strip goes on the key's inner side, so the key keeps its place. */
    var mirrored = false
        set(v) { if (field != v) { field = v; arrange() } }

    var state: MicButton.State
        get() = key.state
        set(v) {
            key.state = v
            val nowListening = v == MicButton.State.LISTENING || v == MicButton.State.HANDS_FREE
            if (nowListening != listening) strip.clear()
            listening = nowListening
            if (v != MicButton.State.IDLE) landed = false
            contentDescription = describe(v)
            updateStrip()
        }

    init {
        orientation = HORIZONTAL
        layoutDirection = View.LAYOUT_DIRECTION_LTR
        gravity = Gravity.CENTER_VERTICAL
        val pad = (Hardware.HOUSING_PAD_DP * d).toInt()
        setPadding(pad, pad, pad, pad)
        background = GradientDrawable().apply {
            cornerRadius = 16 * d
            setColor(Hardware.CHARCOAL)
            setStroke((1.5f * d).toInt(), Hardware.RIM)
        }
        arrange()
        isClickable = true
        isFocusable = true
        contentDescription = describe(MicButton.State.IDLE)
        setOnClickListener { onAccessibilityTap?.invoke() }
        updateStrip()
    }

    private fun arrange() {
        removeAllViews()
        val keyLp = LayoutParams((Hardware.KEY_DP * d).toInt(), (Hardware.KEY_DP * d).toInt())
        val stripLp = LayoutParams((Hardware.STRIP_DP * d).toInt(), (Hardware.KEY_DP * d).toInt())
        if (mirrored) { addView(key, keyLp); addView(strip, stripLp) }
        else { addView(strip, stripLp); addView(key, keyLp) }
    }

    private fun updateStrip() {
        strip.visibility = if (!compact || listening || landed) View.VISIBLE else View.GONE
    }

    /** One mic RMS reading (0..1) while listening. */
    fun push(rms: Float) { if (listening) strip.push(rms) }

    /** Text landed: the strip snaps into a full stop for [holdMs]. */
    fun land(holdMs: Long = 900) {
        state = MicButton.State.IDLE
        landed = true
        updateStrip()
        strip.fullStop(holdMs) { landed = false; updateStrip() }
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
        MicButton.State.BUSY -> "Finishing"
    }
}
