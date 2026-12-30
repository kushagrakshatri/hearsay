package dev.offlineflow.ime

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.os.SystemClock
import android.view.View
import androidx.core.content.ContextCompat
import dev.offlineflow.Hardware
import dev.offlineflow.R
import kotlin.math.min

/**
 * The signature Hearsay key: a 48dp vermilion square with a dark glyph. Idle and hold-to-talk: a mic.
 * Hands-free: a stop square. Busy: a charcoal key with a spinning vermilion arc (still when the phone's
 * animations are off). Theme-independent, so it reads on any host app. [MicDock] gives it its housing,
 * its level strip, its touch target and what TalkBack reads.
 */
class MicButton(context: Context) : View(context) {
    enum class State { IDLE, LISTENING, HANDS_FREE, BUSY }

    var state = State.IDLE
        set(v) { field = v; invalidate() }

    private val d = resources.displayMetrics.density
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val sheen = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = d; color = 0x40FFFFFF }
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = 2.5f * d; strokeCap = Paint.Cap.ROUND }
    private val mic: Drawable = ContextCompat.getDrawable(context, R.drawable.ic_mic)!!.mutate().apply { setTint(Hardware.GLYPH) }
    private val box = RectF()

    init {
        isDuplicateParentStateEnabled = true
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val s = (Hardware.KEY_DP * d).toInt()
        setMeasuredDimension(resolveSize(s, widthMeasureSpec), resolveSize(s, heightMeasureSpec))
    }

    override fun drawableStateChanged() { super.drawableStateChanged(); invalidate() }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val side = min(width, height).toFloat()
        val cx = width / 2f; val cy = height / 2f
        // A short press-in, like a real key.
        val inset = if (isPressed && state != State.BUSY) side * 0.025f else 0f
        box.set(cx - side / 2 + inset, cy - side / 2 + inset, cx + side / 2 - inset, cy + side / 2 - inset)
        fill.color = when {
            state == State.BUSY -> Hardware.BUSY_KEY
            isPressed -> Hardware.VERMILION_PRESSED
            else -> Hardware.VERMILION
        }
        val r = 11 * d
        canvas.drawRoundRect(box, r, r, fill)
        if (state != State.BUSY) {
            // The light catching the top edge.
            canvas.save()
            canvas.clipRect(box.left, box.top, box.right, box.top + r)
            box.inset(d / 2, d / 2)
            canvas.drawRoundRect(box, r, r, sheen)
            canvas.restore()
        }
        when (state) {
            State.BUSY -> drawBusy(canvas, cx, cy)
            State.HANDS_FREE -> {
                fill.color = Hardware.GLYPH
                val half = 6.5f * d
                canvas.drawRoundRect(cx - half, cy - half, cx + half, cy + half, 2.5f * d, 2.5f * d, fill)
            }
            else -> {
                val half = (12 * d).toInt()
                mic.setBounds(cx.toInt() - half, cy.toInt() - half, cx.toInt() + half, cy.toInt() + half)
                mic.draw(canvas)
            }
        }
    }

    private fun drawBusy(canvas: Canvas, cx: Float, cy: Float) {
        val r = 11 * d - ring.strokeWidth / 2
        box.set(cx - r, cy - r, cx + r, cy + r)
        ring.color = Hardware.BUSY_TRACK
        canvas.drawArc(box, 0f, 360f, false, ring)
        ring.color = Hardware.VERMILION
        val spins = ValueAnimator.areAnimatorsEnabled()
        val start = if (spins) (SystemClock.uptimeMillis() % SPIN_MS) * 360f / SPIN_MS - 90f else -90f
        canvas.drawArc(box, start, 90f, false, ring)
        if (spins) postInvalidateOnAnimation()
    }

    private companion object {
        const val SPIN_MS = 700L
    }
}
