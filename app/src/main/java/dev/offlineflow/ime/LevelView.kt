package dev.offlineflow.ime

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.View
import android.view.animation.DecelerateInterpolator
import dev.offlineflow.Hardware
import kotlin.math.min
import kotlin.math.sqrt

/**
 * The short 5-bar level strip beside the key. Every bar is a real mic reading (the last five, newest on
 * the right): no pulsing at rest and nothing made up. When text lands the bars snap into one vermilion
 * full stop for a moment. With the phone's animations off, bars and dot change without moving in between.
 */
class LevelView(context: Context) : View(context) {
    private val d = resources.displayMetrics.density
    private val target = FloatArray(BARS)
    private val shown = FloatArray(BARS)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    /** 0 = bars, 1 = the full stop. */
    private var stop = 0f
    private var stopAnim: ValueAnimator? = null
    private var onStopEnd: (() -> Unit)? = null
    private val endStop = Runnable { val done = onStopEnd; clear(); done?.invoke() }

    init { importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        setMeasuredDimension(
            resolveSize((Hardware.STRIP_DP * d).toInt(), widthMeasureSpec),
            resolveSize((Hardware.KEY_DP * d).toInt(), heightMeasureSpec),
        )
    }

    /** Adds one RMS reading (0..1). Main thread. */
    fun push(rms: Float) {
        if (stop > 0f) endFullStop()
        System.arraycopy(target, 1, target, 0, BARS - 1)
        target[BARS - 1] = loudness(rms)
        if (!ValueAnimator.areAnimatorsEnabled()) target.copyInto(shown)
        invalidate()
    }

    /** Text landed: a single full stop for [holdMs], then quiet bars again. */
    fun fullStop(holdMs: Long, done: () -> Unit = {}) {
        clear()
        onStopEnd = done
        if (ValueAnimator.areAnimatorsEnabled()) {
            stopAnim = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 220
                interpolator = DecelerateInterpolator()
                addUpdateListener { stop = it.animatedValue as Float; invalidate() }
                start()
            }
        } else stop = 1f
        postDelayed(endStop, holdMs)
        invalidate()
    }

    private fun endFullStop() {
        removeCallbacks(endStop)
        stopAnim?.cancel(); stopAnim = null
        stop = 0f
        onStopEnd = null
    }

    /** Back to five quiet bars. */
    fun clear() {
        endFullStop()
        target.fill(0f); shown.fill(0f)
        invalidate()
    }

    /**
     * The floating mic re-adds this view when it changes edge, so a full stop in progress keeps its timeout:
     * [endStop] still has to run, or the strip would stay out.
     */
    override fun onDetachedFromWindow() {
        stopAnim?.end()
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        val barW = 3 * d; val gap = 3 * d
        var x = (width - BARS * barW - (BARS - 1) * gap) / 2f
        val mid = height / 2f
        var moving = false
        if (stop < 1f) for (i in 0 until BARS) {
            val delta = target[i] - shown[i]
            if (delta > 0.02f || delta < -0.02f) { shown[i] += delta * 0.5f; moving = true } else shown[i] = target[i]
            val v = shown[i]
            val h = (MIN_H + (MAX_H - MIN_H) * v * (1f - stop)) * d
            paint.color = when {
                v > PEAK -> Hardware.VERMILION
                v > QUIET -> Hardware.BONE
                else -> Hardware.BAR_REST
            }
            paint.alpha = (255 * (1f - stop)).toInt()
            canvas.drawRoundRect(x, mid - h / 2, x + barW, mid + h / 2, barW / 2, barW / 2, paint)
            x += barW + gap
        }
        if (stop > 0f) {
            paint.color = Hardware.VERMILION
            canvas.drawCircle(width / 2f, mid, 4.5f * d * stop, paint)
        }
        if (moving) postInvalidateOnAnimation()
    }

    companion object {
        const val BARS = 5
        private const val MIN_H = 4f
        private const val MAX_H = 22f
        private const val QUIET = 0.18f
        private const val PEAK = 0.72f

        /** RMS (0..1) to bar height (0..1): speech sits well below full scale, so the low end is stretched. */
        fun loudness(rms: Float): Float = sqrt(min(1f, maxOf(0f, rms) * 10f))
    }
}
