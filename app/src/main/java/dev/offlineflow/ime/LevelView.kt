package dev.offlineflow.ime

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Shader
import android.os.SystemClock
import android.view.View
import androidx.core.graphics.ColorUtils
import dev.offlineflow.Hardware
import kotlin.math.PI
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * The housing's window. Idle: one flat ink line. Listening: a live ink waveform drawn from the real mic level
 * (the newest reading next to the key), fading from 35% to full ink toward the key. Writing it down: a caret.
 * No pulsing at rest and nothing made up: with no readings the line is flat. With the phone's animations off
 * the caret holds still.
 */
class LevelView(context: Context) : View(context) {
    enum class Mode { LINE, WAVE, CARET }

    var mode = Mode.LINE
        set(v) { if (field != v) { field = v; if (v != Mode.WAVE) clear() else invalidate() } }

    /** The key is on the left (floating mic docked left): the newest reading goes on the left too. */
    var keyOnLeft = false
        set(v) { field = v; shaderW = -1; invalidate() }

    private val d = resources.displayMetrics.density
    private val ink = Hardware.onHousing(context)
    private val well = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x2E000000 }
    private val wellEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x26000000; style = Paint.Style.STROKE; strokeWidth = d }
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 1.6f * d; strokeCap = Paint.Cap.ROUND; strokeJoin = Paint.Join.ROUND
    }
    private val caret = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = ink }
    private val levels = FloatArray(SAMPLES)
    private var count = 0
    private val path = Path()
    private var shaderW = -1
    private var wave: Shader? = null
    var radiusPx = 12 * d

    init { importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO }

    /** Adds one RMS reading (0..1). Main thread. */
    fun push(rms: Float) {
        System.arraycopy(levels, 1, levels, 0, SAMPLES - 1)
        levels[SAMPLES - 1] = loudness(rms)
        count = min(SAMPLES, count + 1)
        if (mode == Mode.WAVE) invalidate()
    }

    /** Back to a flat line. */
    fun clear() {
        levels.fill(0f); count = 0
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat(); val h = height.toFloat()
        canvas.drawRoundRect(0f, 0f, w, h, radiusPx, radiusPx, well)
        canvas.drawRoundRect(d / 2, d / 2, w - d / 2, h - d / 2, radiusPx, radiusPx, wellEdge)
        val mid = h / 2
        when (mode) {
            Mode.LINE -> {
                line.shader = null
                line.color = ColorUtils.setAlphaComponent(ink, 158) // 62%
                canvas.drawLine(w * 0.14f, mid, w * 0.86f, mid, line)
            }
            Mode.CARET -> {
                val ch = h * 0.46f; val cw = 2.5f * d
                val on = !ValueAnimator.areAnimatorsEnabled() || (SystemClock.uptimeMillis() / BLINK_MS) % 2 == 0L
                if (on) canvas.drawRoundRect(w / 2 - cw / 2, mid - ch / 2, w / 2 + cw / 2, mid + ch / 2, cw / 2, cw / 2, caret)
                if (ValueAnimator.areAnimatorsEnabled()) postInvalidateDelayed(BLINK_MS - SystemClock.uptimeMillis() % BLINK_MS)
            }
            Mode.WAVE -> drawWave(canvas, w, h, mid)
        }
    }

    private fun drawWave(canvas: Canvas, w: Float, h: Float, mid: Float) {
        val left = 6 * d; val right = w - 6 * d
        if (shaderW != width) {
            val faint = ColorUtils.setAlphaComponent(ink, 89)   // 35%
            val mids = ColorUtils.setAlphaComponent(ink, 204)   // 80%
            wave = if (keyOnLeft) LinearGradient(left, 0f, right, 0f, intArrayOf(ink, mids, faint), floatArrayOf(0f, 0.45f, 1f), Shader.TileMode.CLAMP)
            else LinearGradient(left, 0f, right, 0f, intArrayOf(faint, mids, ink), floatArrayOf(0f, 0.55f, 1f), Shader.TileMode.CLAMP)
            shaderW = width
        }
        line.shader = wave
        path.reset()
        val span = right - left
        val steps = (span / (0.75f * d)).toInt().coerceAtLeast(8)
        val amp = h * 0.42f
        val cycles = span / (9f * d) // one swing every ~9dp, like speech at this scale
        for (i in 0..steps) {
            val t = i.toFloat() / steps
            // Reading for this x: newest next to the key.
            val pos = (if (keyOnLeft) 1f - t else t) * (SAMPLES - 1)
            val a = pos.toInt().coerceIn(0, SAMPLES - 1); val b = min(SAMPLES - 1, a + 1)
            val f = pos - a
            val level = levels[a] * (1 - f) + levels[b] * f
            val edge = min(1f, min(t / 0.05f, (1 - t) / 0.05f))
            val phase = 2 * PI.toFloat() * cycles * t
            val y = mid + amp * level * edge * (0.85f * sin(phase) + 0.15f * sin(phase * 1.9f + 0.7f))
            val x = left + span * t
            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
        }
        canvas.drawPath(path, line)
    }

    companion object {
        /** Readings across the window: the recorder gives one per 100 ms, so the last 2.4 s. */
        const val SAMPLES = 24
        private const val BLINK_MS = 530L

        /** RMS (0..1) to height (0..1): speech sits well below full scale, so the low end is stretched. */
        fun loudness(rms: Float): Float = sqrt(min(1f, maxOf(0f, rms) * 10f))
    }
}
