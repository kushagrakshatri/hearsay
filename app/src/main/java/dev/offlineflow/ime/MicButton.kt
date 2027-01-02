package dev.offlineflow.ime

import android.content.Context
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import android.view.View
import androidx.core.content.ContextCompat
import dev.offlineflow.Hardware
import dev.offlineflow.R

/**
 * The Tape key: a vermilion key with a warm-white mic. Held, it sinks (gradient flips, 1dp down, no outer
 * shadow). Hands-free: a stop square. Finishing keeps the key as it is; the caret in the housing's window says
 * it is writing. [MicDock] gives it its housing, its window, its touch target and what TalkBack reads.
 */
class MicButton(context: Context, private val size: Hardware.Size = Hardware.Size.KEYBOARD) : View(context) {
    enum class State { IDLE, LISTENING, HANDS_FREE, BUSY }

    var state = State.IDLE
        set(v) { field = v; invalidate() }

    private val d = resources.displayMetrics.density
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)
    private val sheen = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE; strokeWidth = d }
    private val drop = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0x59000000 }
    private val glyph = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Hardware.GLYPH }
    private val mic: Drawable = ContextCompat.getDrawable(context, R.drawable.ic_mic)!!.mutate().apply { setTint(Hardware.GLYPH) }
    private val top = Hardware.vermTop(context)
    private val bottom = Hardware.vermBottom(context)
    private val box = RectF()
    private var shaderFor = 0
    private var shaderDown = false

    init {
        isDuplicateParentStateEnabled = true
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = (size.keyWidth * d).toInt()
        val h = ((size.height - 2 * Hardware.PAD_DP) * d).toInt()
        setMeasuredDimension(resolveSize(w, widthMeasureSpec), resolveSize(h, heightMeasureSpec))
    }

    override fun drawableStateChanged() { super.drawableStateChanged(); invalidate() }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val down = isPressed || state == State.LISTENING
        val r = (size.radius - Hardware.PAD_DP) * d
        val shift = if (down) d else 0f
        box.set(0f, shift, width.toFloat(), height.toFloat() - (if (down) 0f else d) )
        // A hairline of shadow under the raised key; none once it is pressed in.
        if (!down) canvas.drawRoundRect(0f, d, width.toFloat(), height.toFloat(), r, r, drop)
        if (shaderFor != height || shaderDown != down) {
            fill.shader = LinearGradient(0f, 0f, 0f, height.toFloat(),
                if (down) bottom else top, if (down) top else bottom, Shader.TileMode.CLAMP)
            shaderFor = height; shaderDown = down
        }
        canvas.drawRoundRect(box, r, r, fill)
        // The light catching the top edge (raised only).
        if (!down) {
            sheen.color = 0x47FFFFFF
            canvas.save()
            canvas.clipRect(box.left, box.top, box.right, box.top + r)
            canvas.drawRoundRect(box.left + d / 2, box.top + d / 2, box.right - d / 2, box.bottom - d / 2, r, r, sheen)
            canvas.restore()
        }
        val cx = width / 2f; val cy = box.centerY()
        if (state == State.HANDS_FREE) {
            val half = size.glyph * 0.27f * d
            canvas.drawRoundRect(cx - half, cy - half, cx + half, cy + half, 2.5f * d, 2.5f * d, glyph)
        } else {
            val half = (size.glyph * d / 2).toInt()
            mic.setBounds(cx.toInt() - half, cy.toInt() - half, cx.toInt() + half, cy.toInt() + half)
            mic.draw(canvas)
        }
    }
}
