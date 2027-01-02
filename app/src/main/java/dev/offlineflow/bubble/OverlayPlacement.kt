package dev.offlineflow.bubble

import dev.offlineflow.bubble.TargetFinder.NodeBounds
import kotlin.math.abs

/**
 * Where the floating mic may sit: never over the text box you're typing in, its row (the Send button lives
 * there, plus 8dp) or the keyboard. When nowhere is clear it isn't shown. Pure geometry in screen pixels.
 */
object OverlayPlacement {
    private const val CLEAR_DP = 8
    const val EDGE_DP = 8
    /** The floating mic and its chip keep this far from the side of the screen. */
    const val SIDE_DP = 16
    /** Send buttons are at least this tall, and often taller than a one-line text box. */
    private const val ROW_DP = 56
    /** How much taller than the box its own row may be before an ancestor is more than the row. */
    private const val ROW_SLACK_DP = 64
    private const val ROW_ANCESTORS = 4
    /** Keyboards often report their top below the suggestion toolbar; clear it by default. */
    private const val TOOLBAR_DP = 48
    /** An app window this much of the screen's width is full screen (the rest is a navigation bar). */
    private const val FULL_WIDTH_SHARE = 0.85f

    /**
     * The band to keep clear around [editor], however large it is, grown by the [ancestors] (nearest first) that
     * are still just its row. It spans the app's window ([windowLeft] to [windowRight]), because Send can be
     * anywhere along it; only in split screen is there room beside it. Null when the box reports no size.
     */
    fun composerRow(
        editor: NodeBounds, ancestors: List<NodeBounds>, screenW: Int, density: Float,
        windowLeft: Int = 0, windowRight: Int = screenW,
    ): NodeBounds? {
        if (editor.height <= 0 || editor.width <= 0) return null
        fun px(v: Int) = (v * density).toInt()
        var top = minOf(editor.top, editor.bottom - px(ROW_DP))
        var bottom = editor.bottom
        val limit = maxOf(editor.height, px(ROW_DP)) + px(ROW_SLACK_DP)
        for (a in ancestors.take(ROW_ANCESTORS)) {
            if (a.height <= 0 || a.height > limit) break
            top = minOf(top, a.top)
            bottom = maxOf(bottom, a.bottom)
        }
        val split = windowRight - windowLeft in 1 until (screenW * FULL_WIDTH_SHARE).toInt()
        return NodeBounds(if (split) windowLeft else 0, top, if (split) windowRight else screenW, bottom)
    }

    /** A clear place: on the [left] or right edge, its top at [y], using width number [size] of those offered. */
    data class Spot(val left: Boolean, val y: Int, val size: Int)

    /**
     * A clear spot for an overlay [height] tall that can be any of [widths] (fullest first). The first [keep] of
     * them are worth changing edge for (they hold the action chip). The saved edge ([preferLeft]) is tried first,
     * slimmed down if need be, then the other edge; only when neither takes one of those are the rest tried the
     * same way. [savedDy] is where the user left it, relative to the keyboard's top; null for the default spot
     * above the keyboard's toolbar. Null: nowhere is clear of [keepOut], the keyboard and the status bar, so
     * don't show it.
     */
    fun find(
        widths: List<Int>, height: Int, screenW: Int, imeTop: Int, topInset: Int, keepOut: List<NodeBounds>,
        preferLeft: Boolean, savedDy: Int?, density: Float, keep: Int = widths.size,
        sidePx: Int? = null, bothEdges: Boolean = true,
    ): Spot? {
        fun px(v: Int) = (v * density).toInt()
        val minY = topInset + px(EDGE_DP)
        val maxY = imeTop - height - px(EDGE_DP)
        if (maxY < minY) return null
        val clear = px(CLEAR_DP)
        val wanted = (if (savedDy != null) imeTop + savedDy else imeTop - px(TOOLBAR_DP) - height).coerceIn(minY, maxY)
        val split = keep.coerceIn(0, widths.size)
        val edges = if (bothEdges) listOf(preferLeft, !preferLeft) else listOf(preferLeft)
        val side = sidePx ?: px(EDGE_DP)
        for (sizes in listOf(0 until split, split until widths.size)) for (left in edges) {
            for (size in sizes) {
                val w = widths[size]
                val x = if (left) side else screenW - side - w
                if (x < 0 || x + w > screenW) continue
                val inWay = keepOut.filter { it.left - clear < x + w && it.right + clear > x }
                val y = (listOf(wanted) + inWay.map { it.top - clear - height } + inWay.map { it.bottom + clear })
                    .filter { y -> y in minY..maxY && inWay.none { y < it.bottom + clear && y + height > it.top - clear } }
                    .minWithOrNull(compareBy<Int> { abs(it - wanted) }.thenBy { it })
                if (y != null) return Spot(left, y, size)
            }
        }
        return null
    }

    /** The widest the action chip's message may be so chip and dock stay on screen. */
    fun chipLabelMaxWidth(screenW: Int, dockW: Int, chipRestW: Int, density: Float): Int =
        maxOf(0, screenW - dockW - chipRestW - (2 * EDGE_DP * density).toInt())
}
