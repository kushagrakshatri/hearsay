package dev.offlineflow.bubble

import dev.offlineflow.bubble.TargetFinder.NodeBounds

/**
 * Where the floating mic may sit: never over the row you're typing in (the text box and its Send
 * button, plus 8dp) and never over the keyboard. Pure geometry in screen pixels, unit-tested.
 */
object OverlayPlacement {
    /** A text box taller than this share of the screen is a document, not a composer row. */
    private const val DOCUMENT_SHARE = 0.35f
    private const val CLEAR_DP = 8
    const val EDGE_DP = 8
    /** Send buttons are at least this tall, and often taller than a one-line text box. */
    private const val ROW_DP = 56
    /** How much taller than the box its own row may be before an ancestor is more than the row. */
    private const val ROW_SLACK_DP = 64
    private const val ROW_ANCESTORS = 4
    /** Keyboards often report their top below the suggestion toolbar; clear it by default. */
    private const val TOOLBAR_DP = 48

    /**
     * The full-width band to keep clear around [editor], grown by the [ancestors] (nearest first) that are
     * still just its row (the Send button lives there). Null for a document-sized box.
     */
    fun composerRow(editor: NodeBounds, ancestors: List<NodeBounds>, screenW: Int, screenH: Int, density: Float): NodeBounds? {
        if (editor.height <= 0 || editor.width <= 0) return null
        if (editor.height > screenH * DOCUMENT_SHARE) return null
        fun px(v: Int) = (v * density).toInt()
        var top = minOf(editor.top, editor.bottom - px(ROW_DP))
        var bottom = editor.bottom
        val limit = maxOf(editor.height, px(ROW_DP)) + px(ROW_SLACK_DP)
        for (a in ancestors.take(ROW_ANCESTORS)) {
            if (a.height <= 0 || a.height > limit) break
            top = minOf(top, a.top)
            bottom = maxOf(bottom, a.bottom)
        }
        return NodeBounds(0, top, screenW, bottom)
    }

    /**
     * The overlay's top edge for an overlay [height] tall. [savedDy] is where the user left it (relative to
     * the keyboard's top), null for the default spot just above the keyboard's toolbar. When that spot
     * overlaps [row] it moves above the row, else below it, else to the top of the screen.
     */
    fun top(height: Int, imeTop: Int, topInset: Int, row: NodeBounds?, savedDy: Int?, density: Float): Int {
        fun px(v: Int) = (v * density).toInt()
        val minY = topInset + px(EDGE_DP)
        val maxY = maxOf(minY, imeTop - height - px(EDGE_DP))
        val wanted = if (savedDy != null) imeTop + savedDy else imeTop - px(TOOLBAR_DP) - height
        val y = wanted.coerceIn(minY, maxY)
        if (row == null) return y
        val zoneTop = row.top - px(CLEAR_DP)
        val zoneBottom = row.bottom + px(CLEAR_DP)
        if (y >= zoneBottom || y + height <= zoneTop) return y
        val above = zoneTop - height
        return when {
            above >= minY -> above
            zoneBottom <= maxY -> zoneBottom
            else -> minY
        }
    }

    /** The widest the action chip's message may be so chip and dock stay on screen. */
    fun chipLabelMaxWidth(screenW: Int, dockW: Int, chipRestW: Int, density: Float): Int =
        maxOf(0, screenW - dockW - chipRestW - (2 * EDGE_DP * density).toInt())
}
