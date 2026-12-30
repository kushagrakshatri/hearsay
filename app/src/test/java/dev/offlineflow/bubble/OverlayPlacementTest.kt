package dev.offlineflow.bubble

import dev.offlineflow.bubble.TargetFinder.NodeBounds
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Screen 1080x2400 at density 3; the keyboard's top is at 1500. */
class OverlayPlacementTest {
    private val w = 1080
    private val h = 2400
    private val d = 3f
    private val inset = 100
    private val mic = 174 // 58dp
    private val clear = 24 // 8dp
    private val imeTop = 1500

    private fun row(editor: NodeBounds, vararg ancestors: NodeBounds) =
        OverlayPlacement.composerRow(editor, ancestors.toList(), w, h, d)

    private fun overlaps(y: Int, r: NodeBounds) = y < r.bottom + clear && y + mic > r.top - clear

    @Test fun rowTakesInTheSendButtonParent() {
        val editor = NodeBounds(40, 1390, 880, 1470)
        val composer = NodeBounds(0, 1280, 1080, 1500)
        val page = NodeBounds(0, 100, 1080, 1500)
        assertEquals(NodeBounds(0, 1280, 1080, 1500), row(editor, composer, page))
        assertEquals(1302, row(editor)!!.top) // a short box still reserves a Send button's height
    }

    @Test fun documentSizedBoxHasNoRow() = assertNull(row(NodeBounds(0, 200, 1080, 1400)))

    @Test fun emptyBoundsHaveNoRow() = assertNull(row(NodeBounds(0, 0, 0, 0)))

    @Test fun defaultSpotClearsTheComposer() {
        val r = row(NodeBounds(40, 1360, 880, 1480))!!
        val y = OverlayPlacement.top(mic, imeTop, inset, r, null, d)
        assertEquals(r.top - clear - mic, y)
        assertTrue(!overlaps(y, r))
    }

    @Test fun multilineGrowthPushesTheMicUp() {
        val one = OverlayPlacement.top(mic, imeTop, inset, row(NodeBounds(40, 1360, 880, 1480)), null, d)
        val three = OverlayPlacement.top(mic, imeTop, inset, row(NodeBounds(40, 1180, 880, 1480)), null, d)
        // The one-line row already reserves 56dp (168px, top 1312); three lines start at 1180.
        assertEquals(1312 - 1180, one - three)
    }

    @Test fun savedSpotOverTheRowMovesAboveIt() {
        val r = row(NodeBounds(40, 1360, 880, 1480))!!
        val y = OverlayPlacement.top(mic, imeTop, inset, r, -150, d)
        assertTrue(!overlaps(y, r))
    }

    @Test fun savedSpotFarAboveIsKept() =
        assertEquals(700, OverlayPlacement.top(mic, imeTop, inset, row(NodeBounds(40, 1360, 880, 1480)), -800, d))

    @Test fun neverCoversTheKeyboard() =
        assertEquals(imeTop - mic - clear, OverlayPlacement.top(mic, imeTop, inset, null, 500, d))

    @Test fun rowAtTheTopOfTheScreenSendsTheMicBelowIt() {
        val r = row(NodeBounds(40, 160, 880, 340))!!
        val y = OverlayPlacement.top(mic, imeTop, inset, r, -1400, d)
        assertEquals(r.bottom + clear, y)
    }

    @Test fun noRoomEitherSideGoesToTheSafeTop() {
        val y = OverlayPlacement.top(mic, 500, inset, NodeBounds(0, 150, w, 450), null, d)
        assertEquals(inset + clear, y)
    }

    @Test fun chipLabelIsCappedToTheScreen() {
        assertEquals(1080 - 312 - 260 - 48, OverlayPlacement.chipLabelMaxWidth(w, 312, 260, d))
        assertEquals(0, OverlayPlacement.chipLabelMaxWidth(300, 312, 260, d))
    }
}
