package dev.offlineflow.bubble

import dev.offlineflow.bubble.OverlayPlacement.Spot
import dev.offlineflow.bubble.TargetFinder.NodeBounds
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Screen 1080x2400 at density 3; the keyboard's top is at 1500. */
class OverlayPlacementTest {
    private val w = 1080
    private val d = 3f
    private val inset = 100
    private val mic = 174 // 58dp
    private val clear = 24 // 8dp
    private val imeTop = 1500

    private fun row(editor: NodeBounds, vararg ancestors: NodeBounds) =
        OverlayPlacement.composerRow(editor, ancestors.toList(), w, d)

    private fun find(
        row: NodeBounds?, savedDy: Int? = null, left: Boolean = false, ime: Int = imeTop, screenW: Int = w,
        widths: List<Int> = listOf(mic), keep: Int = widths.size,
    ) = OverlayPlacement.find(widths, mic, screenW, ime, inset, listOfNotNull(row), left, savedDy, d, keep)

    private fun assertClear(spot: Spot, r: NodeBounds, ime: Int = imeTop) {
        assertTrue("covers the row", spot.y + mic <= r.top - clear || spot.y >= r.bottom + clear)
        assertTrue("covers the keyboard", spot.y + mic <= ime - clear)
        assertTrue("covers the status bar", spot.y >= inset)
    }

    @Test fun rowTakesInTheSendButtonParent() {
        val editor = NodeBounds(40, 1390, 880, 1470)
        val composer = NodeBounds(0, 1280, 1080, 1500)
        val page = NodeBounds(0, 100, 1080, 1500)
        assertEquals(NodeBounds(0, 1280, 1080, 1500), row(editor, composer, page))
        assertEquals(1302, row(editor)!!.top) // a short box still reserves a Send button's height
    }

    @Test fun documentSizedBoxIsStillProtected() =
        assertEquals(NodeBounds(0, 200, 1080, 1400), row(NodeBounds(40, 200, 880, 1400)))

    @Test fun emptyBoundsHaveNoRow() = assertNull(row(NodeBounds(0, 0, 0, 0)))

    @Test fun defaultSpotClearsTheComposer() {
        val r = row(NodeBounds(40, 1360, 880, 1480))!!
        val spot = find(r)!!
        assertEquals(r.top - clear - mic, spot.y)
        assertClear(spot, r)
    }

    @Test fun multilineGrowthPushesTheMicUp() {
        val one = find(row(NodeBounds(40, 1360, 880, 1480)))!!.y
        val three = find(row(NodeBounds(40, 1180, 880, 1480)))!!.y
        // The one-line row already reserves 56dp (168px, top 1312); three lines start at 1180.
        assertEquals(1312 - 1180, one - three)
    }

    @Test fun tallGrowingComposerIsClearedOnBothDocks() {
        val r = row(NodeBounds(40, 500, 880, 1480))!! // well over a third of the screen
        for (left in listOf(true, false)) {
            val spot = find(r, left = left)!!
            assertEquals(left, spot.left)
            assertClear(spot, r)
        }
    }

    @Test fun fullScreenEditorHidesTheMicOnBothDocks() {
        val r = row(NodeBounds(0, 220, 1080, 1480))!!
        assertNull(find(r, left = false))
        assertNull(find(r, left = true))
        assertNull(find(r, savedDy = -900))
    }

    @Test fun micComesBackWhenTheDraftShrinks() {
        assertNull(find(row(NodeBounds(40, 220, 880, 1480))))
        val r = row(NodeBounds(40, 1360, 880, 1480))!!
        assertClear(find(r)!!, r)
    }

    @Test fun rotationToALandscapeFullScreenEditorHidesItAndRotatingBackRestoresIt() {
        // The reported case: 2400x1080, the editor between the status bar and the keyboard.
        val r = OverlayPlacement.composerRow(NodeBounds(144, 130, 2120, 780), emptyList(), 2400, d)!!
        assertNull(find(r, ime = 790, screenW = 2400))
        assertNull(find(r, ime = 790, screenW = 2400, left = true))
        assertNotNull(find(row(NodeBounds(40, 1360, 880, 1480))))
    }

    @Test fun splitScreenUsesTheFreeEdge() {
        // The editor's app is the left half of a 2400 wide screen and fills it top to keyboard.
        val r = OverlayPlacement.composerRow(NodeBounds(20, 130, 1180, 780), emptyList(), 2400, d, 0, 1200)!!
        assertEquals(1200, r.right)
        val spot = find(r, ime = 790, screenW = 2400, left = true)!!
        assertEquals(false, spot.left)
    }

    @Test fun navigationBarBesideTheAppIsNotSplitScreen() = assertEquals(
        2400,
        OverlayPlacement.composerRow(NodeBounds(20, 130, 2000, 780), emptyList(), 2400, d, 0, 2256)!!.right,
    )

    @Test fun slimsDownBeforeChangingEdge() {
        // Room beside the row for the square only.
        val spot = find(NodeBounds(250, 150, 900, 1480), left = true, widths = listOf(312, mic))!!
        assertEquals(true, spot.left)
        assertEquals(1, spot.size)
    }

    @Test fun theActionMovesToTheOtherEdgeBeforeItIsDropped() {
        // Beside the row: room for the square only on the saved (left) edge, for the chip on the right.
        val spot = find(NodeBounds(250, 150, 600, 1480), left = true, widths = listOf(420, 312, mic), keep = 2)!!
        assertEquals(false, spot.left)
        assertEquals(0, spot.size)
    }

    @Test fun theActionIsDroppedOnlyWhenNeitherEdgeHasRoomForIt() {
        val spot = find(NodeBounds(250, 150, 900, 1480), left = true, widths = listOf(420, 312, mic), keep = 2)!!
        assertEquals(true, spot.left)
        assertEquals(2, spot.size)
    }

    @Test fun savedSpotOverTheRowMovesAboveIt() {
        val r = row(NodeBounds(40, 1360, 880, 1480))!!
        assertClear(find(r, savedDy = -150)!!, r)
    }

    @Test fun savedSpotFarAboveIsKept() = assertEquals(700, find(row(NodeBounds(40, 1360, 880, 1480)), savedDy = -800)!!.y)

    @Test fun neverCoversTheKeyboard() = assertEquals(imeTop - mic - clear, find(null, savedDy = 500)!!.y)

    @Test fun rowAtTheTopOfTheScreenSendsTheMicBelowIt() {
        val r = row(NodeBounds(40, 160, 880, 340))!!
        assertEquals(r.bottom + clear, find(r, savedDy = -1400)!!.y)
    }

    @Test fun noRoomEitherSideShowsNothing() = assertNull(find(NodeBounds(0, 150, w, 450), ime = 500))

    @Test fun keyboardTakingTheWholeScreenShowsNothing() = assertNull(find(null, ime = 250))

    @Test fun chipLabelIsCappedToTheScreen() {
        assertEquals(1080 - 312 - 260 - 48, OverlayPlacement.chipLabelMaxWidth(w, 312, 260, d))
        assertEquals(0, OverlayPlacement.chipLabelMaxWidth(300, 312, 260, d))
    }
}
