package icu.ejapon.torahime

import icu.ejapon.torahime.ui.DeleteSweepCalculator
import icu.ejapon.torahime.ui.DeleteSweepDirection
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeleteSweepCalculatorTest {

    @Test
    fun backwardSweepGrowsLeftCancelsRightAndSnapsEmoji() {
        val text = "あいうえおかきくけこ"
        val step = 14f
        assertEquals(0, DeleteSweepCalculator.computeDeleteCharCount("", 0f, step))
        assertEquals(1, DeleteSweepCalculator.computeDeleteCharCount(text, 0f, step))
        assertEquals(3, DeleteSweepCalculator.computeDeleteCharCount(text, -28f, step))
        assertEquals(text.length, DeleteSweepCalculator.computeDeleteCharCount(text, -500f, step))
        // Swipe right past stepPx cancels deletion
        assertEquals(0, DeleteSweepCalculator.computeDeleteCharCount(text, 20f, step))
        // Emoji surrogate pair at the end ("あ😀" length == 3 UTF-16 code units)
        assertEquals(2, DeleteSweepCalculator.computeDeleteCharCount("あ😀", 0f, step, DeleteSweepDirection.BACKWARD))
    }

    @Test
    fun forwardSweepGrowsLeftCancelsRightAndSnapsEmoji() {
        val text = "😀あいうえお"
        val step = 14f
        // Forward emoji surrogate pair at the start ("😀あ..." -> 1st unit snaps to 2)
        assertEquals(2, DeleteSweepCalculator.computeDeleteCharCount(text, 0f, step, DeleteSweepDirection.FORWARD))
        assertEquals(4, DeleteSweepCalculator.computeDeleteCharCount(text, -42f, step, DeleteSweepDirection.FORWARD))
        assertEquals(0, DeleteSweepCalculator.computeDeleteCharCount(text, 22f, step, DeleteSweepDirection.FORWARD))
        assertTrue(DeleteSweepCalculator.isUpwardForwardDeleteGesture(dxPx = -5f, dyPx = -24f, thresholdPx = 18f))
        assertFalse(DeleteSweepCalculator.isUpwardForwardDeleteGesture(dxPx = -30f, dyPx = -10f, thresholdPx = 18f))
        assertTrue(DeleteSweepCalculator.isLeftwardBackwardDeleteGesture(dxPx = -24f, dyPx = -6f, thresholdPx = 16f))
        assertTrue(DeleteSweepCalculator.isLeftwardBackwardDeleteGesture(dxPx = -20f, dyPx = 10f, thresholdPx = 16f))
        assertFalse(DeleteSweepCalculator.isLeftwardBackwardDeleteGesture(dxPx = -8f, dyPx = -24f, thresholdPx = 16f))
        assertFalse(DeleteSweepCalculator.isLeftwardBackwardDeleteGesture(dxPx = -10f, dyPx = 0f, thresholdPx = 16f))
        assertFalse(DeleteSweepCalculator.isLeftwardBackwardDeleteGesture(dxPx = 24f, dyPx = 0f, thresholdPx = 16f))
    }

    @Test
    fun upwardVerticalDeltaControlsForwardDelete() {
        val text = "あいうえおかきくけこ"
        val step = 18f
        // Negative dy (moving upward from originY) grows forward delete count.
        assertEquals(1, DeleteSweepCalculator.computeDeleteCharCount(text, deltaPx = 0f, stepPx = step, direction = DeleteSweepDirection.FORWARD))
        assertEquals(2, DeleteSweepCalculator.computeDeleteCharCount(text, deltaPx = -18f, stepPx = step, direction = DeleteSweepDirection.FORWARD))
        assertEquals(4, DeleteSweepCalculator.computeDeleteCharCount(text, deltaPx = -54f, stepPx = step, direction = DeleteSweepDirection.FORWARD))
        // Dragging back downward past stepPx cancels deletion.
        assertEquals(0, DeleteSweepCalculator.computeDeleteCharCount(text, deltaPx = 20f, stepPx = step, direction = DeleteSweepDirection.FORWARD))
    }
}
