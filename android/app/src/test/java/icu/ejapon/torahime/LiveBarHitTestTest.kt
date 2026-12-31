package icu.ejapon.torahime

import icu.ejapon.torahime.model.LiveSegment
import icu.ejapon.torahime.ui.BarTapResult
import icu.ejapon.torahime.ui.LiveBarHitTest
import org.junit.Assert.assertEquals
import org.junit.Test

class LiveBarHitTestTest {

    @Test
    fun tapExistingDividerDeletesBoundary() {
        val segs = listOf(
            LiveSegment(0, 3, "きょう", "今日", 0, 2),
            LiveSegment(3, 4, "は", "は", 2, 3),
            LiveSegment(4, 7, "てんき", "天気", 3, 5)
        )
        // charEdges: [0, 20, 40, 70, 90, 120] -> dividers at index 2 (x=40) and index 3 (x=70)
        val edges = floatArrayOf(0f, 20f, 40f, 70f, 90f, 120f)
        val res = LiveBarHitTest.resolveBarTap(43f, edges, segs, dividerRadiusPx = 14f, splitGapRadiusPx = 9f)
        assertEquals(BarTapResult.ToggleBoundary(2), res)
    }

    @Test
    fun tapInternalGapInsertsBoundary() {
        val segs = listOf(
            LiveSegment(0, 5, "きょうとへ", "京都へ", 0, 3)
        )
        val edges = floatArrayOf(0f, 30f, 60f, 90f)
        val res = LiveBarHitTest.resolveBarTap(32f, edges, segs, dividerRadiusPx = 14f, splitGapRadiusPx = 9f)
        assertEquals(BarTapResult.ToggleBoundary(1), res)
    }

    @Test
    fun tapSegmentBodyOpensCandidates() {
        val segs = listOf(
            LiveSegment(0, 3, "きょう", "今日", 0, 2),
            LiveSegment(3, 4, "は", "は", 2, 3)
        )
        val edges = floatArrayOf(0f, 40f, 80f, 120f)
        val res = LiveBarHitTest.resolveBarTap(20f, edges, segs, dividerRadiusPx = 10f, splitGapRadiusPx = 8f)
        assertEquals(BarTapResult.OpenSegmentCandidates(0), res)
    }
}
