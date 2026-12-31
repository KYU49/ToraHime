package icu.ejapon.torahime

import icu.ejapon.torahime.model.LiveSegment
import icu.ejapon.torahime.ui.BarTapResult
import icu.ejapon.torahime.ui.LiveBarHitTest
import icu.ejapon.torahime.ui.ReadingBoundarySlot
import icu.ejapon.torahime.ui.SegmentColumnBounds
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

    @Test
    fun twoRowTopTapTogglesExistingDividerOrInternalReadingGap() {
        // Segment 0: "私" (わたし, readingPos 0..3), divider at readingPos=3 (x=68), Segment 1: "は" (x=76..108)
        val slots = listOf(
            ReadingBoundarySlot(readingPos = 1, x = 24f, isExistingDivider = false),
            ReadingBoundarySlot(readingPos = 2, x = 42f, isExistingDivider = false),
            ReadingBoundarySlot(readingPos = 3, x = 68f, isExistingDivider = true)
        )
        val cols = listOf(
            SegmentColumnBounds(0, leftX = 10f, rightX = 60f),
            SegmentColumnBounds(1, leftX = 76f, rightX = 108f)
        )
        val splitY = 26f

        // Tap near existing divider `|` on top row -> delete boundary at readingPos=3
        assertEquals(
            BarTapResult.ToggleReadingBoundary(3),
            LiveBarHitTest.resolveTwoRowTap(65f, 12f, splitY, slots, cols, 18f, 22f, 6f)
        )

        // Tap between わ and たし on top row -> insert boundary at readingPos=1 (even for 1-kanji 私!)
        assertEquals(
            BarTapResult.ToggleReadingBoundary(1),
            LiveBarHitTest.resolveTwoRowTap(26f, 10f, splitY, slots, cols, 18f, 22f, 6f)
        )

        // Tap far away on top row -> None (NEVER opens candidates)
        assertEquals(
            BarTapResult.None,
            LiveBarHitTest.resolveTwoRowTap(180f, 12f, splitY, slots, cols, 18f, 22f, 6f)
        )
    }

    @Test
    fun twoRowBottomTapAlwaysOpensCandidatesNeverTogglesBoundary() {
        val slots = listOf(
            ReadingBoundarySlot(readingPos = 1, x = 24f, isExistingDivider = false),
            ReadingBoundarySlot(readingPos = 3, x = 68f, isExistingDivider = true)
        )
        val cols = listOf(
            SegmentColumnBounds(0, leftX = 10f, rightX = 60f),
            SegmentColumnBounds(1, leftX = 76f, rightX = 108f)
        )
        val splitY = 26f

        // Tap directly under internal gap on bottom row -> opens candidate popup for segment 0
        assertEquals(
            BarTapResult.OpenSegmentCandidates(0),
            LiveBarHitTest.resolveTwoRowTap(24f, 40f, splitY, slots, cols, 18f, 22f, 6f)
        )

        // Tap near divider x on bottom row -> opens segment 0 (closest center with padding), NEVER toggles boundary
        assertEquals(
            BarTapResult.OpenSegmentCandidates(0),
            LiveBarHitTest.resolveTwoRowTap(63f, 42f, splitY, slots, cols, 18f, 22f, 6f)
        )

        // Tap segment 1 body on bottom row -> opens candidate popup for segment 1
        assertEquals(
            BarTapResult.OpenSegmentCandidates(1),
            LiveBarHitTest.resolveTwoRowTap(92f, 40f, splitY, slots, cols, 18f, 22f, 6f)
        )
    }
}
