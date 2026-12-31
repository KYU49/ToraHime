package icu.ejapon.torahime.ui

import icu.ejapon.torahime.model.LiveSegment
import kotlin.math.abs

data class ReadingBoundarySlot(
    val readingPos: Int,
    val x: Float,
    val isExistingDivider: Boolean
)

data class SegmentColumnBounds(
    val segmentIndex: Int,
    val leftX: Float,
    val rightX: Float
)

sealed class BarTapResult {
    /** Tap hit an existing `|` divider (merge) or an inter-character gap inside a segment (split) on the legacy 1-row bar. */
    data class ToggleBoundary(val displayCharIdx: Int) : BarTapResult()
    /** Tap hit the TOP reading row to delete or insert a `|` boundary at an exact reading character index. */
    data class ToggleReadingBoundary(val readingPos: Int) : BarTapResult()
    /** Tap hit the BOTTOM conversion row to open the candidate popup for a segment. */
    data class OpenSegmentCandidates(val segmentIndex: Int) : BarTapResult()
    object None : BarTapResult()
}

/**
 * Pure geometry hit-tester for the live conversion bar (unit-tested on JVM).
 * Supports both the dedicated 2-row layout (`resolveTwoRowTap`: top = reading/boundary, bottom = candidates)
 * and the legacy single-row layout (`resolveBarTap`).
 */
object LiveBarHitTest {

    fun resolveTwoRowTap(
        tapX: Float,
        tapY: Float,
        splitY: Float,
        readingSlots: List<ReadingBoundarySlot>,
        segmentCols: List<SegmentColumnBounds>,
        existingDividerRadiusPx: Float,
        gapSnapRadiusPx: Float,
        segmentTapPadPx: Float
    ): BarTapResult {
        if (tapY < splitY) {
            // TOP row: strictly reading boundary editing (never opens candidates).
            if (readingSlots.isEmpty()) return BarTapResult.None

            var bestDivDist = Float.MAX_VALUE
            var bestDivPos = -1
            for (slot in readingSlots) {
                if (!slot.isExistingDivider) continue
                val d = abs(tapX - slot.x)
                if (d <= existingDividerRadiusPx && d < bestDivDist) {
                    bestDivDist = d
                    bestDivPos = slot.readingPos
                }
            }
            if (bestDivPos >= 0) {
                return BarTapResult.ToggleReadingBoundary(bestDivPos)
            }

            var bestGapDist = Float.MAX_VALUE
            var bestGapPos = -1
            for (slot in readingSlots) {
                if (slot.isExistingDivider) continue
                val d = abs(tapX - slot.x)
                if (d <= gapSnapRadiusPx && d < bestGapDist) {
                    bestGapDist = d
                    bestGapPos = slot.readingPos
                }
            }
            return if (bestGapPos >= 0) {
                BarTapResult.ToggleReadingBoundary(bestGapPos)
            } else {
                BarTapResult.None
            }
        }

        // BOTTOM row: strictly candidate tap (never toggles boundaries).
        if (segmentCols.isEmpty()) return BarTapResult.None
        var bestSeg = -1
        var bestCenterDist = Float.MAX_VALUE
        for (col in segmentCols) {
            if (tapX >= col.leftX - segmentTapPadPx && tapX <= col.rightX + segmentTapPadPx) {
                val center = (col.leftX + col.rightX) * 0.5f
                val dist = abs(tapX - center)
                if (dist < bestCenterDist) {
                    bestCenterDist = dist
                    bestSeg = col.segmentIndex
                }
            }
        }
        return if (bestSeg >= 0) BarTapResult.OpenSegmentCandidates(bestSeg) else BarTapResult.None
    }

    fun resolveBarTap(
        tapX: Float,
        charEdges: FloatArray,
        segments: List<LiveSegment>,
        dividerRadiusPx: Float,
        splitGapRadiusPx: Float
    ): BarTapResult {
        if (segments.isEmpty() || charEdges.size < 2) return BarTapResult.None

        // 1. Prioritize existing `|` dividers (merge segments).
        var bestDivDist = Float.MAX_VALUE
        var bestDivIdx = -1
        for (i in 0 until segments.size - 1) {
            val idx = segments[i].displayEnd.coerceIn(0, charEdges.size - 1)
            val d = abs(tapX - charEdges[idx])
            if (d <= dividerRadiusPx && d < bestDivDist) {
                bestDivDist = d
                bestDivIdx = idx
            }
        }
        if (bestDivIdx >= 0) {
            return BarTapResult.ToggleBoundary(bestDivIdx)
        }

        // 2. Check internal inter-character gaps inside multi-character segments (insert `|`).
        var bestGapDist = Float.MAX_VALUE
        var bestGapIdx = -1
        for (seg in segments) {
            for (ci in (seg.displayStart + 1) until seg.displayEnd) {
                if (ci <= 0 || ci >= charEdges.size) continue
                val d = abs(tapX - charEdges[ci])
                if (d <= splitGapRadiusPx && d < bestGapDist) {
                    bestGapDist = d
                    bestGapIdx = ci
                }
            }
        }
        if (bestGapIdx >= 0) {
            return BarTapResult.ToggleBoundary(bestGapIdx)
        }

        // 3. Otherwise locate segment body to open candidate popup.
        for ((segIdx, seg) in segments.withIndex()) {
            val l = charEdges[seg.displayStart.coerceIn(0, charEdges.size - 1)]
            val r = charEdges[seg.displayEnd.coerceIn(0, charEdges.size - 1)]
            if (tapX >= l && tapX <= r) {
                return BarTapResult.OpenSegmentCandidates(segIdx)
            }
        }
        return BarTapResult.None
    }
}
