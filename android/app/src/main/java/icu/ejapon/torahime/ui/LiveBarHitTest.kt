package icu.ejapon.torahime.ui

import icu.ejapon.torahime.model.LiveSegment
import kotlin.math.abs

sealed class BarTapResult {
    /** Tap hit an existing `|` divider (merge) or an inter-character gap inside a segment (split). */
    data class ToggleBoundary(val displayCharIdx: Int) : BarTapResult()
    /** Tap hit the body of a segment to open its candidate popup. */
    data class OpenSegmentCandidates(val segmentIndex: Int) : BarTapResult()
    object None : BarTapResult()
}

/**
 * Pure geometry hit-tester for the real-time conversion bar (unit-tested on JVM).
 *
 * @param tapX X coordinate in content space (including scroll offset).
 * @param charEdges Length = `displayText.length + 1`, where `charEdges[i]` is the left edge of char `i`
 *                  and `charEdges[last]` is the right edge of the last char.
 * @param segments Active conversion segments.
 * @param dividerRadiusPx Tap radius around an existing `|` divider to delete it.
 * @param splitGapRadiusPx Tap radius around an internal inter-character gap to insert `|`.
 */
object LiveBarHitTest {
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
