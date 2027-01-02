package icu.ejapon.torahime.settings

/**
 * Pure layout & gesture math for the icon-rail + right-peeking detail drawer in settings.
 * Kept free of Android imports so geometry and hysteresis are directly unit-testable.
 */
data class DrawerMetrics(
    val railWidthPx: Int,
    val peekWidthPx: Int,
    val detailWidthPx: Int,
    val maxOffsetPx: Int
)

object SettingsDrawerMath {

    fun computeMetrics(
        totalWidthPx: Int,
        railWidthPx: Int,
        desiredPeekPx: Int,
        minPeekPx: Int
    ): DrawerMetrics {
        if (totalWidthPx <= 0) {
            return DrawerMetrics(railWidthPx = 0, peekWidthPx = 0, detailWidthPx = 0, maxOffsetPx = 0)
        }
        val safeRail = railWidthPx.coerceIn(0, totalWidthPx)
        val detailWidth = (totalWidthPx - safeRail).coerceAtLeast(0)
        val safeMinPeek = minPeekPx.coerceAtLeast(0).coerceAtMost(detailWidth)
        val maxPeek = (detailWidth * 0.25f).toInt().coerceAtLeast(safeMinPeek).coerceAtMost(detailWidth)
        val peek = desiredPeekPx.coerceIn(safeMinPeek, maxPeek)
        val maxOffset = (detailWidth - peek).coerceAtLeast(0)
        return DrawerMetrics(
            railWidthPx = safeRail,
            peekWidthPx = peek,
            detailWidthPx = detailWidth,
            maxOffsetPx = maxOffset
        )
    }

    fun translationXForProgress(progress: Float, maxOffsetPx: Int): Float =
        (1f - progress.coerceIn(0f, 1f)) * maxOffsetPx.coerceAtLeast(0)

    fun progressForDrag(startProgress: Float, deltaXPx: Float, maxOffsetPx: Int): Float {
        if (maxOffsetPx <= 0) return 1f
        return (startProgress - deltaXPx / maxOffsetPx.toFloat()).coerceIn(0f, 1f)
    }

    fun resolveSettleOpen(
        currentProgress: Float,
        velocityXPxPerSec: Float,
        flingThresholdPxPerSec: Float,
        startedOpen: Boolean
    ): Boolean {
        val threshold = flingThresholdPxPerSec.coerceAtLeast(0f)
        if (velocityXPxPerSec <= -threshold) return true
        if (velocityXPxPerSec >= threshold) return false
        return if (startedOpen) currentProgress >= 0.72f else currentProgress >= 0.28f
    }

    fun headingAlphaForProgress(progress: Float): Float =
        (1f - progress.coerceIn(0f, 1f) * 0.85f).coerceIn(0f, 1f)

    fun peekScrimAlphaForProgress(progress: Float): Float =
        (1f - progress.coerceIn(0f, 1f)).coerceIn(0f, 1f)
}
