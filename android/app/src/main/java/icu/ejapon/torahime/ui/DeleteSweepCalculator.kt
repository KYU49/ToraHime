package icu.ejapon.torahime.ui

import kotlin.math.abs

enum class DeleteSweepDirection {
    BACKWARD,
    FORWARD
}

/**
 * Pure Kotlin range calculator for bidirectional Delete swipe-to-select-range (JVM-testable).
 * - `BACKWARD` mode receives horizontal delta (`x - originX`): dragging left (negative) grows selection;
 *   dragging right past `stepPx` cancels deletion (returns 0).
 * - `FORWARD` mode receives vertical delta (`y - originY`): dragging up (negative) grows selection;
 *   dragging back down past `stepPx` cancels deletion (returns 0).
 */
object DeleteSweepCalculator {

    fun computeDeleteCharCount(
        text: String,
        deltaPx: Float,
        stepPx: Float,
        direction: DeleteSweepDirection = DeleteSweepDirection.BACKWARD
    ): Int {
        if (text.isEmpty() || stepPx <= 0f) return 0
        if (deltaPx > stepPx) return 0

        val leftPx = (-deltaPx).coerceAtLeast(0f)
        val baseSteps = (leftPx / stepPx).toInt()
        val raw = if (baseSteps <= 8) {
            1 + baseSteps
        } else {
            1 + 8 + ((leftPx - stepPx * 8f) / (stepPx * 0.55f)).toInt()
        }
        var count = raw.coerceIn(1, text.length)

        // Snap cleanly across UTF-16 surrogate pairs so emoji are never sliced in half.
        when (direction) {
            DeleteSweepDirection.BACKWARD -> {
                val cut = text.length - count
                if (cut in 1 until text.length && Character.isLowSurrogate(text[cut])) {
                    count++
                }
            }
            DeleteSweepDirection.FORWARD -> {
                if (count in 1 until text.length && Character.isLowSurrogate(text[count])) {
                    count++
                }
            }
        }
        return count.coerceAtMost(text.length)
    }

    /** Convenience helper deciding if initial drag gesture is a clean upward swipe for forward delete. */
    fun isUpwardForwardDeleteGesture(dxPx: Float, dyPx: Float, thresholdPx: Float): Boolean =
        dyPx <= -thresholdPx && abs(dyPx) >= abs(dxPx) * 1.1f

    /** Convenience helper deciding if initial drag gesture is a leftward swipe for backward range delete. */
    fun isLeftwardBackwardDeleteGesture(dxPx: Float, dyPx: Float, thresholdPx: Float): Boolean =
        dxPx <= -thresholdPx && abs(dxPx) >= abs(dyPx) * 0.85f
}
