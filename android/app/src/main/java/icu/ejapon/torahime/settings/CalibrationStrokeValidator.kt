package icu.ejapon.torahime.settings

import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.KeySpec
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

sealed class StrokeValidationResult {
    object Valid : StrokeValidationResult()
    data class Invalid(val message: String) : StrokeValidationResult()
}

/**
 * Pure Kotlin validator rejecting obviously wrong-key or wrong-direction swipes during guided
 * distortion auto-calibration so bad input never corrupts the fitted profile.
 */
object CalibrationStrokeValidator {

    private const val MAX_CENTER_TAP_DIST = 0.11f
    private const val MIN_FLICK_DIST = 0.028f
    // ~60 deg tolerance: accepts natural thumb tilt while rejecting 90 deg / 180 deg wrong swipes.
    private const val MAX_ANGLE_ERR_RAD = 1.05f
    private const val KEY_BOUND_TOLERANCE_CELLS = 1.15f

    fun dirLabel(dir: FlickDirection): String = when (dir) {
        FlickDirection.CENTER -> "動かさずタップしてください"
        FlickDirection.LEFT -> "← 左へフリックしてください"
        FlickDirection.UP -> "↑ 上へフリックしてください"
        FlickDirection.RIGHT -> "→ 右へフリックしてください"
        FlickDirection.DOWN -> "↓ 下へフリックしてください"
    }

    fun validate(
        expectedKey: KeySpec,
        expectedDir: FlickDirection,
        tx: Float,
        ty: Float,
        dx: Float,
        dy: Float
    ): StrokeValidationResult {
        val label = expectedKey.label
        val dxKey = abs(tx - expectedKey.rect.cx)
        val dyKey = abs(ty - expectedKey.rect.cy)
        if (dxKey > expectedKey.rect.w * KEY_BOUND_TOLERANCE_CELLS ||
            dyKey > expectedKey.rect.h * KEY_BOUND_TOLERANCE_CELLS
        ) {
            return StrokeValidationResult.Invalid(
                "違うキーを押しました：「$label」を${dirLabel(expectedDir)}"
            )
        }

        val dist = hypot(dx, dy)
        if (expectedDir == FlickDirection.CENTER) {
            if (dist > MAX_CENTER_TAP_DIST) {
                return StrokeValidationResult.Invalid(
                    "フリックされました：「$label」を${dirLabel(expectedDir)}"
                )
            }
            return StrokeValidationResult.Valid
        }

        if (dist < MIN_FLICK_DIST) {
            return StrokeValidationResult.Invalid(
                "フリックが短すぎます：「$label」を${dirLabel(expectedDir)}"
            )
        }

        val ideal = when (expectedDir) {
            FlickDirection.RIGHT -> 0.0
            FlickDirection.DOWN -> PI * 0.5
            FlickDirection.LEFT -> PI
            FlickDirection.UP -> -PI * 0.5
            FlickDirection.CENTER -> 0.0
        }
        val actual = atan2(dy.toDouble(), dx.toDouble())
        val diff = atan2(sin(actual - ideal), cos(actual - ideal))
        if (abs(diff) > MAX_ANGLE_ERR_RAD) {
            return StrokeValidationResult.Invalid(
                "方向が違います！「$label」を${dirLabel(expectedDir)}"
            )
        }

        return StrokeValidationResult.Valid
    }
}
