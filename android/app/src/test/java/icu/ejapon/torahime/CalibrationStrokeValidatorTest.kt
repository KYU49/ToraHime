package icu.ejapon.torahime

import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyRect
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.settings.CalibrationStrokeValidator
import icu.ejapon.torahime.settings.StrokeValidationResult
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class CalibrationStrokeValidatorTest {

    private val kaKey = KeySpec(
        id = "ka",
        label = "か",
        subLabel = null,
        rect = KeyRect(0.40f, 0.00f, 0.20f, 0.25f),
        role = KeyRole.CHARACTER,
        tap = KeyAction("text", "か"),
        longPress = null,
        flick = null
    )

    @Test
    fun acceptsValidTapAndTiltedFlick() {
        // Clean tap near center
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.CENTER, 0.50f, 0.12f, 0.01f, -0.01f)
                is StrokeValidationResult.Valid
        )
        // Left flick tilted ~30 deg downward (should be accepted for natural thumb arc)
        val ang = Math.toRadians(150.0)
        val dx = (cos(ang) * 0.12).toFloat()
        val dy = (sin(ang) * 0.12).toFloat()
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.LEFT, 0.50f, 0.12f, dx, dy)
                is StrokeValidationResult.Valid
        )
    }

    @Test
    fun rejectsWrongDirectionAndOppositeSwipes() {
        // Expected LEFT, swiped RIGHT (180 deg wrong)
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.LEFT, 0.50f, 0.12f, 0.12f, 0.0f)
                is StrokeValidationResult.Invalid
        )
        // Expected LEFT, swiped UP (90 deg wrong)
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.LEFT, 0.50f, 0.12f, 0.0f, -0.12f)
                is StrokeValidationResult.Invalid
        )
    }

    @Test
    fun rejectsTapInsteadOfFlickFlickInsteadOfTapAndWrongKey() {
        // Tap when UP flick expected
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.UP, 0.50f, 0.12f, 0.005f, -0.005f)
                is StrokeValidationResult.Invalid
        )
        // Long flick when CENTER tap expected
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.CENTER, 0.50f, 0.12f, 0.15f, 0.0f)
                is StrokeValidationResult.Invalid
        )
        // Far wrong key (bottom-right instead of top-middle `ka`)
        assertTrue(
            CalibrationStrokeValidator.validate(kaKey, FlickDirection.CENTER, 0.90f, 0.85f, 0.0f, 0.0f)
                is StrokeValidationResult.Invalid
        )
    }
}
