package icu.ejapon.torahime

import icu.ejapon.torahime.ui.EmptyBarHintLayout
import icu.ejapon.torahime.ui.EmptyBarHintMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EmptyBarHintLayoutTest {

    private fun fakeMeasureWidth(text: String, sizePx: Float): Float {
        // Approximate Japanese/ASCII widths proportionally to textSize.
        var units = 0f
        for (ch in text) {
            units += if (ch.code <= 0x7F) 0.55f else 1.0f
        }
        return units * sizePx
    }

    private fun fakeMeasureLineHeight(sizePx: Float): Float = sizePx * 1.25f

    @Test
    fun wideViewportUsesSingleLineWithoutEllipsis() {
        val spec = EmptyBarHintLayout.hintSpec(EmptyBarHintMode.JAPANESE)
        val res = EmptyBarHintLayout.resolve(
            spec = spec,
            availableWidthPx = 320f,
            availableHeightPx = 50f,
            baseTextSizePx = 11f,
            minTextSizePx = 8.5f,
            lineGapPx = 2f,
            measureWidthAtSize = ::fakeMeasureWidth,
            measureLineHeightAtSize = ::fakeMeasureLineHeight
        )
        assertEquals(listOf(spec.singleLine), res.lines)
        assertEquals(11f, res.textSizePx, 0.01f)
        assertFalse(res.needsEllipsis)
    }

    @Test
    fun narrowOrUndoVisibleViewportWrapsToTwoLinesAtBaseSize() {
        val spec = EmptyBarHintLayout.hintSpec(EmptyBarHintMode.JAPANESE)
        // Single line measures ~180px; 165px forces clean 2-line wrap at full 11px size.
        val res = EmptyBarHintLayout.resolve(
            spec = spec,
            availableWidthPx = 165f,
            availableHeightPx = 50f,
            baseTextSizePx = 11f,
            minTextSizePx = 8.5f,
            lineGapPx = 2f,
            measureWidthAtSize = ::fakeMeasureWidth,
            measureLineHeightAtSize = ::fakeMeasureLineHeight
        )
        assertEquals(listOf(spec.line1, spec.line2), res.lines)
        assertEquals(11f, res.textSizePx, 0.01f)
        assertFalse(res.needsEllipsis)
    }

    @Test
    fun largeFontScaleAndUltraNarrowViewportScaleDownAndEllipsizeOnlyBelowMin() {
        val spec = EmptyBarHintLayout.hintSpec(EmptyBarHintMode.TWELVE_KEY_EN)

        // Large font scale (1.4x: 15.4px base) in a 110px viewport scales down cleanly without ellipsis.
        val scaled = EmptyBarHintLayout.resolve(
            spec = spec,
            availableWidthPx = 110f,
            availableHeightPx = 50f,
            baseTextSizePx = 15.4f,
            minTextSizePx = 8.5f,
            lineGapPx = 2f,
            measureWidthAtSize = ::fakeMeasureWidth,
            measureLineHeightAtSize = ::fakeMeasureLineHeight
        )
        assertEquals(listOf(spec.line1, spec.line2), scaled.lines)
        assertTrue(scaled.textSizePx < 15.4f)
        assertTrue(scaled.textSizePx >= 8.5f)
        assertFalse(scaled.needsEllipsis)
        val maxScaledW = maxOf(
            fakeMeasureWidth(spec.line1, scaled.textSizePx),
            fakeMeasureWidth(spec.line2, scaled.textSizePx)
        )
        assertTrue(maxScaledW <= 110.5f)
        assertTrue(fakeMeasureLineHeight(scaled.textSizePx) * 2f + 2f <= 50.5f)

        // Ultra-narrow split screen (70px) clamps at minTextSizePx and requests ellipsis.
        val tiny = EmptyBarHintLayout.resolve(
            spec = spec,
            availableWidthPx = 70f,
            availableHeightPx = 50f,
            baseTextSizePx = 11f,
            minTextSizePx = 8.5f,
            lineGapPx = 2f,
            measureWidthAtSize = ::fakeMeasureWidth,
            measureLineHeightAtSize = ::fakeMeasureLineHeight
        )
        assertEquals(listOf(spec.line1, spec.line2), tiny.lines)
        assertEquals(8.5f, tiny.textSizePx, 0.01f)
        assertTrue(tiny.needsEllipsis)
    }

    @Test
    fun qwertyEnglishHintModeProvidesDedicatedCopy() {
        val spec = EmptyBarHintLayout.hintSpec(EmptyBarHintMode.QWERTY_EN)
        assertTrue(spec.singleLine.contains("QWERTY"))
        assertTrue(spec.line2.contains("日本語"))
    }
}
