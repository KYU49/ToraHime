package icu.ejapon.torahime

import icu.ejapon.torahime.settings.SettingsDrawerMath
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class SettingsDrawerMathTest {

    @Test
    fun computeMetricsPreservesWidthInvariantsAcrossScreenSizes() {
        val widths = listOf(320, 360, 412, 800, 80)
        val rail = 64
        val desiredPeek = 52
        val minPeek = 32

        for (total in widths) {
            val m = SettingsDrawerMath.computeMetrics(total, rail, desiredPeek, minPeek)
            assertTrue("rail >= 0 for $total", m.railWidthPx >= 0)
            assertTrue("peek >= 0 for $total", m.peekWidthPx >= 0)
            assertTrue("detail >= 0 for $total", m.detailWidthPx >= 0)
            assertTrue("maxOffset >= 0 for $total", m.maxOffsetPx >= 0)
            assertEquals("detail == total - rail for $total", total - m.railWidthPx, m.detailWidthPx)
            assertEquals(
                "rail + maxOffset + peek == total for $total",
                total,
                m.railWidthPx + m.maxOffsetPx + m.peekWidthPx
            )
            if (total >= 320) {
                assertEquals(rail, m.railWidthPx)
                assertEquals(desiredPeek, m.peekWidthPx)
            } else {
                // Narrow screen (80px): detail=16px, peek clamped safely within detail
                assertTrue(m.peekWidthPx <= m.detailWidthPx)
            }
        }

        val zero = SettingsDrawerMath.computeMetrics(0, rail, desiredPeek, minPeek)
        assertEquals(0, zero.detailWidthPx)
        assertEquals(0, zero.maxOffsetPx)
    }

    @Test
    fun translationAndDragProgressClampCleanly() {
        assertEquals(240f, SettingsDrawerMath.translationXForProgress(0f, 240), 0.001f)
        assertEquals(120f, SettingsDrawerMath.translationXForProgress(0.5f, 240), 0.001f)
        assertEquals(0f, SettingsDrawerMath.translationXForProgress(1f, 240), 0.001f)
        assertEquals(240f, SettingsDrawerMath.translationXForProgress(-0.2f, 240), 0.001f)
        assertEquals(0f, SettingsDrawerMath.translationXForProgress(1.5f, 240), 0.001f)

        // Leftward drag (negative deltaX) opens drawer (increases progress)
        assertEquals(0.5f, SettingsDrawerMath.progressForDrag(0f, -120f, 240), 0.001f)
        assertEquals(1f, SettingsDrawerMath.progressForDrag(0.5f, -300f, 240), 0.001f)
        // Rightward drag (positive deltaX) closes drawer (decreases progress)
        assertEquals(0.5f, SettingsDrawerMath.progressForDrag(1f, 120f, 240), 0.001f)
        assertEquals(0f, SettingsDrawerMath.progressForDrag(0.2f, 100f, 240), 0.001f)
        // Zero maxOffset defaults safely to open (1f)
        assertEquals(1f, SettingsDrawerMath.progressForDrag(0f, -10f, 0), 0.001f)
    }

    @Test
    fun resolveSettleOpenRespectsFlingVelocityAndHysteresis() {
        // Fast left fling always opens
        assertTrue(SettingsDrawerMath.resolveSettleOpen(0.05f, -500f, 360f, startedOpen = false))
        assertTrue(SettingsDrawerMath.resolveSettleOpen(0.10f, -360f, 360f, startedOpen = true))
        // Fast right fling always retracts
        assertFalse(SettingsDrawerMath.resolveSettleOpen(0.95f, 500f, 360f, startedOpen = true))
        assertFalse(SettingsDrawerMath.resolveSettleOpen(0.90f, 360f, 360f, startedOpen = false))
        // Hysteresis when starting closed (threshold 0.28)
        assertFalse(SettingsDrawerMath.resolveSettleOpen(0.25f, 0f, 360f, startedOpen = false))
        assertTrue(SettingsDrawerMath.resolveSettleOpen(0.30f, 0f, 360f, startedOpen = false))
        // Hysteresis when starting open (threshold 0.72)
        assertTrue(SettingsDrawerMath.resolveSettleOpen(0.75f, 0f, 360f, startedOpen = true))
        assertFalse(SettingsDrawerMath.resolveSettleOpen(0.68f, 0f, 360f, startedOpen = true))
    }

    @Test
    fun alphaCurvesAreBoundedAndMonotonic() {
        val samples = listOf(-0.1f, 0f, 0.25f, 0.5f, 0.75f, 1f, 1.2f)
        var prevHeading = Float.MAX_VALUE
        var prevScrim = Float.MAX_VALUE
        for (p in samples) {
            val h = SettingsDrawerMath.headingAlphaForProgress(p)
            val s = SettingsDrawerMath.peekScrimAlphaForProgress(p)
            assertTrue("heading alpha in [0,1]", h in 0f..1f)
            assertTrue("scrim alpha in [0,1]", s in 0f..1f)
            assertTrue("heading non-increasing", h <= prevHeading + 1e-6f)
            assertTrue("scrim non-increasing", s <= prevScrim + 1e-6f)
            prevHeading = h
            prevScrim = s
        }
        assertEquals(1f, SettingsDrawerMath.headingAlphaForProgress(0f), 0.001f)
        assertEquals(0f, SettingsDrawerMath.headingAlphaForProgress(0.7f), 0.001f)
        assertEquals(0f, SettingsDrawerMath.headingAlphaForProgress(1f), 0.001f)
        assertEquals(1f, SettingsDrawerMath.peekScrimAlphaForProgress(0f), 0.001f)
        assertEquals(0f, SettingsDrawerMath.peekScrimAlphaForProgress(1f), 0.001f)
    }

    @Test
    fun settingsActivityDefinesAllEightCategoriesAndStraightDrawerWithoutRemovedTerm() {
        val src = File("src/main/java/icu/ejapon/torahime/settings/SettingsActivity.kt").readText()
        val requiredCategories = listOf(
            "SETUP(",
            "ENGINE(",
            "FLICK(",
            "QWERTY(",
            "DICTIONARY(",
            "CLIPBOARD_PRIVACY(",
            "ADVANCED(",
            "LICENSES("
        )
        for (entry in requiredCategories) {
            assertTrue("missing category $entry", src.contains(entry))
        }
        assertFalse("unexpected term in SettingsActivity.kt", src.contains("ポケモン"))
        assertFalse("rounded sheet should not be used", src.contains("leftRoundedSheet"))
        assertFalse("headings must not shift left into rail", src.contains("-dp(12)"))

        val drawerSrc = File("src/main/java/icu/ejapon/torahime/settings/SettingsRailDrawerLayout.kt").readText()
        assertTrue("drawer should use BOUNDS outline", drawerSrc.contains("ViewOutlineProvider.BOUNDS"))
        assertFalse("drawer should not round corners", drawerSrc.contains("setRoundRect"))

        val notices = listOf(
            File("../../THIRD_PARTY_NOTICES.md"),
            File("../THIRD_PARTY_NOTICES.md"),
            File("THIRD_PARTY_NOTICES.md")
        ).firstOrNull { it.exists() }
        assertTrue("THIRD_PARTY_NOTICES.md should exist", notices != null)
        val noticesText = notices!!.readText()
        assertTrue("notices should mention torahime-engine", noticesText.contains("torahime-engine"))
        assertTrue("notices should mention jawiki-kana-kanji-dict", noticesText.contains("jawiki-kana-kanji-dict"))
        assertFalse("unexpected term in THIRD_PARTY_NOTICES.md", noticesText.contains("ポケモン"))
    }
}
