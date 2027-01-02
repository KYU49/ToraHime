package icu.ejapon.torahime

import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.ui.QwertyLayoutComposer
import icu.ejapon.torahime.ui.QwertyNumberRowMode
import icu.ejapon.torahime.ui.QwertySymbolStyle
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class QwertyLayoutComposerTest {

    @Test
    fun allSymbolStylesCoverAsciiPunctDigitsAndFullWidthRows() {
        val asciiPunct = "!\"#\$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        for (style in QwertySymbolStyle.entries) {
            val unshifted = QwertyLayoutComposer.symbolPageKeys(style, shifted = false)
            val shifted = QwertyLayoutComposer.symbolPageKeys(style, shifted = true)

            val values = (unshifted + shifted)
                .filter { it.tap.type == "symbol_text" }
                .mapNotNull { it.tap.value }
                .toSet()

            for (ch in asciiPunct) {
                val hex = ch.code.toString(16).uppercase().padStart(4, '0')
                assertTrue("[$style] missing ASCII symbol '$ch' (U+$hex)", values.contains(ch.toString()))
            }
            for (d in '0'..'9') {
                assertTrue("[$style] missing digit '$d'", values.contains(d.toString()))
            }

            for (list in listOf(unshifted, shifted)) {
                for (rowIdx in 0..3) {
                    val y = rowIdx * 0.25f
                    val row = list.filter { abs(it.rect.y - y) < 1e-4f }.sortedBy { it.rect.x }
                    assertTrue("[$style] row $rowIdx empty", row.isNotEmpty())
                    var cur = 0f
                    for (k in row) {
                        assertEquals("[$style] row $rowIdx gap/overlap at ${k.id}", cur, k.rect.x, 1e-4f)
                        cur += k.rect.w
                    }
                    assertEquals("[$style] row $rowIdx width sum", 1f, cur, 1e-4f)
                }
            }
        }
    }

    @Test
    fun mainQwertyLongPressAdaptsToAllFourStyles() {
        val base = ConversionStateParser.parseLayout(File("src/main/assets/layouts/default_qwerty.json").readText())

        val jis = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.JIS, shiftActive = false, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals(listOf("!", "\"", "#", "\$", "%", "&", "'", "(", ")"), listOf("a","s","d","f","g","h","j","k","l").map { id -> jis.first { it.id == id }.subLabel })
        assertEquals(listOf("-", "@", "[", "]", ";", ":", "/"), listOf("z","x","c","v","b","n","m").map { id -> jis.first { it.id == id }.subLabel })

        val jisShift = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.JIS, shiftActive = true, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals(listOf("!", "\"", "#", "\$", "%", "&", "'", "(", ")", "="), listOf("q","w","e","r","t","y","u","i","o","p").map { id -> jisShift.first { it.id == id }.subLabel })
        assertEquals(listOf("=", "`", "{", "}", "+", "*", "?"), listOf("z","x","c","v","b","n","m").map { id -> jisShift.first { it.id == id }.subLabel })

        val us = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.US, shiftActive = false, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals(listOf("@", "#", "\$", "%", "^", "&", "*", "(", ")"), listOf("a","s","d","f","g","h","j","k","l").map { id -> us.first { it.id == id }.subLabel })
        assertEquals(listOf("!", "-", "=", "[", "]", ";", "'"), listOf("z","x","c","v","b","n","m").map { id -> us.first { it.id == id }.subLabel })

        val usShift = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.US, shiftActive = true, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals(listOf("`", "_", "+", "{", "}", ":", "\""), listOf("z","x","c","v","b","n","m").map { id -> usShift.first { it.id == id }.subLabel })

        val uk = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.UK, shiftActive = false, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals("£", uk.first { it.id == "s" }.subLabel)
        val ukShift = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.UK, shiftActive = true, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals("£", ukShift.first { it.id == "e" }.subLabel)
        assertEquals("#", ukShift.first { it.id == "z" }.subLabel)
        assertEquals("@", ukShift.first { it.id == "m" }.subLabel)

        val gb = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.GBOARD, shiftActive = false, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals("（", gb.first { it.id == "k" }.subLabel)
        assertEquals("「", gb.first { it.id == "x" }.subLabel)
    }

    @Test
    fun pcFullPresetsSwapSymbolsOnShiftAndShow13KeyNumberRow() {
        val pcJis = ConversionStateParser.parseLayout(File("src/main/assets/layouts/pc_jis_qwerty.json").readText())
        val pcUs = ConversionStateParser.parseLayout(File("src/main/assets/layouts/pc_us_qwerty.json").readText())

        val jisShifted = QwertyLayoutComposer.composeMainKeys(pcJis, QwertySymbolStyle.JIS, shiftActive = true, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals("+", jisShifted.first { it.id == "semicolon" }.label)
        assertEquals(";", jisShifted.first { it.id == "semicolon" }.subLabel)
        assertEquals("*", jisShifted.first { it.id == "colon" }.tap.value)
        assertEquals("`", jisShifted.first { it.id == "at" }.tap.value)
        assertEquals("_", jisShifted.first { it.id == "backslash" }.tap.value)

        val usShifted = QwertyLayoutComposer.composeMainKeys(pcUs, QwertySymbolStyle.US, shiftActive = true, showNumberRow = false, preserveCustomLongPress = false)
        assertEquals(":", usShifted.first { it.id == "semicolon" }.tap.value)
        assertEquals("\"", usShifted.first { it.id == "apostrophe" }.tap.value)
        assertEquals("|", usShifted.first { it.id == "backslash" }.tap.value)

        val jisWithNum = QwertyLayoutComposer.composeMainKeys(pcJis, QwertySymbolStyle.JIS, shiftActive = false, showNumberRow = true, preserveCustomLongPress = false)
        assertEquals(13, jisWithNum.count { abs(it.rect.y) < 1e-4f })
        assertNull(jisWithNum.first { it.id == "q" }.subLabel)
        assertNull(jisWithNum.first { it.id == "q" }.longPress)

        val usWithNum = QwertyLayoutComposer.composeMainKeys(pcUs, QwertySymbolStyle.US, shiftActive = false, showNumberRow = true, preserveCustomLongPress = false)
        assertEquals(13, usWithNum.count { abs(it.rect.y) < 1e-4f })
        assertEquals("`", usWithNum.first { it.id == "num_row_0" }.label)
    }

    @Test
    fun numberRowScalesRowsHidesRedundantDigitsAndRescalesGlideY() {
        val base = ConversionStateParser.parseLayout(File("src/main/assets/layouts/default_qwerty.json").readText())
        val keys = QwertyLayoutComposer.composeMainKeys(base, QwertySymbolStyle.JIS, shiftActive = false, showNumberRow = true, preserveCustomLongPress = false)

        val numRow = keys.filter { abs(it.rect.y) < 1e-4f }.sortedBy { it.rect.x }
        assertEquals(10, numRow.size)
        assertEquals(listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"), numRow.map { it.label })
        assertNull(numRow[9].subLabel)
        assertNull(keys.first { it.id == "q" }.subLabel)
        assertNull(keys.first { it.id == "q" }.longPress)
        assertEquals(KeyRole.CHARACTER, numRow[0].role)

        val rowYs = keys.map { it.rect.y }.distinct().sorted()
        assertEquals(5, rowYs.size)
        assertEquals(0f, rowYs[0], 1e-4f)
        assertEquals(0.16f, rowYs[1], 1e-4f)
        assertEquals(0.37f, rowYs[2], 1e-4f)
        assertEquals(0.58f, rowYs[3], 1e-4f)
        assertEquals(0.79f, rowYs[4], 1e-4f)

        // Verify bottom edge hits 1.0 exactly and no vertical gaps exist.
        val qKey = keys.first { it.id == "q" }
        val aKey = keys.first { it.id == "a" }
        val zKey = keys.first { it.id == "z" }
        val enterKey = keys.first { it.id == "enter" }
        assertEquals(1.0f, enterKey.rect.y + enterKey.rect.h, 1e-4f)
        assertEquals(0.125f, QwertyLayoutComposer.toGlideNormalizedY(qKey.rect.cy, true), 1e-3f)
        assertEquals(0.375f, QwertyLayoutComposer.toGlideNormalizedY(aKey.rect.cy, true), 1e-3f)
        assertEquals(0.625f, QwertyLayoutComposer.toGlideNormalizedY(zKey.rect.cy, true), 1e-3f)
        assertEquals(0.5f, QwertyLayoutComposer.toGlideNormalizedY(0.5f, false), 1e-4f)
    }

    @Test
    fun detectsPasswordInputTypesAndNumberRowVisibilityMode() {
        assertTrue(QwertyLayoutComposer.isPasswordInputType(0x00000081)) // TYPE_CLASS_TEXT | TEXT_VARIATION_PASSWORD
        assertTrue(QwertyLayoutComposer.isPasswordInputType(0x00000091)) // VISIBLE_PASSWORD
        assertTrue(QwertyLayoutComposer.isPasswordInputType(0x000000e1)) // WEB_PASSWORD
        assertTrue(QwertyLayoutComposer.isPasswordInputType(0x00000012)) // TYPE_CLASS_NUMBER | NUMBER_VARIATION_PASSWORD

        assertFalse(QwertyLayoutComposer.isPasswordInputType(0x00000001)) // normal text
        assertFalse(QwertyLayoutComposer.isPasswordInputType(0x00000021)) // email
        assertFalse(QwertyLayoutComposer.isPasswordInputType(0x00000011)) // URI
        assertFalse(QwertyLayoutComposer.isPasswordInputType(0x00000003)) // phone
        assertFalse(QwertyLayoutComposer.isPasswordInputType(0x00000002)) // number

        assertTrue(QwertyLayoutComposer.shouldShowNumberRow(QwertyNumberRowMode.ALWAYS, isPasswordField = false))
        assertFalse(QwertyLayoutComposer.shouldShowNumberRow(QwertyNumberRowMode.HIDDEN, isPasswordField = true))
        assertTrue(QwertyLayoutComposer.shouldShowNumberRow(QwertyNumberRowMode.PASSWORD_ONLY, isPasswordField = true))
        assertFalse(QwertyLayoutComposer.shouldShowNumberRow(QwertyNumberRowMode.PASSWORD_ONLY, isPasswordField = false))
    }

    @Test
    fun shiftStateTransitionsSupportOneShotAndCapsLock() {
        val off = icu.ejapon.torahime.ui.QwertyShiftState.OFF
        val once = icu.ejapon.torahime.ui.QwertyShiftState.SHIFT_ONCE
        val caps = icu.ejapon.torahime.ui.QwertyShiftState.CAPS_LOCK

        assertFalse(off.isUppercaseLetters)
        assertFalse(off.shiftsSymbols)
        assertTrue(once.isUppercaseLetters)
        assertTrue(once.shiftsSymbols)
        assertTrue(caps.isUppercaseLetters)
        assertFalse(caps.shiftsSymbols)

        assertEquals(once, off.onTap())
        assertEquals(off, once.onTap())
        assertEquals(off, caps.onTap())

        assertEquals(caps, off.onLongPress())
        assertEquals(caps, once.onLongPress())
        assertEquals(off, caps.onLongPress())

        assertEquals(off, off.onKeyConsumed())
        assertEquals(off, once.onKeyConsumed())
        assertEquals(caps, caps.onKeyConsumed())
    }
}
