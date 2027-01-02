package icu.ejapon.torahime

import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.ui.JisSymbolLayout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class JisSymbolLayoutTest {

    @Test
    fun row0MatchesExactJis109aNumberRow() {
        val uRow0 = JisSymbolLayout.unshiftedKeys.filter { abs(it.rect.y - 0f) < 1e-4f }
        val sRow0 = JisSymbolLayout.shiftedKeys.filter { abs(it.rect.y - 0f) < 1e-4f }

        assertEquals(13, uRow0.size)
        assertEquals(13, sRow0.size)
        assertEquals(
            listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-", "^", "¥"),
            uRow0.map { it.label }
        )
        assertEquals(
            listOf("!", "\"", "#", "$", "%", "&", "'", "(", ")", null, "=", "~", "|"),
            uRow0.map { it.subLabel }
        )
        assertEquals(
            listOf("!", "\"", "#", "$", "%", "&", "'", "(", ")", "0", "=", "~", "|"),
            sRow0.map { it.label }
        )
        assertNull(uRow0[9].subLabel)
        assertNull(sRow0[9].subLabel)
        assertNull(sRow0[9].longPress)
        assertEquals("symbol_text", uRow0[0].tap.type)
        assertEquals("1", uRow0[0].tap.value)
        assertEquals("!", uRow0[0].longPress?.value)
        assertEquals("!", sRow0[0].tap.value)
        assertEquals("1", sRow0[0].longPress?.value)
    }

    @Test
    fun row1AndRow2MatchJisSymbolPositions() {
        val uRow1 = JisSymbolLayout.unshiftedKeys.filter { abs(it.rect.y - 0.25f) < 1e-4f }
        val sRow1 = JisSymbolLayout.shiftedKeys.filter { abs(it.rect.y - 0.25f) < 1e-4f }
        assertEquals(listOf("@", "[", ";", ":", "]"), uRow1.takeLast(5).map { it.label })
        assertEquals(listOf("`", "{", "+", "*", "}"), sRow1.takeLast(5).map { it.label })
        assertEquals(listOf("`", "{", "+", "*", "}"), uRow1.takeLast(5).map { it.subLabel })

        val uRow2Chars = JisSymbolLayout.unshiftedKeys
            .filter { abs(it.rect.y - 0.50f) < 1e-4f && it.role == KeyRole.CHARACTER }
        val sRow2Chars = JisSymbolLayout.shiftedKeys
            .filter { abs(it.rect.y - 0.50f) < 1e-4f && it.role == KeyRole.CHARACTER }
        assertEquals(listOf(",", ".", "/", "\\"), uRow2Chars.takeLast(4).map { it.label })
        assertEquals(listOf("<", ">", "?", "_"), sRow2Chars.takeLast(4).map { it.label })
        assertEquals(listOf("<", ">", "?", "_"), uRow2Chars.takeLast(4).map { it.subLabel })
    }

    @Test
    fun coversAllAsciiSymbolsYenAndDigits() {
        val allValues = (JisSymbolLayout.unshiftedKeys + JisSymbolLayout.shiftedKeys)
            .filter { it.tap.type == "symbol_text" }
            .mapNotNull { it.tap.value }
            .toSet()

        val asciiPunct = "!\"#\$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        for (ch in asciiPunct) {
            val hex = ch.code.toString(16).uppercase().padStart(4, '0')
            assertTrue("missing ASCII symbol '$ch' (U+$hex)", allValues.contains(ch.toString()))
        }
        for (ch in '0'..'9') {
            assertTrue("missing digit '$ch'", allValues.contains(ch.toString()))
        }
        assertTrue("missing yen sign", allValues.contains("¥"))
    }

    @Test
    fun rowsCoverFullWidthWithoutOverlap() {
        for (list in listOf(JisSymbolLayout.unshiftedKeys, JisSymbolLayout.shiftedKeys)) {
            for (rowIdx in 0..3) {
                val y = rowIdx * 0.25f
                val rowKeys = list
                    .filter { abs(it.rect.y - y) < 1e-4f }
                    .sortedBy { it.rect.x }
                assertTrue("row $rowIdx empty", rowKeys.isNotEmpty())
                assertEquals("row $rowIdx start", 0f, rowKeys.first().rect.x, 1e-4f)
                var cursor = 0f
                for (k in rowKeys) {
                    assertEquals("row $rowIdx gap/overlap at ${k.id}", cursor, k.rect.x, 1e-4f)
                    cursor += k.rect.w
                }
                assertEquals("row $rowIdx end", 1f, cursor, 1e-4f)
            }
        }
    }
}
