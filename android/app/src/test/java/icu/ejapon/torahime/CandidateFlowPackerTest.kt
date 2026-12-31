package icu.ejapon.torahime

import icu.ejapon.torahime.ui.CandidateFlowPacker
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CandidateFlowPackerTest {

    @Test
    fun emptyInputReturnsEmptyRows() {
        assertTrue(CandidateFlowPacker.packRows(IntArray(0), maxWidth = 300, hGap = 6).isEmpty())
    }

    @Test
    fun packsMultiplePillsPerRowAndWrapsCleanly() {
        val widths = intArrayOf(60, 60, 60, 100, 50)
        // Row 0: 60 + 6 + 60 + 6 + 60 = 192 <= 200
        // Row 1: 100 + 6 + 50 = 156 <= 200
        val rows = CandidateFlowPacker.packRows(widths, maxWidth = 200, hGap = 6)
        assertEquals(listOf(0..2, 3..4), rows)
    }

    @Test
    fun oversizedSinglePillGetsItsOwnRow() {
        val widths = intArrayOf(50, 260, 50)
        val rows = CandidateFlowPacker.packRows(widths, maxWidth = 200, hGap = 6)
        assertEquals(listOf(0..0, 1..1, 2..2), rows)
    }
}
