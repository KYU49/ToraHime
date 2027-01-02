package icu.ejapon.torahime

import icu.ejapon.torahime.ui.WidthBadgeClassifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class WidthBadgeClassifierTest {

    @Test
    fun classifiesAmbiguousHalfAndFullWidth() {
        assertEquals("半", WidthBadgeClassifier.classify("("))
        assertEquals("半", WidthBadgeClassifier.classify(")"))
        assertEquals("半", WidthBadgeClassifier.classify("()"))
        assertEquals("全", WidthBadgeClassifier.classify("（"))
        assertEquals("全", WidthBadgeClassifier.classify("）"))
        assertEquals("全", WidthBadgeClassifier.classify("（）"))
        assertEquals("半", WidthBadgeClassifier.classify("!"))
        assertEquals("全", WidthBadgeClassifier.classify("！"))
        assertEquals("半", WidthBadgeClassifier.classify("?"))
        assertEquals("全", WidthBadgeClassifier.classify("？"))
        assertEquals("半", WidthBadgeClassifier.classify("123"))
        assertEquals("全", WidthBadgeClassifier.classify("１２３"))
        assertEquals("半", WidthBadgeClassifier.classify(" "))
        assertEquals("全", WidthBadgeClassifier.classify("　"))
    }

    @Test
    fun ignoresProlongedSoundMarkAndNormalText() {
        assertNull(WidthBadgeClassifier.classify("ー"))
        assertNull(WidthBadgeClassifier.classify("あ"))
        assertNull(WidthBadgeClassifier.classify("今日"))
        assertNull(WidthBadgeClassifier.classify("「」"))
        assertNull(WidthBadgeClassifier.classify(""))
        assertNull(WidthBadgeClassifier.classify("(）"))
    }
}
