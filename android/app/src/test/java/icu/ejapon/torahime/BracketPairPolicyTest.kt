package icu.ejapon.torahime

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BracketPairPolicyTest {
    @Test
    fun allEighteenPairsRecognized() {
        val pairs = listOf(
            "（）", "()", "「」", "『』", "【】", "〈〉", "《》", "〔〕", "〖〗",
            "〚〛", "［］", "[]", "｛｝", "{}", "＜＞", "<>", "“”", "‘’",
        )
        for (p in pairs) {
            assertTrue("expected match for $p", BracketPairPolicy.isMatchingPair(p[0], p[1]))
            assertTrue("expected empty pair for $p", BracketPairPolicy.isEmptyBracketPair(p))
            assertTrue("expected endsWith for prefix+$p", BracketPairPolicy.endsWithEmptyBracketPair("例$p"))
            assertTrue(
                "expected direct insert move for $p",
                BracketPairPolicy.shouldMoveCursorLeftAfterDirectInsert(p, null)
            )
            assertTrue(
                "expected consecutive insert move for $p",
                BracketPairPolicy.shouldMoveCursorLeftAfterDirectInsert(p[1].toString(), p[0])
            )
            assertTrue(
                "expected commit move for $p",
                BracketPairPolicy.shouldMoveCursorLeftAfterCommit(p, "")
            )
        }
    }

    @Test
    fun rejectsNonEmptyMismatchedAndTrailingText() {
        assertFalse(BracketPairPolicy.isMatchingPair('(', ']'))
        assertFalse(BracketPairPolicy.isEmptyBracketPair("(a)"))
        assertFalse(BracketPairPolicy.isEmptyBracketPair(""))
        assertFalse(BracketPairPolicy.isEmptyBracketPair("("))
        assertFalse(BracketPairPolicy.endsWithEmptyBracketPair("(abc)"))
        assertFalse(BracketPairPolicy.endsWithEmptyBracketPair(")"))
        assertFalse(BracketPairPolicy.shouldMoveCursorLeftAfterDirectInsert(")", '['))
        assertFalse(BracketPairPolicy.shouldMoveCursorLeftAfterDirectInsert(")", null))
        assertFalse(BracketPairPolicy.shouldMoveCursorLeftAfterDirectInsert("abc", '('))
        assertFalse(BracketPairPolicy.shouldMoveCursorLeftAfterCommit("()", " "))
        assertFalse(BracketPairPolicy.shouldMoveCursorLeftAfterCommit("かっこ", ""))
        assertFalse(BracketPairPolicy.shouldMoveCursorLeftAfterCommit("", ""))
    }
}
