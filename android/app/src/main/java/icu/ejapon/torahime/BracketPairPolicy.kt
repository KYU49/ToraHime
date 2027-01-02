package icu.ejapon.torahime

/**
 * Pure-Kotlin helper identifying empty matched bracket/quote pairs for auto-cursor placement.
 * Keeps the exact same 18 pairs as `crates/torahime-core/src/lib.rs::matching_bracket_pair`.
 */
object BracketPairPolicy {
    private val PAIRS: Map<Char, Char> = mapOf(
        '（' to '）',
        '(' to ')',
        '「' to '」',
        '『' to '』',
        '【' to '】',
        '〈' to '〉',
        '《' to '》',
        '〔' to '〕',
        '〖' to '〗',
        '〚' to '〛',
        '［' to '］',
        '[' to ']',
        '｛' to '｝',
        '{' to '}',
        '＜' to '＞',
        '<' to '>',
        '“' to '”',
        '‘' to '’',
    )

    fun isMatchingPair(open: Char, close: Char): Boolean = PAIRS[open] == close

    fun isEmptyBracketPair(text: String): Boolean =
        text.length == 2 && isMatchingPair(text[0], text[1])

    fun endsWithEmptyBracketPair(text: String): Boolean =
        text.length >= 2 && isMatchingPair(text[text.length - 2], text[text.length - 1])

    fun shouldMoveCursorLeftAfterDirectInsert(inserted: String, prevCharBeforeInsert: Char?): Boolean {
        if (isEmptyBracketPair(inserted)) return true
        if (inserted.length == 1 && prevCharBeforeInsert != null) {
            return isMatchingPair(prevCharBeforeInsert, inserted[0])
        }
        return false
    }

    fun shouldMoveCursorLeftAfterCommit(committed: String, trailingText: String): Boolean {
        return trailingText.isEmpty() && endsWithEmptyBracketPair(committed)
    }
}
