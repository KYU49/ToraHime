package icu.ejapon.torahime.ui

/**
 * Classifies ambiguous half-width / full-width candidates for compact top-right `半` / `全` badges.
 * Strictly returns `null` for Japanese kana, kanji, unambiguous brackets (`「」`, `『』`, `【】`),
 * Japanese punctuation (`。`, `、`), and the prolonged sound mark `ー` (U+30FC).
 */
object WidthBadgeClassifier {

    private val AMBIGUOUS_HALF_CHARS: Set<Char> = buildSet {
        addAll("()[]{}<>!?.,:;/'\"`~@#\$%^&*+-=_|\\".toList())
        addAll('0'..'9')
        addAll('A'..'Z')
        addAll('a'..'z')
        add(' ')
    }

    private val AMBIGUOUS_FULL_CHARS: Set<Char> = buildSet {
        addAll("（）［］｛｝＜＞！？．，：；／’”｀～〜＠＃＄％＆＊＋－−＝＿｜＼".toList())
        addAll('０'..'９')
        addAll('Ａ'..'Ｚ')
        addAll('ａ'..'ｚ')
        add('\u3000')
    }

    fun classify(text: String): String? {
        if (text.isEmpty()) return null
        if (text.length > 4) return null
        var hasHalf = false
        var hasFull = false
        for (ch in text) {
            if (ch == 'ー') return null // Never classify prolonged sound mark U+30FC.
            when (ch) {
                in AMBIGUOUS_HALF_CHARS -> hasHalf = true
                in AMBIGUOUS_FULL_CHARS -> hasFull = true
                else -> return null
            }
        }
        return when {
            hasHalf && !hasFull -> "半"
            hasFull && !hasHalf -> "全"
            else -> null
        }
    }
}
