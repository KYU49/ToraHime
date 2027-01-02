package icu.ejapon.torahime.ui

import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyRect
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.model.KeyboardLayoutSpec

enum class QwertySymbolStyle(val wireName: String, val displayLabel: String) {
    JIS("jis", "JIS（日本語 109A・標準）"),
    US("us", "US（英語 ANSI 104）"),
    UK("uk", "UK（英語 ISO 105）"),
    GBOARD("gboard", "スマホ標準（Gboard 風）");

    companion object {
        fun fromWire(value: String?): QwertySymbolStyle =
            entries.firstOrNull { it.wireName == value } ?: JIS
    }
}

enum class QwertyNumberRowMode(val wireName: String, val displayLabel: String) {
    PASSWORD_ONLY("password_only", "パスワードでのみ表示"),
    ALWAYS("always", "常に表示"),
    HIDDEN("hidden", "非表示");

    companion object {
        fun fromWire(value: String?): QwertyNumberRowMode =
            entries.firstOrNull { it.wireName == value } ?: PASSWORD_ONLY
    }
}

enum class QwertyShiftState {
    OFF,
    SHIFT_ONCE,
    CAPS_LOCK;

    val isUppercaseLetters: Boolean get() = this != OFF
    val shiftsSymbols: Boolean get() = this == SHIFT_ONCE

    fun onTap(): QwertyShiftState = when (this) {
        OFF -> SHIFT_ONCE
        SHIFT_ONCE -> OFF
        CAPS_LOCK -> OFF
    }

    fun onLongPress(): QwertyShiftState = when (this) {
        OFF, SHIFT_ONCE -> CAPS_LOCK
        CAPS_LOCK -> OFF
    }

    fun onKeyConsumed(): QwertyShiftState = when (this) {
        SHIFT_ONCE -> OFF
        OFF, CAPS_LOCK -> this
    }
}

/**
 * Pure-Kotlin QWERTY key composer (JVM-testable without Robolectric/Android Views).
 * Applies consistent symbol/long-press layouts (JIS/US/UK/Gboard) to both the main keyboard
 * and `?123` symbol screen, and optionally prepends a top number row while rescaling glide Y.
 */
object QwertyLayoutComposer {

    const val NUMBER_ROW_HEIGHT = 0.16f
    const val MAIN_AREA_SCALE = 0.84f

    private const val RH = 0.25f

    private val ROW0_ALPHA = listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p")
    private val ROW1_ALPHA = listOf("a", "s", "d", "f", "g", "h", "j", "k", "l")
    private val ROW2_ALPHA = listOf("z", "x", "c", "v", "b", "n", "m")

    private val JIS_SHIFTED_DIGITS = listOf("!", "\"", "#", "\$", "%", "&", "'", "(", ")", "=")
    private val US_SHIFTED_DIGITS = listOf("!", "@", "#", "\$", "%", "^", "&", "*", "(", ")")
    private val UK_SHIFTED_DIGITS = listOf("!", "\"", "£", "\$", "%", "^", "&", "*", "(", ")")

    private val JIS_ROW1_SYMS = listOf("!", "\"", "#", "\$", "%", "&", "'", "(", ")")
    private val US_ROW1_SYMS = listOf("@", "#", "\$", "%", "^", "&", "*", "(", ")")
    private val UK_ROW1_SYMS = listOf("\"", "£", "\$", "%", "^", "&", "*", "(", ")")
    private val GBOARD_ROW1_SYMS = listOf("@", "#", "¥", "_", "&", "ー", "+", "（", "）")

    private val JIS_ROW2_NORMAL = listOf("-", "@", "[", "]", ";", ":", "/")
    private val JIS_ROW2_SHIFTED = listOf("=", "`", "{", "}", "+", "*", "?")

    private val US_ROW2_NORMAL = listOf("!", "-", "=", "[", "]", ";", "'")
    private val US_ROW2_SHIFTED = listOf("`", "_", "+", "{", "}", ":", "\"")

    private val UK_ROW2_NORMAL = listOf("!", "-", "=", "[", "]", ";", "'")
    private val UK_ROW2_SHIFTED = listOf("#", "_", "+", "{", "}", ":", "@")

    private val GBOARD_ROW2_NORMAL = listOf("*", "「", "」", "：", "；", "！", "？")

    private val NUM_ROW_10_DIGITS = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")
    private val JIS_NUM_ROW_10_SHIFTED: List<String?> = listOf("!", "\"", "#", "\$", "%", "&", "'", "(", ")", null)
    private val US_NUM_ROW_10_SHIFTED: List<String?> = listOf("!", "@", "#", "\$", "%", "^", "&", "*", "(", ")")
    private val UK_NUM_ROW_10_SHIFTED: List<String?> = listOf("!", "\"", "£", "\$", "%", "^", "&", "*", "(", ")")

    private val JIS_NUM_ROW_13: List<Pair<String, String?>> = listOf(
        "1" to "!",
        "2" to "\"",
        "3" to "#",
        "4" to "\$",
        "5" to "%",
        "6" to "&",
        "7" to "'",
        "8" to "(",
        "9" to ")",
        "0" to null,
        "-" to "=",
        "^" to "~",
        "¥" to "|"
    )

    private val US_NUM_ROW_13: List<Pair<String, String?>> = listOf(
        "`" to "~",
        "1" to "!",
        "2" to "@",
        "3" to "#",
        "4" to "\$",
        "5" to "%",
        "6" to "^",
        "7" to "&",
        "8" to "*",
        "9" to "(",
        "0" to ")",
        "-" to "_",
        "=" to "+"
    )

    private val UK_SYM_ROW0: List<Pair<String, String?>> = listOf(
        "`" to "¬",
        "1" to "!",
        "2" to "\"",
        "3" to "£",
        "4" to "\$",
        "5" to "%",
        "6" to "^",
        "7" to "&",
        "8" to "*",
        "9" to "(",
        "0" to ")",
        "-" to "_",
        "=" to "+"
    )

    private val US_SYM_ROW1: List<Pair<String, String?>> = listOf(
        "「" to "『",
        "」" to "』",
        "（" to "【",
        "）" to "】",
        "ー" to "〜",
        "[" to "{",
        "]" to "}",
        "\\" to "|",
        ";" to ":",
        "'" to "\""
    )

    private val US_SYM_ROW2: List<Pair<String, String?>> = listOf(
        "・" to "…",
        "！" to "‼",
        "？" to "※",
        "¥" to "€",
        "," to "<",
        "." to ">",
        "/" to "?"
    )

    private val UK_SYM_ROW1: List<Pair<String, String?>> = listOf(
        "「" to "『",
        "」" to "』",
        "（" to "【",
        "）" to "】",
        "ー" to "〜",
        "[" to "{",
        "]" to "}",
        ";" to ":",
        "'" to "@",
        "#" to "~"
    )

    private val UK_SYM_ROW2: List<Pair<String, String?>> = listOf(
        "・" to "…",
        "！" to "‼",
        "？" to "※",
        "\\" to "|",
        "," to "<",
        "." to ">",
        "/" to "?"
    )

    private val GBOARD_SYM_ROW0: List<Pair<String, String?>> = listOf(
        "1" to "~",
        "2" to "`",
        "3" to "|",
        "4" to "<",
        "5" to ">",
        "6" to "¥",
        "7" to "€",
        "8" to "£",
        "9" to "¢",
        "0" to "°"
    )

    private val GBOARD_SYM_ROW1: List<Pair<String, String?>> = listOf(
        "@" to "\$",
        "#" to "^",
        "¥" to "=",
        "_" to "{",
        "&" to "}",
        "-" to "\\",
        "+" to "[",
        "(" to "]",
        ")" to "「",
        "/" to "」"
    )

    private val GBOARD_SYM_ROW2: List<Pair<String, String?>> = listOf(
        "*" to "%",
        "\"" to "©",
        "'" to "®",
        ":" to "™",
        ";" to ",",
        "!" to ".",
        "?" to "ー"
    )

    /**
     * Matches Android `InputType` password variations using raw constants so unit tests run on JVM:
     * - `TYPE_CLASS_TEXT` (0x1) with `PASSWORD` (0x80), `VISIBLE_PASSWORD` (0x90), `WEB_PASSWORD` (0xe0)
     * - `TYPE_CLASS_NUMBER` (0x2) with `NUMBER_VARIATION_PASSWORD` (0x10)
     */
    fun isPasswordInputType(inputType: Int): Boolean {
        val cls = inputType and 0x0000000f
        val variation = inputType and 0x00000ff0
        return (cls == 0x00000001 && (variation == 0x00000080 || variation == 0x00000090 || variation == 0x000000e0)) ||
            (cls == 0x00000002 && variation == 0x00000010)
    }

    fun shouldShowNumberRow(mode: QwertyNumberRowMode, isPasswordField: Boolean): Boolean = when (mode) {
        QwertyNumberRowMode.ALWAYS -> true
        QwertyNumberRowMode.HIDDEN -> false
        QwertyNumberRowMode.PASSWORD_ONLY -> isPasswordField
    }

    fun toGlideNormalizedY(y: Float, showNumberRow: Boolean): Float =
        if (!showNumberRow) y.coerceIn(0f, 1f)
        else ((y - NUMBER_ROW_HEIGHT) / MAIN_AREA_SCALE).coerceIn(0f, 1f)

    fun symbolPageKeys(style: QwertySymbolStyle, shifted: Boolean): List<KeySpec> = when (style) {
        QwertySymbolStyle.JIS -> JisSymbolLayout.keys(shifted)
        QwertySymbolStyle.US -> buildSymbolPage(
            prefix = "us",
            row0 = US_NUM_ROW_13,
            row1 = US_SYM_ROW1,
            row2 = US_SYM_ROW2,
            shiftLabel = "⇧",
            isShifted = shifted
        )
        QwertySymbolStyle.UK -> buildSymbolPage(
            prefix = "uk",
            row0 = UK_SYM_ROW0,
            row1 = UK_SYM_ROW1,
            row2 = UK_SYM_ROW2,
            shiftLabel = "⇧",
            isShifted = shifted
        )
        QwertySymbolStyle.GBOARD -> buildSymbolPage(
            prefix = "gb",
            row0 = GBOARD_SYM_ROW0,
            row1 = GBOARD_SYM_ROW1,
            row2 = GBOARD_SYM_ROW2,
            shiftLabel = if (shifted) "123" else "=\\<",
            isShifted = shifted
        )
    }

    fun composeMainKeys(
        base: KeyboardLayoutSpec,
        style: QwertySymbolStyle,
        shiftActive: Boolean,
        showNumberRow: Boolean,
        preserveCustomLongPress: Boolean
    ): List<KeySpec> {
        val isPcFull = base.id == "pc_jis_qwerty" || base.id == "pc_us_qwerty"
        val transformed = base.keys.map { k ->
            transformMainKey(
                k = k,
                style = style,
                shiftActive = shiftActive,
                showNumberRow = showNumberRow,
                isPcFull = isPcFull,
                preserveCustomLongPress = preserveCustomLongPress
            )
        }
        if (!showNumberRow) {
            return transformed
        }
        val out = ArrayList<KeySpec>(transformed.size + 13)
        out.addAll(buildNumberRow(base.id, style, shiftActive))
        for (k in transformed) {
            out.add(
                k.copy(
                    rect = KeyRect(
                        x = k.rect.x,
                        y = NUMBER_ROW_HEIGHT + k.rect.y * MAIN_AREA_SCALE,
                        w = k.rect.w,
                        h = k.rect.h * MAIN_AREA_SCALE
                    )
                )
            )
        }
        return out
    }

    private fun shiftedDigitsFor(style: QwertySymbolStyle): List<String> = when (style) {
        QwertySymbolStyle.JIS -> JIS_SHIFTED_DIGITS
        QwertySymbolStyle.US, QwertySymbolStyle.GBOARD -> US_SHIFTED_DIGITS
        QwertySymbolStyle.UK -> UK_SHIFTED_DIGITS
    }

    private fun transformMainKey(
        k: KeySpec,
        style: QwertySymbolStyle,
        shiftActive: Boolean,
        showNumberRow: Boolean,
        isPcFull: Boolean,
        preserveCustomLongPress: Boolean
    ): KeySpec {
        if (isPcFull) {
            if (k.tap.type == "romaji") {
                val r0Idx = ROW0_ALPHA.indexOf(k.id)
                if (r0Idx >= 0) {
                    if (showNumberRow) {
                        return k.copy(subLabel = null, longPress = null)
                    }
                    if (shiftActive) {
                        val sym = shiftedDigitsFor(style)[r0Idx]
                        return k.copy(subLabel = sym, longPress = KeyAction("text", sym))
                    }
                }
                return k
            }
            if (k.role == KeyRole.CHARACTER &&
                k.tap.type == "text" &&
                k.id != "comma" &&
                k.id != "period" &&
                !k.subLabel.isNullOrEmpty() &&
                shiftActive
            ) {
                val baseSym = k.tap.value ?: k.label
                val shiftedSym = k.subLabel
                return k.copy(
                    label = shiftedSym,
                    subLabel = baseSym,
                    tap = KeyAction("text", shiftedSym),
                    longPress = KeyAction("text", baseSym)
                )
            }
            return k
        }

        if (preserveCustomLongPress || k.tap.type != "romaji") {
            return k
        }

        val r0Idx = ROW0_ALPHA.indexOf(k.id)
        if (r0Idx >= 0) {
            if (showNumberRow) {
                return k.copy(subLabel = null, longPress = null)
            }
            val sym = if (shiftActive) shiftedDigitsFor(style)[r0Idx] else NUM_ROW_10_DIGITS[r0Idx]
            return k.copy(subLabel = sym, longPress = KeyAction("text", sym))
        }

        val r1Idx = ROW1_ALPHA.indexOf(k.id)
        if (r1Idx >= 0) {
            val sym = when (style) {
                QwertySymbolStyle.JIS -> JIS_ROW1_SYMS[r1Idx]
                QwertySymbolStyle.US -> US_ROW1_SYMS[r1Idx]
                QwertySymbolStyle.UK -> UK_ROW1_SYMS[r1Idx]
                QwertySymbolStyle.GBOARD -> GBOARD_ROW1_SYMS[r1Idx]
            }
            return k.copy(subLabel = sym, longPress = KeyAction("text", sym))
        }

        val r2Idx = ROW2_ALPHA.indexOf(k.id)
        if (r2Idx >= 0) {
            val sym = when (style) {
                QwertySymbolStyle.JIS -> if (shiftActive) JIS_ROW2_SHIFTED[r2Idx] else JIS_ROW2_NORMAL[r2Idx]
                QwertySymbolStyle.US -> if (shiftActive) US_ROW2_SHIFTED[r2Idx] else US_ROW2_NORMAL[r2Idx]
                QwertySymbolStyle.UK -> if (shiftActive) UK_ROW2_SHIFTED[r2Idx] else UK_ROW2_NORMAL[r2Idx]
                QwertySymbolStyle.GBOARD -> GBOARD_ROW2_NORMAL[r2Idx]
            }
            return k.copy(subLabel = sym, longPress = KeyAction("text", sym))
        }

        return k
    }

    private fun buildNumberRow(baseId: String, style: QwertySymbolStyle, shiftActive: Boolean): List<KeySpec> {
        val pairs: List<Pair<String, String?>> = when {
            baseId == "pc_jis_qwerty" && style == QwertySymbolStyle.JIS -> JIS_NUM_ROW_13
            baseId == "pc_us_qwerty" && style == QwertySymbolStyle.US -> US_NUM_ROW_13
            else -> {
                val shifted = when (style) {
                    QwertySymbolStyle.JIS -> JIS_NUM_ROW_10_SHIFTED
                    QwertySymbolStyle.US, QwertySymbolStyle.GBOARD -> US_NUM_ROW_10_SHIFTED
                    QwertySymbolStyle.UK -> UK_NUM_ROW_10_SHIFTED
                }
                NUM_ROW_10_DIGITS.indices.map { i -> NUM_ROW_10_DIGITS[i] to shifted[i] }
            }
        }
        val w = 1f / pairs.size.toFloat()
        return pairs.mapIndexed { i, (normal, shifted) ->
            buildPairKey(
                id = "num_row_$i",
                rect = KeyRect(i * w, 0f, w, NUMBER_ROW_HEIGHT),
                normal = normal,
                shifted = shifted,
                isShifted = shiftActive,
                actionType = "text"
            )
        }
    }

    private fun buildPairKey(
        id: String,
        rect: KeyRect,
        normal: String,
        shifted: String?,
        isShifted: Boolean,
        actionType: String
    ): KeySpec {
        val label: String
        val subLabel: String?
        val tapVal: String
        val lpVal: String?
        if (!isShifted) {
            label = normal
            subLabel = shifted
            tapVal = normal
            lpVal = shifted
        } else {
            label = shifted ?: normal
            subLabel = if (shifted != null) normal else null
            tapVal = shifted ?: normal
            lpVal = if (shifted != null) normal else null
        }
        return KeySpec(
            id = id,
            label = label,
            subLabel = subLabel,
            rect = rect,
            role = KeyRole.CHARACTER,
            tap = KeyAction(actionType, tapVal),
            longPress = lpVal?.let { KeyAction(actionType, it) },
            flick = null
        )
    }

    private fun buildSymbolPage(
        prefix: String,
        row0: List<Pair<String, String?>>,
        row1: List<Pair<String, String?>>,
        row2: List<Pair<String, String?>>,
        shiftLabel: String,
        isShifted: Boolean
    ): List<KeySpec> {
        val out = ArrayList<KeySpec>(row0.size + row1.size + row2.size + 8)
        val suffix = if (isShifted) "s" else "n"

        val w0 = 1f / row0.size.toFloat()
        for ((i, pair) in row0.withIndex()) {
            out.add(
                buildPairKey(
                    id = "${prefix}_${suffix}_r0_$i",
                    rect = KeyRect(i * w0, 0f, w0, RH),
                    normal = pair.first,
                    shifted = pair.second,
                    isShifted = isShifted,
                    actionType = "symbol_text"
                )
            )
        }

        val w1 = 1f / row1.size.toFloat()
        for ((i, pair) in row1.withIndex()) {
            out.add(
                buildPairKey(
                    id = "${prefix}_${suffix}_r1_$i",
                    rect = KeyRect(i * w1, RH, w1, RH),
                    normal = pair.first,
                    shifted = pair.second,
                    isShifted = isShifted,
                    actionType = "symbol_text"
                )
            )
        }

        out.add(
            KeySpec(
                id = "sym_shift",
                label = shiftLabel,
                subLabel = null,
                rect = KeyRect(0f, RH * 2f, 0.15f, RH),
                role = KeyRole.FUNCTION,
                tap = KeyAction("sym_shift"),
                longPress = null,
                flick = null
            )
        )
        val w2 = 0.70f / row2.size.toFloat()
        for ((i, pair) in row2.withIndex()) {
            out.add(
                buildPairKey(
                    id = "${prefix}_${suffix}_r2_$i",
                    rect = KeyRect(0.15f + i * w2, RH * 2f, w2, RH),
                    normal = pair.first,
                    shifted = pair.second,
                    isShifted = isShifted,
                    actionType = "symbol_text"
                )
            )
        }
        out.add(
            KeySpec(
                id = "sym_backspace",
                label = "⌫",
                subLabel = null,
                rect = KeyRect(0.85f, RH * 2f, 0.15f, RH),
                role = KeyRole.FUNCTION,
                tap = KeyAction("backspace"),
                longPress = KeyAction("custom_command", "delete_word"),
                flick = null
            )
        )

        // Row 3 identical to JisSymbolLayout.
        out.add(
            KeySpec(
                id = "sym_back",
                label = "あ/ABC",
                subLabel = null,
                rect = KeyRect(0f, RH * 3f, 0.20f, RH),
                role = KeyRole.FUNCTION,
                tap = KeyAction("sym_back"),
                longPress = KeyAction("custom_command", "switch_12key"),
                flick = null
            )
        )
        out.add(
            KeySpec(
                id = "sym_list",
                label = "一覧",
                subLabel = null,
                rect = KeyRect(0.20f, RH * 3f, 0.12f, RH),
                role = KeyRole.SYMBOLS,
                tap = KeyAction("open_symbols_panel"),
                longPress = KeyAction("open_emoji"),
                flick = null
            )
        )
        out.add(
            KeySpec(
                id = "sym_comma",
                label = "、",
                subLabel = ",",
                rect = KeyRect(0.32f, RH * 3f, 0.10f, RH),
                role = KeyRole.CHARACTER,
                tap = KeyAction("symbol_text", "、"),
                longPress = KeyAction("symbol_text", ","),
                flick = null
            )
        )
        out.add(
            KeySpec(
                id = "sym_space",
                label = "空白",
                subLabel = null,
                rect = KeyRect(0.42f, RH * 3f, 0.28f, RH),
                role = KeyRole.SPACE,
                tap = KeyAction("space"),
                longPress = null,
                flick = null
            )
        )
        out.add(
            KeySpec(
                id = "sym_period",
                label = "。",
                subLabel = ".",
                rect = KeyRect(0.70f, RH * 3f, 0.10f, RH),
                role = KeyRole.CHARACTER,
                tap = KeyAction("symbol_text", "。"),
                longPress = KeyAction("symbol_text", "."),
                flick = null
            )
        )
        out.add(
            KeySpec(
                id = "sym_enter",
                label = "⏎",
                subLabel = null,
                rect = KeyRect(0.80f, RH * 3f, 0.20f, RH),
                role = KeyRole.PRIMARY_ACTION,
                tap = KeyAction("enter"),
                longPress = null,
                flick = null
            )
        )
        return out
    }
}
