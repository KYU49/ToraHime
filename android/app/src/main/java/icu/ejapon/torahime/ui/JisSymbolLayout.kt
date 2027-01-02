package icu.ejapon.torahime.ui

import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyRect
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec

/**
 * Pure-Kotlin PC JIS 109A Japanese keyboard symbol layout for the QWERTY `?123` screen.
 * Supports persistent `⇧` Shift toggling and per-key long-press shifted/unshifted symbol access.
 */
object JisSymbolLayout {

    private const val RH = 0.25f

    private val row0Pairs: List<Pair<String, String?>> = listOf(
        "1" to "!",
        "2" to "\"",
        "3" to "#",
        "4" to "$",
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

    private val row1Pairs: List<Pair<String, String?>> = listOf(
        "「" to "『",
        "」" to "』",
        "（" to "【",
        "）" to "】",
        "ー" to "〜",
        "@" to "`",
        "[" to "{",
        ";" to "+",
        ":" to "*",
        "]" to "}"
    )

    private val row2Pairs: List<Pair<String, String?>> = listOf(
        "・" to "…",
        "！" to "‼",
        "？" to "※",
        "," to "<",
        "." to ">",
        "/" to "?",
        "\\" to "_"
    )

    val unshiftedKeys: List<KeySpec> = buildKeys(isShifted = false)
    val shiftedKeys: List<KeySpec> = buildKeys(isShifted = true)

    fun keys(shifted: Boolean): List<KeySpec> = if (shifted) shiftedKeys else unshiftedKeys

    private fun buildPairKey(
        id: String,
        rect: KeyRect,
        normal: String,
        shifted: String?,
        isShifted: Boolean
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
            tap = KeyAction("symbol_text", tapVal),
            longPress = lpVal?.let { KeyAction("symbol_text", it) },
            flick = null
        )
    }

    private fun buildKeys(isShifted: Boolean): List<KeySpec> {
        val out = ArrayList<KeySpec>(38)
        val suffix = if (isShifted) "s" else "n"

        // Row 0: 13 keys matching exact JIS 109A number row.
        val w0 = 1f / 13f
        for ((i, pair) in row0Pairs.withIndex()) {
            out.add(
                buildPairKey(
                    id = "jis_${suffix}_r0_$i",
                    rect = KeyRect(i * w0, 0f, w0, RH),
                    normal = pair.first,
                    shifted = pair.second,
                    isShifted = isShifted
                )
            )
        }

        // Row 1: Japanese brackets/marks + exact JIS @ [ ; : ]
        for ((i, pair) in row1Pairs.withIndex()) {
            out.add(
                buildPairKey(
                    id = "jis_${suffix}_r1_$i",
                    rect = KeyRect(i * 0.10f, RH, 0.10f, RH),
                    normal = pair.first,
                    shifted = pair.second,
                    isShifted = isShifted
                )
            )
        }

        // Row 2: [⇧ 0.15] + 7 keys (0.10 each, ending with JIS , . / \) + [⌫ 0.15]
        out.add(
            KeySpec(
                id = "sym_shift",
                label = "⇧",
                subLabel = null,
                rect = KeyRect(0f, RH * 2f, 0.15f, RH),
                role = KeyRole.FUNCTION,
                tap = KeyAction("sym_shift"),
                longPress = null,
                flick = null
            )
        )
        for ((i, pair) in row2Pairs.withIndex()) {
            out.add(
                buildPairKey(
                    id = "jis_${suffix}_r2_$i",
                    rect = KeyRect(0.15f + i * 0.10f, RH * 2f, 0.10f, RH),
                    normal = pair.first,
                    shifted = pair.second,
                    isShifted = isShifted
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

        // Row 3: [あ/ABC 0.20] [一覧 0.12] [、 0.10] [空白 0.28] [。 0.10] [⏎ 0.20]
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
