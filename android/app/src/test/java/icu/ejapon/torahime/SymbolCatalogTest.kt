package icu.ejapon.torahime

import icu.ejapon.torahime.model.EngineMode
import icu.ejapon.torahime.ui.SymbolCatalog
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SymbolCatalogTest {

    @Test
    fun catalogHasFourHierarchicalNonEmptyCategories() {
        assertEquals(4, SymbolCatalog.categories.size)
        val ids = SymbolCatalog.categories.map { it.id }
        assertEquals(listOf("symbols", "numbers", "kaomoji", "emoji"), ids)
        for (cat in SymbolCatalog.categories) {
            assertTrue("category ${cat.id} should have sub-tabs", cat.subCategories.isNotEmpty())
            for (sub in cat.subCategories) {
                assertTrue("sub-tab ${cat.id}/${sub.id} should have items", sub.items.isNotEmpty())
                for (item in sub.items) {
                    assertFalse("blank item in ${cat.id}/${sub.id}", item.isBlank())
                }
            }
        }
    }

    @Test
    fun kaomojiCatalogContainsAll38CustomTenItems() {
        val kaomoji = SymbolCatalog.categories.first { it.id == "kaomoji" }
        val customTen = kaomoji.subCategories.first()
        assertEquals("custom_ten", customTen.id)
        val expected = listOf(
            "\"φ(･･ )ﾒﾓﾒﾓ",
            "( - -)( _ _)ｳﾝｳﾝ",
            "( ´=ω=)ゞﾔﾚﾔﾚ",
            "( ´Д`)=3",
            "((( ；ﾟДﾟ)))ｶﾞｸｶﾞｸﾌﾞﾙﾌﾞﾙ",
            "(* ´ω`)",
            "(*ﾟ∀ﾟ)",
            "(-_-;)",
            "(-д-｡)ﾉ ⌒ ﾟ ﾎﾟｨｯ",
            "(//▽//)ｷｬｯ",
            "(TдT)",
            "(_･ω･)_ﾊﾞｧﾝ",
            "(`･ω･´)",
            "(´、･ω･)、＿/ｶﾁｬｶﾁｬｴﾝﾀｰ",
            "(´･ω･`)",
            "(º﹃º\u00A0)",
            "(๑╹ω╹๑ )",
            "(∀ﾟ)(ﾟ∀ﾟ)(ﾟ∀)ｸﾙｯｸﾙｰ",
            "(∩ﾟДﾟ)っ))`3ﾟ)・:ﾟ,",
            "(ゝω・)ゞﾃﾍﾍﾟﾛ",
            "(ノ_・。)",
            "(・∀・)",
            "(；∀；)",
            "(￣^￣ゞﾋﾞｼｯ",
            "(￣△￣)",
            "(￣▽￣)",
            "(￣ー￣)ﾆﾔﾘ",
            "(￣＾￣)",
            "º(￣(ｴ)￣)ºｺﾏｯﾀｸﾏｯﾀｰ",
            "ʕ⊙₍-. ͡ .-₎⊙ʔ",
            "Σ(ﾟДﾟ)",
            "ψ((( ﾟДﾟ)))ψﾀｶﾏﾙｯ",
            "⁽˙³˙⁾",
            "くコ:彡",
            "・ω・",
            "ヾ(´･∀･`)ﾉﾜﾁｮｰｲ",
            "ﾍ(ﾟ∀ﾟﾍ)ｱﾋｬ",
            "ﾜｸ(((o(*ﾟ∀ﾟ*)o)))ﾜｸ"
        )
        assertEquals(38, expected.size)
        assertEquals(expected, customTen.items)
    }

    @Test
    fun engineModeDefaultsToTorahimeEngineOnly() {
        assertEquals(EngineMode.TORAHIME_ENGINE_ONLY, EngineMode.entries.first())
        assertEquals(EngineMode.TORAHIME_ENGINE_ONLY, EngineMode.fromWire("unknown"))
        assertEquals(EngineMode.TORAHIME_ENGINE_ONLY, EngineMode.fromWire("torahime_engine_only"))
    }

    @Test
    fun numpadRemovesFullWidthBottomRowAndSupportsUserKaomojiAndTabResolution() {
        val numbers = SymbolCatalog.categories.first { it.id == "numbers" }
        val numpad = numbers.subCategories.first { it.id == "numpad" }
        assertEquals(20, numpad.items.size)
        for (fw in listOf("１", "２", "３", "０")) {
            assertFalse("unexpected full-width digit $fw in numpad", numpad.items.contains(fw))
        }

        // Empty user kaomoji keeps catalog unchanged.
        assertEquals(SymbolCatalog.categories, SymbolCatalog.resolveCategories(emptyList()))

        // Non-empty user kaomoji prepends user_kaomoji sub-tab while preserving all 38 custom_ten items.
        val resolved = SymbolCatalog.resolveCategories(listOf(" ( ˘ω˘ ) ", "(・∀・)", "( ˘ω˘ )", ""))
        val kaomoji = resolved.first { it.id == "kaomoji" }
        assertEquals(SymbolCatalog.USER_KAOMOJI_SUB_ID, kaomoji.subCategories[0].id)
        assertEquals("ユーザー辞書", kaomoji.subCategories[0].label)
        assertEquals(listOf("( ˘ω˘ )", "(・∀・)"), kaomoji.subCategories[0].items)
        assertEquals("custom_ten", kaomoji.subCategories[1].id)
        assertEquals(38, kaomoji.subCategories[1].items.size)

        // Tab selection resolves saved IDs and falls back cleanly when removed.
        assertEquals(2 to 0, SymbolCatalog.resolveTabSelection(resolved, "kaomoji", SymbolCatalog.USER_KAOMOJI_SUB_ID))
        assertEquals(2 to 1, SymbolCatalog.resolveTabSelection(resolved, "kaomoji", "custom_ten"))
        assertEquals(2 to 0, SymbolCatalog.resolveTabSelection(SymbolCatalog.categories, "kaomoji", SymbolCatalog.USER_KAOMOJI_SUB_ID))
        assertEquals(0 to 0, SymbolCatalog.resolveTabSelection(resolved, "nonexistent", "missing"))
    }
}

