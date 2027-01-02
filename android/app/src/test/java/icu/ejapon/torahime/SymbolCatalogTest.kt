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
}

