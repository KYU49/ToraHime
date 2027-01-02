package icu.ejapon.torahime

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
}
