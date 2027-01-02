package icu.ejapon.torahime

import icu.ejapon.torahime.settings.AddonDictAutoUpdateMode
import icu.ejapon.torahime.settings.AddonDictionaryManager
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class AddonDictionaryPolicyTest {

    @Test
    fun shouldAutoCheckHonorsModeNetworkIncognitoAndInterval() {
        val day = 24L * 60L * 60L * 1000L
        val week = 7L * day
        val now = 1_800_000_000_000L

        assertFalse(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_DAILY,
                nowMs = now,
                lastCheckMs = 0L,
                isUnmeteredNetwork = true,
                isIncognito = true
            )
        )
        assertFalse(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.OFF,
                nowMs = now,
                lastCheckMs = 0L,
                isUnmeteredNetwork = true,
                isIncognito = false
            )
        )
        assertFalse(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_DAILY,
                nowMs = now,
                lastCheckMs = 0L,
                isUnmeteredNetwork = false,
                isIncognito = false
            )
        )
        assertTrue(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_DAILY,
                nowMs = now,
                lastCheckMs = 0L,
                isUnmeteredNetwork = true,
                isIncognito = false
            )
        )
        assertFalse(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_DAILY,
                nowMs = now,
                lastCheckMs = now - day + 1000L,
                isUnmeteredNetwork = true,
                isIncognito = false
            )
        )
        assertTrue(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_DAILY,
                nowMs = now,
                lastCheckMs = now - day,
                isUnmeteredNetwork = true,
                isIncognito = false
            )
        )
        assertFalse(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_WEEKLY,
                nowMs = now,
                lastCheckMs = now - day,
                isUnmeteredNetwork = true,
                isIncognito = false
            )
        )
        assertTrue(
            AddonDictionaryManager.shouldAutoCheck(
                mode = AddonDictAutoUpdateMode.WIFI_WEEKLY,
                nowMs = now,
                lastCheckMs = now - week,
                isUnmeteredNetwork = true,
                isIncognito = false
            )
        )
    }

    @Test
    fun catalogIncludesJawikiAndMobileModelsWithoutRemovedTerm() {
        val catalog = AddonDictionaryManager.BUILT_IN_CATALOG
        val jawiki = catalog.firstOrNull { it.id == "jawiki-latest" }
        assertTrue("jawiki-latest missing from catalog", jawiki != null)
        assertTrue(jawiki!!.url.endsWith("/SKK-JISYO.jawiki"))
        assertTrue(jawiki.autoUpdateTag.isNotBlank())

        for (spec in catalog) {
            assertFalse("unexpected term in ${spec.id} title", spec.title.contains("ポケモン"))
            assertFalse("unexpected term in ${spec.id} desc", spec.description.contains("ポケモン"))
        }

        val srcRoot = File("src/main/java/icu/ejapon/torahime/settings")
        for (name in listOf("SettingsActivity.kt", "AddonDictionaryActivity.kt", "AddonDictionaryManager.kt")) {
            val content = File(srcRoot, name).readText()
            assertFalse("unexpected term in $name", content.contains("ポケモン"))
        }

        val modelSrc = File(srcRoot, "ModelManager.kt").readText()
        assertTrue(modelSrc.contains("torahime-engine-s8-q4"))
        assertTrue(modelSrc.contains("torahime_engine_s8_q4_k_m.gguf"))
        assertTrue(modelSrc.contains("torahime-engine-t12-q3"))
        assertTrue(modelSrc.contains("torahime_engine_t12_q3_k_m_imatrix.gguf"))
        assertEquals(AddonDictAutoUpdateMode.WIFI_DAILY, AddonDictAutoUpdateMode.fromWire(null))
    }
}
