package icu.ejapon.torahime

import icu.ejapon.torahime.settings.DistortionProfileStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DistortionProfileStoreTest {

    @Test
    fun migratesLegacyAndSupportsNamedCrud() {
        var rawStore: String? = null
        var legacyJson: String? = "{\"per_key\":{\"a\":{\"rotation_rad\":0.1}}}"
        val store = DistortionProfileStore(
            readJson = { rawStore },
            writeJson = { rawStore = it },
            readLegacyDistortion = { legacyJson },
            writeLegacyDistortion = { legacyJson = it }
        )

        val initial = store.listProfiles()
        assertEquals(1, initial.size)
        assertEquals("標準", initial[0].name)
        assertEquals("{\"per_key\":{\"a\":{\"rotation_rad\":0.1}}}", initial[0].distortionJson)
        // Cannot delete last remaining profile.
        assertFalse(store.deleteProfile(initial[0].id))

        val oneHand = store.createProfile("片手右手", "")
        assertEquals(2, store.listProfiles().size)
        assertEquals(oneHand.id, store.getActiveProfile().id)

        store.updateActiveDistortionJson("{\"per_key\":{\"ka\":{\"rotation_rad\":0.2}}}")
        assertEquals("{\"per_key\":{\"ka\":{\"rotation_rad\":0.2}}}", store.getActiveProfile().distortionJson)
        assertEquals("{\"per_key\":{\"ka\":{\"rotation_rad\":0.2}}}", legacyJson)

        // Original profile remains untouched.
        val defAfter = store.listProfiles().first { it.id == initial[0].id }
        assertEquals("{\"per_key\":{\"a\":{\"rotation_rad\":0.1}}}", defAfter.distortionJson)

        assertTrue(store.renameProfile(oneHand.id, "寝転び"))
        assertEquals("寝転び", store.getActiveProfile().name)

        store.setActiveProfile(initial[0].id)
        assertEquals("標準", store.getActiveProfile().name)

        assertTrue(store.deleteProfile(oneHand.id))
        assertEquals(1, store.listProfiles().size)
    }
}
