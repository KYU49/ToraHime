package icu.ejapon.torahime.settings

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

data class NamedDistortionProfile(
    val id: String,
    var name: String,
    var distortionJson: String,
    var updatedAtMs: Long = System.currentTimeMillis()
)

/**
 * Pure Kotlin store logic for multiple named 12-key distortion profiles (JVM-testable).
 * Keeps each profile's baseline calibration (`per_key`) separate from online adaptation (`adaptive_delta`).
 */
class DistortionProfileStore(
    private val readJson: () -> String?,
    private val writeJson: (String) -> Unit,
    private val readLegacyDistortion: () -> String? = { null },
    private val writeLegacyDistortion: (String?) -> Unit = {}
) {
    constructor(prefs: PrefsStore) : this(
        readJson = { prefs.distortionProfilesJson },
        writeJson = { prefs.distortionProfilesJson = it },
        readLegacyDistortion = { prefs.distortionJson },
        writeLegacyDistortion = { prefs.distortionJson = it }
    )

    private data class State(var activeId: String, val profiles: MutableList<NamedDistortionProfile>)

    private fun loadState(): State {
        val raw = readJson()
        if (!raw.isNullOrBlank()) {
            val parsed = runCatching {
                val obj = JSONObject(raw)
                val arr = obj.optJSONArray("profiles") ?: JSONArray()
                val list = MutableList(0) { NamedDistortionProfile("", "", "") }
                for (i in 0 until arr.length()) {
                    val p = arr.getJSONObject(i)
                    val id = p.optString("id").ifEmpty { UUID.randomUUID().toString() }
                    val name = p.optString("name").ifEmpty { "プロファイル" }
                    val dj = p.optString("distortion_json")
                    val ts = p.optLong("updated_at_ms", System.currentTimeMillis())
                    list.add(NamedDistortionProfile(id, name, dj, ts))
                }
                if (list.isEmpty()) {
                    null
                } else {
                    val active = obj.optString("active_id").takeIf { aid -> list.any { it.id == aid } }
                        ?: list.first().id
                    State(active, list)
                }
            }.getOrNull()
            if (parsed != null) return parsed
        }
        val legacy = readLegacyDistortion().orEmpty()
        val defId = "default"
        val st = State(
            activeId = defId,
            profiles = mutableListOf(NamedDistortionProfile(defId, "標準", legacy))
        )
        saveState(st)
        return st
    }

    private fun saveState(st: State) {
        val arr = JSONArray()
        for (p in st.profiles) {
            arr.put(
                JSONObject().apply {
                    put("id", p.id)
                    put("name", p.name)
                    put("distortion_json", p.distortionJson)
                    put("updated_at_ms", p.updatedAtMs)
                }
            )
        }
        val root = JSONObject().apply {
            put("active_id", st.activeId)
            put("profiles", arr)
        }
        writeJson(root.toString())
        val active = st.profiles.firstOrNull { it.id == st.activeId }
        if (active != null && active.distortionJson.isNotEmpty()) {
            writeLegacyDistortion(active.distortionJson)
        } else if (active != null) {
            writeLegacyDistortion(null)
        }
    }

    fun listProfiles(): List<NamedDistortionProfile> = loadState().profiles.map { it.copy() }

    fun getActiveProfile(): NamedDistortionProfile {
        val st = loadState()
        return (st.profiles.firstOrNull { it.id == st.activeId } ?: st.profiles.first()).copy()
    }

    fun setActiveProfile(id: String): NamedDistortionProfile {
        val st = loadState()
        val target = st.profiles.firstOrNull { it.id == id } ?: st.profiles.first()
        st.activeId = target.id
        saveState(st)
        return target.copy()
    }

    fun createProfile(name: String, initialJson: String = ""): NamedDistortionProfile {
        val st = loadState()
        val cleanName = name.trim().ifEmpty { "パターン${st.profiles.size + 1}" }
        val p = NamedDistortionProfile(UUID.randomUUID().toString(), cleanName, initialJson)
        st.profiles.add(p)
        st.activeId = p.id
        saveState(st)
        return p.copy()
    }

    fun renameProfile(id: String, newName: String): Boolean {
        val clean = newName.trim()
        if (clean.isEmpty()) return false
        val st = loadState()
        val p = st.profiles.firstOrNull { it.id == id } ?: return false
        p.name = clean
        p.updatedAtMs = System.currentTimeMillis()
        saveState(st)
        return true
    }

    fun updateActiveDistortionJson(distortionJson: String) {
        val st = loadState()
        val p = st.profiles.firstOrNull { it.id == st.activeId } ?: return
        p.distortionJson = distortionJson
        p.updatedAtMs = System.currentTimeMillis()
        saveState(st)
    }

    fun deleteProfile(id: String): Boolean {
        val st = loadState()
        if (st.profiles.size <= 1) return false
        val removed = st.profiles.removeAll { it.id == id }
        if (!removed) return false
        if (st.activeId == id) {
            st.activeId = st.profiles.first().id
        }
        saveState(st)
        return true
    }
}
