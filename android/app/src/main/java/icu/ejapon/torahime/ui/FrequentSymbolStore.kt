package icu.ejapon.torahime.ui

import icu.ejapon.torahime.settings.PrefsStore
import org.json.JSONArray
import org.json.JSONObject

/**
 * Persists MRU frequent symbols/numbers/kaomoji/emojis per top-level category.
 */
class FrequentSymbolStore(private val prefs: PrefsStore) {

    fun getFrequent(categoryId: String): List<String> {
        val raw = prefs.frequentSymbolsJson ?: return emptyList()
        return runCatching {
            val root = JSONObject(raw)
            val arr = root.optJSONArray(categoryId) ?: return emptyList()
            buildList {
                for (i in 0 until arr.length()) {
                    val s = arr.optString(i)
                    if (s.isNotEmpty()) add(s)
                }
            }
        }.getOrDefault(emptyList())
    }

    fun recordUse(categoryId: String, item: String, incognito: Boolean) {
        if (incognito || item.isEmpty()) return
        val current = getFrequent(categoryId).toMutableList()
        current.remove(item)
        current.add(0, item)
        val trimmed = current.take(MAX_PER_CATEGORY)

        val root = runCatching {
            prefs.frequentSymbolsJson?.let { JSONObject(it) } ?: JSONObject()
        }.getOrElse { JSONObject() }
        root.put(categoryId, JSONArray(trimmed))
        prefs.frequentSymbolsJson = root.toString()
    }

    companion object {
        const val MAX_PER_CATEGORY = 24
    }
}
