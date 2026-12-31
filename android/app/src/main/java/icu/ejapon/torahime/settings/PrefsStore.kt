package icu.ejapon.torahime.settings

import android.content.Context
import icu.ejapon.torahime.model.EngineMode

class PrefsStore(private val context: Context) {
    private val prefs = context.getSharedPreferences("torahime_prefs", Context.MODE_PRIVATE)

    var engineMode: EngineMode
        get() = EngineMode.fromWire(prefs.getString(KEY_MODE, EngineMode.HYBRID.wireName) ?: "hybrid")
        set(value) = prefs.edit().putString(KEY_MODE, value.wireName).apply()

    var activeQwertyPreset: String
        get() = prefs.getString(KEY_QWERTY_PRESET, "default_qwerty.json") ?: "default_qwerty.json"
        set(value) = prefs.edit().putString(KEY_QWERTY_PRESET, value).apply()

    var custom12KeyLayoutJson: String?
        get() = prefs.getString(KEY_LAYOUT_12KEY, null)
        set(value) = prefs.edit().putString(KEY_LAYOUT_12KEY, value).apply()

    var customQwertyLayoutJson: String?
        get() = prefs.getString(KEY_LAYOUT_QWERTY, null)
        set(value) = prefs.edit().putString(KEY_LAYOUT_QWERTY, value).apply()

    var distortionJson: String?
        get() = prefs.getString(KEY_DISTORTION, null)
        set(value) = prefs.edit().putString(KEY_DISTORTION, value).apply()

    var showWarpedKeycaps: Boolean
        get() = prefs.getBoolean(KEY_SHOW_WARPED, true)
        set(value) = prefs.edit().putBoolean(KEY_SHOW_WARPED, value).apply()

    var incognitoMode: Boolean
        get() = prefs.getBoolean(KEY_INCOGNITO, false)
        set(value) = prefs.edit().putBoolean(KEY_INCOGNITO, value).apply()

    fun load12KeyLayoutJson(): String {
        custom12KeyLayoutJson?.let { return it }
        return context.assets.open("layouts/default_12key.json").bufferedReader().use { it.readText() }
    }

    fun load12KeyEnLayoutJson(): String {
        return context.assets.open("layouts/default_12key_en.json").bufferedReader().use { it.readText() }
    }

    fun loadQwertyLayoutJson(): String {
        customQwertyLayoutJson?.let { return it }
        val assetName = activeQwertyPreset
        return runCatching {
            context.assets.open("layouts/$assetName").bufferedReader().use { it.readText() }
        }.getOrElse {
            context.assets.open("layouts/default_qwerty.json").bufferedReader().use { it.readText() }
        }
    }

    companion object {
        private const val KEY_MODE = "engine_mode"
        private const val KEY_QWERTY_PRESET = "qwerty_preset"
        private const val KEY_LAYOUT_12KEY = "layout_12key_json"
        private const val KEY_LAYOUT_QWERTY = "layout_qwerty_json"
        private const val KEY_DISTORTION = "distortion_12key_json"
        private const val KEY_SHOW_WARPED = "show_warped_keycaps"
        private const val KEY_INCOGNITO = "incognito_mode"
    }
}
