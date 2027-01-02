package icu.ejapon.torahime.settings

import android.content.Context
import icu.ejapon.torahime.clipboard.ClipboardLimitMode
import icu.ejapon.torahime.clipboard.ClipboardPolicy
import icu.ejapon.torahime.model.ComposingSpaceAction
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.EngineMode
import icu.ejapon.torahime.ui.QwertyNumberRowMode
import icu.ejapon.torahime.ui.QwertySymbolStyle

class PrefsStore(private val context: Context) {
    private val prefs = context.getSharedPreferences("torahime_prefs", Context.MODE_PRIVATE)

    init {
        val ver = prefs.getInt(KEY_MIGRATION_VER, 0)
        if (ver < CURRENT_MIGRATION_VER) {
            val editor = prefs.edit()
            prefs.getString(KEY_LAYOUT_12KEY, null)?.let { existing ->
                val migrated = ConversionStateParser.migrate12KeyLayoutJson(existing)
                if (migrated != existing) {
                    editor.putString(KEY_LAYOUT_12KEY, migrated)
                }
            }
            prefs.getString(KEY_DISTORTION, null)?.let { existingDist ->
                val backfilled = ConversionStateParser.backfillAllKeyDistortionJson(existingDist)
                if (backfilled != existingDist) {
                    editor.putString(KEY_DISTORTION, backfilled)
                }
            }
            editor.putInt(KEY_MIGRATION_VER, CURRENT_MIGRATION_VER).apply()
        }
    }

    var engineMode: EngineMode
        get() = EngineMode.fromWire(
            prefs.getString(KEY_MODE, EngineMode.TORAHIME_ENGINE_ONLY.wireName)
                ?: EngineMode.TORAHIME_ENGINE_ONLY.wireName
        )
        set(value) = prefs.edit().putString(KEY_MODE, value.wireName).apply()

    var composingSpaceAction: ComposingSpaceAction
        get() = ComposingSpaceAction.fromWire(
            prefs.getString(KEY_COMPOSING_SPACE_ACTION, ComposingSpaceAction.INSERT_SPACE.wireName)
        )
        set(value) = prefs.edit().putString(KEY_COMPOSING_SPACE_ACTION, value.wireName).apply()

    var activeQwertyPreset: String
        get() = prefs.getString(KEY_QWERTY_PRESET, "default_qwerty.json") ?: "default_qwerty.json"
        set(value) = prefs.edit().putString(KEY_QWERTY_PRESET, value).apply()

    var qwertySymbolStyle: QwertySymbolStyle
        get() = QwertySymbolStyle.fromWire(prefs.getString(KEY_QWERTY_SYMBOL_STYLE, QwertySymbolStyle.JIS.wireName))
        set(value) = prefs.edit().putString(KEY_QWERTY_SYMBOL_STYLE, value.wireName).apply()

    var qwertyNumberRowMode: QwertyNumberRowMode
        get() = QwertyNumberRowMode.fromWire(prefs.getString(KEY_QWERTY_NUMBER_ROW_MODE, QwertyNumberRowMode.PASSWORD_ONLY.wireName))
        set(value) = prefs.edit().putString(KEY_QWERTY_NUMBER_ROW_MODE, value.wireName).apply()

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

    var glideAutoSpace: Boolean
        get() = prefs.getBoolean(KEY_GLIDE_AUTO_SPACE, true)
        set(value) = prefs.edit().putBoolean(KEY_GLIDE_AUTO_SPACE, value).apply()

    var glideAutoCapitalize: Boolean
        get() = prefs.getBoolean(KEY_GLIDE_AUTO_CAP, true)
        set(value) = prefs.edit().putBoolean(KEY_GLIDE_AUTO_CAP, value).apply()

    var glideBackspaceDeleteWord: Boolean
        get() = prefs.getBoolean(KEY_GLIDE_WORD_BS, true)
        set(value) = prefs.edit().putBoolean(KEY_GLIDE_WORD_BS, value).apply()

    var qwertyGlobeSwitchesLang: Boolean
        get() = prefs.getBoolean(KEY_QWERTY_GLOBE_LANG, false)
        set(value) = prefs.edit().putBoolean(KEY_QWERTY_GLOBE_LANG, value).apply()

    var incognitoMode: Boolean
        get() = prefs.getBoolean(KEY_INCOGNITO, false)
        set(value) = prefs.edit().putBoolean(KEY_INCOGNITO, value).apply()

    var clipboardEnabled: Boolean
        get() = prefs.getBoolean(KEY_CLIP_ENABLED, true)
        set(value) = prefs.edit().putBoolean(KEY_CLIP_ENABLED, value).apply()

    var clipboardLimitMode: ClipboardLimitMode
        get() = ClipboardLimitMode.fromWire(prefs.getString(KEY_CLIP_MODE, ClipboardLimitMode.DURATION.wireName))
        set(value) = prefs.edit().putString(KEY_CLIP_MODE, value.wireName).apply()

    var clipboardRetentionMinutes: Long
        get() = prefs.getLong(KEY_CLIP_RETENTION_MIN, 1440L)
        set(value) = prefs.edit().putLong(KEY_CLIP_RETENTION_MIN, value).apply()

    var clipboardMaxCount: Int
        get() = prefs.getInt(KEY_CLIP_MAX_COUNT, 20)
        set(value) = prefs.edit().putInt(KEY_CLIP_MAX_COUNT, value).apply()

    var clipboardEntriesJson: String?
        get() = prefs.getString(KEY_CLIP_ENTRIES, null)
        set(value) = prefs.edit().putString(KEY_CLIP_ENTRIES, value).apply()

    var distortionProfilesJson: String?
        get() = prefs.getString(KEY_DISTORTION_PROFILES, null)
        set(value) = prefs.edit().putString(KEY_DISTORTION_PROFILES, value).apply()

    var userDictTsv: String
        get() = prefs.getString(KEY_USER_DICT_TSV, "") ?: ""
        set(value) = prefs.edit().putString(KEY_USER_DICT_TSV, value).apply()

    var addonDictsMetaJson: String?
        get() = prefs.getString(KEY_ADDON_DICTS_META, null)
        set(value) = prefs.edit().putString(KEY_ADDON_DICTS_META, value).apply()

    var activeTorahimeEngineModelId: String?
        get() = prefs.getString(KEY_ACTIVE_TORAHIME_MODEL, null)
        set(value) = prefs.edit().putString(KEY_ACTIVE_TORAHIME_MODEL, value).apply()

    var addonDictAutoUpdateMode: AddonDictAutoUpdateMode
        get() = AddonDictAutoUpdateMode.fromWire(
            prefs.getString(KEY_ADDON_AUTO_UPDATE_MODE, AddonDictAutoUpdateMode.WIFI_DAILY.wireName)
        )
        set(value) = prefs.edit().putString(KEY_ADDON_AUTO_UPDATE_MODE, value.wireName).apply()

    var addonDictLastCheckMs: Long
        get() = prefs.getLong(KEY_ADDON_LAST_CHECK_MS, 0L)
        set(value) = prefs.edit().putLong(KEY_ADDON_LAST_CHECK_MS, value).apply()

    var symbolWidthConfigJson: String?
        get() = prefs.getString(KEY_SYMBOL_WIDTH_JSON, null)
        set(value) = prefs.edit().putString(KEY_SYMBOL_WIDTH_JSON, value).apply()

    var typoProfileJson: String?
        get() = prefs.getString(KEY_TYPO_PROFILE_JSON, null)
        set(value) = prefs.edit().putString(KEY_TYPO_PROFILE_JSON, value).apply()

    var frequentSymbolsJson: String?
        get() = prefs.getString(KEY_FREQUENT_SYMBOLS_JSON, null)
        set(value) = prefs.edit().putString(KEY_FREQUENT_SYMBOLS_JSON, value).apply()

    var lastSymbolTopTabId: String
        get() = prefs.getString(KEY_LAST_SYMBOL_TOP_TAB, "symbols") ?: "symbols"
        set(value) = prefs.edit().putString(KEY_LAST_SYMBOL_TOP_TAB, value).apply()

    var lastSymbolSubTabId: String
        get() = prefs.getString(KEY_LAST_SYMBOL_SUB_TAB, "") ?: ""
        set(value) = prefs.edit().putString(KEY_LAST_SYMBOL_SUB_TAB, value).apply()

    var autoMoveCursorInsideBrackets: Boolean
        get() = prefs.getBoolean(KEY_AUTO_CURSOR_INSIDE_BRACKETS, true)
        set(value) = prefs.edit().putBoolean(KEY_AUTO_CURSOR_INSIDE_BRACKETS, value).apply()

    fun glideConfigJson(): String =
        """{"auto_space":$glideAutoSpace,"auto_capitalize_first":$glideAutoCapitalize,"backspace_delete_word":$glideBackspaceDeleteWord}"""

    fun clipboardPolicy(): ClipboardPolicy = ClipboardPolicy(
        mode = clipboardLimitMode,
        retentionMinutes = clipboardRetentionMinutes,
        maxItems = clipboardMaxCount
    )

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
        private const val CURRENT_MIGRATION_VER = 4
        private const val KEY_MIGRATION_VER = "prefs_migration_ver"
        private const val KEY_MODE = "engine_mode"
        private const val KEY_COMPOSING_SPACE_ACTION = "composing_space_action"
        private const val KEY_QWERTY_PRESET = "qwerty_preset"
        private const val KEY_QWERTY_SYMBOL_STYLE = "qwerty_symbol_style"
        private const val KEY_QWERTY_NUMBER_ROW_MODE = "qwerty_number_row_mode"
        private const val KEY_LAYOUT_12KEY = "layout_12key_json"
        private const val KEY_LAYOUT_QWERTY = "layout_qwerty_json"
        private const val KEY_DISTORTION = "distortion_12key_json"
        private const val KEY_DISTORTION_PROFILES = "distortion_12key_profiles_json"
        private const val KEY_SHOW_WARPED = "show_warped_keycaps"
        private const val KEY_GLIDE_AUTO_SPACE = "glide_auto_space"
        private const val KEY_GLIDE_AUTO_CAP = "glide_auto_capitalize_first"
        private const val KEY_GLIDE_WORD_BS = "glide_backspace_delete_word"
        private const val KEY_QWERTY_GLOBE_LANG = "qwerty_globe_switches_lang"
        private const val KEY_INCOGNITO = "incognito_mode"
        private const val KEY_CLIP_ENABLED = "clip_enabled"
        private const val KEY_CLIP_MODE = "clip_mode"
        private const val KEY_CLIP_RETENTION_MIN = "clip_retention_min"
        private const val KEY_CLIP_MAX_COUNT = "clip_max_count"
        private const val KEY_CLIP_ENTRIES = "clip_entries_json"
        private const val KEY_USER_DICT_TSV = "user_dict_mozc_tsv"
        private const val KEY_ADDON_DICTS_META = "addon_dicts_meta_json"
        private const val KEY_ACTIVE_TORAHIME_MODEL = "active_torahime_engine_model_id"
        private const val KEY_ADDON_AUTO_UPDATE_MODE = "addon_dict_auto_update_mode"
        private const val KEY_ADDON_LAST_CHECK_MS = "addon_dict_last_check_ms"
        private const val KEY_SYMBOL_WIDTH_JSON = "symbol_width_config_json"
        private const val KEY_TYPO_PROFILE_JSON = "typo_profile_json"
        private const val KEY_FREQUENT_SYMBOLS_JSON = "frequent_symbols_json"
        private const val KEY_LAST_SYMBOL_TOP_TAB = "last_symbol_top_tab_id"
        private const val KEY_LAST_SYMBOL_SUB_TAB = "last_symbol_sub_tab_id"
        private const val KEY_AUTO_CURSOR_INSIDE_BRACKETS = "auto_move_cursor_inside_brackets"
    }
}
