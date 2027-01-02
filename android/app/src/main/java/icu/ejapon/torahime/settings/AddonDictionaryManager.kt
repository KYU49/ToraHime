package icu.ejapon.torahime.settings

import android.content.Context
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * Manages downloadable & locally imported add-on dictionaries (Pokémon, memes, proper nouns, etc.).
 * Normalized UTF-8 TSV bodies live under `filesDir/addon_dicts/<id>.tsv`, never in SharedPreferences.
 */
class AddonDictionaryManager(
    private val context: Context,
    private val prefs: PrefsStore
) {
    data class AddonDictSpec(
        val id: String,
        val title: String,
        val description: String,
        val sizeHint: String,
        val licenseNote: String,
        val url: String
    )

    data class InstalledAddonDict(
        val id: String,
        val title: String,
        val enabled: Boolean,
        val entryCount: Int,
        val fileBytes: Long,
        val builtIn: Boolean,
        val licenseNote: String
    )

    val dictsRoot: File = File(context.filesDir, "addon_dicts").apply { mkdirs() }

    val builtInCatalog: List<AddonDictSpec> = listOf(
        AddonDictSpec(
            id = "nico-pixiv",
            title = "ニコニコ・ピクシブ辞書（ポケモン・ミーム等）",
            description = "ゲーム・アニメ・ポケモン・ネットミーム・固有名詞など約10万語を収録した定番拡張辞書。",
            sizeHint = "約6.6 MB",
            licenseNote = "dic-nico-intersection-pixiv (ncaq)",
            url = "https://raw.githubusercontent.com/ncaq/dic-nico-intersection-pixiv/master/public/dic-nico-intersection-pixiv-google.txt"
        ),
        AddonDictSpec(
            id = "skk-propernoun",
            title = "SKK 固有名詞辞書",
            description = "企業名・サービス名・作品名などの固有名詞を幅広く補強。",
            sizeHint = "約0.5 MB",
            licenseNote = "GPL-2.0 (skk-dev/dict)",
            url = "https://raw.githubusercontent.com/skk-dev/dict/master/SKK-JISYO.propernoun"
        ),
        AddonDictSpec(
            id = "skk-jinmei",
            title = "SKK 人名辞書",
            description = "日本・海外の人名や著名人の読みを補強。",
            sizeHint = "約0.6 MB",
            licenseNote = "GPL-2.0 (skk-dev/dict)",
            url = "https://raw.githubusercontent.com/skk-dev/dict/master/SKK-JISYO.jinmei"
        ),
        AddonDictSpec(
            id = "skk-station",
            title = "SKK 駅名辞書",
            description = "全国の鉄道駅名の変換精度を補強。",
            sizeHint = "約0.5 MB",
            licenseNote = "GPL-2.0 (skk-dev/dict)",
            url = "https://raw.githubusercontent.com/skk-dev/dict/master/SKK-JISYO.station"
        ),
        AddonDictSpec(
            id = "skk-emoji-ja",
            title = "SKK 絵文字辞書（日本語）",
            description = "日本語の読みから絵文字を変換候補に表示。",
            sizeHint = "約30 KB",
            licenseNote = "SKK-JISYO.emoji-ja (ymrl)",
            url = "https://raw.githubusercontent.com/ymrl/SKK-JISYO.emoji-ja/master/SKK-JISYO.emoji-ja.utf8"
        ),
        AddonDictSpec(
            id = "anime-abbr",
            title = "アニメ略称辞書",
            description = "アニメ作品の定番略称を正式名称に変換。",
            sizeHint = "約5 KB",
            licenseNote = "anime_abbreviation_IME_dict (shirry0129)",
            url = "https://raw.githubusercontent.com/shirry0129/anime_abbreviation_IME_dict/master/anime_dict_MSIME.txt"
        )
    )

    fun loadInstalled(): List<InstalledAddonDict> {
        val raw = prefs.addonDictsMetaJson ?: return emptyList()
        val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
        val out = ArrayList<InstalledAddonDict>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val id = o.optString("id")
            if (id.isEmpty()) continue
            val f = File(dictsRoot, "$id.tsv")
            if (!f.exists()) continue
            out.add(
                InstalledAddonDict(
                    id = id,
                    title = o.optString("title", id),
                    enabled = o.optBoolean("enabled", true),
                    entryCount = o.optInt("entry_count", 0),
                    fileBytes = f.length(),
                    builtIn = o.optBoolean("built_in", false),
                    licenseNote = o.optString("license_note", "")
                )
            )
        }
        return out
    }

    private fun saveInstalled(list: List<InstalledAddonDict>) {
        val arr = JSONArray()
        for (item in list) {
            arr.put(
                JSONObject().apply {
                    put("id", item.id)
                    put("title", item.title)
                    put("enabled", item.enabled)
                    put("entry_count", item.entryCount)
                    put("built_in", item.builtIn)
                    put("license_note", item.licenseNote)
                }
            )
        }
        prefs.addonDictsMetaJson = arr.toString()
    }

    fun isInstalled(id: String): Boolean = loadInstalled().any { it.id == id }

    fun setEnabled(id: String, enabled: Boolean) {
        val updated = loadInstalled().map {
            if (it.id == id) it.copy(enabled = enabled) else it
        }
        saveInstalled(updated)
    }

    fun delete(id: String) {
        File(dictsRoot, "$id.tsv").delete()
        saveInstalled(loadInstalled().filterNot { it.id == id })
    }

    fun enabledFilePaths(): List<String> = loadInstalled()
        .filter { it.enabled }
        .map { File(dictsRoot, "${it.id}.tsv") }
        .filter { it.exists() && it.length() > 0L }
        .map { it.absolutePath }

    fun syncToNative(): Int {
        if (!ToraHimeNative.isLoaded()) return 0
        val paths = enabledFilePaths().joinToString("\n")
        return ToraHimeNative.setAddonDictFiles(paths)
    }

    suspend fun downloadBuiltIn(
        spec: AddonDictSpec,
        onProgress: (percent: Int) -> Unit
    ): Result<InstalledAddonDict> = withContext(Dispatchers.IO) {
        runCatching {
            val conn = ModelManager.openWithRedirects(spec.url)
            val bytes = try {
                if (conn.responseCode !in 200..299) {
                    throw IllegalStateException("HTTP ${conn.responseCode}")
                }
                val total = conn.contentLengthLong
                val baos = java.io.ByteArrayOutputStream()
                conn.inputStream.use { input ->
                    val buf = ByteArray(32 * 1024)
                    var done = 0L
                    var lastPct = -1
                    while (true) {
                        val r = input.read(buf)
                        if (r <= 0) break
                        baos.write(buf, 0, r)
                        done += r
                        if (total > 0) {
                            val pct = ((done * 90L) / total).toInt().coerceIn(0, 90)
                            if (pct != lastPct) {
                                lastPct = pct
                                onProgress(pct)
                            }
                        }
                    }
                }
                baos.toByteArray()
            } finally {
                conn.disconnect()
            }
            onProgress(95)
            val rows = UserDictionaryCodec.parseImportBytes(bytes)
            if (rows.isEmpty()) {
                throw IllegalStateException("有効な辞書エントリが見つかりませんでした")
            }
            val item = writeNormalized(
                id = spec.id,
                title = spec.title,
                rows = rows,
                builtIn = true,
                licenseNote = spec.licenseNote
            )
            onProgress(100)
            item
        }
    }

    suspend fun importLocalBytes(title: String, bytes: ByteArray): Result<InstalledAddonDict> =
        withContext(Dispatchers.IO) {
            runCatching {
                val rows = UserDictionaryCodec.parseImportBytes(bytes)
                if (rows.isEmpty()) {
                    throw IllegalStateException("有効な辞書エントリが見つかりませんでした")
                }
                val id = "local-" + UUID.randomUUID().toString().take(8)
                writeNormalized(
                    id = id,
                    title = title.ifBlank { "インポート辞書" },
                    rows = rows,
                    builtIn = false,
                    licenseNote = "ローカルインポート"
                )
            }
        }

    private fun writeNormalized(
        id: String,
        title: String,
        rows: List<UserDictionaryCodec.UserDictRow>,
        builtIn: Boolean,
        licenseNote: String
    ): InstalledAddonDict {
        val target = File(dictsRoot, "$id.tsv")
        val tmp = File(dictsRoot, "$id.tsv.tmp")
        val normalized = UserDictionaryCodec.serializeMozcTsv(rows)
        tmp.writeText(normalized, Charsets.UTF_8)
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        val item = InstalledAddonDict(
            id = id,
            title = title,
            enabled = true,
            entryCount = rows.size,
            fileBytes = target.length(),
            builtIn = builtIn,
            licenseNote = licenseNote
        )
        val existing = loadInstalled().filterNot { it.id == id }
        saveInstalled(existing + item)
        return item
    }
}
