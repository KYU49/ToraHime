package icu.ejapon.torahime.settings

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.util.UUID

enum class AddonDictAutoUpdateMode(
    val wireName: String,
    val displayLabel: String,
    val intervalMs: Long
) {
    WIFI_DAILY("wifi_daily", "Wi-Fi時に毎日チェック（推奨）", 24L * 60L * 60L * 1000L),
    WIFI_WEEKLY("wifi_weekly", "Wi-Fi時に毎週チェック", 7L * 24L * 60L * 60L * 1000L),
    OFF("off", "手動のみ", Long.MAX_VALUE);

    companion object {
        fun fromWire(value: String?): AddonDictAutoUpdateMode =
            entries.firstOrNull { it.wireName == value } ?: WIFI_DAILY
    }
}

/**
 * Manages downloadable, auto-updating, and locally/URL-imported add-on dictionaries
 * (Wikipedia new words, games, memes, proper nouns, stations, emoji, etc.).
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
        val url: String,
        val autoUpdateTag: String = ""
    )

    data class InstalledAddonDict(
        val id: String,
        val title: String,
        val enabled: Boolean,
        val entryCount: Int,
        val fileBytes: Long,
        val builtIn: Boolean,
        val licenseNote: String,
        val sourceUrl: String = "",
        val etag: String = "",
        val lastModified: String = "",
        val lastUpdatedMs: Long = 0L
    )

    sealed class UpdateOutcome {
        data class Updated(val item: InstalledAddonDict) : UpdateOutcome()
        data class NotModified(val item: InstalledAddonDict?) : UpdateOutcome()
    }

    data class UpdateSummary(
        val checkedCount: Int,
        val updatedCount: Int,
        val failedCount: Int
    )

    val dictsRoot: File = File(context.filesDir, "addon_dicts").apply { mkdirs() }

    val builtInCatalog: List<AddonDictSpec> = BUILT_IN_CATALOG

    fun loadInstalled(): List<InstalledAddonDict> {
        val raw = prefs.addonDictsMetaJson ?: return emptyList()
        val arr = runCatching { JSONArray(raw) }.getOrNull() ?: return emptyList()
        val catalogById = builtInCatalog.associateBy { it.id }
        val out = ArrayList<InstalledAddonDict>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val id = o.optString("id")
            if (id.isEmpty()) continue
            val f = File(dictsRoot, "$id.tsv")
            if (!f.exists()) continue
            val catalogSpec = catalogById[id]
            val srcUrl = o.optString("source_url", "").ifBlank { catalogSpec?.url.orEmpty() }
            out.add(
                InstalledAddonDict(
                    id = id,
                    title = catalogSpec?.title ?: o.optString("title", id),
                    enabled = o.optBoolean("enabled", true),
                    entryCount = o.optInt("entry_count", 0),
                    fileBytes = f.length(),
                    builtIn = o.optBoolean("built_in", false),
                    licenseNote = o.optString("license_note", catalogSpec?.licenseNote.orEmpty()),
                    sourceUrl = srcUrl,
                    etag = o.optString("etag", ""),
                    lastModified = o.optString("last_modified", ""),
                    lastUpdatedMs = o.optLong("last_updated_ms", f.lastModified())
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
                    put("source_url", item.sourceUrl)
                    put("etag", item.etag)
                    put("last_modified", item.lastModified)
                    put("last_updated_ms", item.lastUpdatedMs)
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

    fun isUnmeteredNetwork(): Boolean {
        return runCatching {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                ?: return false
            val net = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(net) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
        }.getOrDefault(false)
    }

    suspend fun downloadBuiltIn(
        spec: AddonDictSpec,
        onProgress: (percent: Int) -> Unit
    ): Result<InstalledAddonDict> = withContext(Dispatchers.IO) {
        runCatching {
            val outcome = downloadFromUrl(
                id = spec.id,
                title = spec.title,
                url = spec.url,
                builtIn = true,
                licenseNote = spec.licenseNote,
                existingEtag = "",
                existingLastModified = "",
                preserveExistingEnabled = true,
                onProgress = onProgress
            ).getOrThrow()
            when (outcome) {
                is UpdateOutcome.Updated -> outcome.item
                is UpdateOutcome.NotModified -> outcome.item
                    ?: throw IllegalStateException("辞書が見つかりませんでした")
            }
        }
    }

    suspend fun importFromCustomUrl(
        title: String,
        url: String,
        onProgress: (percent: Int) -> Unit
    ): Result<InstalledAddonDict> = withContext(Dispatchers.IO) {
        runCatching {
            val cleanUrl = url.trim()
            if (!cleanUrl.startsWith("https://", true) && !cleanUrl.startsWith("http://", true)) {
                throw IllegalArgumentException("https:// または http:// で始まるURLを入力してください")
            }
            val id = "url-" + UUID.randomUUID().toString().take(8)
            val outcome = downloadFromUrl(
                id = id,
                title = title.trim().ifBlank { "URL辞書" },
                url = cleanUrl,
                builtIn = false,
                licenseNote = "URL登録（自動更新対応）",
                existingEtag = "",
                existingLastModified = "",
                preserveExistingEnabled = false,
                onProgress = onProgress
            ).getOrThrow()
            when (outcome) {
                is UpdateOutcome.Updated -> outcome.item
                is UpdateOutcome.NotModified -> outcome.item
                    ?: throw IllegalStateException("辞書を取得できませんでした")
            }
        }
    }

    suspend fun downloadFromUrl(
        id: String,
        title: String,
        url: String,
        builtIn: Boolean,
        licenseNote: String,
        existingEtag: String,
        existingLastModified: String,
        preserveExistingEnabled: Boolean,
        onProgress: (percent: Int) -> Unit
    ): Result<UpdateOutcome> = withContext(Dispatchers.IO) {
        runCatching {
            val headers = HashMap<String, String>()
            if (existingEtag.isNotBlank()) headers["If-None-Match"] = existingEtag
            if (existingLastModified.isNotBlank()) headers["If-Modified-Since"] = existingLastModified

            val rawTmp = File(dictsRoot, "$id.raw.tmp")
            val tsvTmp = File(dictsRoot, "$id.tsv.tmp")
            val conn = ModelManager.openWithRedirects(url, extraHeaders = headers)
            val newEtag: String
            val newLastMod: String
            try {
                val code = conn.responseCode
                if (code == HttpURLConnection.HTTP_NOT_MODIFIED) {
                    val existing = loadInstalled().firstOrNull { it.id == id }
                    return@runCatching UpdateOutcome.NotModified(existing)
                }
                if (code !in 200..299) {
                    throw IllegalStateException("HTTP $code")
                }
                newEtag = conn.getHeaderField("ETag").orEmpty()
                newLastMod = conn.getHeaderField("Last-Modified").orEmpty()
                val total = conn.contentLengthLong
                conn.inputStream.use { input ->
                    FileOutputStream(rawTmp).use { out ->
                        val buf = ByteArray(64 * 1024)
                        var done = 0L
                        var lastPct = -1
                        while (true) {
                            val r = input.read(buf)
                            if (r <= 0) break
                            out.write(buf, 0, r)
                            done += r
                            if (total > 0) {
                                val pct = ((done * 85L) / total).toInt().coerceIn(0, 85)
                                if (pct != lastPct) {
                                    lastPct = pct
                                    onProgress(pct)
                                }
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                rawTmp.delete()
                throw t
            } finally {
                conn.disconnect()
            }

            onProgress(90)
            val count = try {
                UserDictionaryCodec.streamConvertFileToMozcTsv(rawTmp, tsvTmp)
            } finally {
                rawTmp.delete()
            }
            if (count <= 0) {
                tsvTmp.delete()
                throw IllegalStateException("有効な辞書エントリが見つかりませんでした")
            }

            val target = File(dictsRoot, "$id.tsv")
            if (!tsvTmp.renameTo(target)) {
                tsvTmp.copyTo(target, overwrite = true)
                tsvTmp.delete()
            }

            val prev = loadInstalled().firstOrNull { it.id == id }
            val enabled = if (preserveExistingEnabled && prev != null) prev.enabled else true
            val item = InstalledAddonDict(
                id = id,
                title = title,
                enabled = enabled,
                entryCount = count,
                fileBytes = target.length(),
                builtIn = builtIn,
                licenseNote = licenseNote,
                sourceUrl = url,
                etag = newEtag,
                lastModified = newLastMod,
                lastUpdatedMs = System.currentTimeMillis()
            )
            val others = loadInstalled().filterNot { it.id == id }
            saveInstalled(others + item)
            onProgress(100)
            UpdateOutcome.Updated(item)
        }
    }

    suspend fun checkAndUpdateInstalled(
        force: Boolean,
        onItemProgress: ((String) -> Unit)? = null
    ): UpdateSummary = withContext(Dispatchers.IO) {
        val now = System.currentTimeMillis()
        if (!force) {
            if (!shouldAutoCheck(
                    mode = prefs.addonDictAutoUpdateMode,
                    nowMs = now,
                    lastCheckMs = prefs.addonDictLastCheckMs,
                    isUnmeteredNetwork = isUnmeteredNetwork(),
                    isIncognito = prefs.incognitoMode
                )
            ) {
                return@withContext UpdateSummary(0, 0, 0)
            }
        }
        prefs.addonDictLastCheckMs = now
        val updatable = loadInstalled().filter { it.sourceUrl.isNotBlank() }
        var checked = 0
        var updated = 0
        var failed = 0
        for (item in updatable) {
            checked++
            onItemProgress?.invoke("確認中: ${item.title}")
            val res = downloadFromUrl(
                id = item.id,
                title = item.title,
                url = item.sourceUrl,
                builtIn = item.builtIn,
                licenseNote = item.licenseNote,
                existingEtag = item.etag,
                existingLastModified = item.lastModified,
                preserveExistingEnabled = true,
                onProgress = {}
            )
            res.onSuccess { outcome ->
                if (outcome is UpdateOutcome.Updated) {
                    updated++
                }
            }.onFailure {
                failed++
            }
        }
        UpdateSummary(checked, updated, failed)
    }

    suspend fun importLocalBytes(title: String, bytes: ByteArray): Result<InstalledAddonDict> =
        withContext(Dispatchers.IO) {
            runCatching {
                val id = "local-" + UUID.randomUUID().toString().take(8)
                val rawTmp = File(dictsRoot, "$id.raw.tmp")
                val tsvTmp = File(dictsRoot, "$id.tsv.tmp")
                rawTmp.writeBytes(bytes)
                val count = try {
                    UserDictionaryCodec.streamConvertFileToMozcTsv(rawTmp, tsvTmp)
                } finally {
                    rawTmp.delete()
                }
                if (count <= 0) {
                    tsvTmp.delete()
                    throw IllegalStateException("有効な辞書エントリが見つかりませんでした")
                }
                val target = File(dictsRoot, "$id.tsv")
                if (!tsvTmp.renameTo(target)) {
                    tsvTmp.copyTo(target, overwrite = true)
                    tsvTmp.delete()
                }
                val item = InstalledAddonDict(
                    id = id,
                    title = title.ifBlank { "インポート辞書" },
                    enabled = true,
                    entryCount = count,
                    fileBytes = target.length(),
                    builtIn = false,
                    licenseNote = "ローカルインポート",
                    lastUpdatedMs = System.currentTimeMillis()
                )
                saveInstalled(loadInstalled().filterNot { it.id == id } + item)
                item
            }
        }

    companion object {
        val BUILT_IN_CATALOG: List<AddonDictSpec> = listOf(
            AddonDictSpec(
                id = "jawiki-latest",
                title = "Wikipedia 日本語版 新語辞書（定期自動更新）",
                description = "GitHub Actions で月2〜3回自動生成される Wikipedia 日本語版の見出し語辞書（約65万語）。最新ゲーム・作品名・時事・人名などの新語を自動更新で取り込めます（大容量のため必要時のみON推奨）。",
                sizeHint = "約28 MB",
                licenseNote = "CC BY-SA 4.0 / MIT (tokuhirom/jawiki-kana-kanji-dict)",
                url = "https://github.com/tokuhirom/jawiki-kana-kanji-dict/releases/latest/download/SKK-JISYO.jawiki",
                autoUpdateTag = "月2〜3回 自動更新"
            ),
            AddonDictSpec(
                id = "nico-pixiv",
                title = "ニコニコ・ピクシブ辞書（ゲーム・アニメ・ミーム）",
                description = "ゲーム・アニメ・ネットミーム・固有名詞など約10万語を収録した定番拡張辞書。",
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

        fun shouldAutoCheck(
            mode: AddonDictAutoUpdateMode,
            nowMs: Long,
            lastCheckMs: Long,
            isUnmeteredNetwork: Boolean,
            isIncognito: Boolean
        ): Boolean {
            if (isIncognito) return false
            if (mode == AddonDictAutoUpdateMode.OFF) return false
            if (!isUnmeteredNetwork) return false
            if (lastCheckMs <= 0L) return true
            return (nowMs - lastCheckMs) >= mode.intervalMs
        }
    }
}
