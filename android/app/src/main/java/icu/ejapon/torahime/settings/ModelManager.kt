package icu.ejapon.torahime.settings

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

data class ModelSpec(
    val id: String,
    val title: String,
    val roleBadge: String,
    val description: String,
    val sizeHint: String,
    val licenseNote: String,
    val repo: String,
    val files: List<String>,
    val downloadBaseUrl: String = "https://huggingface.co/$repo/resolve/main",
    val isNagamochiGguf: Boolean = false,
    val isTorahimeEngineGguf: Boolean = false,
    val recommended: Boolean = false,
    val featured: Boolean = false,
    val advanced: Boolean = false
)

/**
 * Downloads `torahime-engine`, Mitsume, and Nagamochi weights directly into app-private storage
 * (`filesDir/models/`) so no model weights ever enter git or the APK.
 * The compact block-deflated dictionary (`lexicon_lite.dict`, ~6.7 MB) is bundled inside the APK
 * assets and extracted once on startup.
 */
class ModelManager(private val context: Context) {
    val modelsRoot: File = File(context.filesDir, "models").apply { mkdirs() }
    val sharedLexiconFile: File = File(modelsRoot, LEXICON_FILE)
    val liteLexiconFile: File = File(modelsRoot, LITE_LEXICON_FILE)

    val availableModels: List<ModelSpec> = listOf(
        ModelSpec(
            id = "torahime-engine-s8-q4",
            title = "torahime-engine v1.0 s8 Q4_K_M",
            roleBadge = "スマホ推奨・標準",
            description = "8層蒸留のスマホ最適化版（69.4M）。12層比でCPU 1.57倍速・容量-40%・ローマ字/12キー打ち間違い耐性が大幅向上。単体で文脈理解・自動文節区切り・修正履歴RAG・追加辞書注入に対応。",
            sizeHint = "約45.5 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0 (KYU49/torahime-engine)",
            repo = "KYU49/torahime-engine",
            files = listOf("torahime_engine_s8_q4_k_m.gguf"),
            downloadBaseUrl = "https://github.com/KYU49/torahime-engine/releases/download/v1.0.0",
            isTorahimeEngineGguf = true,
            recommended = true,
            featured = true
        ),
        ModelSpec(
            id = "torahime-engine-t12-q3",
            title = "torahime-engine v1.0 t12 Q3_K_M (imatrix)",
            roleBadge = "精度優先・打ち間違い強化",
            description = "12層（99.6M）のまま打ち間違い耐性を強化したQ3_K_M + imatrix版（全体Exact 68.46%）。やや大きめですが変換精度と打ち間違い補正の両立を重視する場合におすすめです。",
            sizeHint = "約53.7 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0 (KYU49/torahime-engine)",
            repo = "KYU49/torahime-engine",
            files = listOf("torahime_engine_t12_q3_k_m_imatrix.gguf"),
            downloadBaseUrl = "https://github.com/KYU49/torahime-engine/releases/download/v1.0.0",
            isTorahimeEngineGguf = true,
            featured = true
        ),
        ModelSpec(
            id = "torahime-engine-q5",
            title = "torahime-engine v1.0 Q5_K_M",
            roleBadge = "12層基準版",
            description = "打ち間違い強化前の12層基準版（99.6M、ふつうの文の精度重視・F16比-0.43pt）。",
            sizeHint = "約75.7 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0 (KYU49/torahime-engine)",
            repo = "KYU49/torahime-engine",
            files = listOf("torahime_engine_q5_k_m.gguf"),
            downloadBaseUrl = "https://github.com/KYU49/torahime-engine/releases/download/v1.0.0",
            isTorahimeEngineGguf = true,
            advanced = true
        ),
        ModelSpec(
            id = "torahime-engine-q4",
            title = "torahime-engine v1.0 Q4_K_M",
            roleBadge = "12層軽量版",
            description = "12層基準版の4bit量子化版（99.6M）。Q5_K_Mより省メモリな互換版です。",
            sizeHint = "約65.0 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0 (KYU49/torahime-engine)",
            repo = "KYU49/torahime-engine",
            files = listOf("torahime_engine_q4_k_m.gguf"),
            downloadBaseUrl = "https://github.com/KYU49/torahime-engine/releases/download/v1.0.0",
            isTorahimeEngineGguf = true,
            advanced = true
        ),
        ModelSpec(
            id = "mitsume-nano",
            title = "Mitsume v1 Nano",
            roleBadge = "上級者向け・高速変換",
            description = "HybridモードやMitsumeのみモード向けの軽量かな漢字変換モデル。内蔵軽量辞書（約6.7 MB）と組み合わせて動作します。",
            sizeHint = "約19 MB（軽量辞書はアプリ内蔵）",
            licenseNote = "Apache-2.0 (sizumita/mitsume-v1-nano)",
            repo = "sizumita/mitsume-v1-nano",
            files = listOf("config.json", "vocab.json", "model.safetensors"),
            advanced = true
        ),
        ModelSpec(
            id = "nagamochi-gguf",
            title = "Nagamochi v1 Q5_K_M",
            roleBadge = "上級者向け・文脈/学習",
            description = "HybridモードやNagamochiのみモード向けのRWKV-7ベース文脈理解モデル。",
            sizeHint = "約76 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0",
            repo = "Miwa-Keita/nagamochi-v1-stage2-gguf",
            files = listOf("model-Q5_K_M.gguf"),
            isNagamochiGguf = true,
            advanced = true
        ),
        ModelSpec(
            id = "mitsume-xsmall",
            title = "Mitsume v1 XSmall",
            roleBadge = "上級者向け・Nanoの代替",
            description = "Nanoの代わりに使う大きめの高速変換モデル。メモリ・処理負荷が増えるため、必要な場合のみ追加してください。",
            sizeHint = "約50 MB（軽量辞書はアプリ内蔵）",
            licenseNote = "Apache-2.0 (sizumita/mitsume-v1-xsmall)",
            repo = "sizumita/mitsume-v1-xsmall",
            files = listOf("config.json", "vocab.json", "model.safetensors"),
            advanced = true
        )
    )

    fun recommendedModels(): List<ModelSpec> = availableModels.filter { it.recommended }

    fun featuredModels(): List<ModelSpec> = availableModels.filter { it.featured || it.recommended }

    fun advancedModels(): List<ModelSpec> = availableModels.filter { it.advanced }

    /**
     * Extracts the bundled `lexicon_lite.dict` (~6.7 MB) from APK assets into `filesDir/models/`
     * atomically if missing or if the asset size changed (e.g., after an app update).
     */
    fun ensureBundledLiteLexicon(): File? {
        return runCatching {
            val expectedLen = runCatching {
                context.assets.openFd(LITE_LEXICON_FILE).use { it.length }
            }.getOrDefault(-1L)

            if (liteLexiconFile.exists() && liteLexiconFile.length() > MIN_LITE_BYTES) {
                if (expectedLen < 0L || liteLexiconFile.length() == expectedLen) {
                    return liteLexiconFile
                }
            }
            val tmp = File(modelsRoot, "$LITE_LEXICON_FILE.tmp")
            context.assets.open(LITE_LEXICON_FILE).use { input ->
                FileOutputStream(tmp).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val r = input.read(buf)
                        if (r <= 0) break
                        out.write(buf, 0, r)
                    }
                }
            }
            if (!tmp.renameTo(liteLexiconFile)) {
                tmp.copyTo(liteLexiconFile, overwrite = true)
                tmp.delete()
            }
            if (liteLexiconFile.exists() && liteLexiconFile.length() > MIN_LITE_BYTES) liteLexiconFile else null
        }.getOrNull()
    }

    fun hasLegacyFullLexicon(): Boolean {
        if (sharedLexiconFile.exists() && sharedLexiconFile.length() > MIN_LEGACY_BYTES) {
            return true
        }
        return availableModels.any { spec ->
            !spec.isNagamochiGguf && !spec.isTorahimeEngineGguf &&
                File(modelDir(spec), LEXICON_FILE).let { it.exists() && it.length() > MIN_LEGACY_BYTES }
        }
    }

    fun deleteLegacyFullLexicon(): Long {
        var freed = 0L
        if (sharedLexiconFile.exists()) {
            val sz = sharedLexiconFile.length()
            if (sharedLexiconFile.delete()) freed += sz
        }
        for (spec in availableModels) {
            if (spec.isNagamochiGguf || spec.isTorahimeEngineGguf) continue
            val f = File(modelDir(spec), LEXICON_FILE)
            if (f.exists()) {
                val sz = f.length()
                if (f.delete()) freed += sz
            }
        }
        return freed
    }

    fun isLexiconDownloaded(): Boolean =
        (liteLexiconFile.exists() && liteLexiconFile.length() > MIN_LITE_BYTES) || hasLegacyFullLexicon()

    fun hasAnyMitsumeWeights(): Boolean = availableModels.any { spec ->
        !spec.isNagamochiGguf && !spec.isTorahimeEngineGguf &&
            File(modelDir(spec), "model.safetensors").let { it.exists() && it.length() > 1024 }
    }

    fun isRecommendedReady(): Boolean = findTorahimeEngineGguf() != null

    fun isDefaultRecommendedDownloaded(): Boolean = recommendedModels().all { isDownloaded(it) }

    fun modelDir(spec: ModelSpec): File = File(modelsRoot, spec.id)

    fun isDownloaded(spec: ModelSpec): Boolean {
        val d = modelDir(spec)
        return spec.files.all { fname ->
            File(d, fname).let { f -> f.exists() && f.length() > 1024 }
        }
    }

    fun findBestMitsumeDir(): File? {
        for (id in listOf("mitsume-xsmall", "mitsume-nano")) {
            val spec = availableModels.firstOrNull { it.id == id } ?: continue
            if (isDownloaded(spec)) return modelDir(spec)
        }
        return null
    }

    fun findActiveTorahimeEngineSpec(preferredId: String? = null): ModelSpec? {
        if (!preferredId.isNullOrBlank()) {
            val prefSpec = availableModels.firstOrNull { it.id == preferredId && it.isTorahimeEngineGguf }
            if (prefSpec != null && isDownloaded(prefSpec)) {
                return prefSpec
            }
        }
        for (id in listOf("torahime-engine-s8-q4", "torahime-engine-t12-q3", "torahime-engine-q5", "torahime-engine-q4")) {
            val spec = availableModels.firstOrNull { it.id == id } ?: continue
            if (isDownloaded(spec)) {
                return spec
            }
        }
        return null
    }

    fun findTorahimeEngineGguf(preferredId: String? = null): File? {
        val spec = findActiveTorahimeEngineSpec(preferredId) ?: return null
        return File(modelDir(spec), spec.files.first())
    }

    fun findNagamochiGguf(): File? {
        val spec = availableModels.firstOrNull { it.isNagamochiGguf && !it.isTorahimeEngineGguf } ?: return null
        return if (isDownloaded(spec)) File(modelDir(spec), spec.files.first()) else null
    }

    suspend fun download(
        spec: ModelSpec,
        onProgress: (file: String, percent: Int) -> Unit
    ): Result<File> = withContext(Dispatchers.IO) {
        runCatching {
            val dir = modelDir(spec).apply { mkdirs() }
            for (fname in spec.files) {
                val target = File(dir, fname)
                if (target.exists() && target.length() > 1024) {
                    onProgress(fname, 100)
                    continue
                }
                val tmp = File(dir, "$fname.tmp")
                val conn = openWithRedirects("${spec.downloadBaseUrl.trimEnd('/')}/$fname")
                try {
                    if (conn.responseCode !in 200..299) {
                        throw IllegalStateException("HTTP ${conn.responseCode} downloading $fname")
                    }
                    val total = conn.contentLengthLong
                    var done = 0L
                    var lastPct = -1
                    conn.inputStream.use { input ->
                        FileOutputStream(tmp).use { out ->
                            val buf = ByteArray(64 * 1024)
                            while (true) {
                                val r = input.read(buf)
                                if (r <= 0) break
                                out.write(buf, 0, r)
                                done += r
                                if (total > 0) {
                                    val pct = ((done * 100L) / total).toInt().coerceIn(0, 99)
                                    if (pct != lastPct || total > 2_000_000L) {
                                        lastPct = pct
                                        val label = if (total > 2_000_000L) {
                                            "$fname (${done / 1_048_576}/${total / 1_048_576} MB)"
                                        } else {
                                            fname
                                        }
                                        onProgress(label, pct)
                                    }
                                }
                            }
                        }
                    }
                } finally {
                    conn.disconnect()
                }
                if (!tmp.renameTo(target)) {
                    tmp.copyTo(target, overwrite = true)
                    tmp.delete()
                }
                onProgress(fname, 100)
            }
            dir
        }
    }

    fun delete(spec: ModelSpec): Boolean = modelDir(spec).deleteRecursively()

    companion object {
        const val LEXICON_FILE = "lexicon.dict"
        const val LITE_LEXICON_FILE = "lexicon_lite.dict"
        private const val MIN_LITE_BYTES = 100_000L
        private const val MIN_LEGACY_BYTES = 1_000_000L

        internal fun openWithRedirects(
            initialUrl: String,
            maxRedirects: Int = 6,
            extraHeaders: Map<String, String> = emptyMap()
        ): HttpURLConnection {
            var currentUrl = URL(initialUrl)
            repeat(maxRedirects + 1) { hop ->
                val conn = (currentUrl.openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false
                    connectTimeout = 20_000
                    readTimeout = 60_000
                    setRequestProperty("User-Agent", "ToraHime-Android/0.1")
                    for ((k, v) in extraHeaders) {
                        if (v.isNotBlank()) setRequestProperty(k, v)
                    }
                }
                conn.connect()
                val code = conn.responseCode
                if (code == HttpURLConnection.HTTP_MOVED_PERM ||
                    code == HttpURLConnection.HTTP_MOVED_TEMP ||
                    code == HttpURLConnection.HTTP_SEE_OTHER ||
                    code == 307 || code == 308
                ) {
                    val loc = conn.getHeaderField("Location")
                    conn.disconnect()
                    if (loc.isNullOrBlank() || hop >= maxRedirects) {
                        throw IllegalStateException("Redirect error ($code) from $currentUrl")
                    }
                    currentUrl = URL(currentUrl, loc)
                } else {
                    return conn
                }
            }
            throw IllegalStateException("Too many redirects for $initialUrl")
        }
    }
}
