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
    val isNagamochiGguf: Boolean = false,
    val recommended: Boolean = false,
    val advanced: Boolean = false
)

/**
 * Downloads Mitsume and Nagamochi weights directly into app-private storage (`filesDir/models/`)
 * so no model weights ever enter git or the APK.
 * The compact block-deflated dictionary (`lexicon_lite.dict`, ~6.7 MB) is bundled inside the APK
 * assets and extracted once on startup so users never have to download the 151 MB `lexicon.dict`.
 */
class ModelManager(private val context: Context) {
    val modelsRoot: File = File(context.filesDir, "models").apply { mkdirs() }
    val sharedLexiconFile: File = File(modelsRoot, LEXICON_FILE)
    val liteLexiconFile: File = File(modelsRoot, LITE_LEXICON_FILE)

    val availableModels: List<ModelSpec> = listOf(
        ModelSpec(
            id = "mitsume-nano",
            title = "Mitsume v1 Nano",
            roleBadge = "おすすめ・高速変換",
            description = "軽量・超高速のかな漢字変換モデル。アプリ内蔵の軽量辞書（約6.7 MB）と組み合わせて、自動文節区切り・漢字変換を高速に行います。",
            sizeHint = "約19 MB（軽量辞書はアプリ内蔵）",
            licenseNote = "Apache-2.0 (sizumita/mitsume-v1-nano)",
            repo = "sizumita/mitsume-v1-nano",
            files = listOf("config.json", "vocab.json", "model.safetensors"),
            recommended = true
        ),
        ModelSpec(
            id = "nagamochi-gguf",
            title = "Nagamochi v1 Q5_K_M",
            roleBadge = "おすすめ・文脈/学習",
            description = "RWKV-7ベースの文脈理解・変換履歴学習モデル。前後の文章や修正履歴を踏まえて変換精度を引き上げます。",
            sizeHint = "約76 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0",
            repo = "Miwa-Keita/nagamochi-v1-stage2-gguf",
            files = listOf("model-Q5_K_M.gguf"),
            isNagamochiGguf = true,
            recommended = true
        ),
        ModelSpec(
            id = "mitsume-xsmall",
            title = "Mitsume v1 XSmall",
            roleBadge = "上級者向け・Nanoの代替",
            description = "Nanoの代わりに使う大きめの高速変換モデル。メモリ・処理負荷が増えるため、まずNanoで試して精度不足を感じる場合のみ追加してください。",
            sizeHint = "約50 MB（軽量辞書はアプリ内蔵）",
            licenseNote = "Apache-2.0 (sizumita/mitsume-v1-xsmall)",
            repo = "sizumita/mitsume-v1-xsmall",
            files = listOf("config.json", "vocab.json", "model.safetensors"),
            advanced = true
        )
    )

    fun recommendedModels(): List<ModelSpec> = availableModels.filter { it.recommended }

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
            !spec.isNagamochiGguf &&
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
            if (spec.isNagamochiGguf) continue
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
        !spec.isNagamochiGguf &&
            File(modelDir(spec), "model.safetensors").let { it.exists() && it.length() > 1024 }
    }

    fun isRecommendedReady(): Boolean = recommendedModels().all { isDownloaded(it) }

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

    fun findNagamochiGguf(): File? {
        val spec = availableModels.firstOrNull { it.isNagamochiGguf } ?: return null
        return if (isDownloaded(spec)) File(modelDir(spec), "model-Q5_K_M.gguf") else null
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
                val url = URL("https://huggingface.co/${spec.repo}/resolve/main/$fname")
                val conn = (url.openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = true
                    connectTimeout = 20_000
                    readTimeout = 60_000
                    setRequestProperty("User-Agent", "ToraHime-Android/0.1")
                }
                conn.connect()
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
                conn.disconnect()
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
    }
}
