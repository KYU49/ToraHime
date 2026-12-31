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
    val sizeHint: String,
    val licenseNote: String,
    val repo: String,
    val files: List<String>,
    val isNagamochiGguf: Boolean = false
)

/**
 * Downloads Mitsume and Nagamochi weights directly into app-private storage (`filesDir/models/`)
 * so no model binaries ever enter git or the APK.
 */
class ModelManager(context: Context) {
    val modelsRoot: File = File(context.filesDir, "models").apply { mkdirs() }

    val availableModels: List<ModelSpec> = listOf(
        ModelSpec(
            id = "mitsume-nano",
            title = "Mitsume v1 Nano",
            sizeHint = "~19 MB",
            licenseNote = "Apache-2.0 (sizumita/mitsume-v1-nano)",
            repo = "sizumita/mitsume-v1-nano",
            files = listOf("config.json", "vocab.json", "model.safetensors")
        ),
        ModelSpec(
            id = "mitsume-xsmall",
            title = "Mitsume v1 XSmall",
            sizeHint = "~40 MB",
            licenseNote = "Apache-2.0 (sizumita/mitsume-v1-xsmall)",
            repo = "sizumita/mitsume-v1-xsmall",
            files = listOf("config.json", "vocab.json", "model.safetensors")
        ),
        ModelSpec(
            id = "nagamochi-gguf",
            title = "Nagamochi v1 Q5_K_M",
            sizeHint = "~76 MB",
            licenseNote = "Apache-2.0 / tokenizer CC BY-SA 4.0",
            repo = "Miwa-Keita/nagamochi-v1-stage2-gguf",
            files = listOf("model-Q5_K_M.gguf"),
            isNagamochiGguf = true
        )
    )

    fun modelDir(spec: ModelSpec): File = File(modelsRoot, spec.id)

    fun isDownloaded(spec: ModelSpec): Boolean {
        val d = modelDir(spec)
        return spec.files.all { File(d, it).let { f -> f.exists() && f.length() > 1024 } }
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
                conn.inputStream.use { input ->
                    FileOutputStream(tmp).use { out ->
                        val buf = ByteArray(64 * 1024)
                        while (true) {
                            val r = input.read(buf)
                            if (r <= 0) break
                            out.write(buf, 0, r)
                            done += r
                            if (total > 0) {
                                onProgress(fname, ((done * 100L) / total).toInt().coerceIn(0, 99))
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
}
