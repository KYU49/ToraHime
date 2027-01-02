package icu.ejapon.torahime.settings

import android.graphics.Typeface
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import icu.ejapon.torahime.R
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Download, import (TSV/TXT/ZIP/SKK), enable/disable, or delete add-on dictionaries
 * such as Pokémon, memes, proper nouns, person names, stations, and anime abbreviations.
 */
class AddonDictionaryActivity : AppCompatActivity() {

    private lateinit var prefs: PrefsStore
    private lateinit var manager: AddonDictionaryManager
    private lateinit var installedHost: LinearLayout
    private lateinit var catalogHost: LinearLayout

    private val importLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri == null) return@registerForActivityResult
        lifecycleScope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    val name = queryDisplayName(uri) ?: "インポート辞書"
                    val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                        ?: throw IllegalStateException("ファイルを開けませんでした")
                    manager.importLocalBytes(name, bytes).getOrThrow()
                }
            }
            res.onSuccess { item ->
                syncToEngineAsync()
                toast("「${item.title}」(${item.entryCount}件)を追加しました")
                render()
            }.onFailure {
                toast("読み込み失敗: ${it.message}")
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        manager = AddonDictionaryManager(this, prefs)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_bg))
            setPadding(dp(14), dp(10), dp(14), dp(28))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(Button(this).apply {
            text = "←"
            textSize = 18f
            setBackgroundColor(0x00000000)
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
            setOnClickListener { finish() }
        }, LinearLayout.LayoutParams(dp(44), dp(44)))
        header.addView(TextView(this).apply {
            text = "追加辞書（拡張・有効/無効）"
            textSize = 18.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        })
        root.addView(header)

        root.addView(TextView(this).apply {
            text = "ポケモン名・ネットミーム・固有名詞などの辞書を必要なときだけダウンロードし、スイッチでいつでも有効／無効を切り替えられます。手元のTSV/ZIP/SKK辞書も追加できます。"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(2), dp(4), dp(10))
        })

        root.addView(Button(this).apply {
            text = "+ ローカル辞書ファイルを追加（TSV / TXT / ZIP / SKK）"
            setOnClickListener {
                importLauncher.launch(
                    arrayOf("text/*", "application/zip", "application/x-zip-compressed", "application/octet-stream", "*/*")
                )
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(12) })

        root.addView(sectionTitle("インストール済み"))
        installedHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(installedHost)

        root.addView(sectionTitle("ダウンロード可能な辞書"))
        catalogHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        root.addView(catalogHost)

        val scroll = ScrollView(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_bg))
            addView(root)
        }
        setContentView(scroll)
        EdgeToEdgeHelper.enable(this, scroll)
        render()
    }

    private fun render() {
        val installed = manager.loadInstalled()
        val installedMap = installed.associateBy { it.id }

        installedHost.removeAllViews()
        if (installed.isEmpty()) {
            installedHost.addView(TextView(this).apply {
                text = "追加済みの辞書はありません。下のカタログからダウンロードできます。"
                textSize = 12.5f
                setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
                setPadding(dp(6), dp(6), dp(6), dp(12))
            })
        } else {
            for (item in installed) {
                installedHost.addView(buildInstalledCard(item))
            }
        }

        catalogHost.removeAllViews()
        for (spec in manager.builtInCatalog) {
            val already = installedMap.containsKey(spec.id)
            catalogHost.addView(buildCatalogCard(spec, already))
        }
    }

    private fun buildInstalledCard(item: AddonDictionaryManager.InstalledAddonDict): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_bg),
                dp(12).toFloat()
            )
            setPadding(dp(12), dp(10), dp(8), dp(10))
        }
        val textCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        textCol.addView(TextView(this).apply {
            text = item.title
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        })
        val kb = item.fileBytes / 1024L
        val sizeStr = if (kb >= 1024L) "${kb / 1024L}.${(kb % 1024L) / 100L} MB" else "$kb KB"
        textCol.addView(TextView(this).apply {
            text = "${item.entryCount} 件・$sizeStr・${item.licenseNote}"
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
        })
        card.addView(textCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        card.addView(Switch(this).apply {
            isChecked = item.enabled
            setOnCheckedChangeListener { _, checked ->
                manager.setEnabled(item.id, checked)
                syncToEngineAsync()
            }
        })
        card.addView(Button(this).apply {
            text = "削除"
            textSize = 11.5f
            setBackgroundColor(0x00000000)
            setTextColor(0xFFC5221F.toInt())
            setOnClickListener {
                manager.delete(item.id)
                syncToEngineAsync()
                render()
            }
        }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, dp(36)))

        return card.apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
    }

    private fun buildCatalogCard(spec: AddonDictionaryManager.AddonDictSpec, already: Boolean): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_bg),
                dp(12).toFloat()
            )
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        card.addView(TextView(this).apply {
            text = "${spec.title}（${spec.sizeHint}）"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        })
        card.addView(TextView(this).apply {
            text = "${spec.description}\nライセンス: ${spec.licenseNote}"
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
            setPadding(0, dp(2), 0, dp(6))
        })
        val bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        val status = TextView(this).apply {
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
            visibility = View.GONE
        }
        val btn = Button(this).apply {
            text = if (already) "再ダウンロードして更新" else "ダウンロード"
            setOnClickListener {
                isEnabled = false
                bar.visibility = View.VISIBLE
                status.visibility = View.VISIBLE
                status.text = "ダウンロード中..."
                lifecycleScope.launch {
                    val res = manager.downloadBuiltIn(spec) { pct ->
                        runOnUiThread {
                            bar.progress = pct
                            status.text = if (pct >= 95) "辞書を解析中..." else "ダウンロード中... ($pct%)"
                        }
                    }
                    isEnabled = true
                    bar.visibility = View.GONE
                    res.onSuccess { item ->
                        syncToEngineAsync()
                        toast("「${item.title}」(${item.entryCount}件)を導入しました")
                        render()
                    }.onFailure { e ->
                        status.text = "失敗: ${e.message}"
                        toast("失敗: ${e.message}")
                    }
                }
            }
        }
        card.addView(status)
        card.addView(bar)
        card.addView(btn)
        return card.apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
    }

    private fun syncToEngineAsync() {
        lifecycleScope.launch(Dispatchers.IO) {
            if (ToraHimeNative.ensureLoaded()) {
                manager.syncToNative()
            }
        }
    }

    private fun queryDisplayName(uri: android.net.Uri): String? {
        return runCatching {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            }
        }.getOrNull()
    }

    private fun sectionTitle(title: String): TextView = TextView(this).apply {
        text = title
        textSize = 14.5f
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        setPadding(dp(4), dp(8), dp(4), dp(6))
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
