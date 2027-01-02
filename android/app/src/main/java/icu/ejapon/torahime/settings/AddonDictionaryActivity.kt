package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.graphics.Typeface
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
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
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Download, auto-update, import (TSV/TXT/ZIP/SKK or URL), enable/disable, or delete add-on
 * dictionaries such as Wikipedia new words, games, memes, proper nouns, stations, and emoji.
 */
class AddonDictionaryActivity : AppCompatActivity() {

    private lateinit var prefs: PrefsStore
    private lateinit var manager: AddonDictionaryManager
    private lateinit var installedHost: LinearLayout
    private lateinit var catalogHost: LinearLayout
    private lateinit var updateStatusText: TextView

    private val dateFmt = SimpleDateFormat("yyyy/MM/dd", Locale.JAPAN)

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
            text = "追加辞書（拡張・自動更新）"
            textSize = 18.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        })
        root.addView(header)

        root.addView(TextView(this).apply {
            text = "Wikipedia新語・ゲーム・ネットミーム・固有名詞などの辞書を必要なときだけ追加し、スイッチで有効／無効を切り替えられます。定期自動更新や手元のTSV/ZIP/SKK・URL登録にも対応しています。"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(2), dp(4), dp(10))
        })

        root.addView(buildAutoUpdateCard())

        val actionRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        actionRow.addView(Button(this).apply {
            text = "+ ローカル辞書"
            setOnClickListener {
                importLauncher.launch(
                    arrayOf("text/*", "application/zip", "application/x-zip-compressed", "application/octet-stream", "*/*")
                )
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        actionRow.addView(Button(this).apply {
            text = "+ URLから追加"
            setOnClickListener { showAddUrlDialog() }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        root.addView(actionRow, LinearLayout.LayoutParams(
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

    private fun buildAutoUpdateCard(): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_bg),
                dp(12).toFloat()
            )
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        card.addView(TextView(this).apply {
            text = "辞書の自動更新（ETag / Last-Modified 差分判定）"
            textSize = 13.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        })
        val modes = AddonDictAutoUpdateMode.entries
        val spinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@AddonDictionaryActivity,
                android.R.layout.simple_spinner_dropdown_item,
                modes.map { it.displayLabel }
            )
            setSelection(modes.indexOf(prefs.addonDictAutoUpdateMode).coerceAtLeast(0))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    val chosen = modes[pos]
                    if (prefs.addonDictAutoUpdateMode != chosen) {
                        prefs.addonDictAutoUpdateMode = chosen
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        card.addView(spinner)

        updateStatusText = TextView(this).apply {
            text = formatLastCheckLabel()
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_sub))
            setPadding(0, dp(2), 0, dp(6))
        }
        card.addView(updateStatusText)

        card.addView(Button(this).apply {
            text = "導入済み辞書を今すぐ更新チェック"
            setOnClickListener {
                isEnabled = false
                updateStatusText.text = "確認中..."
                lifecycleScope.launch {
                    val summary = manager.checkAndUpdateInstalled(force = true) { msg ->
                        runOnUiThread { updateStatusText.text = msg }
                    }
                    isEnabled = true
                    if (summary.updatedCount > 0) {
                        syncToEngineAsync()
                    }
                    val statusMsg = when {
                        summary.checkedCount == 0 -> "更新対象のオンライン辞書がありません"
                        summary.updatedCount > 0 && summary.failedCount > 0 ->
                            "${summary.updatedCount} 件更新・${summary.failedCount} 件失敗"
                        summary.updatedCount > 0 -> "${summary.updatedCount} 件を更新しました"
                        summary.failedCount > 0 -> "確認失敗（${summary.failedCount} 件）"
                        else -> "すべて最新です（${summary.checkedCount} 件確認）"
                    }
                    updateStatusText.text = "$statusMsg・${formatLastCheckLabel()}"
                    toast(statusMsg)
                    render()
                }
            }
        })

        return card.apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(10) }
        }
    }

    private fun showAddUrlDialog() {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(12), dp(18), dp(4))
        }
        val titleInput = EditText(this).apply {
            hint = "辞書名（例: 新語カスタム辞書）"
            isSingleLine = true
        }
        val urlInput = EditText(this).apply {
            hint = "https://...（TSV / TXT / ZIP / SKK）"
            isSingleLine = true
        }
        box.addView(titleInput)
        box.addView(urlInput, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })

        AlertDialog.Builder(this)
            .setTitle("URLから追加辞書を登録")
            .setView(box)
            .setPositiveButton("追加") { _, _ ->
                val title = titleInput.text.toString().trim()
                val url = urlInput.text.toString().trim()
                if (url.isEmpty()) return@setPositiveButton
                updateStatusText.text = "URL辞書を取得中..."
                lifecycleScope.launch {
                    val res = manager.importFromCustomUrl(title, url) { pct ->
                        runOnUiThread {
                            updateStatusText.text = if (pct >= 90) "辞書を解析中..." else "取得中... ($pct%)"
                        }
                    }
                    res.onSuccess { item ->
                        syncToEngineAsync()
                        updateStatusText.text = "「${item.title}」を追加しました"
                        toast("「${item.title}」(${item.entryCount}件)を追加しました")
                        render()
                    }.onFailure { e ->
                        updateStatusText.text = "取得失敗: ${e.message}"
                        toast("取得失敗: ${e.message}")
                    }
                }
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun formatLastCheckLabel(): String {
        val ts = prefs.addonDictLastCheckMs
        return if (ts <= 0L) "最終チェック：未実施" else "最終チェック：${dateFmt.format(Date(ts))}"
    }

    private fun render() {
        val installed = manager.loadInstalled()
        val installedMap = installed.associateBy { it.id }

        installedHost.removeAllViews()
        if (installed.isEmpty()) {
            installedHost.addView(TextView(this).apply {
                text = "追加済みの辞書はありません。下のカタログまたはURLから追加できます。"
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
        val dateStr = if (item.lastUpdatedMs > 0L) "・更新: ${dateFmt.format(Date(item.lastUpdatedMs))}" else ""
        textCol.addView(TextView(this).apply {
            text = "${item.entryCount} 件・$sizeStr$dateStr\n${item.licenseNote}"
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
        val titleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(this).apply {
            text = "${spec.title}（${spec.sizeHint}）"
            textSize = 13.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_fg))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        if (spec.autoUpdateTag.isNotBlank()) {
            titleRow.addView(TextView(this).apply {
                text = spec.autoUpdateTag
                textSize = 10f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_accent_fg))
                background = EdgeToEdgeHelper.roundedCard(
                    ContextCompat.getColor(this@AddonDictionaryActivity, R.color.th_key_accent_bg),
                    dp(8).toFloat()
                )
                setPadding(dp(7), dp(2), dp(7), dp(2))
            })
        }
        card.addView(titleRow)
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
                            status.text = if (pct >= 90) "辞書を解析中..." else "ダウンロード中... ($pct%)"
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
