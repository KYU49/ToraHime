package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Typeface
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.util.TypedValue
import android.view.Gravity
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.nativebridge.ToraHimeNative

/**
 * Mozc-format TSV user dictionary editor with `抑制単語` (suppression word) support,
 * wildcard `*` reading suppression, search filter, and TSV file/clipboard import & export.
 */
class UserDictionaryActivity : AppCompatActivity() {

    private data class DictRow(
        var reading: String,
        var surface: String,
        var pos: String,
        var comment: String
    ) {
        val isSuppression: Boolean get() = pos == "抑制単語"
    }

    private val posOptions = listOf(
        "名詞", "固有名詞", "人名", "地名", "組織", "感動詞", "顔文字", "短縮よみ", "抑制単語"
    )

    private lateinit var prefs: PrefsStore
    private lateinit var listHost: LinearLayout
    private lateinit var countLabel: TextView
    private val entries = ArrayList<DictRow>()
    private var query: String = ""

    private val importLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            contentResolver.openInputStream(uri)?.bufferedReader(Charsets.UTF_8)?.use { it.readText() }
        }.onSuccess { text ->
            if (!text.isNullOrEmpty()) {
                promptImportMode(text)
            } else {
                toast("ファイルが空でした")
            }
        }.onFailure {
            toast("読み込みに失敗しました: ${it.message}")
        }
    }

    private val exportLauncher = registerForActivityResult(
        ActivityResultContracts.CreateDocument("text/tab-separated-values")
    ) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            val tsv = serializeTsv()
            contentResolver.openOutputStream(uri)?.bufferedWriter(Charsets.UTF_8)?.use { it.write(tsv) }
        }.onSuccess {
            toast("TSVを書き出しました")
        }.onFailure {
            toast("書き出しに失敗しました: ${it.message}")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        ToraHimeNative.ensureLoaded()
        val initialTsv = prefs.userDictTsv.orEmpty().ifBlank {
            if (ToraHimeNative.isLoaded()) ToraHimeNative.getUserDictTsv() else ""
        }
        entries.clear()
        entries.addAll(parseTsv(initialTsv))

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_bg))
            setPadding(dp(14), dp(10), dp(14), dp(24))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(Button(this).apply {
            text = "←"
            textSize = 18f
            setBackgroundColor(0x00000000)
            setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_fg))
            setOnClickListener { finish() }
        }, LinearLayout.LayoutParams(dp(44), dp(44)))
        header.addView(TextView(this).apply {
            text = "ユーザー辞書（Mozc形式）"
            textSize = 18.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_fg))
        })
        root.addView(header)

        root.addView(TextView(this).apply {
            text = "Mozcのタブ区切りTSV（読み・単語・品詞・コメント）に対応。品詞を「抑制単語」にすると誤変換候補を非表示にできます（読みを「*」にすると全読みで抑制）。"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(2), dp(4), dp(10))
        })

        val searchBox = EditText(this).apply {
            hint = "読み・単語・品詞・コメントで検索"
            setSingleLine(true)
            setPadding(dp(12), dp(9), dp(12), dp(9))
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_bg),
                dp(10).toFloat()
            )
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, a: Int) = Unit
                override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) = Unit
                override fun afterTextChanged(s: Editable?) {
                    query = s?.toString()?.trim().orEmpty()
                    renderList()
                }
            })
        }
        root.addView(searchBox, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(8) })

        val actionRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        actionRow.addView(Button(this).apply {
            text = "+ 単語を追加"
            setOnClickListener { openEntryDialog(null) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.2f).apply { marginEnd = dp(3) })
        actionRow.addView(Button(this).apply {
            text = "インポート"
            setOnClickListener { openImportChooser() }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginStart = dp(3)
            marginEnd = dp(3)
        })
        actionRow.addView(Button(this).apply {
            text = "エクスポート"
            setOnClickListener { openExportChooser() }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(3) })
        root.addView(actionRow)

        countLabel = TextView(this).apply {
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(8), dp(4), dp(4))
        }
        root.addView(countLabel)

        listHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val scroll = ScrollView(this).apply {
            addView(listHost)
        }
        root.addView(scroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f
        ))

        setContentView(root)
        EdgeToEdgeHelper.enable(this, root)
        renderList()
    }

    private fun parseTsv(tsv: String): List<DictRow> {
        val out = ArrayList<DictRow>()
        for (rawLine in tsv.lineSequence()) {
            val line = rawLine.trimEnd('\r')
            if (line.isBlank() || line.trimStart().startsWith("#")) continue
            val cols = line.split('\t')
            if (cols.size < 2) continue
            val reading = cols[0].trim()
            val surface = cols[1].trim()
            if (reading.isEmpty() || surface.isEmpty()) continue
            val pos = cols.getOrNull(2)?.trim().orEmpty().ifEmpty { "名詞" }
            val comment = cols.getOrNull(3)?.trim().orEmpty()
            out.add(DictRow(reading, surface, pos, comment))
        }
        return out
    }

    private fun serializeTsv(): String {
        val sb = StringBuilder()
        for (e in entries) {
            sb.append(e.reading).append('\t').append(e.surface).append('\t').append(e.pos)
            if (e.comment.isNotEmpty()) {
                sb.append('\t').append(e.comment)
            }
            sb.append('\n')
        }
        return sb.toString()
    }

    private fun persistAndSync() {
        val tsv = serializeTsv()
        prefs.userDictTsv = tsv
        if (ToraHimeNative.ensureLoaded()) {
            ToraHimeNative.setUserDictTsv(tsv)
        }
        renderList()
    }

    private fun renderList() {
        listHost.removeAllViews()
        val filtered = if (query.isEmpty()) {
            entries.withIndex().toList()
        } else {
            val q = query.lowercase()
            entries.withIndex().filter { (_, e) ->
                e.reading.lowercase().contains(q) ||
                    e.surface.lowercase().contains(q) ||
                    e.pos.lowercase().contains(q) ||
                    e.comment.lowercase().contains(q)
            }
        }
        val suppCount = entries.count { it.isSuppression }
        countLabel.text = "登録 ${entries.size} 件（抑制単語 $suppCount 件） / 表示 ${filtered.size} 件"

        if (filtered.isEmpty()) {
            listHost.addView(TextView(this).apply {
                text = if (entries.isEmpty()) "まだ単語が登録されていません。「+ 単語を追加」やMozc TSVのインポートから追加できます。" else "条件に一致する単語がありません。"
                textSize = 13f
                setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_sub))
                setPadding(dp(8), dp(20), dp(8), dp(20))
            })
            return
        }

        for ((idx, row) in filtered) {
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = EdgeToEdgeHelper.roundedCard(
                    ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_bg),
                    dp(12).toFloat()
                )
                setPadding(dp(12), dp(10), dp(8), dp(10))
                setOnClickListener { openEntryDialog(idx) }
            }
            val textCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            val topLine = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            topLine.addView(TextView(this).apply {
                text = "${row.reading}  →  ${row.surface}"
                textSize = 14.5f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_fg))
            }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            val badgeBg = if (row.isSuppression) 0xFFFCE8E6.toInt() else ContextCompat.getColor(this, R.color.th_key_accent_bg)
            val badgeFg = if (row.isSuppression) 0xFFC5221F.toInt() else ContextCompat.getColor(this, R.color.th_key_accent_fg)
            topLine.addView(TextView(this).apply {
                text = row.pos
                textSize = 10.5f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(badgeFg)
                background = EdgeToEdgeHelper.roundedCard(badgeBg, dp(8).toFloat())
                setPadding(dp(7), dp(2), dp(7), dp(2))
            })
            textCol.addView(topLine)
            if (row.comment.isNotEmpty()) {
                textCol.addView(TextView(this).apply {
                    text = row.comment
                    textSize = 11.5f
                    setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_sub))
                    setPadding(0, dp(2), 0, 0)
                })
            }
            card.addView(textCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            card.addView(Button(this).apply {
                text = "削除"
                textSize = 11.5f
                setBackgroundColor(0x00000000)
                setTextColor(0xFFC5221F.toInt())
                setOnClickListener {
                    if (idx in entries.indices) {
                        entries.removeAt(idx)
                        persistAndSync()
                    }
                }
            }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, dp(36)))

            listHost.addView(card, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(6) })
        }
    }

    private fun openEntryDialog(editIndex: Int?) {
        val existing = editIndex?.let { entries.getOrNull(it) }
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(10), dp(18), dp(4))
        }
        val readingEdit = EditText(this).apply {
            hint = "読み（抑制単語は * で全読み対象）"
            setText(existing?.reading.orEmpty())
            setSingleLine(true)
        }
        val surfaceEdit = EditText(this).apply {
            hint = "単語（変換後の表記）"
            setText(existing?.surface.orEmpty())
            setSingleLine(true)
        }
        val posSpinner = Spinner(this).apply {
            val allPos = if (existing != null && existing.pos !in posOptions) {
                listOf(existing.pos) + posOptions
            } else {
                posOptions
            }
            adapter = ArrayAdapter(this@UserDictionaryActivity, android.R.layout.simple_spinner_dropdown_item, allPos)
            val selIdx = allPos.indexOf(existing?.pos ?: "名詞").coerceAtLeast(0)
            setSelection(selIdx)
        }
        val commentEdit = EditText(this).apply {
            hint = "コメント（任意）"
            setText(existing?.comment.orEmpty())
            setSingleLine(true)
        }
        box.addView(readingEdit)
        box.addView(surfaceEdit)
        box.addView(posSpinner)
        box.addView(commentEdit)

        AlertDialog.Builder(this)
            .setTitle(if (existing == null) "単語を追加" else "単語を編集")
            .setView(box)
            .setPositiveButton("保存") { _, _ ->
                val r = readingEdit.text.toString().trim()
                val s = surfaceEdit.text.toString().trim()
                val p = posSpinner.selectedItem?.toString().orEmpty().ifEmpty { "名詞" }
                val c = commentEdit.text.toString().trim()
                if (r.isEmpty() || s.isEmpty()) {
                    toast("読みと単語を入力してください")
                    return@setPositiveButton
                }
                if (editIndex != null && editIndex in entries.indices) {
                    entries[editIndex] = DictRow(r, s, p, c)
                } else {
                    entries.add(0, DictRow(r, s, p, c))
                }
                persistAndSync()
                toast("保存しました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun openImportChooser() {
        val items = arrayOf("TSVファイルを選択", "TSVテキストを貼り付け")
        AlertDialog.Builder(this)
            .setTitle("TSVインポート")
            .setItems(items) { _, which ->
                if (which == 0) {
                    importLauncher.launch(arrayOf("text/*", "*/*"))
                } else {
                    val edit = EditText(this).apply {
                        hint = "読み\t単語\t品詞\tコメント"
                        minLines = 6
                        textSize = 12f
                    }
                    AlertDialog.Builder(this)
                        .setTitle("Mozc TSVを貼り付け")
                        .setView(edit)
                        .setPositiveButton("次へ") { _, _ ->
                            val raw = edit.text.toString()
                            if (raw.isNotBlank()) promptImportMode(raw)
                        }
                        .setNegativeButton("キャンセル", null)
                        .show()
                }
            }
            .show()
    }

    private fun promptImportMode(tsvText: String) {
        val parsed = parseTsv(tsvText)
        if (parsed.isEmpty()) {
            toast("有効な行が見つかりませんでした")
            return
        }
        AlertDialog.Builder(this)
            .setTitle("${parsed.size} 件を読み込みます")
            .setMessage("既存の登録に追加（マージ）しますか？それともすべて置き換えますか？")
            .setPositiveButton("追加（マージ）") { _, _ ->
                entries.addAll(parsed)
                persistAndSync()
                toast("${parsed.size} 件を追加しました")
            }
            .setNeutralButton("置き換え") { _, _ ->
                entries.clear()
                entries.addAll(parsed)
                persistAndSync()
                toast("${parsed.size} 件で置き換えました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun openExportChooser() {
        val items = arrayOf("TSVファイルとして保存", "クリップボードにコピー")
        AlertDialog.Builder(this)
            .setTitle("TSVエクスポート")
            .setItems(items) { _, which ->
                if (which == 0) {
                    exportLauncher.launch("torahime_user_dict.tsv")
                } else {
                    val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                    cm?.setPrimaryClip(ClipData.newPlainText("torahime_user_dict", serializeTsv()))
                    toast("クリップボードにコピーしました")
                }
            }
            .show()
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
