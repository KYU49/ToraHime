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
import android.view.View
import android.widget.AdapterView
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

    private val posOptions = listOf(
        "名詞", "固有名詞", "人名", "地名", "組織", "感動詞", "顔文字", "短縮よみ", "抑制単語"
    )

    private lateinit var prefs: PrefsStore
    private lateinit var listHost: LinearLayout
    private lateinit var countLabel: TextView
    private val entries = ArrayList<UserDictionaryCodec.UserDictRow>()
    private var query: String = ""

    private val importLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri == null) return@registerForActivityResult
        runCatching {
            contentResolver.openInputStream(uri)?.use { it.readBytes() }
        }.onSuccess { bytes ->
            if (bytes != null && bytes.isNotEmpty()) {
                val parsed = UserDictionaryCodec.parseImportBytes(bytes)
                promptImportMode(parsed)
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
            val tsv = UserDictionaryCodec.serializeMozcTsv(entries)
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
        entries.addAll(UserDictionaryCodec.parseDictionaryText(initialTsv))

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
            text = "Mozc TSV・Gboard辞書（ZIP含む）・SKK形式に対応。品詞「顔文字」は記号パレットの顔文字欄に追加され、読みを空欄にすると変換辞書では無視されます。「抑制単語」は誤変換候補を非表示にできます（読み「*」で全読み抑制）。"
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

    private fun serializeTsv(): String = UserDictionaryCodec.serializeMozcTsv(entries)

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
                text = if (entries.isEmpty()) "まだ単語が登録されていません。「+ 単語を追加」やTSV/ZIP/SKKインポートから追加できます。" else "条件に一致する単語がありません。"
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
                setPadding(dp(10), dp(10), dp(6), dp(10))
                setOnClickListener { openEntryDialog(idx) }
            }
            val badgeBg = if (row.isSuppression) 0xFFFCE8E6.toInt() else ContextCompat.getColor(this, R.color.th_key_accent_bg)
            val badgeFg = if (row.isSuppression) 0xFFC5221F.toInt() else ContextCompat.getColor(this, R.color.th_key_accent_fg)
            card.addView(TextView(this).apply {
                text = UserDictionaryCodec.abbreviatePos(row.pos)
                textSize = 10.5f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                minWidth = dp(40)
                setTextColor(badgeFg)
                background = EdgeToEdgeHelper.roundedCard(badgeBg, dp(8).toFloat())
                setPadding(dp(6), dp(3), dp(6), dp(3))
            }, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { marginEnd = dp(10) })

            val textCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            textCol.addView(TextView(this).apply {
                text = row.surface
                textSize = 16f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_fg))
            })
            val readingLabel = when {
                row.reading.isNotEmpty() -> row.reading
                row.isSuppression -> "*"
                else -> "(読みなし・顔文字欄のみ)"
            }
            val subText = if (row.comment.isNotEmpty()) "$readingLabel ・ ${row.comment}" else readingLabel
            textCol.addView(TextView(this).apply {
                text = subText
                textSize = 11.5f
                setTextColor(ContextCompat.getColor(this@UserDictionaryActivity, R.color.th_key_sub))
                setPadding(0, dp(2), 0, 0)
            })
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
            setText(existing?.reading.orEmpty())
            setSingleLine(true)
        }
        val surfaceEdit = EditText(this).apply {
            hint = "単語（変換後の表記）"
            setText(existing?.surface.orEmpty())
            setSingleLine(true)
        }
        val allPos = if (existing != null && existing.pos !in posOptions) {
            listOf(existing.pos) + posOptions
        } else {
            posOptions
        }
        fun updateReadingHint(selectedPos: String) {
            readingEdit.hint = when (selectedPos) {
                "顔文字" -> "読み（任意・空欄なら顔文字欄のみに追加）"
                "抑制単語" -> "読み（* で全読み対象）"
                else -> "読み（ひらがな・カタカナ）"
            }
        }
        val posSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@UserDictionaryActivity, android.R.layout.simple_spinner_dropdown_item, allPos)
            val selIdx = allPos.indexOf(existing?.pos ?: "名詞").coerceAtLeast(0)
            setSelection(selIdx)
            updateReadingHint(allPos[selIdx])
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    updateReadingHint(allPos.getOrElse(position) { "名詞" })
                }

                override fun onNothingSelected(parent: AdapterView<*>?) = Unit
            }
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
                val allowsEmptyReading = (p == "顔文字")
                if (s.isEmpty() || (!allowsEmptyReading && r.isEmpty())) {
                    toast(if (allowsEmptyReading) "顔文字（単語）を入力してください" else "読みと単語を入力してください")
                    return@setPositiveButton
                }
                if (editIndex != null && editIndex in entries.indices) {
                    entries[editIndex] = UserDictionaryCodec.UserDictRow(r, s, p, c)
                } else {
                    entries.add(0, UserDictionaryCodec.UserDictRow(r, s, p, c))
                }
                persistAndSync()
                toast("保存しました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun openImportChooser() {
        val items = arrayOf("ファイルを選択（TSV / TXT / ZIP / SKK）", "辞書テキストを貼り付け")
        AlertDialog.Builder(this)
            .setTitle("辞書インポート")
            .setItems(items) { _, which ->
                if (which == 0) {
                    importLauncher.launch(
                        arrayOf("text/*", "application/zip", "application/x-zip-compressed", "application/octet-stream", "*/*")
                    )
                } else {
                    val edit = EditText(this).apply {
                        hint = "読み\t単語\t品詞\tコメント"
                        minLines = 6
                        textSize = 12f
                    }
                    AlertDialog.Builder(this)
                        .setTitle("辞書テキストを貼り付け")
                        .setView(edit)
                        .setPositiveButton("次へ") { _, _ ->
                            val raw = edit.text.toString()
                            if (raw.isNotBlank()) promptImportMode(UserDictionaryCodec.parseDictionaryText(raw))
                        }
                        .setNegativeButton("キャンセル", null)
                        .show()
                }
            }
            .show()
    }

    private fun promptImportMode(parsed: List<UserDictionaryCodec.UserDictRow>) {
        if (parsed.isEmpty()) {
            toast("有効な行が見つかりませんでした")
            return
        }
        AlertDialog.Builder(this)
            .setTitle("${parsed.size} 件を読み込みます")
            .setMessage("既存の登録に追加（重複除外マージ）しますか？それともすべて置き換えますか？")
            .setPositiveButton("追加（マージ）") { _, _ ->
                val merged = UserDictionaryCodec.mergeDeduplicated(entries, parsed)
                val added = merged.size - entries.size
                entries.clear()
                entries.addAll(merged)
                persistAndSync()
                toast("${added} 件を追加しました（重複スキップ ${parsed.size - added} 件）")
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
