package icu.ejapon.torahime.settings

import android.graphics.Typeface
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import org.json.JSONObject

/**
 * Mozc-style per-symbol, per-state (`変換中` / `変換前` / `英語時`) half/full-width configuration UI.
 * Matches all 23 groups in Rust `symbol_width::ALL_SYMBOL_KEYS` and strictly excludes `ー` (U+30FC).
 */
class SymbolWidthSettingsActivity : AppCompatActivity() {

    private data class SymbolGroupMeta(val key: String, val label: String, val example: String)

    private val groups = listOf(
        SymbolGroupMeta("paren", "丸括弧", "() / （）"),
        SymbolGroupMeta("square", "角括弧", "[] / ［］"),
        SymbolGroupMeta("curly", "波括弧", "{} / ｛｝"),
        SymbolGroupMeta("angle", "山括弧", "<> / ＜＞"),
        SymbolGroupMeta("exclamation", "感嘆符", "! / ！"),
        SymbolGroupMeta("question", "疑問符", "? / ？"),
        SymbolGroupMeta("period", "句点・ピリオド", ". / 。"),
        SymbolGroupMeta("comma", "読点・カンマ", ", / 、"),
        SymbolGroupMeta("colon", "コロン", ": / ："),
        SymbolGroupMeta("semicolon", "セミコロン", "; / ；"),
        SymbolGroupMeta("slash", "スラッシュ", "/ / ／"),
        SymbolGroupMeta("tilde", "波線", "~ / 〜"),
        SymbolGroupMeta("at", "アットマーク", "@ / ＠"),
        SymbolGroupMeta("hash", "シャープ", "# / ＃"),
        SymbolGroupMeta("percent", "パーセント", "% / ％"),
        SymbolGroupMeta("ampersand", "アンパサンド", "& / ＆"),
        SymbolGroupMeta("plus", "プラス", "+ / ＋"),
        SymbolGroupMeta("minus", "マイナス", "- / －"),
        SymbolGroupMeta("equals", "イコール", "= / ＝"),
        SymbolGroupMeta("asterisk", "アスタリスク", "* / ＊"),
        SymbolGroupMeta("space", "スペース", "半角 / 全角"),
        SymbolGroupMeta("digits", "数字", "0-9 / ０-９"),
        SymbolGroupMeta("alphabets", "英字", "A-Z / Ａ-Ｚ")
    )

    private val cycleOrder = listOf("full_width", "half_width", "remember", "as_is")
    private val stateKeys = listOf("composing" to "変換中", "pre_composition" to "変換前", "english" to "英語時")

    private lateinit var prefs: PrefsStore
    private lateinit var rowsHost: LinearLayout
    private var configJson: JSONObject = JSONObject()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        ToraHimeNative.ensureLoaded()
        loadConfig()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_bg))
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
            setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_fg))
            setOnClickListener { finish() }
        }, LinearLayout.LayoutParams(dp(44), dp(44)))
        header.addView(TextView(this).apply {
            text = "記号の半角・全角設定"
            textSize = 18.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_fg))
        })
        root.addView(header)

        root.addView(TextView(this).apply {
            text = "Mozcのように状態別（変換中・変換前・英語時）で全角／半角／記憶／そのままを切り替えできます。タップするたびに切替わります。※長音符「ー」は常に変換対象外です。"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(2), dp(4), dp(10))
        })

        val presetRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        presetRow.addView(Button(this).apply {
            text = "Mozc標準"
            setOnClickListener { applyPreset("mozc") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(3) })
        presetRow.addView(Button(this).apply {
            text = "すべて全角"
            setOnClickListener { applyPreset("full_width") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
            marginStart = dp(3)
            marginEnd = dp(3)
        })
        presetRow.addView(Button(this).apply {
            text = "すべて半角"
            setOnClickListener { applyPreset("half_width") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(3) })
        root.addView(presetRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(8) })

        // Column header
        val colHeader = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(10), dp(4), dp(10), dp(4))
        }
        colHeader.addView(TextView(this).apply {
            text = "記号グループ"
            textSize = 11.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_sub))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.35f))
        for ((_, label) in stateKeys) {
            colHeader.addView(TextView(this).apply {
                text = label
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_sub))
            }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        }
        root.addView(colHeader)

        rowsHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val scroll = ScrollView(this).apply { addView(rowsHost) }
        root.addView(scroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f
        ))

        setContentView(root)
        EdgeToEdgeHelper.enable(this, root)
        renderRows()
    }

    private fun loadConfig() {
        val raw = prefs.symbolWidthConfigJson?.takeIf { it.isNotBlank() }
            ?: if (ToraHimeNative.isLoaded()) ToraHimeNative.getSymbolWidthConfigJson() else ""
        configJson = runCatching { JSONObject(raw) }.getOrNull() ?: buildPresetJson("mozc")
        if (!configJson.has("rules")) {
            configJson = buildPresetJson("mozc")
        }
        if (!configJson.has("remembered_full")) {
            configJson.put("remembered_full", JSONObject())
        }
    }

    private fun buildPresetJson(mode: String): JSONObject {
        val rules = JSONObject()
        val mozcRemember = setOf("paren", "exclamation", "question")
        val mozcFull = setOf("square", "curly", "angle", "period", "comma", "tilde")
        for (g in groups) {
            val (comp, pre, en) = when (mode) {
                "full_width" -> Triple("full_width", "full_width", "full_width")
                "half_width" -> Triple("half_width", "half_width", "half_width")
                else -> when {
                    g.key in mozcRemember -> Triple("remember", "remember", "half_width")
                    g.key in mozcFull -> Triple("full_width", "full_width", "half_width")
                    else -> Triple("half_width", "half_width", "half_width")
                }
            }
            rules.put(
                g.key,
                JSONObject().apply {
                    put("composing", comp)
                    put("pre_composition", pre)
                    put("english", en)
                }
            )
        }
        return JSONObject().apply {
            put("rules", rules)
            put("remembered_full", JSONObject())
        }
    }

    private fun applyPreset(mode: String) {
        val remembered = configJson.optJSONObject("remembered_full") ?: JSONObject()
        configJson = buildPresetJson(mode).apply {
            put("remembered_full", JSONObject(remembered.toString()))
        }
        saveAndSync()
        val label = when (mode) {
            "full_width" -> "すべて全角にしました"
            "half_width" -> "すべて半角にしました"
            else -> "Mozc標準に戻しました"
        }
        Toast.makeText(this, label, Toast.LENGTH_SHORT).show()
    }

    private fun saveAndSync() {
        val serialized = configJson.toString(2)
        prefs.symbolWidthConfigJson = serialized
        if (ToraHimeNative.ensureLoaded()) {
            ToraHimeNative.setSymbolWidthConfigJson(serialized)
        }
        renderRows()
    }

    private fun ruleLabel(rule: String): String = when (rule) {
        "full_width" -> "全角"
        "half_width" -> "半角"
        "remember" -> "記憶"
        else -> "そのまま"
    }

    private fun ruleColors(rule: String): Pair<Int, Int> = when (rule) {
        "full_width" -> 0xFFD3E3FD.toInt() to 0xFF0B57D0.toInt()
        "half_width" -> 0xFFD4EDDA.toInt() to 0xFF155724.toInt()
        "remember" -> 0xFFFFF3CD.toInt() to 0xFF7A4F01.toInt()
        else -> ContextCompat.getColor(this, R.color.th_bar_bg) to ContextCompat.getColor(this, R.color.th_key_fg)
    }

    private fun renderRows() {
        rowsHost.removeAllViews()
        val rules = configJson.optJSONObject("rules") ?: JSONObject().also { configJson.put("rules", it) }
        for (g in groups) {
            val gObj = rules.optJSONObject(g.key) ?: JSONObject().apply {
                put("composing", "half_width")
                put("pre_composition", "half_width")
                put("english", "half_width")
            }.also { rules.put(g.key, it) }

            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = EdgeToEdgeHelper.roundedCard(
                    ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_bg),
                    dp(10).toFloat()
                )
                setPadding(dp(10), dp(8), dp(6), dp(8))
            }
            val metaCol = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            metaCol.addView(TextView(this).apply {
                text = g.label
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_fg))
            })
            metaCol.addView(TextView(this).apply {
                text = g.example
                textSize = 11f
                setTextColor(ContextCompat.getColor(this@SymbolWidthSettingsActivity, R.color.th_key_sub))
            })
            row.addView(metaCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.35f))

            for ((stateKey, _) in stateKeys) {
                val cur = gObj.optString(stateKey, "as_is")
                val (bg, fg) = ruleColors(cur)
                val pill = TextView(this).apply {
                    text = ruleLabel(cur)
                    textSize = 11f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(fg)
                    background = EdgeToEdgeHelper.roundedCard(bg, dp(8).toFloat())
                    setPadding(dp(4), dp(8), dp(4), dp(8))
                    setOnClickListener {
                        val nextIdx = (cycleOrder.indexOf(cur) + 1) % cycleOrder.size
                        gObj.put(stateKey, cycleOrder[nextIdx])
                        saveAndSync()
                    }
                }
                row.addView(pill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = dp(2)
                    marginEnd = dp(2)
                })
            }
            rowsHost.addView(row, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(5) })
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
