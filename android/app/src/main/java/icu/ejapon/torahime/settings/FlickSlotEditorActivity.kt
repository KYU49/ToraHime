package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.graphics.Typeface
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.GridLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import icu.ejapon.torahime.nativebridge.ToraHimeNative

/**
 * Visual 12-key flick empty-slot editor.
 * Shows the 5x4 keyboard visually with `空きN` badges and a 5-way cross editor with quick symbol chips.
 */
class FlickSlotEditorActivity : AppCompatActivity() {

    private lateinit var prefs: PrefsStore
    private lateinit var gridContainer: LinearLayout
    private lateinit var editorCard: LinearLayout
    private var selectedKeyId: String = "ya"
    private lateinit var layoutSpec: KeyboardLayoutSpec

    private val quickSymbols = listOf("「", "」", "(", ")", "ー", "〜", "・", "、", "。", "！", "？", "＠")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        ToraHimeNative.ensureLoaded()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_bg))
            val p = dp(16)
            setPadding(p, dp(10), p, dp(24))
        }

        // Header
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        header.addView(Button(this).apply {
            text = "←"
            textSize = 18f
            setBackgroundColor(0x00000000)
            setTextColor(ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_fg))
            setOnClickListener { finish() }
        }, LinearLayout.LayoutParams(dp(44), dp(44)))
        header.addView(TextView(this).apply {
            text = "フリックの空き枠カスタム"
            textSize = 19f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_fg))
        })
        root.addView(header)

        root.addView(TextView(this).apply {
            text = "キーをタップして、空いている上下左右のフリックに好きな文字や記号を割り当てられます。"
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(4), dp(4), dp(12))
        })

        gridContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_bar_bg),
                dp(14).toFloat()
            )
            val p = dp(8)
            setPadding(p, p, p, p)
        }
        root.addView(gridContainer)

        editorCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            val p = dp(14)
            setPadding(p, p, p, p)
        }
        root.addView(editorCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(14) })

        root.addView(Button(this).apply {
            text = "初期配列に戻す"
            setOnClickListener {
                AlertDialog.Builder(this@FlickSlotEditorActivity)
                    .setTitle("12キー配列をリセット")
                    .setMessage("カスタマイズしたフリック割り当てを初期状態に戻しますか？")
                    .setPositiveButton("戻す") { _, _ ->
                        prefs.custom12KeyLayoutJson = null
                        val fresh = prefs.load12KeyLayoutJson()
                        ToraHimeNative.setLayoutJson("12key", fresh)
                        reloadAndRender()
                        Toast.makeText(this@FlickSlotEditorActivity, "初期配列に戻しました", Toast.LENGTH_SHORT).show()
                    }
                    .setNegativeButton("キャンセル", null)
                    .show()
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(14) })

        val scroll = ScrollView(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_bg))
            addView(root)
        }
        setContentView(scroll)
        EdgeToEdgeHelper.enable(this, scroll)

        reloadAndRender()
    }

    private fun reloadAndRender() {
        layoutSpec = ConversionStateParser.parseLayout(prefs.load12KeyLayoutJson())
        if (layoutSpec.findKey(selectedKeyId)?.flick == null) {
            selectedKeyId = layoutSpec.keys.firstOrNull { it.flick != null }?.id ?: ""
        }
        renderMiniGrid()
        renderFiveWayEditor()
    }

    private fun emptyCount(key: KeySpec): Int {
        val fm = key.flick ?: return 0
        var c = 0
        if (fm.left == null) c++
        if (fm.up == null) c++
        if (fm.right == null) c++
        if (fm.down == null) c++
        return c
    }

    private fun renderMiniGrid() {
        gridContainer.removeAllViews()
        val accentBg = ContextCompat.getColor(this, R.color.th_key_accent_bg)
        val keyBg = ContextCompat.getColor(this, R.color.th_key_bg)
        val fnBg = ContextCompat.getColor(this, R.color.th_key_fn_bg)
        val fg = ContextCompat.getColor(this, R.color.th_key_fg)
        val accentFg = ContextCompat.getColor(this, R.color.th_key_accent_fg)

        for (rowIdx in 0 until 4) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
            }
            for (colIdx in 0 until 5) {
                val cx = colIdx * 0.20f + 0.10f
                val cy = rowIdx * 0.25f + 0.125f
                val key = layoutSpec.keys.firstOrNull { it.rect.contains(cx, cy) }
                val cell = LinearLayout(this).apply {
                    orientation = LinearLayout.VERTICAL
                    gravity = Gravity.CENTER
                    val isSelected = key != null && key.id == selectedKeyId
                    val hasFlick = key?.flick != null
                    background = EdgeToEdgeHelper.roundedCard(
                        when {
                            isSelected -> accentBg
                            hasFlick -> keyBg
                            else -> fnBg
                        },
                        dp(8).toFloat(),
                        strokeColor = if (isSelected) accentFg else 0,
                        strokePx = if (isSelected) dp(2) else 0
                    )
                    if (key != null && hasFlick) {
                        setOnClickListener {
                            selectedKeyId = key.id
                            renderMiniGrid()
                            renderFiveWayEditor()
                        }
                    } else {
                        alpha = 0.5f
                    }
                }
                val lbl = TextView(this).apply {
                    text = key?.label.orEmpty()
                    textSize = if ((key?.label?.length ?: 0) >= 3) 11f else 15f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(fg)
                }
                cell.addView(lbl)
                val empties = key?.let { emptyCount(it) } ?: 0
                if (empties > 0) {
                    cell.addView(TextView(this).apply {
                        text = "空き$empties"
                        textSize = 9.5f
                        typeface = Typeface.DEFAULT_BOLD
                        setTextColor(accentFg)
                    })
                }
                row.addView(cell, LinearLayout.LayoutParams(0, dp(52), 1f).apply {
                    val m = dp(2)
                    setMargins(m, m, m, m)
                })
            }
            gridContainer.addView(row)
        }
    }

    private fun renderFiveWayEditor() {
        editorCard.removeAllViews()
        val key = layoutSpec.findKey(selectedKeyId) ?: return
        val fm = key.flick ?: return
        val fg = ContextCompat.getColor(this, R.color.th_key_fg)
        val sub = ContextCompat.getColor(this, R.color.th_key_sub)

        editorCard.addView(TextView(this).apply {
            text = "「${key.label}」キーのフリック割り当て"
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(fg)
        })
        editorCard.addView(TextView(this).apply {
            text = "＋枠をタップして文字を追加、設定済みの枠をタップして変更・削除できます。"
            textSize = 12f
            setTextColor(sub)
            setPadding(0, dp(2), 0, dp(12))
        })

        fun slotButton(dir: FlickDirection, enabled: Boolean = true): LinearLayout {
            val currentLabel = fm.labelFor(dir)
            val isEmpty = currentLabel.isNullOrEmpty()
            return LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER
                val bg = when {
                    !enabled -> ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_bar_bg)
                    isEmpty -> ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_accent_bg)
                    else -> ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_fn_bg)
                }
                background = EdgeToEdgeHelper.roundedCard(
                    bg,
                    dp(10).toFloat(),
                    strokeColor = if (isEmpty && enabled) ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_divider) else 0,
                    strokePx = if (isEmpty && enabled) dp(1) else 0
                )
                setPadding(dp(6), dp(8), dp(6), dp(8))
                if (enabled) {
                    setOnClickListener { openAssignDialog(key, dir, currentLabel) }
                }
                addView(TextView(this@FlickSlotEditorActivity).apply {
                    text = dir.jaLabel
                    textSize = 10f
                    setTextColor(sub)
                })
                addView(TextView(this@FlickSlotEditorActivity).apply {
                    text = if (isEmpty) "＋" else currentLabel
                    textSize = if (isEmpty) 20f else 16f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(
                        if (isEmpty) ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_accent_fg)
                        else fg
                    )
                })
            }
        }

        val grid = GridLayout(this).apply {
            rowCount = 3
            columnCount = 3
        }
        fun place(view: android.view.View, row: Int, col: Int) {
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(row, 1f),
                GridLayout.spec(col, 1f)
            ).apply {
                width = 0
                height = dp(60)
                setMargins(dp(4), dp(4), dp(4), dp(4))
            }
            grid.addView(view, lp)
        }
        place(TextView(this), 0, 0)
        place(slotButton(FlickDirection.UP), 0, 1)
        place(TextView(this), 0, 2)
        place(slotButton(FlickDirection.LEFT), 1, 0)
        place(slotButton(FlickDirection.CENTER, enabled = false), 1, 1)
        place(slotButton(FlickDirection.RIGHT), 1, 2)
        place(TextView(this), 2, 0)
        place(slotButton(FlickDirection.DOWN), 2, 1)
        place(TextView(this), 2, 2)

        editorCard.addView(grid, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))
    }

    private fun openAssignDialog(key: KeySpec, dir: FlickDirection, currentLabel: String?) {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(10), dp(18), dp(6))
        }
        val input = EditText(this).apply {
            hint = "入力する文字（例：「 や 、）"
            setText(currentLabel.orEmpty())
        }
        box.addView(input)
        box.addView(TextView(this).apply {
            text = "よく使う記号（タップで入力）"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_sub))
            setPadding(0, dp(10), 0, dp(6))
        })

        // 2 rows of quick symbol chips
        for (chunk in quickSymbols.chunked(6)) {
            val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            for (sym in chunk) {
                row.addView(TextView(this).apply {
                    text = sym
                    textSize = 16f
                    gravity = Gravity.CENTER
                    background = EdgeToEdgeHelper.roundedCard(
                        ContextCompat.getColor(this@FlickSlotEditorActivity, R.color.th_key_fn_bg),
                        dp(8).toFloat()
                    )
                    setPadding(0, dp(7), 0, dp(7))
                    setOnClickListener {
                        input.setText(sym)
                        input.setSelection(sym.length)
                    }
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    setMargins(dp(2), dp(2), dp(2), dp(2))
                })
            }
            box.addView(row)
        }

        AlertDialog.Builder(this)
            .setTitle("「${key.label}」の${dir.jaLabel}フリック")
            .setView(box)
            .setPositiveButton("保存") { _, _ ->
                val value = input.text.toString()
                val updated = ConversionStateParser.assignFlickSlotInJson(
                    prefs.load12KeyLayoutJson(),
                    key.id,
                    dir,
                    value.takeIf { it.isNotEmpty() }
                )
                prefs.custom12KeyLayoutJson = updated
                ToraHimeNative.setLayoutJson("12key", updated)
                reloadAndRender()
            }
            .setNeutralButton("空きに戻す") { _, _ ->
                val updated = ConversionStateParser.assignFlickSlotInJson(
                    prefs.load12KeyLayoutJson(),
                    key.id,
                    dir,
                    null
                )
                prefs.custom12KeyLayoutJson = updated
                ToraHimeNative.setLayoutJson("12key", updated)
                reloadAndRender()
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
