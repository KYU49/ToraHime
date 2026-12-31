package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Typeface
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.clipboard.ClipboardEntry
import icu.ejapon.torahime.clipboard.ClipboardPolicy

/**
 * Compact 248dp clipboard history panel opened from the `📋` button in `LiveConversionBarView`.
 * Separates pinned long-term items (`📌 ピン留め`) from expiring/count-capped recent copies.
 */
class ClipboardPanelView(context: Context) : LinearLayout(context) {
    var onInsertText: ((String) -> Unit)? = null
    var onTogglePin: ((String) -> Unit)? = null
    var onDeleteItem: ((String) -> Unit)? = null
    var onClearUnpinned: (() -> Unit)? = null
    var onClose: (() -> Unit)? = null

    private val titleView: TextView
    private val listContainer: LinearLayout

    init {
        orientation = VERTICAL
        setBackgroundColor(ContextCompat.getColor(context, R.color.th_bg))

        val header = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(4), dp(8), dp(4))
        }
        val backBtn = TextView(context).apply {
            text = context.getString(R.string.back_to_keyboard)
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_fg))
            setPadding(dp(8), dp(6), dp(8), dp(6))
            setOnClickListener { onClose?.invoke() }
        }
        titleView = TextView(context).apply {
            text = "クリップボード"
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
        }
        val clearBtn = TextView(context).apply {
            text = "履歴消去"
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
            setPadding(dp(8), dp(6), dp(8), dp(6))
            setOnClickListener { onClearUnpinned?.invoke() }
        }
        header.addView(backBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(34)))
        header.addView(titleView, LayoutParams(0, dp(34), 1f))
        header.addView(clearBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(34)))
        addView(header)

        listContainer = LinearLayout(context).apply {
            orientation = VERTICAL
            setPadding(dp(8), dp(2), dp(8), dp(10))
        }
        val scroll = ScrollView(context).apply {
            addView(listContainer)
        }
        addView(scroll, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
    }

    fun refresh(entries: List<ClipboardEntry>, policy: ClipboardPolicy) {
        val pinned = entries.filter { it.pinned }
        val recent = entries.filterNot { it.pinned }
        titleView.text = "クリップボード（${policy.summaryText()} / 📌${pinned.size}）"

        listContainer.removeAllViews()
        if (entries.isEmpty()) {
            listContainer.addView(TextView(context).apply {
                text = "コピーしたテキストがここに表示されます。\nピン留め(📌)すると期間・個数制限の対象外になり長期保存されます。"
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
                setPadding(dp(12), dp(36), dp(12), dp(12))
            })
            return
        }

        if (pinned.isNotEmpty()) {
            listContainer.addView(sectionLabel("📌 ピン留め（長期保存）"))
            pinned.forEach { listContainer.addView(buildItemRow(it)) }
        }
        if (recent.isNotEmpty()) {
            listContainer.addView(sectionLabel("最近のコピー（${policy.summaryText()}）"))
            recent.forEach { listContainer.addView(buildItemRow(it)) }
        }
    }

    private fun sectionLabel(text: String): TextView = TextView(context).apply {
        this.text = text
        textSize = 11f
        typeface = Typeface.DEFAULT_BOLD
        setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
        setPadding(dp(4), dp(6), dp(4), dp(4))
    }

    private fun buildItemRow(entry: ClipboardEntry): View {
        val bgColor = if (entry.pinned) {
            ContextCompat.getColor(context, R.color.th_key_accent_bg)
        } else {
            ContextCompat.getColor(context, R.color.th_key_bg)
        }
        val fg = ContextCompat.getColor(context, R.color.th_key_fg)
        val sub = ContextCompat.getColor(context, R.color.th_key_sub)

        return LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = RoundedPillDrawable(bgColor, dp(10).toFloat())
            setPadding(dp(10), dp(6), dp(4), dp(6))
            setOnClickListener { onInsertText?.invoke(entry.text) }

            val textTv = TextView(context).apply {
                text = entry.text.replace('\n', '↵')
                textSize = 14f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setTextColor(fg)
            }
            val pinBtn = TextView(context).apply {
                text = "📌"
                textSize = 15f
                alpha = if (entry.pinned) 1.0f else 0.4f
                gravity = Gravity.CENTER
                contentDescription = if (entry.pinned) "ピン解除" else "ピン留め"
                setOnClickListener { onTogglePin?.invoke(entry.id) }
            }
            val delBtn = TextView(context).apply {
                text = "✕"
                textSize = 14f
                gravity = Gravity.CENTER
                setTextColor(sub)
                contentDescription = "削除"
                setOnClickListener { onDeleteItem?.invoke(entry.id) }
            }

            addView(textTv, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
            addView(pinBtn, LayoutParams(dp(36), dp(36)))
            addView(delBtn, LayoutParams(dp(32), dp(36)))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(5)
            }
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
