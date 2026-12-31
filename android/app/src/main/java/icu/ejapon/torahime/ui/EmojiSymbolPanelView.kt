package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Typeface
import android.util.TypedValue
import android.view.Gravity
import android.widget.GridLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R

/**
 * Symbol & Emoji picker opened from the full 1-cell `☆123` key:
 * - Tap `☆123` -> Symbols tab
 * - Long-press `☆123` -> Emoji tab
 */
class EmojiSymbolPanelView(context: Context) : LinearLayout(context) {
    var onInsertText: ((String) -> Unit)? = null
    var onBackspace: (() -> Unit)? = null
    var onClose: (() -> Unit)? = null

    private val grid: GridLayout
    private val symTab: TextView
    private val emojiTab: TextView
    private var showingEmoji = false

    private val symbols = listOf(
        "、", "。", "！", "？", "「", "」", "『", "』",
        "（", "）", "【", "】", "・", "〜", "…", "ー",
        "：", "；", "＠", "＃", "％", "＆", "＊", "＋",
        "−", "＝", "／", "＼", "｜", "＿", "＾", "＄",
        "★", "☆", "♪", "♡", "→", "←", "↑", "↓",
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
        ".", ",", "!", "?", "(", ")", "[", "]", "\"", "'"
    )

    private val emojis = listOf(
        "😀", "😄", "😊", "🥰", "😂", "🤣", "😉", "🤔",
        "😮", "😢", "😭", "😅", "🙏", "👍", "👏", "🎉",
        "🔥", "✨", "❤️", "💙", "⭐", "🌟", "🌸", "🍀",
        "☕", "🍵", "🍜", "🍣", "🍰", "🎵", "💡", "💻",
        "📱", "🚀", "🐯", "🐱", "🐶", "🐼", "🦊", "☀️",
        "🌧️", "🌈", "⛩️", "🗾", "📝", "✅", "⚠️", "❓"
    )

    init {
        orientation = VERTICAL
        setBackgroundColor(ContextCompat.getColor(context, R.color.th_bg))

        val header = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(4), dp(8), dp(4))
        }
        val backBtn = makeTab(context.getString(R.string.back_to_keyboard)) {
            onClose?.invoke()
        }
        symTab = makeTab("記号・数字") { showMode(false) }
        emojiTab = makeTab("絵文字") { showMode(true) }
        val delBtn = makeTab("⌫") { onBackspace?.invoke() }

        header.addView(backBtn, LayoutParams(0, dp(36), 1f))
        header.addView(symTab, LayoutParams(0, dp(36), 1.2f))
        header.addView(emojiTab, LayoutParams(0, dp(36), 1.2f))
        header.addView(delBtn, LayoutParams(dp(56), dp(36)))
        addView(header)

        grid = GridLayout(context).apply {
            columnCount = 8
            setPadding(dp(4), dp(4), dp(4), dp(8))
        }
        val scroll = ScrollView(context).apply {
            addView(grid)
        }
        addView(scroll, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
        showMode(false)
    }

    fun showMode(emoji: Boolean) {
        showingEmoji = emoji
        val accentBg = ContextCompat.getColor(context, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(context, R.color.th_key_accent_fg)
        val normalFg = ContextCompat.getColor(context, R.color.th_key_fg)
        symTab.setBackgroundColor(if (!emoji) accentBg else 0)
        symTab.setTextColor(if (!emoji) accentFg else normalFg)
        emojiTab.setBackgroundColor(if (emoji) accentBg else 0)
        emojiTab.setTextColor(if (emoji) accentFg else normalFg)

        grid.removeAllViews()
        val items = if (emoji) emojis else symbols
        val fg = ContextCompat.getColor(context, R.color.th_key_fg)
        val bg = ContextCompat.getColor(context, R.color.th_key_bg)
        for (item in items) {
            val tv = TextView(context).apply {
                text = item
                textSize = if (emoji) 22f else 18f
                gravity = Gravity.CENTER
                setTextColor(fg)
                background = RoundedPillDrawable(bg, dp(8).toFloat())
                setOnClickListener { onInsertText?.invoke(item) }
            }
            val lp = GridLayout.LayoutParams().apply {
                width = 0
                height = dp(44)
                columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f)
                setMargins(dp(2), dp(2), dp(2), dp(2))
            }
            grid.addView(tv, lp)
        }
    }

    private fun makeTab(label: String, onClick: () -> Unit): TextView = TextView(context).apply {
        text = label
        textSize = 13f
        typeface = Typeface.DEFAULT_BOLD
        gravity = Gravity.CENTER
        setTextColor(ContextCompat.getColor(context, R.color.th_key_fg))
        setOnClickListener { onClick() }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
