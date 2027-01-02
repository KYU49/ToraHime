package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.GridLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R

/**
 * Hierarchical Symbol, Number, Kaomoji, and Emoji picker with MRU frequent bar at top
 * and top-right `半` / `全` badges on ambiguous half/full-width characters.
 */
class EmojiSymbolPanelView(context: Context) : LinearLayout(context) {
    var onInsertText: ((String) -> Unit)? = null
    var onBackspace: (() -> Unit)? = null
    var onClose: (() -> Unit)? = null
    var frequentStore: FrequentSymbolStore? = null
    var isIncognitoProvider: () -> Boolean = { false }

    private val topTabViews = HashMap<String, TextView>()
    private val subTabRow: LinearLayout
    private val frequentStrip: LinearLayout
    private val frequentItemsRow: LinearLayout
    private val grid: GridLayout
    private val mainScroll: ScrollView

    private var currentTopIdx = 0
    private var currentSubIdx = 0

    private val handler = Handler(Looper.getMainLooper())
    private val repeatDelRunnable = object : Runnable {
        override fun run() {
            onBackspace?.invoke()
            handler.postDelayed(this, 70L)
        }
    }

    init {
        orientation = VERTICAL
        setBackgroundColor(ContextCompat.getColor(context, R.color.th_bg))

        // Top navigation bar: Back | 記号 | 数字 | 顔文字 | 絵文字 | ⌫
        val header = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), dp(3), dp(4), dp(3))
        }
        val backBtn = makeTab(context.getString(R.string.back_to_keyboard)) {
            onClose?.invoke()
        }
        header.addView(backBtn, LayoutParams(dp(48), dp(34)))

        for ((idx, cat) in SymbolCatalog.categories.withIndex()) {
            val tv = makeTab(cat.label) {
                currentTopIdx = idx
                currentSubIdx = 0
                render()
            }
            topTabViews[cat.id] = tv
            header.addView(tv, LayoutParams(0, dp(34), 1f))
        }

        val delBtn = makeTab("⌫") { onBackspace?.invoke() }.apply {
            setOnTouchListener { _, ev ->
                when (ev.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        handler.postDelayed(repeatDelRunnable, 360L)
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        handler.removeCallbacks(repeatDelRunnable)
                    }
                }
                false
            }
        }
        header.addView(delBtn, LayoutParams(dp(44), dp(34)))
        addView(header)

        // Sub-category scrollable tab strip
        subTabRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(6), dp(2), dp(6), dp(3))
        }
        val subScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            addView(subTabRow)
        }
        addView(subScroll, LayoutParams(LayoutParams.MATCH_PARENT, dp(30)))

        // MRU Frequent bar (hidden when empty)
        frequentItemsRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(2), 0, dp(6), 0)
        }
        val freqScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            addView(frequentItemsRow)
        }
        frequentStrip = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = GONE
            setBackgroundColor(ContextCompat.getColor(context, R.color.th_bar_bg))
            setPadding(dp(6), dp(2), dp(2), dp(2))
            addView(TextView(context).apply {
                text = "★"
                textSize = 11f
                setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
                setPadding(0, 0, dp(4), 0)
            })
            addView(freqScroll, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
        }
        addView(frequentStrip, LayoutParams(LayoutParams.MATCH_PARENT, dp(34)))

        grid = GridLayout(context).apply {
            setPadding(dp(4), dp(4), dp(4), dp(8))
        }
        mainScroll = ScrollView(context).apply {
            addView(grid)
        }
        addView(mainScroll, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
        render()
    }

    override fun onDetachedFromWindow() {
        handler.removeCallbacks(repeatDelRunnable)
        super.onDetachedFromWindow()
    }

    fun showMode(emoji: Boolean) {
        currentTopIdx = if (emoji) {
            SymbolCatalog.categories.indexOfFirst { it.id == "emoji" }.coerceAtLeast(0)
        } else {
            0
        }
        currentSubIdx = 0
        render()
    }

    private fun handlePick(catId: String, item: String) {
        frequentStore?.recordUse(catId, item, isIncognitoProvider())
        onInsertText?.invoke(item)
        refreshFrequentBar(SymbolCatalog.categories[currentTopIdx])
    }

    private fun render() {
        val topCat = SymbolCatalog.categories[currentTopIdx]
        val subCat = topCat.subCategories.getOrElse(currentSubIdx) { topCat.subCategories.first() }

        val accentBg = ContextCompat.getColor(context, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(context, R.color.th_key_accent_fg)
        val normalFg = ContextCompat.getColor(context, R.color.th_key_fg)
        val subFg = ContextCompat.getColor(context, R.color.th_key_sub)
        val keyBg = ContextCompat.getColor(context, R.color.th_key_bg)

        for (cat in SymbolCatalog.categories) {
            val tv = topTabViews[cat.id] ?: continue
            val sel = cat.id == topCat.id
            tv.background = if (sel) RoundedPillDrawable(accentBg, dp(8).toFloat()) else null
            tv.setTextColor(if (sel) accentFg else normalFg)
        }

        // Sub-category pills
        subTabRow.removeAllViews()
        for ((si, sc) in topCat.subCategories.withIndex()) {
            val sel = si == currentSubIdx
            val tv = TextView(context).apply {
                text = sc.label
                textSize = 11.5f
                typeface = if (sel) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                gravity = Gravity.CENTER
                setTextColor(if (sel) accentFg else subFg)
                background = RoundedPillDrawable(if (sel) accentBg else keyBg, dp(10).toFloat())
                setPadding(dp(10), dp(3), dp(10), dp(3))
                setOnClickListener {
                    currentSubIdx = si
                    render()
                }
            }
            subTabRow.addView(tv, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                marginEnd = dp(5)
            })
        }

        refreshFrequentBar(topCat)

        // Main grid
        grid.removeAllViews()
        grid.columnCount = subCat.columns
        val cellH = when {
            topCat.id == "numbers" && subCat.id == "numpad" -> dp(42)
            topCat.id == "kaomoji" -> dp(38)
            else -> dp(40)
        }
        for (item in subCat.items) {
            val cell = buildItemView(topCat.id, item, subCat.textSizeSp, normalFg, keyBg, cellH)
            val lp = GridLayout.LayoutParams().apply {
                width = 0
                height = cellH
                columnSpec = GridLayout.spec(GridLayout.UNDEFINED, 1f)
                setMargins(dp(2), dp(2), dp(2), dp(2))
            }
            grid.addView(cell, lp)
        }
        mainScroll.scrollTo(0, 0)
    }

    private fun refreshFrequentBar(topCat: SymbolCatalog.TopCategory) {
        val freq = frequentStore?.getFrequent(topCat.id).orEmpty()
        if (freq.isEmpty()) {
            frequentStrip.visibility = GONE
            return
        }
        frequentStrip.visibility = VISIBLE
        frequentItemsRow.removeAllViews()
        val fg = ContextCompat.getColor(context, R.color.th_key_fg)
        val bg = ContextCompat.getColor(context, R.color.th_key_bg)
        val tSize = when (topCat.id) {
            "emoji" -> 18f
            "kaomoji" -> 12f
            else -> 15.5f
        }
        for (item in freq) {
            val chip = buildItemView(topCat.id, item, tSize, fg, bg, dp(28), minWrap = true)
            frequentItemsRow.addView(chip, LayoutParams(LayoutParams.WRAP_CONTENT, dp(28)).apply {
                marginEnd = dp(4)
            })
        }
    }

    private fun buildItemView(
        catId: String,
        item: String,
        textSizeSp: Float,
        fg: Int,
        bg: Int,
        heightPx: Int,
        minWrap: Boolean = false
    ): View {
        val badge = WidthBadgeClassifier.classify(item)
        val tv = TextView(context).apply {
            text = item
            textSize = textSizeSp
            gravity = Gravity.CENTER
            maxLines = 1
            setTextColor(fg)
            background = RoundedPillDrawable(bg, dp(7).toFloat())
            if (minWrap) {
                setPadding(dp(8), 0, if (badge != null) dp(12) else dp(8), 0)
                minimumWidth = dp(32)
            } else {
                setPadding(dp(2), 0, dp(2), 0)
            }
            setOnClickListener { handlePick(catId, item) }
        }
        if (badge == null) return tv

        val frame = FrameLayout(context)
        frame.addView(tv, FrameLayout.LayoutParams(
            if (minWrap) ViewGroup.LayoutParams.WRAP_CONTENT else ViewGroup.LayoutParams.MATCH_PARENT,
            heightPx
        ))
        val badgeBgColor = if (badge == "半") 0xFFD2E3FC.toInt() else 0xFFFEEFC3.toInt()
        val badgeFgColor = if (badge == "半") 0xFF174EA6.toInt() else 0xFFB06000.toInt()
        val badgeTv = TextView(context).apply {
            text = badge
            textSize = 7.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(badgeFgColor)
            background = RoundedPillDrawable(badgeBgColor, dp(3).toFloat())
            setPadding(dp(2), 0, dp(2), 0)
        }
        frame.addView(
            badgeTv,
            FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP or Gravity.END
            ).apply {
                topMargin = dp(1)
                marginEnd = dp(1)
            }
        )
        return frame
    }

    private fun makeTab(label: String, onClick: () -> Unit): TextView = TextView(context).apply {
        text = label
        textSize = 12.5f
        typeface = Typeface.DEFAULT_BOLD
        gravity = Gravity.CENTER
        setTextColor(ContextCompat.getColor(context, R.color.th_key_fg))
        setOnClickListener { onClick() }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
