package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.GridLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R

/**
 * Hierarchical Symbol, Number, Kaomoji, and Emoji picker with MRU frequent bar at top.
 * Width (`半` / `全`) badges are intentionally shown only on conversion candidates, not here.
 */
class EmojiSymbolPanelView(context: Context) : LinearLayout(context) {
    var onInsertText: ((catId: String, text: String) -> Unit)? = null
    var onBackspace: (() -> Unit)? = null
    var onClose: (() -> Unit)? = null
    var onTabChanged: ((topId: String, subId: String) -> Unit)? = null
    var frequentStore: FrequentSymbolStore? = null
    var isIncognitoProvider: () -> Boolean = { false }

    private val topTabViews = HashMap<String, TextView>()
    private val subTabRow: LinearLayout
    private val frequentStrip: LinearLayout
    private val frequentItemsRow: LinearLayout
    private val grid: GridLayout
    private val mainScroll: ScrollView

    private var activeCategories: List<SymbolCatalog.TopCategory> = SymbolCatalog.categories
    private var currentTopIdx = 0
    private var currentSubIdx = 0
    private var currentTopId: String = SymbolCatalog.categories.first().id
    private var currentSubId: String = SymbolCatalog.categories.first().subCategories.first().id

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
                val topCat = activeCategories.getOrElse(currentTopIdx) { activeCategories.first() }
                currentTopId = topCat.id
                currentSubId = topCat.subCategories.firstOrNull()?.id.orEmpty()
                onTabChanged?.invoke(currentTopId, currentSubId)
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

    fun setUserKaomoji(items: List<String>) {
        val nextCats = SymbolCatalog.resolveCategories(items)
        val changed = nextCats != activeCategories
        activeCategories = nextCats
        val (ti, si) = SymbolCatalog.resolveTabSelection(activeCategories, currentTopId, currentSubId)
        currentTopIdx = ti
        currentSubIdx = si
        val topCat = activeCategories[currentTopIdx]
        currentTopId = topCat.id
        currentSubId = topCat.subCategories.getOrElse(currentSubIdx) { topCat.subCategories.first() }.id
        if (changed && visibility == VISIBLE) {
            render()
        }
    }

    fun restoreSavedTab(topId: String, subId: String) {
        currentTopId = topId
        currentSubId = subId
        val (ti, si) = SymbolCatalog.resolveTabSelection(activeCategories, currentTopId, currentSubId)
        currentTopIdx = ti
        currentSubIdx = si
        val topCat = activeCategories[currentTopIdx]
        currentTopId = topCat.id
        currentSubId = topCat.subCategories.getOrElse(currentSubIdx) { topCat.subCategories.first() }.id
        render()
    }

    fun openLastTab() {
        val (ti, si) = SymbolCatalog.resolveTabSelection(activeCategories, currentTopId, currentSubId)
        currentTopIdx = ti
        currentSubIdx = si
        val topCat = activeCategories[currentTopIdx]
        currentTopId = topCat.id
        currentSubId = topCat.subCategories.getOrElse(currentSubIdx) { topCat.subCategories.first() }.id
        render()
    }

    fun openCategory(topId: String) {
        currentTopId = topId
        currentSubId = ""
        val (ti, si) = SymbolCatalog.resolveTabSelection(activeCategories, currentTopId, currentSubId)
        currentTopIdx = ti
        currentSubIdx = si
        val topCat = activeCategories[currentTopIdx]
        currentTopId = topCat.id
        currentSubId = topCat.subCategories.getOrElse(currentSubIdx) { topCat.subCategories.first() }.id
        onTabChanged?.invoke(currentTopId, currentSubId)
        render()
    }

    private fun handlePick(catId: String, item: String) {
        frequentStore?.recordUse(catId, item, isIncognitoProvider())
        onInsertText?.invoke(catId, item)
        refreshFrequentBar(activeCategories[currentTopIdx])
    }

    private fun render() {
        val topCat = activeCategories.getOrElse(currentTopIdx) { activeCategories.first() }
        val subCat = topCat.subCategories.getOrElse(currentSubIdx) { topCat.subCategories.first() }
        currentTopId = topCat.id
        currentSubId = subCat.id

        val accentBg = ContextCompat.getColor(context, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(context, R.color.th_key_accent_fg)
        val normalFg = ContextCompat.getColor(context, R.color.th_key_fg)
        val subFg = ContextCompat.getColor(context, R.color.th_key_sub)
        val keyBg = ContextCompat.getColor(context, R.color.th_key_bg)

        for (cat in activeCategories) {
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
                    currentSubId = sc.id
                    onTabChanged?.invoke(currentTopId, currentSubId)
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
            val cell = buildItemView(topCat.id, item, subCat.textSizeSp, normalFg, keyBg)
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
            val chip = buildItemView(topCat.id, item, tSize, fg, bg, minWrap = true)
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
        minWrap: Boolean = false
    ): View {
        return TextView(context).apply {
            text = item
            textSize = textSizeSp
            gravity = Gravity.CENTER
            maxLines = 1
            setTextColor(fg)
            background = RoundedPillDrawable(bg, dp(7).toFloat())
            if (minWrap) {
                setPadding(dp(8), 0, dp(8), 0)
                minimumWidth = dp(32)
            } else {
                setPadding(dp(2), 0, dp(2), 0)
            }
            setOnClickListener { handlePick(catId, item) }
        }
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
