package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.provider.Settings
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils
import androidx.lifecycle.lifecycleScope
import icu.ejapon.torahime.R
import icu.ejapon.torahime.clipboard.ClipboardLimitMode
import icu.ejapon.torahime.clipboard.ClipboardStore
import icu.ejapon.torahime.model.ComposingSpaceAction
import icu.ejapon.torahime.model.EngineMode
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import icu.ejapon.torahime.ui.QwertyNumberRowMode
import icu.ejapon.torahime.ui.QwertySymbolStyle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Organized 8-category master-detail settings home for 寅姫 (ToraHime):
 * - Left persistent icon rail (64dp) + category headings & live subtitles
 * - Elevated straight-edged right-peeking detail drawer that slides left over the headings on tap or swipe
 * - Headings fade completely out before open state so strictly only icons show in the rail
 * - Tap any icon while open to switch categories; Back button / ← / rightward swipe reveals headings
 * - True Android 15 edge-to-edge layout via `EdgeToEdgeHelper`
 */
class SettingsActivity : AppCompatActivity() {

    enum class SettingsCategory(
        val title: String,
        val defaultSubtitle: String,
        val iconRes: Int
    ) {
        SETUP("はじめに", "IME有効化・入力テスト", R.drawable.ic_settings_setup),
        ENGINE("AI変換・モデル", "モデル取得・変換モード", R.drawable.ic_settings_engine),
        FLICK("12キー・フリック", "空き枠・歪み自動調整", R.drawable.ic_settings_flick),
        QWERTY("QWERTY・グラインド", "配列・数字行・なぞり入力", R.drawable.ic_settings_qwerty),
        DICTIONARY("辞書・記号", "ユーザー辞書・追加辞書・半角全角", R.drawable.ic_settings_dictionary),
        CLIPBOARD_PRIVACY("履歴・プライバシー", "クリップボード・シークレット", R.drawable.ic_settings_privacy),
        ADVANCED("上級者向け", "配列JSONの直接編集", R.drawable.ic_settings_advanced),
        LICENSES("ライセンス・情報", "AGPL-3.0・モデル・辞書・OSS", R.drawable.ic_settings_license)
    }

    private data class CategoryRowViews(
        val root: LinearLayout,
        val accentBar: View,
        val iconPill: FrameLayout,
        val iconView: ImageView,
        val statusDot: View,
        val headingCol: LinearLayout,
        val titleView: TextView,
        val subtitleView: TextView
    )

    private lateinit var prefs: PrefsStore
    private lateinit var modelManager: ModelManager
    private lateinit var railDrawer: SettingsRailDrawerLayout
    private lateinit var drawerHeaderTitle: TextView
    private lateinit var drawerHeaderSubtitle: TextView
    private lateinit var peekVeil: View
    private lateinit var handleChevron: TextView

    private lateinit var statusBanner: TextView
    private lateinit var modelCardsHost: LinearLayout
    private lateinit var bundleBtn: Button
    private lateinit var bundleStatus: TextView
    private lateinit var bundleBar: ProgressBar
    private lateinit var advancedModelHost: LinearLayout
    private lateinit var legacyDictCleanupBtn: Button
    private lateinit var warpedSwitch: Switch

    private val categoryRows = LinkedHashMap<SettingsCategory, CategoryRowViews>()
    private val categoryPages = LinkedHashMap<SettingsCategory, ScrollView>()
    private val headingContainers = ArrayList<View>()
    private var activeCategory: SettingsCategory = SettingsCategory.SETUP

    private val backCallback = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() {
            if (::railDrawer.isInitialized && railDrawer.isDrawerOpen) {
                railDrawer.setDrawerOpen(false, animate = true)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN)

        prefs = PrefsStore(this)
        modelManager = ModelManager(this)
        ToraHimeNative.ensureLoaded()
        lifecycleScope.launch(Dispatchers.IO) {
            val lite = modelManager.ensureBundledLiteLexicon()
            if (lite != null && ToraHimeNative.ensureLoaded()) {
                val status = runCatching {
                    org.json.JSONObject(ToraHimeNative.getStatusJson())
                }.getOrNull()
                if (status?.optBoolean("mitsume_dict_loaded", false) != true) {
                    val mDir = modelManager.findBestMitsumeDir()
                    if (mDir != null) {
                        ToraHimeNative.loadMitsume(mDir.absolutePath)
                    } else {
                        ToraHimeNative.loadLexicon(lite.absolutePath)
                    }
                }
                if (status?.optBoolean("torahime_engine_loaded", false) != true) {
                    modelManager.findTorahimeEngineGguf(prefs.activeTorahimeEngineModelId)?.let { teFile ->
                        ToraHimeNative.loadTorahimeEngineGguf(teFile.absolutePath, false)
                    }
                }
            }
        }

        val restoredCategory = savedInstanceState?.getString(STATE_CATEGORY)
            ?.let { name -> SettingsCategory.entries.firstOrNull { it.name == name } }
            ?: SettingsCategory.SETUP
        val restoredOpen = savedInstanceState?.getBoolean(STATE_DRAWER_OPEN, false) ?: false

        onBackPressedDispatcher.addCallback(this, backCallback)

        railDrawer = SettingsRailDrawerLayout(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_bg))
            isFocusable = true
            isFocusableInTouchMode = true
        }

        val menuPane = buildMenuPane()
        val detailDrawer = buildDetailDrawer()
        railDrawer.attachPanes(menuPane, detailDrawer)

        railDrawer.onProgressChanged = { p ->
            val headingAlpha = SettingsDrawerMath.headingAlphaForProgress(p)
            val headingVis = if (headingAlpha <= 0.001f) View.INVISIBLE else View.VISIBLE
            for (v in headingContainers) {
                v.alpha = headingAlpha
                v.visibility = headingVis
            }
            val scrim = SettingsDrawerMath.peekScrimAlphaForProgress(p)
            peekVeil.alpha = 0.45f * scrim
            handleChevron.alpha = 0.7f * scrim
        }
        railDrawer.onDrawerStateChanged = { open ->
            backCallback.isEnabled = open
            if (!open) {
                hideSoftKeyboard()
            }
        }

        setContentView(railDrawer)
        EdgeToEdgeHelper.enable(this, railDrawer)

        selectCategory(restoredCategory, openDrawer = false)
        railDrawer.setDrawerOpen(restoredOpen, animate = false)
        backCallback.isEnabled = restoredOpen
        railDrawer.onProgressChanged?.invoke(railDrawer.progress)
        railDrawer.requestFocus()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_CATEGORY, activeCategory.name)
        if (::railDrawer.isInitialized) {
            outState.putBoolean(STATE_DRAWER_OPEN, railDrawer.isDrawerOpen)
        }
    }

    override fun onResume() {
        super.onResume()
        refreshReadinessBanner()
        if (::warpedSwitch.isInitialized) {
            warpedSwitch.isChecked = prefs.showWarpedKeycaps
        }
        refreshModelUi()
        refreshCategorySubtitles()
    }

    private fun buildMenuPane(): LinearLayout {
        headingContainers.clear()
        categoryRows.clear()

        val menuPane = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_bg))
        }

        // Top app bar with ToraHime icon anchored to the 64dp left rail
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(64)
            )
        }
        val logoSlot = FrameLayout(this).apply {
            contentDescription = getString(R.string.settings_title)
            setOnClickListener {
                if (railDrawer.isDrawerOpen) {
                    railDrawer.setDrawerOpen(false, animate = true)
                }
            }
            addView(ImageView(this@SettingsActivity).apply {
                setImageResource(R.drawable.ic_torahime_icon)
                scaleType = ImageView.ScaleType.FIT_CENTER
            }, FrameLayout.LayoutParams(dp(34), dp(34), Gravity.CENTER))
        }
        topBar.addView(logoSlot, LinearLayout.LayoutParams(dp(64), LinearLayout.LayoutParams.MATCH_PARENT))

        val titleCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), 0, dp(58), 0)
        }
        titleCol.addView(TextView(this).apply {
            text = getString(R.string.settings_title)
            textSize = 19f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        })
        titleCol.addView(TextView(this).apply {
            text = "v${appVersionName()} • Pure Rust IME"
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        })
        topBar.addView(titleCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f))
        headingContainers.add(titleCol)
        menuPane.addView(topBar)

        val menuDivider = View(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_drawer_border))
            alpha = 0.55f
        }
        menuPane.addView(menuDivider, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(1)).apply {
            marginStart = dp(64)
            marginEnd = dp(52)
        })
        headingContainers.add(menuDivider)

        // Scrollable category rows
        val listContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(8), 0, dp(24))
        }
        for (category in SettingsCategory.entries) {
            val rowViews = buildCategoryRow(category)
            categoryRows[category] = rowViews
            headingContainers.add(rowViews.headingCol)
            listContent.addView(rowViews.root)
        }

        val scroll = ScrollView(this).apply {
            isVerticalScrollBarEnabled = false
            addView(listContent)
        }
        menuPane.addView(scroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f
        ))
        return menuPane
    }

    private fun buildCategoryRow(category: SettingsCategory): CategoryRowViews {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(64)
            isClickable = true
            isFocusable = true
            background = selectableItemBg()
            setOnClickListener { selectCategory(category, openDrawer = true) }
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            )
        }

        // Left 64dp icon rail slot
        val iconSlot = FrameLayout(this)
        val accentBar = View(this).apply {
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_key_accent_fg),
                dp(2).toFloat()
            )
            visibility = View.INVISIBLE
        }
        iconSlot.addView(accentBar, FrameLayout.LayoutParams(dp(3), dp(24), Gravity.START or Gravity.CENTER_VERTICAL))

        val iconPill = FrameLayout(this)
        val iconView = ImageView(this).apply {
            setImageResource(category.iconRes)
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        iconPill.addView(iconView, FrameLayout.LayoutParams(dp(22), dp(22), Gravity.CENTER))
        iconSlot.addView(iconPill, FrameLayout.LayoutParams(dp(44), dp(40), Gravity.CENTER))

        val statusDot = View(this).apply {
            background = EdgeToEdgeHelper.roundedCard(0xFFD97706.toInt(), dp(4).toFloat())
            visibility = View.GONE
        }
        iconSlot.addView(
            statusDot,
            FrameLayout.LayoutParams(dp(8), dp(8), Gravity.TOP or Gravity.END).apply {
                topMargin = dp(12)
                marginEnd = dp(9)
            }
        )
        row.addView(iconSlot, LinearLayout.LayoutParams(dp(64), dp(64)))

        // Right heading & live subtitle column (kept clear of the 52dp peeking drawer)
        val headingCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), dp(8), dp(58), dp(8))
        }
        val titleView = TextView(this).apply {
            text = category.title
            textSize = 15f
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
        }
        val subtitleView = TextView(this).apply {
            text = category.defaultSubtitle
            textSize = 11.5f
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
        }
        headingCol.addView(titleView)
        headingCol.addView(subtitleView)
        row.addView(headingCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

        return CategoryRowViews(
            root = row,
            accentBar = accentBar,
            iconPill = iconPill,
            iconView = iconView,
            statusDot = statusDot,
            headingCol = headingCol,
            titleView = titleView,
            subtitleView = subtitleView
        )
    }

    private fun buildDetailDrawer(): FrameLayout {
        val drawerBg = ContextCompat.getColor(this, R.color.th_drawer_bg)
        val drawerBorder = ContextCompat.getColor(this, R.color.th_drawer_border)
        val drawerRoot = FrameLayout(this).apply {
            setBackgroundColor(drawerBg)
        }

        val inner = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), 0, 0, 0)
        }

        // Sticky drawer header
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4), 0, dp(12), 0)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(60)
            )
        }
        val backBtn = ImageView(this).apply {
            setImageResource(R.drawable.ic_settings_back)
            imageTintList = ColorStateList.valueOf(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
            setPadding(dp(8), dp(8), dp(8), dp(8))
            contentDescription = "見出しを表示"
            isClickable = true
            isFocusable = true
            background = selectableItemBg(borderless = true)
            setOnClickListener { railDrawer.setDrawerOpen(false, animate = true) }
        }
        header.addView(backBtn, LinearLayout.LayoutParams(dp(40), dp(40)))

        val headerTextCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(6), 0, 0, 0)
        }
        drawerHeaderTitle = TextView(this).apply {
            textSize = 17f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        drawerHeaderSubtitle = TextView(this).apply {
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        headerTextCol.addView(drawerHeaderTitle)
        headerTextCol.addView(drawerHeaderSubtitle)
        header.addView(headerTextCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        inner.addView(header)

        inner.addView(View(this).apply {
            setBackgroundColor(drawerBorder)
        }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(1)))

        // Keep all 8 pages alive so active downloads and form states survive category switches
        val pagesContainer = FrameLayout(this)
        categoryPages.clear()
        for (category in SettingsCategory.entries) {
            val page = buildCategoryPage(category)
            page.visibility = if (category == activeCategory) View.VISIBLE else View.GONE
            categoryPages[category] = page
            pagesContainer.addView(page, FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            ))
        }
        inner.addView(pagesContainer, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f
        ))

        drawerRoot.addView(inner, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT
        ))

        // Subtle veil over peeking drawer when retracted
        peekVeil = View(this).apply {
            setBackgroundColor(drawerBg)
            alpha = 0.45f
            isClickable = false
            isFocusable = false
        }
        drawerRoot.addView(peekVeil, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.MATCH_PARENT
        ))

        // Crisp full-height straight left border separating the drawer from the icon rail
        drawerRoot.addView(View(this).apply {
            setBackgroundColor(drawerBorder)
            isClickable = false
            isFocusable = false
        }, FrameLayout.LayoutParams(
            dp(1),
            FrameLayout.LayoutParams.MATCH_PARENT,
            Gravity.START
        ))

        // Left-edge drag handle pill + subtle chevron affordance
        val subColor = ContextCompat.getColor(this, R.color.th_key_sub)
        val handleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            isClickable = false
            isFocusable = false
        }
        val handlePill = View(this).apply {
            background = EdgeToEdgeHelper.roundedCard(
                ColorUtils.setAlphaComponent(subColor, 140),
                dp(2).toFloat()
            )
        }
        handleChevron = TextView(this).apply {
            text = "‹"
            textSize = 16f
            setTextColor(subColor)
            alpha = 0.7f
            setPadding(dp(2), 0, 0, dp(2))
        }
        handleRow.addView(handlePill, LinearLayout.LayoutParams(dp(4), dp(44)))
        handleRow.addView(handleChevron)
        drawerRoot.addView(handleRow, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.WRAP_CONTENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
            Gravity.START or Gravity.CENTER_VERTICAL
        ).apply { marginStart = dp(4) })

        return drawerRoot
    }

    private fun buildCategoryPage(category: SettingsCategory): ScrollView {
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(12), dp(14), dp(28))
        }
        when (category) {
            SettingsCategory.SETUP -> populateSetupPage(body)
            SettingsCategory.ENGINE -> populateEnginePage(body)
            SettingsCategory.FLICK -> populateFlickPage(body)
            SettingsCategory.QWERTY -> populateQwertyPage(body)
            SettingsCategory.DICTIONARY -> populateDictionaryPage(body)
            SettingsCategory.CLIPBOARD_PRIVACY -> populateClipboardPrivacyPage(body)
            SettingsCategory.ADVANCED -> populateAdvancedPage(body)
            SettingsCategory.LICENSES -> populateLicensesPage(body)
        }
        return ScrollView(this).apply {
            isFillViewport = true
            addView(body)
        }
    }

    private fun selectCategory(category: SettingsCategory, openDrawer: Boolean) {
        if (activeCategory == SettingsCategory.SETUP && category != SettingsCategory.SETUP) {
            hideSoftKeyboard()
        }
        activeCategory = category

        val accentBg = ContextCompat.getColor(this, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(this, R.color.th_key_accent_fg)
        val keyFg = ContextCompat.getColor(this, R.color.th_key_fg)
        val subFg = ContextCompat.getColor(this, R.color.th_key_sub)

        for ((cat, views) in categoryRows) {
            val active = cat == category
            views.accentBar.visibility = if (active) View.VISIBLE else View.INVISIBLE
            views.iconPill.background = if (active) {
                EdgeToEdgeHelper.roundedCard(accentBg, dp(12).toFloat())
            } else {
                null
            }
            views.iconView.imageTintList = ColorStateList.valueOf(if (active) accentFg else subFg)
            views.titleView.setTextColor(if (active) accentFg else keyFg)
            views.titleView.typeface = if (active) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
        for ((cat, page) in categoryPages) {
            page.visibility = if (cat == category) View.VISIBLE else View.GONE
        }

        if (::drawerHeaderTitle.isInitialized) {
            drawerHeaderTitle.text = category.title
        }
        refreshCategorySubtitles()

        if (openDrawer && ::railDrawer.isInitialized) {
            railDrawer.setDrawerOpen(true, animate = true)
        }
    }

    private fun populateSetupPage(parent: LinearLayout) {
        statusBanner = TextView(this).apply {
            textSize = 12.5f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        parent.addView(statusBanner, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val setupCard = makeCard("初期セットアップ")
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(compactButton("IMEを有効にする") {
            startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        row.addView(compactButton("キーボード切替") {
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.showInputMethodPicker()
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        setupCard.addView(row)
        parent.addView(setupCard, cardLayoutParams())

        val testCard = makeCard("入力テスト")
        val testField = EditText(this).apply {
            hint = "ここで入力テストできます"
            textSize = 14f
            setPadding(dp(12), dp(10), dp(12), dp(10))
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_bar_bg),
                dp(10).toFloat()
            )
        }
        testCard.addView(testField, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))
        testCard.addView(caption("操作のヒント：左下の「あa」タップで12キー日本語⇄英語、長押しでQWERTYに切替できます。").apply {
            setPadding(0, dp(8), 0, dp(2))
        })
        parent.addView(testCard, cardLayoutParams())

        fun focusTestField(hintText: String) {
            testField.hint = hintText
            val scrollView = categoryPages[SettingsCategory.SETUP]
            scrollView?.post {
                scrollView.smoothScrollTo(0, testCard.top)
            }
            testField.requestFocus()
            testField.setSelection(testField.text?.length ?: 0)
            val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.showSoftInput(testField, InputMethodManager.SHOW_IMPLICIT)
        }

        val barBg = ContextCompat.getColor(this, R.color.th_bar_bg)
        val accentBg = ContextCompat.getColor(this, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(this, R.color.th_key_accent_fg)
        val keyFg = ContextCompat.getColor(this, R.color.th_key_fg)
        val subFg = ContextCompat.getColor(this, R.color.th_key_sub)

        fun tutorialStep(num: String, body: String): LinearLayout {
            return LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, dp(4), 0, dp(2))
                addView(TextView(this@SettingsActivity).apply {
                    text = num
                    textSize = 11.5f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(accentFg)
                    background = EdgeToEdgeHelper.roundedCard(accentBg, dp(10).toFloat())
                }, LinearLayout.LayoutParams(dp(20), dp(20)).apply {
                    topMargin = dp(1)
                    marginEnd = dp(8)
                })
                addView(TextView(this@SettingsActivity).apply {
                    text = body
                    textSize = 12.5f
                    setTextColor(keyFg)
                    setLineSpacing(dp(2).toFloat(), 1f)
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            }
        }

        // Tutorial 1: 12-key boundary editing and conversion
        val tut1Card = makeCard("チュートリアル①：12キーの区切り操作と変換")
        val mockBar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(barBg, dp(10).toFloat())
            setPadding(dp(10), dp(8), dp(10), dp(8))
        }
        val readingRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        fun addMockReadingToken(txt: String, isDivider: Boolean = false, isDot: Boolean = false) {
            readingRow.addView(TextView(this@SettingsActivity).apply {
                text = txt
                textSize = if (isDivider) 12.5f else 11.5f
                typeface = if (isDivider) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setTextColor(when {
                    isDivider -> accentFg
                    isDot -> subFg
                    else -> subFg
                })
                setPadding(if (isDivider || isDot) dp(5) else dp(2), 0, if (isDivider || isDot) dp(5) else dp(2), 0)
            })
        }
        addMockReadingToken("くぎり")
        addMockReadingToken("|", isDivider = true)
        addMockReadingToken("せん")
        addMockReadingToken("·", isDot = true)
        addMockReadingToken("そうさ")
        addMockReadingToken("|", isDivider = true)
        addMockReadingToken("の")
        mockBar.addView(readingRow)

        mockBar.addView(View(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_drawer_border))
            alpha = 0.55f
        }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(1)).apply {
            topMargin = dp(5)
            bottomMargin = dp(5)
        })

        val surfaceRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        fun addMockSurfaceToken(txt: String, isDivider: Boolean = false) {
            surfaceRow.addView(TextView(this@SettingsActivity).apply {
                text = txt
                textSize = if (isDivider) 13.5f else 14f
                typeface = if (isDivider) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setTextColor(if (isDivider) accentFg else keyFg)
                setPadding(if (isDivider) dp(5) else dp(2), 0, if (isDivider) dp(5) else dp(2), 0)
            })
        }
        addMockSurfaceToken("区切り")
        addMockSurfaceToken("|", isDivider = true)
        addMockSurfaceToken("線")
        addMockSurfaceToken("|", isDivider = true)
        addMockSurfaceToken("操作")
        addMockSurfaceToken("|", isDivider = true)
        addMockSurfaceToken("の")
        mockBar.addView(surfaceRow)

        tut1Card.addView(mockBar, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(8) })
        tut1Card.addView(tutorialStep("1", "上段（よみ）の | / · をタップ：縦線 | をタップで区切りを削除（結合）、文字間の · をタップで区切りを追加し、その場で再変換されます。"))
        tut1Card.addView(tutorialStep("2", "下段（変換結果）の単語をタップ：文節ごとの別候補から選べます。選択した文節は固定され、前後の変換も崩れません。"))
        tut1Card.addView(tutorialStep("3", "確定後も ↶ で戻せる：誤って確定しても、バーの「戻す」ボタンで確定前の変換状態に戻せます。"))
        tut1Card.addView(compactButton("入力テスト欄で試す") {
            focusTestField("「くぎりせんそうさの」と打って上段の区切りをタップ")
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        parent.addView(tut1Card, cardLayoutParams())

        // Tutorial 2: QWERTY seamless JP/EN input
        val tut2Card = makeCard("チュートリアル②：QWERTY の日英シームレス入力")
        val compareRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
        }
        val leftPill = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(accentBg, dp(10).toFloat())
            setPadding(dp(10), dp(8), dp(10), dp(8))
            addView(TextView(this@SettingsActivity).apply {
                text = "なぞり（グラインド）"
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(accentFg)
            })
            addView(TextView(this@SettingsActivity).apply {
                text = "→ English（例: hello world）"
                textSize = 11.5f
                setTextColor(keyFg)
                setPadding(0, dp(2), 0, 0)
            })
        }
        val rightPill = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(barBg, dp(10).toFloat())
            setPadding(dp(10), dp(8), dp(10), dp(8))
            addView(TextView(this@SettingsActivity).apply {
                text = "タップ（ローマ字）"
                textSize = 12f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(keyFg)
            })
            addView(TextView(this@SettingsActivity).apply {
                text = "→ 日本語（例: こんにちは）"
                textSize = 11.5f
                setTextColor(subFg)
                setPadding(0, dp(2), 0, 0)
            })
        }
        compareRow.addView(leftPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply { marginEnd = dp(4) })
        compareRow.addView(rightPill, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply { marginStart = dp(4) })
        tut2Card.addView(compareRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(8) })
        tut2Card.addView(tutorialStep("1", "QWERTY への切替：左下の「あa」キーを長押しすると 12キー ⇄ QWERTY を切り替えられます。"))
        tut2Card.addView(tutorialStep("2", "切替なしで日英混在入力：キーをなぞると英語（自動スペース＆文頭大文字）、タップするとローマ字の日本語を入力できます。単独の i も前後から I / い を自動判別します。"))
        tut2Card.addView(tutorialStep("3", "便利な操作：⇧ の長押しで CapsLock（全大文字）、なぞり入力直後の ⌫ で英単語をまとめて削除できます。"))
        tut2Card.addView(compactButton("入力テスト欄で試す") {
            focusTestField("なぞりで英語、タップで日本語を切替なしで試せます")
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        parent.addView(tut2Card, cardLayoutParams())
    }

    private fun populateEnginePage(parent: LinearLayout) {
        val modeCard = makeCard("変換モード")
        val rg = RadioGroup(this)
        val current = prefs.engineMode
        val idToMode = LinkedHashMap<Int, EngineMode>()
        var initialId = -1
        for (mode in EngineMode.entries) {
            val btnId = View.generateViewId()
            idToMode[btnId] = mode
            if (mode == current) initialId = btnId
            rg.addView(RadioButton(this).apply {
                id = btnId
                text = mode.displayLabel
                textSize = 13.5f
            })
        }
        if (initialId != -1) rg.check(initialId)
        rg.setOnCheckedChangeListener { _, checkedId ->
            val mode = idToMode[checkedId] ?: return@setOnCheckedChangeListener
            prefs.engineMode = mode
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setMode(mode.wireName)
            }
            refreshCategorySubtitles()
        }
        modeCard.addView(rg)
        parent.addView(modeCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val spaceCard = makeCard("変換中のキー操作")
        spaceCard.addView(caption("未変換中の空白（スペース）ボタンの動作"))
        val spaceEntries = ComposingSpaceAction.entries
        val spaceSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@SettingsActivity,
                android.R.layout.simple_spinner_dropdown_item,
                spaceEntries.map { it.displayLabel }
            )
            setSelection(spaceEntries.indexOf(prefs.composingSpaceAction).coerceAtLeast(0))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    val chosen = spaceEntries[pos]
                    if (prefs.composingSpaceAction != chosen) {
                        prefs.composingSpaceAction = chosen
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        spaceCard.addView(spaceSpinner)
        spaceCard.addView(caption("デフォルトは「未変換のままスペースを入れる」です。最後の文字・文節の候補切替や候補一覧、確定、何もしない等へ変更できます。"))
        parent.addView(spaceCard, cardLayoutParams())

        val modelCard = makeCard("AI変換モデル（迷ったらtorahime-engine）")
        modelCard.addView(caption("約6.7 MBの軽量辞書（lexicon_lite.dict）はアプリに内蔵済みです。スマホ標準は高速＆打ち間違い強化の「s8 Q4_K_M（約45.5 MB）」、精度優先なら「t12 Q3_K_M imatrix（約53.7 MB）」がおすすめです。12層基準版（Q5/Q4）やHybrid/Mitsume/Nagamochi用モデルは下の折りたたみにあります。"))

        bundleBtn = compactButton("スマホ推奨モデルをダウンロード（約45.5 MB）") {
            downloadRecommendedBundle()
        }
        bundleStatus = TextView(this).apply {
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            setPadding(0, dp(4), 0, dp(2))
        }
        bundleBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        legacyDictCleanupBtn = compactButton("旧フル辞書(約151 MB)を削除して空き容量を確保") {
            lifecycleScope.launch(Dispatchers.IO) {
                val freedBytes = modelManager.deleteLegacyFullLexicon()
                val lite = modelManager.ensureBundledLiteLexicon()
                if (ToraHimeNative.ensureLoaded()) {
                    val mDir = modelManager.findBestMitsumeDir()
                    if (mDir != null) {
                        ToraHimeNative.loadMitsume(mDir.absolutePath)
                    } else if (lite != null) {
                        ToraHimeNative.loadLexicon(lite.absolutePath)
                    }
                }
                val freedMb = freedBytes / (1024L * 1024L)
                withContext(Dispatchers.Main) {
                    toast("旧フル辞書を削除しました（約${freedMb} MB解放）")
                    refreshModelUi()
                    refreshCategorySubtitles()
                }
            }
        }.apply {
            visibility = View.GONE
        }
        modelCard.addView(bundleBtn, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })
        modelCard.addView(bundleStatus)
        modelCard.addView(bundleBar)
        modelCard.addView(legacyDictCleanupBtn, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })

        modelCardsHost = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        modelCard.addView(modelCardsHost, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })

        val advToggle = TextView(this).apply {
            text = "▶ 上級者向け・代替モデル（12層 Q5/Q4 / Mitsume / Nagamochi）"
            textSize = 12.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            setPadding(dp(2), dp(10), dp(2), dp(4))
        }
        advancedModelHost = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }
        advToggle.setOnClickListener {
            val open = advancedModelHost.visibility != View.VISIBLE
            advancedModelHost.visibility = if (open) View.VISIBLE else View.GONE
            advToggle.text = if (open) {
                "▼ 上級者向け・代替モデル（12層 Q5/Q4 / Mitsume / Nagamochi）"
            } else {
                "▶ 上級者向け・代替モデル（12層 Q5/Q4 / Mitsume / Nagamochi）"
            }
        }
        modelCard.addView(advToggle)
        modelCard.addView(advancedModelHost)

        parent.addView(modelCard, cardLayoutParams())
        refreshModelUi()
    }

    private fun populateFlickPage(parent: LinearLayout) {
        val distortionCard = makeCard("歪みと見た目")
        warpedSwitch = Switch(this).apply {
            text = "キーボードに歪んだ枠と文字の傾きを表示"
            textSize = 13.5f
            isChecked = prefs.showWarpedKeycaps
            setPadding(0, dp(4), 0, dp(6))
            setOnCheckedChangeListener { _, checked ->
                prefs.showWarpedKeycaps = checked
                refreshCategorySubtitles()
            }
        }
        distortionCard.addView(warpedSwitch)
        distortionCard.addView(menuRow(
            title = "フリックの歪み自動調整",
            subtitle = "名前付きパターン管理・自動計測・元の測定値を上書きしない自動最適化"
        ) {
            startActivity(Intent(this, DistortionCalibratorActivity::class.java))
        })
        parent.addView(distortionCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val slotCard = makeCard("キー割り当て")
        slotCard.addView(menuRow(
            title = "フリックの空き枠カスタム",
            subtitle = "空いているフリック方向に記号や文字を視覚的に割り当て"
        ) {
            startActivity(Intent(this, FlickSlotEditorActivity::class.java))
        })
        parent.addView(slotCard, cardLayoutParams())
    }

    private fun populateQwertyPage(parent: LinearLayout) {
        val layoutCard = makeCard("配列とキー表示")
        layoutCard.addView(caption("QWERTY 配列プリセット"))
        val presetNames = listOf(
            "標準 QWERTY（4段）",
            "ワイドスペース QWERTY（4段）",
            "PC JIS フル配列（@ [ ; : ] 表出し）",
            "PC US フル配列（英語 ANSI 表出し）"
        )
        val presetFiles = listOf(
            "default_qwerty.json",
            "compact_qwerty.json",
            "pc_jis_qwerty.json",
            "pc_us_qwerty.json"
        )
        val styleEntries = QwertySymbolStyle.entries
        lateinit var symbolStyleSpinner: Spinner
        val spinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@SettingsActivity, android.R.layout.simple_spinner_dropdown_item, presetNames)
            val idx = presetFiles.indexOf(prefs.activeQwertyPreset).coerceAtLeast(0)
            setSelection(idx)
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    val chosen = presetFiles[pos]
                    if (prefs.activeQwertyPreset != chosen) {
                        prefs.activeQwertyPreset = chosen
                        prefs.customQwertyLayoutJson = null
                        val json = prefs.loadQwertyLayoutJson()
                        ToraHimeNative.setLayoutJson("qwerty", json)
                        val autoStyle = when (chosen) {
                            "pc_jis_qwerty.json" -> QwertySymbolStyle.JIS
                            "pc_us_qwerty.json" -> QwertySymbolStyle.US
                            else -> null
                        }
                        if (autoStyle != null && prefs.qwertySymbolStyle != autoStyle) {
                            prefs.qwertySymbolStyle = autoStyle
                            symbolStyleSpinner.setSelection(styleEntries.indexOf(autoStyle))
                        }
                        refreshCategorySubtitles()
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        layoutCard.addView(spinner)

        layoutCard.addView(caption("QWERTY 記号・長押し配列").apply { setPadding(0, dp(8), 0, dp(2)) })
        symbolStyleSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@SettingsActivity,
                android.R.layout.simple_spinner_dropdown_item,
                styleEntries.map { it.displayLabel }
            )
            setSelection(styleEntries.indexOf(prefs.qwertySymbolStyle).coerceAtLeast(0))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    val chosen = styleEntries[pos]
                    if (prefs.qwertySymbolStyle != chosen) {
                        prefs.qwertySymbolStyle = chosen
                        refreshCategorySubtitles()
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        layoutCard.addView(symbolStyleSpinner)
        layoutCard.addView(caption("通常キーの長押し記号と ?123 記号画面の両方に反映されます"))

        layoutCard.addView(caption("QWERTY 数字行の表示").apply { setPadding(0, dp(6), 0, dp(2)) })
        val numModeEntries = QwertyNumberRowMode.entries
        val numRowSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@SettingsActivity,
                android.R.layout.simple_spinner_dropdown_item,
                numModeEntries.map { it.displayLabel }
            )
            setSelection(numModeEntries.indexOf(prefs.qwertyNumberRowMode).coerceAtLeast(0))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    val chosen = numModeEntries[pos]
                    if (prefs.qwertyNumberRowMode != chosen) {
                        prefs.qwertyNumberRowMode = chosen
                        refreshCategorySubtitles()
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        layoutCard.addView(numRowSpinner)

        layoutCard.addView(Switch(this).apply {
            text = "左下「あa」で英日切替（オフで12キーに戻る）"
            textSize = 13.5f
            isChecked = prefs.qwertyGlobeSwitchesLang
            setPadding(0, dp(10), 0, dp(4))
            setOnCheckedChangeListener { _, checked ->
                prefs.qwertyGlobeSwitchesLang = checked
            }
        })
        parent.addView(layoutCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val glideCard = makeCard("グラインド入力")
        fun syncGlideCfg() {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setGlideConfigJson(prefs.glideConfigJson())
            }
        }
        glideCard.addView(Switch(this).apply {
            text = "グラインド入力時に半角スペースを自動挿入"
            textSize = 13.5f
            isChecked = prefs.glideAutoSpace
            setPadding(0, dp(4), 0, dp(6))
            setOnCheckedChangeListener { _, checked ->
                prefs.glideAutoSpace = checked
                syncGlideCfg()
            }
        })
        glideCard.addView(Switch(this).apply {
            text = "グラインド入力時に最初の単語を自動大文字化"
            textSize = 13.5f
            isChecked = prefs.glideAutoCapitalize
            setPadding(0, dp(4), 0, dp(6))
            setOnCheckedChangeListener { _, checked ->
                prefs.glideAutoCapitalize = checked
                syncGlideCfg()
            }
        })
        glideCard.addView(Switch(this).apply {
            text = "グラインド入力時は⌫で単語ごとに削除"
            textSize = 13.5f
            isChecked = prefs.glideBackspaceDeleteWord
            setPadding(0, dp(4), 0, dp(4))
            setOnCheckedChangeListener { _, checked ->
                prefs.glideBackspaceDeleteWord = checked
                syncGlideCfg()
            }
        })
        parent.addView(glideCard, cardLayoutParams())
    }

    private fun populateDictionaryPage(parent: LinearLayout) {
        val dictCard = makeCard("辞書管理")
        dictCard.addView(menuRow(
            title = "ユーザー辞書（Mozc形式・抑制単語対応）",
            subtitle = "単語の登録・TSV/ZIP/SKK入出力・誤変換候補の抑制単語設定"
        ) {
            startActivity(Intent(this, UserDictionaryActivity::class.java))
        })
        dictCard.addView(menuRow(
            title = "追加辞書（ゲーム・ミーム・Wikipedia新語等）",
            subtitle = "ダウンロード・定期自動更新・ローカル/URL追加・有効/無効切替"
        ) {
            startActivity(Intent(this, AddonDictionaryActivity::class.java))
        })
        parent.addView(dictCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val symbolCard = makeCard("記号の入力形式")
        symbolCard.addView(menuRow(
            title = "記号の半角・全角設定（Mozc形式）",
            subtitle = "変換中・変換前・英語時ごとに全角/半角/記憶/そのままを細かく設定"
        ) {
            startActivity(Intent(this, SymbolWidthSettingsActivity::class.java))
        })
        symbolCard.addView(Switch(this).apply {
            text = "括弧ペア入力時にカーソルを中へ移動"
            textSize = 13.5f
            isChecked = prefs.autoMoveCursorInsideBrackets
            setPadding(0, dp(10), 0, dp(2))
            setOnCheckedChangeListener { _, checked ->
                prefs.autoMoveCursorInsideBrackets = checked
                if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.setAutoCursorInsideBrackets(checked)
                }
            }
        })
        symbolCard.addView(caption("() や「」などを入力・確定したとき、自動で括弧の中にカーソルを移動します"))
        parent.addView(symbolCard, cardLayoutParams())
    }

    private fun populateClipboardPrivacyPage(parent: LinearLayout) {
        val clipCard = makeCard("クリップボード履歴")
        val clipStore = ClipboardStore(this, prefs)

        clipCard.addView(Switch(this).apply {
            text = "クリップボード履歴を保存"
            textSize = 13.5f
            isChecked = prefs.clipboardEnabled
            setOnCheckedChangeListener { _, checked ->
                prefs.clipboardEnabled = checked
                refreshCategorySubtitles()
            }
        })

        val modeGroup = RadioGroup(this).apply {
            orientation = RadioGroup.HORIZONTAL
            setPadding(0, dp(6), 0, dp(4))
        }
        val rbDurationId = View.generateViewId()
        val rbCountId = View.generateViewId()
        modeGroup.addView(RadioButton(this).apply {
            id = rbDurationId
            text = "期間で保存"
            textSize = 13f
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        modeGroup.addView(RadioButton(this).apply {
            id = rbCountId
            text = "個数で制限"
            textSize = 13f
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        modeGroup.check(if (prefs.clipboardLimitMode == ClipboardLimitMode.DURATION) rbDurationId else rbCountId)
        clipCard.addView(modeGroup)

        val durLabels = listOf("1時間", "24時間", "7日間", "30日間")
        val durValues = listOf(60L, 1440L, 10080L, 43200L)
        val durRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        durRow.addView(TextView(this).apply {
            text = "保存期間："
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
        })
        durRow.addView(Spinner(this).apply {
            adapter = ArrayAdapter(this@SettingsActivity, android.R.layout.simple_spinner_dropdown_item, durLabels)
            setSelection(durValues.indexOf(prefs.clipboardRetentionMinutes).coerceAtLeast(1))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    prefs.clipboardRetentionMinutes = durValues[pos]
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        clipCard.addView(durRow)

        val cntLabels = listOf("10件", "20件", "50件", "100件")
        val cntValues = listOf(10, 20, 50, 100)
        val cntRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        cntRow.addView(TextView(this).apply {
            text = "保存件数："
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
        })
        cntRow.addView(Spinner(this).apply {
            adapter = ArrayAdapter(this@SettingsActivity, android.R.layout.simple_spinner_dropdown_item, cntLabels)
            setSelection(cntValues.indexOf(prefs.clipboardMaxCount).coerceAtLeast(1))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    prefs.clipboardMaxCount = cntValues[pos]
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        clipCard.addView(cntRow)

        fun syncModeVisibility(mode: ClipboardLimitMode) {
            durRow.visibility = if (mode == ClipboardLimitMode.DURATION) View.VISIBLE else View.GONE
            cntRow.visibility = if (mode == ClipboardLimitMode.COUNT) View.VISIBLE else View.GONE
        }
        syncModeVisibility(prefs.clipboardLimitMode)
        modeGroup.setOnCheckedChangeListener { _, checkedId ->
            val mode = if (checkedId == rbDurationId) ClipboardLimitMode.DURATION else ClipboardLimitMode.COUNT
            prefs.clipboardLimitMode = mode
            syncModeVisibility(mode)
        }

        clipCard.addView(caption("📌 ピン留めした項目は期間・個数制限の対象外となり長期保存されます。機密指定されたコピーやシークレットモード中は自動保存されません。"))

        val clearRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        clearRow.addView(compactButton("ピン留め以外を消去") {
            clipStore.clearUnpinned()
            toast("ピン留め以外の履歴を消去しました")
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        clearRow.addView(compactButton("すべて消去") {
            clipStore.clearAll()
            toast("クリップボード履歴をすべて消去しました")
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        clipCard.addView(clearRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })
        parent.addView(clipCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val privacyCard = makeCard("履歴とプライバシー")
        privacyCard.addView(Switch(this).apply {
            text = "シークレットモード（変換履歴を学習しない）"
            textSize = 13.5f
            isChecked = prefs.incognitoMode
            setOnCheckedChangeListener { _, checked ->
                prefs.incognitoMode = checked
                if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.setIncognito(checked)
                }
                refreshCategorySubtitles()
            }
        })
        privacyCard.addView(compactButton("変換履歴とキャッシュを消去") {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.clearHistory()
                toast("変換履歴とキャッシュを消去しました")
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        parent.addView(privacyCard, cardLayoutParams())
    }

    private fun populateAdvancedPage(parent: LinearLayout) {
        val jsonCard = makeCard("配列JSONの直接編集")
        jsonCard.addView(caption("通常は各カテゴリの設定画面で十分です。配列データを直接インポート/編集したい場合のみ使ってください。"))
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(compactButton("12キー JSON") {
            openJsonEditor("12key")
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        row.addView(compactButton("QWERTY JSON") {
            openJsonEditor("qwerty")
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        jsonCard.addView(row, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })
        parent.addView(jsonCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))
    }

    private fun populateLicensesPage(parent: LinearLayout) {
        val appCard = makeCard("アプリ・ソースコードライセンス")
        appCard.addView(caption("寅姫 (ToraHime) v${appVersionName()}"))
        appCard.addView(caption("パッケージ: $packageName"))
        appCard.addView(caption("ソースコードライセンス: GNU AGPL-3.0-or-later"))
        appCard.addView(caption("リポジトリ: https://github.com/KYU49/ToraHime"))
        appCard.addView(compactButton("GNU AGPL-3.0 ライセンス全文を表示") {
            showAssetTextDialog("GNU AGPL-3.0 ライセンス", "LICENSE")
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })
        parent.addView(appCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        val modelDictCard = makeCard("同梱辞書・AIモデル・追加辞書のライセンス")
        modelDictCard.addView(caption("内蔵軽量辞書 (lexicon_lite.dict): Mozc (BSD-3-Clause) / SudachiDict (Apache-2.0) / Unicode CLDR (Unicode License v3)"))
        modelDictCard.addView(caption("torahime-engine / Nagamochi: モデル重み Apache-2.0、トークナイザー CC BY-SA 4.0（京都大学 NLP グループ由来）"))
        modelDictCard.addView(caption("Mitsume: Apache-2.0"))
        modelDictCard.addView(caption("追加辞書カタログ: jawiki (CC BY-SA 4.0 / MIT)、SKK-JISYO (GPL-2.0) 等（各辞書画面に個別表記）"))
        modelDictCard.addView(compactButton("サードパーティ通知全文を表示") {
            showAssetTextDialog("サードパーティライセンス通知", "THIRD_PARTY_NOTICES.md")
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })
        parent.addView(modelDictCard, cardLayoutParams())

        val ossCard = makeCard("利用しているオープンソースライブラリ")
        ossCard.addView(caption("Android / Kotlin: AndroidX (core-ktx, appcompat), Material Components, kotlinx-coroutines — Apache License 2.0"))
        ossCard.addView(caption("Rust クレート: serde, serde_json, memmap2, half, rustc-hash, thiserror, jni — MIT OR Apache-2.0"))
        parent.addView(ossCard, cardLayoutParams())
    }

    private fun showAssetTextDialog(title: String, assetName: String) {
        val textContent = runCatching {
            assets.open(assetName).bufferedReader(Charsets.UTF_8).use { it.readText() }
        }.getOrElse {
            "ライセンス文書（$assetName）の読み込みに失敗しました。\nソースリポジトリ（https://github.com/KYU49/ToraHime）をご参照ください。"
        }
        val textView = TextView(this).apply {
            text = textContent
            textSize = 11.5f
            typeface = Typeface.MONOSPACE
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
            setTextIsSelectable(true)
            val p = dp(14)
            setPadding(p, dp(10), p, p)
        }
        val scroll = ScrollView(this).apply { addView(textView) }
        AlertDialog.Builder(this)
            .setTitle(title)
            .setView(scroll)
            .setPositiveButton("閉じる", null)
            .show()
    }

    private fun refreshReadinessBanner() {
        val (enabled, selected, modelsReady) = readinessFlags()
        val (msg, bg, fg) = when {
            !enabled -> Triple("あと3ステップ：「IMEを有効にする」から寅姫をオンにしてください", 0xFFFFF3CD.toInt(), 0xFF7A4F01.toInt())
            !selected -> Triple("あと2ステップ：「キーボード切替」から寅姫を選んでください", 0xFFFFF3CD.toInt(), 0xFF7A4F01.toInt())
            !modelsReady -> Triple("軽量辞書は内蔵済みです！「AI変換・モデル」からスマホ推奨版（約45.5 MB）を入れると標準AI変換が有効になります", 0xFFD3E3FD.toInt(), 0xFF0B57D0.toInt())
            else -> Triple("準備完了！下のテスト欄でリアルタイム変換を試せます", 0xFFD4EDDA.toInt(), 0xFF155724.toInt())
        }
        if (::statusBanner.isInitialized) {
            statusBanner.text = msg
            statusBanner.setTextColor(fg)
            statusBanner.background = EdgeToEdgeHelper.roundedCard(bg, dp(12).toFloat())
        }
    }

    private fun refreshCategorySubtitles() {
        val (enabled, selected, modelsReady) = readinessFlags()
        val activeSpec = modelManager.findActiveTorahimeEngineSpec(prefs.activeTorahimeEngineModelId)

        val setupSub = when {
            !enabled -> "IMEを有効にしてください"
            !selected -> "キーボードを選択してください"
            !modelsReady -> "モデル未取得（内蔵辞書のみ）"
            else -> "準備完了"
        }
        val engineSub = "${prefs.engineMode.displayLabel}・${activeSpec?.title ?: "内蔵辞書のみ"}"
        val flickSub = if (prefs.showWarpedKeycaps) "傾き表示オン・空き枠/歪み調整" else "空き枠・歪み自動調整"
        val presetShort = when (prefs.activeQwertyPreset) {
            "compact_qwerty.json" -> "ワイド4段"
            "pc_jis_qwerty.json" -> "PC JIS"
            "pc_us_qwerty.json" -> "PC US"
            else -> "標準4段"
        }
        val qwertySub = "$presetShort・${prefs.qwertySymbolStyle.name}・数字:${prefs.qwertyNumberRowMode.displayLabel}"
        val clipState = if (prefs.clipboardEnabled) "クリップ履歴オン" else "クリップ履歴オフ"
        val privacySub = "$clipState・${if (prefs.incognitoMode) "シークレット中" else "学習オン"}"
        val advancedSub = "配列JSONの直接編集"
        val licensesSub = "AGPL-3.0・OSS・辞書/モデル"

        val subtitles = mapOf(
            SettingsCategory.SETUP to setupSub,
            SettingsCategory.ENGINE to engineSub,
            SettingsCategory.FLICK to flickSub,
            SettingsCategory.QWERTY to qwertySub,
            SettingsCategory.DICTIONARY to SettingsCategory.DICTIONARY.defaultSubtitle,
            SettingsCategory.CLIPBOARD_PRIVACY to privacySub,
            SettingsCategory.ADVANCED to advancedSub,
            SettingsCategory.LICENSES to licensesSub
        )

        for ((cat, views) in categoryRows) {
            views.subtitleView.text = subtitles[cat] ?: cat.defaultSubtitle
            when (cat) {
                SettingsCategory.SETUP -> {
                    val needsIme = !enabled || !selected
                    views.statusDot.visibility = if (needsIme) View.VISIBLE else View.GONE
                    views.statusDot.background = EdgeToEdgeHelper.roundedCard(0xFFD97706.toInt(), dp(4).toFloat())
                }
                SettingsCategory.ENGINE -> {
                    views.statusDot.visibility = if (!modelsReady) View.VISIBLE else View.GONE
                    views.statusDot.background = EdgeToEdgeHelper.roundedCard(0xFF1A73E8.toInt(), dp(4).toFloat())
                }
                else -> views.statusDot.visibility = View.GONE
            }
        }
        if (::drawerHeaderSubtitle.isInitialized) {
            drawerHeaderSubtitle.text = subtitles[activeCategory] ?: activeCategory.defaultSubtitle
        }
    }

    private fun readinessFlags(): Triple<Boolean, Boolean, Boolean> {
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        val enabled = imm?.enabledInputMethodList?.any { it.packageName == packageName } == true
        val selected = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)
            ?.startsWith("$packageName/") == true
        val modelsReady = modelManager.isRecommendedReady()
        return Triple(enabled, selected, modelsReady)
    }

    private fun refreshModelUi() {
        if (!::modelCardsHost.isInitialized) return
        val defaultDownloaded = modelManager.isDefaultRecommendedDownloaded()
        val activeSpec = modelManager.findActiveTorahimeEngineSpec(prefs.activeTorahimeEngineModelId)

        bundleBtn.text = if (defaultDownloaded) {
            "スマホ推奨モデルを再読み込み"
        } else {
            "スマホ推奨モデルをダウンロード（約45.5 MB）"
        }
        bundleStatus.text = if (activeSpec != null) {
            "準備完了：${activeSpec.title}"
        } else {
            "おすすめモデル：未ダウンロード（軽量辞書はアプリ内蔵済み）"
        }
        if (::legacyDictCleanupBtn.isInitialized) {
            legacyDictCleanupBtn.visibility =
                if (modelManager.hasLegacyFullLexicon()) View.VISIBLE else View.GONE
        }

        modelCardsHost.removeAllViews()
        for (spec in modelManager.featuredModels()) {
            modelCardsHost.addView(buildModelRow(spec, activeSpec?.id))
        }
        advancedModelHost.removeAllViews()
        for (spec in modelManager.advancedModels()) {
            advancedModelHost.addView(buildModelRow(spec, activeSpec?.id))
        }
    }

    private fun buildModelRow(spec: ModelSpec, activeTorahimeId: String?): LinearLayout {
        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_bar_bg),
                dp(10).toFloat()
            )
            setPadding(dp(11), dp(9), dp(11), dp(9))
        }
        val titleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(this).apply {
            text = "${spec.title}（${spec.sizeHint}）"
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        titleRow.addView(TextView(this).apply {
            text = spec.roleBadge
            textSize = 10f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_accent_fg))
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_key_accent_bg),
                dp(8).toFloat()
            )
            setPadding(dp(7), dp(2), dp(7), dp(2))
        })
        box.addView(titleRow)
        box.addView(caption(spec.description))

        val downloaded = modelManager.isDownloaded(spec)
        val isActive = spec.isTorahimeEngineGguf && downloaded && spec.id == activeTorahimeId
        val status = TextView(this).apply {
            text = when {
                isActive -> "状態：ダウンロード済み（使用中）"
                downloaded -> "状態：ダウンロード済み"
                else -> "状態：未ダウンロード"
            }
            textSize = 11.5f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
        }
        val bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val actionLabel = when {
            isActive -> "再読み込み"
            downloaded -> "このモデルを使う"
            else -> "ダウンロード"
        }
        lateinit var actionBtn: Button
        actionBtn = compactButton(actionLabel) {
            if (modelManager.isDownloaded(spec)) {
                loadModelIntoNative(spec)
                return@compactButton
            }
            actionBtn.isEnabled = false
            bar.visibility = View.VISIBLE
            lifecycleScope.launch {
                val res = modelManager.download(spec) { file, pct ->
                    runOnUiThread {
                        status.text = "取得中：$file ($pct%)"
                        bar.progress = pct
                    }
                }
                actionBtn.isEnabled = true
                bar.visibility = View.GONE
                res.onSuccess {
                    loadModelIntoNative(spec)
                    refreshModelUi()
                    refreshReadinessBanner()
                    refreshCategorySubtitles()
                }.onFailure { e ->
                    status.text = "失敗：${e.message}"
                    toast("ダウンロード失敗：${e.message}")
                }
            }
        }
        val delBtn = compactButton("削除") {
            modelManager.delete(spec)
            if (prefs.activeTorahimeEngineModelId == spec.id) {
                prefs.activeTorahimeEngineModelId = null
            }
            refreshModelUi()
            refreshReadinessBanner()
            refreshCategorySubtitles()
        }.apply {
            isEnabled = downloaded
        }
        btnRow.addView(actionBtn, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.5f).apply { marginEnd = dp(4) })
        btnRow.addView(delBtn, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        box.addView(status)
        box.addView(bar)
        box.addView(btnRow)

        return box.apply {
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) }
        }
    }

    private fun downloadRecommendedBundle() {
        val specs = modelManager.recommendedModels()
        if (modelManager.isDefaultRecommendedDownloaded()) {
            specs.forEach { loadModelIntoNative(it) }
            toast("スマホ推奨モデルを読み込みました")
            return
        }
        bundleBtn.isEnabled = false
        bundleBar.visibility = View.VISIBLE
        bundleBar.progress = 0
        lifecycleScope.launch {
            var okAll = true
            for ((idx, spec) in specs.withIndex()) {
                if (modelManager.isDownloaded(spec)) {
                    loadModelIntoNative(spec)
                    continue
                }
                val res = modelManager.download(spec) { file, pct ->
                    runOnUiThread {
                        val overall = ((idx * 100) + pct) / specs.size
                        bundleStatus.text = "取得中：${spec.title} / $file ($pct%)"
                        bundleBar.progress = overall
                    }
                }
                if (res.isSuccess) {
                    loadModelIntoNative(spec)
                } else {
                    okAll = false
                    bundleStatus.text = "失敗：${spec.title} (${res.exceptionOrNull()?.message})"
                    toast("失敗：${res.exceptionOrNull()?.message}")
                    break
                }
            }
            bundleBtn.isEnabled = true
            bundleBar.visibility = View.GONE
            refreshModelUi()
            refreshReadinessBanner()
            refreshCategorySubtitles()
            if (okAll) toast("スマホ推奨モデルの準備が完了しました！")
        }
    }

    private fun loadModelIntoNative(spec: ModelSpec) {
        lifecycleScope.launch(Dispatchers.IO) {
            if (!ToraHimeNative.ensureLoaded()) return@launch
            val dir = modelManager.modelDir(spec)
            val ok = when {
                spec.isTorahimeEngineGguf ->
                    ToraHimeNative.loadTorahimeEngineGguf("${dir.absolutePath}/${spec.files.first()}", false)
                spec.isNagamochiGguf ->
                    ToraHimeNative.loadNagamochiGguf("${dir.absolutePath}/${spec.files.first()}", true)
                else ->
                    ToraHimeNative.loadMitsume(dir.absolutePath)
            }
            if (spec.isTorahimeEngineGguf && ok) {
                prefs.activeTorahimeEngineModelId = spec.id
            }
            withContext(Dispatchers.Main) {
                toast(if (ok) "${spec.title} を読み込みました" else "${spec.title} の読み込みに失敗")
                refreshModelUi()
                refreshReadinessBanner()
                refreshCategorySubtitles()
            }
        }
    }

    private fun openJsonEditor(kind: String) {
        val current = if (kind == "qwerty") prefs.loadQwertyLayoutJson() else prefs.load12KeyLayoutJson()
        val edit = EditText(this).apply {
            setText(current)
            textSize = 11f
            setHorizontallyScrolling(true)
        }
        AlertDialog.Builder(this)
            .setTitle("${kind} 配列JSON編集")
            .setView(edit)
            .setPositiveButton("適用") { _, _ ->
                val raw = edit.text.toString()
                if (ToraHimeNative.setLayoutJson(kind, raw)) {
                    if (kind == "qwerty") prefs.customQwertyLayoutJson = raw else prefs.custom12KeyLayoutJson = raw
                    toast("配列JSONを保存しました")
                } else {
                    toast("JSON形式が正しくありません")
                }
            }
            .setNeutralButton("リセット") { _, _ ->
                if (kind == "qwerty") prefs.customQwertyLayoutJson = null else prefs.custom12KeyLayoutJson = null
                val fresh = if (kind == "qwerty") prefs.loadQwertyLayoutJson() else prefs.load12KeyLayoutJson()
                ToraHimeNative.setLayoutJson(kind, fresh)
                toast("初期配列に戻しました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun menuRow(title: String, subtitle: String, onClick: () -> Unit): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_bar_bg),
                dp(12).toFloat()
            )
            setPadding(dp(12), dp(10), dp(12), dp(10))
            setOnClickListener { onClick() }
            val textCol = LinearLayout(this@SettingsActivity).apply { orientation = LinearLayout.VERTICAL }
            textCol.addView(TextView(this@SettingsActivity).apply {
                text = title
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
            })
            textCol.addView(TextView(this@SettingsActivity).apply {
                text = subtitle
                textSize = 11.5f
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            })
            addView(textCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(TextView(this@SettingsActivity).apply {
                text = "›"
                textSize = 22f
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
                setPadding(dp(6), 0, 0, 0)
            })
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(8) }
        }
    }

    private fun makeCard(title: String): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(12), dp(14), dp(12))
            addView(TextView(this@SettingsActivity).apply {
                text = title
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
                setPadding(0, 0, 0, dp(6))
            })
        }
    }

    private fun compactButton(label: String, onClick: () -> Unit): Button = Button(this).apply {
        text = label
        textSize = 12.5f
        isAllCaps = false
        minWidth = 0
        minimumWidth = 0
        setPadding(dp(8), dp(8), dp(8), dp(8))
        setOnClickListener { onClick() }
    }

    private fun selectableItemBg(borderless: Boolean = false) = run {
        val outValue = TypedValue()
        val attr = if (borderless) {
            android.R.attr.selectableItemBackgroundBorderless
        } else {
            android.R.attr.selectableItemBackground
        }
        theme.resolveAttribute(attr, outValue, true)
        ContextCompat.getDrawable(this, outValue.resourceId)
    }

    private fun hideSoftKeyboard() {
        val target = currentFocus ?: railDrawer
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        imm?.hideSoftInputFromWindow(target.windowToken, 0)
        currentFocus?.clearFocus()
        if (::railDrawer.isInitialized) {
            railDrawer.requestFocus()
        }
    }

    private fun appVersionName(): String =
        runCatching { packageManager.getPackageInfo(packageName, 0).versionName }.getOrNull() ?: "0.1.0"

    private fun cardLayoutParams() = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.MATCH_PARENT,
        LinearLayout.LayoutParams.WRAP_CONTENT
    ).apply { topMargin = dp(10) }

    private fun caption(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 12f
        setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
        setPadding(0, dp(2), 0, dp(6))
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    companion object {
        private const val STATE_CATEGORY = "state_category"
        private const val STATE_DRAWER_OPEN = "state_drawer_open"
    }
}
