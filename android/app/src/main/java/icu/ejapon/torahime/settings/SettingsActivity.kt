package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Typeface
import android.os.Bundle
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import icu.ejapon.torahime.R
import icu.ejapon.torahime.clipboard.ClipboardLimitMode
import icu.ejapon.torahime.clipboard.ClipboardStore
import icu.ejapon.torahime.model.EngineMode
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import icu.ejapon.torahime.ui.QwertyNumberRowMode
import icu.ejapon.torahime.ui.QwertySymbolStyle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Clean, card-based settings home for 寅姫 (ToraHime):
 * - True Android 15 edge-to-edge layout
 * - Readiness banner refreshed in `onResume()`
 * - 1-tap recommended model bundle (Mitsume v1 Nano + Nagamochi v1 Q5_K_M); XSmall tucked into collapsed advanced section
 * - Dedicated visual sub-screens for flick slot editing and guided typing distortion auto-calibration
 * - Raw JSON layout editors tucked cleanly inside a collapsed advanced section
 */
class SettingsActivity : AppCompatActivity() {

    private lateinit var prefs: PrefsStore
    private lateinit var modelManager: ModelManager
    private lateinit var statusBanner: TextView
    private lateinit var modelCardsHost: LinearLayout
    private lateinit var bundleBtn: Button
    private lateinit var bundleStatus: TextView
    private lateinit var bundleBar: ProgressBar
    private lateinit var advancedModelHost: LinearLayout
    private lateinit var legacyDictCleanupBtn: Button
    private lateinit var warpedSwitch: Switch

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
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
                        ToraHimeNative.loadTorahimeEngineGguf(teFile.absolutePath, true)
                    }
                }
            }
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_bg))
            val p = dp(16)
            setPadding(p, dp(14), p, dp(32))
        }

        // Title
        root.addView(TextView(this).apply {
            text = getString(R.string.settings_title)
            textSize = 23f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
        })
        root.addView(caption("Pure Rust + SIMD 日本語キーボード（torahime-engine / Mitsume / Nagamochi）"))

        // Readiness banner
        statusBanner = TextView(this).apply {
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(dp(14), dp(11), dp(14), dp(11))
        }
        root.addView(statusBanner, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(10) })

        addGettingStartedCard(root)
        addRecommendedModelsCard(root)
        addEngineModeCard(root)
        addKeyboardCustomizeCard(root)
        addHistoryPrivacyCard(root)
        addClipboardCard(root)
        addAdvancedJsonSection(root)

        val scroll = ScrollView(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_bg))
            addView(root)
        }
        setContentView(scroll)
        EdgeToEdgeHelper.enable(this, scroll)
    }

    override fun onResume() {
        super.onResume()
        refreshReadinessBanner()
        if (::warpedSwitch.isInitialized) {
            warpedSwitch.isChecked = prefs.showWarpedKeycaps
        }
        refreshModelUi()
    }

    private fun refreshReadinessBanner() {
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        val enabled = imm?.enabledInputMethodList?.any { it.packageName == packageName } == true
        val selected = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)
            ?.startsWith("$packageName/") == true
        val modelsReady = modelManager.isRecommendedReady()

        val (msg, bg, fg) = when {
            !enabled -> Triple("あと3ステップ：「IMEを有効にする」から寅姫をオンにしてください", 0xFFFFF3CD.toInt(), 0xFF7A4F01.toInt())
            !selected -> Triple("あと2ステップ：「キーボードを切替」から寅姫を選んでください", 0xFFFFF3CD.toInt(), 0xFF7A4F01.toInt())
            !modelsReady -> Triple("軽量辞書は内蔵済みです！下のtorahime-engineスマホ推奨版（約45.5 MB）を入れると標準AI変換が有効になります", 0xFFD3E3FD.toInt(), 0xFF0B57D0.toInt())
            else -> Triple("準備完了！下のテスト欄でリアルタイム変換を試せます", 0xFFD4EDDA.toInt(), 0xFF155724.toInt())
        }
        statusBanner.text = msg
        statusBanner.setTextColor(fg)
        statusBanner.background = EdgeToEdgeHelper.roundedCard(bg, dp(12).toFloat())
    }

    private fun addGettingStartedCard(parent: LinearLayout) {
        val card = makeCard("1. はじめに")
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(Button(this).apply {
            text = "IMEを有効にする"
            setOnClickListener { startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS)) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        row.addView(Button(this).apply {
            text = "キーボードを切替"
            setOnClickListener {
                val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                imm?.showInputMethodPicker()
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        card.addView(row)

        val testField = EditText(this).apply {
            hint = "ここで入力テストできます"
            setPadding(dp(12), dp(10), dp(12), dp(10))
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_bar_bg),
                dp(10).toFloat()
            )
        }
        card.addView(testField, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(10) })

        card.addView(caption("操作のヒント：左下の「あa」タップで12キー日本語⇄英語、長押しでQWERTYに切替できます。"))
        parent.addView(card, cardLayoutParams())
    }

    private fun addRecommendedModelsCard(parent: LinearLayout) {
        val card = makeCard("2. AI変換モデル（迷ったらtorahime-engine）")
        card.addView(caption("約6.7 MBの軽量辞書（lexicon_lite.dict）はアプリに内蔵済みです。スマホ標準は高速＆打ち間違い強化の「s8 Q4_K_M（約45.5 MB）」、精度優先なら「t12 Q3_K_M imatrix（約53.7 MB）」がおすすめです。12層基準版（Q5/Q4）やHybrid/Mitsume/Nagamochi用モデルは下の折りたたみにあります。"))

        bundleBtn = Button(this).apply {
            text = "スマホ推奨モデルをダウンロード（約45.5 MB）"
            setOnClickListener { downloadRecommendedBundle() }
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
        legacyDictCleanupBtn = Button(this).apply {
            text = "旧フル辞書(約151 MB)を削除して空き容量を確保"
            visibility = View.GONE
            setOnClickListener {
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
                    }
                }
            }
        }
        card.addView(bundleBtn, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        card.addView(bundleStatus)
        card.addView(bundleBar)
        card.addView(legacyDictCleanupBtn, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })

        modelCardsHost = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        card.addView(modelCardsHost, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })

        // Collapsed advanced / alternate model section (12-layer Q5/Q4 / Mitsume / Nagamochi)
        val advToggle = TextView(this).apply {
            text = "▶ 上級者向け・代替モデル（12層 Q5/Q4 / Mitsume / Nagamochi）"
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            setPadding(dp(2), dp(12), dp(2), dp(4))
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
        card.addView(advToggle)
        card.addView(advancedModelHost)

        parent.addView(card, cardLayoutParams())
        refreshModelUi()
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
            setPadding(dp(12), dp(10), dp(12), dp(10))
        }
        val titleRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(this).apply {
            text = "${spec.title}（${spec.sizeHint}）"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        titleRow.addView(TextView(this).apply {
            text = spec.roleBadge
            textSize = 10.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_accent_fg))
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_key_accent_bg),
                dp(8).toFloat()
            )
            setPadding(dp(8), dp(2), dp(8), dp(2))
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
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
        }
        val bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            visibility = View.GONE
        }
        val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val actionBtn = Button(this).apply {
            text = when {
                isActive -> "再読み込み"
                downloaded -> "このモデルを使う"
                else -> "ダウンロード"
            }
            setOnClickListener {
                if (modelManager.isDownloaded(spec)) {
                    loadModelIntoNative(spec)
                    return@setOnClickListener
                }
                isEnabled = false
                bar.visibility = View.VISIBLE
                lifecycleScope.launch {
                    val res = modelManager.download(spec) { file, pct ->
                        runOnUiThread {
                            status.text = "取得中：$file ($pct%)"
                            bar.progress = pct
                        }
                    }
                    isEnabled = true
                    bar.visibility = View.GONE
                    res.onSuccess {
                        loadModelIntoNative(spec)
                        refreshModelUi()
                        refreshReadinessBanner()
                    }.onFailure { e ->
                        status.text = "失敗：${e.message}"
                        toast("ダウンロード失敗：${e.message}")
                    }
                }
            }
        }
        val delBtn = Button(this).apply {
            text = "削除"
            isEnabled = downloaded
            setOnClickListener {
                modelManager.delete(spec)
                if (prefs.activeTorahimeEngineModelId == spec.id) {
                    prefs.activeTorahimeEngineModelId = null
                }
                refreshModelUi()
                refreshReadinessBanner()
            }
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
            if (okAll) toast("スマホ推奨モデルの準備が完了しました！")
        }
    }

    private fun loadModelIntoNative(spec: ModelSpec) {
        lifecycleScope.launch(Dispatchers.IO) {
            if (!ToraHimeNative.ensureLoaded()) return@launch
            val dir = modelManager.modelDir(spec)
            val ok = when {
                spec.isTorahimeEngineGguf ->
                    ToraHimeNative.loadTorahimeEngineGguf("${dir.absolutePath}/${spec.files.first()}", true)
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
            }
        }
    }

    private fun addEngineModeCard(parent: LinearLayout) {
        val card = makeCard("3. 変換モード")
        val rg = RadioGroup(this)
        val current = prefs.engineMode
        val idToMode = LinkedHashMap<Int, EngineMode>()
        var initialId = -1
        for (mode in EngineMode.entries) {
            val btnId = View.generateViewId()
            idToMode[btnId] = mode
            if (mode == current) initialId = btnId
            val rb = RadioButton(this).apply {
                id = btnId
                text = mode.displayLabel
            }
            rg.addView(rb)
        }
        if (initialId != -1) rg.check(initialId)
        rg.setOnCheckedChangeListener { _, checkedId ->
            val mode = idToMode[checkedId] ?: return@setOnCheckedChangeListener
            prefs.engineMode = mode
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setMode(mode.wireName)
            }
        }
        card.addView(rg)
        parent.addView(card, cardLayoutParams())
    }

    private fun addKeyboardCustomizeCard(parent: LinearLayout) {
        val card = makeCard("4. キーボードのカスタマイズ")

        card.addView(caption("QWERTY 配列プリセット"))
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
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        card.addView(spinner)

        card.addView(caption("QWERTY 記号・長押し配列"))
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
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        card.addView(symbolStyleSpinner)
        card.addView(caption("通常キーの長押し記号と ?123 記号画面の両方に反映されます"))

        card.addView(caption("QWERTY 数字行の表示"))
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
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        card.addView(numRowSpinner)

        warpedSwitch = Switch(this).apply {
            text = "キーボードに歪んだ枠と文字の傾きを表示"
            isChecked = prefs.showWarpedKeycaps
            setPadding(0, dp(10), 0, dp(6))
            setOnCheckedChangeListener { _, checked -> prefs.showWarpedKeycaps = checked }
        }
        card.addView(warpedSwitch)

        fun syncGlideCfg() {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setGlideConfigJson(prefs.glideConfigJson())
            }
        }

        card.addView(Switch(this).apply {
            text = "グラインド入力時に半角スペースを自動挿入"
            isChecked = prefs.glideAutoSpace
            setPadding(0, dp(4), 0, dp(4))
            setOnCheckedChangeListener { _, checked ->
                prefs.glideAutoSpace = checked
                syncGlideCfg()
            }
        })
        card.addView(Switch(this).apply {
            text = "グラインド入力時に最初の単語を自動大文字化"
            isChecked = prefs.glideAutoCapitalize
            setPadding(0, dp(4), 0, dp(4))
            setOnCheckedChangeListener { _, checked ->
                prefs.glideAutoCapitalize = checked
                syncGlideCfg()
            }
        })
        card.addView(Switch(this).apply {
            text = "グラインド入力時は⌫で単語ごとに削除"
            isChecked = prefs.glideBackspaceDeleteWord
            setPadding(0, dp(4), 0, dp(4))
            setOnCheckedChangeListener { _, checked ->
                prefs.glideBackspaceDeleteWord = checked
                syncGlideCfg()
            }
        })
        card.addView(Switch(this).apply {
            text = "QWERTYの左下「あa」で英日切替（オフで12キーに戻る）"
            isChecked = prefs.qwertyGlobeSwitchesLang
            setPadding(0, dp(4), 0, dp(8))
            setOnCheckedChangeListener { _, checked ->
                prefs.qwertyGlobeSwitchesLang = checked
            }
        })

        card.addView(menuRow(
            title = "フリックの空き枠カスタム",
            subtitle = "空いているフリック方向に記号や文字を視覚的に割り当て"
        ) {
            startActivity(Intent(this, FlickSlotEditorActivity::class.java))
        })
        card.addView(menuRow(
            title = "フリックの歪み自動調整",
            subtitle = "名前付きパターン管理・自動計測・元の測定値を上書きしない自動最適化"
        ) {
            startActivity(Intent(this, DistortionCalibratorActivity::class.java))
        })
        card.addView(menuRow(
            title = "記号の半角・全角設定（Mozc形式）",
            subtitle = "変換中・変換前・英語時ごとに全角/半角/記憶/そのままを細かく設定"
        ) {
            startActivity(Intent(this, SymbolWidthSettingsActivity::class.java))
        })
        card.addView(menuRow(
            title = "ユーザー辞書（Mozc形式・抑制単語対応）",
            subtitle = "単語の登録・TSV/ZIP/SKK入出力・誤変換候補の抑制単語設定"
        ) {
            startActivity(Intent(this, UserDictionaryActivity::class.java))
        })
        card.addView(menuRow(
            title = "追加辞書（ゲーム・ミーム・Wikipedia新語等）",
            subtitle = "ダウンロード・定期自動更新・ローカル/URL追加・有効/無効切替"
        ) {
            startActivity(Intent(this, AddonDictionaryActivity::class.java))
        })

        parent.addView(card, cardLayoutParams())
    }

    private fun addHistoryPrivacyCard(parent: LinearLayout) {
        val card = makeCard("5. 履歴とプライバシー")
        val incogSwitch = Switch(this).apply {
            text = "シークレットモード（変換履歴を学習しない）"
            isChecked = prefs.incognitoMode
            setOnCheckedChangeListener { _, checked ->
                prefs.incognitoMode = checked
                if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.setIncognito(checked)
                }
            }
        }
        card.addView(incogSwitch)
        card.addView(Button(this).apply {
            text = "変換履歴とキャッシュを消去"
            setOnClickListener {
                if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.clearHistory()
                    toast("変換履歴とキャッシュを消去しました")
                }
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        parent.addView(card, cardLayoutParams())
    }

    private fun addClipboardCard(parent: LinearLayout) {
        val card = makeCard("6. クリップボード履歴")
        val clipStore = ClipboardStore(this, prefs)

        val enableSwitch = Switch(this).apply {
            text = "クリップボード履歴を保存"
            isChecked = prefs.clipboardEnabled
            setOnCheckedChangeListener { _, checked -> prefs.clipboardEnabled = checked }
        }
        card.addView(enableSwitch)

        val modeGroup = RadioGroup(this).apply {
            orientation = RadioGroup.HORIZONTAL
            setPadding(0, dp(6), 0, dp(4))
        }
        val rbDurationId = View.generateViewId()
        val rbCountId = View.generateViewId()
        val rbDuration = RadioButton(this).apply {
            id = rbDurationId
            text = "期間で保存"
        }
        val rbCount = RadioButton(this).apply {
            id = rbCountId
            text = "個数で制限"
        }
        modeGroup.addView(rbDuration, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        modeGroup.addView(rbCount, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        modeGroup.check(if (prefs.clipboardLimitMode == ClipboardLimitMode.DURATION) rbDurationId else rbCountId)
        card.addView(modeGroup)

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
        val durSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@SettingsActivity, android.R.layout.simple_spinner_dropdown_item, durLabels)
            val idx = durValues.indexOf(prefs.clipboardRetentionMinutes).coerceAtLeast(1)
            setSelection(idx)
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    prefs.clipboardRetentionMinutes = durValues[pos]
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        durRow.addView(durSpinner, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        card.addView(durRow)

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
        val cntSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@SettingsActivity, android.R.layout.simple_spinner_dropdown_item, cntLabels)
            val idx = cntValues.indexOf(prefs.clipboardMaxCount).coerceAtLeast(1)
            setSelection(idx)
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    prefs.clipboardMaxCount = cntValues[pos]
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        cntRow.addView(cntSpinner, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        card.addView(cntRow)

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

        card.addView(caption("📌 ピン留めした項目は期間・個数制限の対象外となり長期保存されます。機密指定されたコピーやシークレットモード中は自動保存されません。"))

        val clearRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        clearRow.addView(Button(this).apply {
            text = "ピン留め以外を消去"
            setOnClickListener {
                clipStore.clearUnpinned()
                toast("ピン留め以外の履歴を消去しました")
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        clearRow.addView(Button(this).apply {
            text = "すべて消去"
            setOnClickListener {
                clipStore.clearAll()
                toast("クリップボード履歴をすべて消去しました")
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        card.addView(clearRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })

        parent.addView(card, cardLayoutParams())
    }

    private fun addAdvancedJsonSection(parent: LinearLayout) {
        val toggle = TextView(this).apply {
            text = "▶ 上級者向け設定（配列JSONを直接編集）"
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            setPadding(dp(6), dp(14), dp(6), dp(8))
        }
        val body = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@SettingsActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(12), dp(14), dp(12))
        }
        body.addView(caption("通常は上のカスタマイズ画面で十分です。配列データを直接インポート/編集したい場合のみ使ってください。"))
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(Button(this).apply {
            text = "12キー JSON"
            setOnClickListener { openJsonEditor("12key") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = dp(4) })
        row.addView(Button(this).apply {
            text = "QWERTY JSON"
            setOnClickListener { openJsonEditor("qwerty") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        body.addView(row)

        toggle.setOnClickListener {
            val open = body.visibility != View.VISIBLE
            body.visibility = if (open) View.VISIBLE else View.GONE
            toggle.text = if (open) "▼ 上級者向け設定（配列JSONを直接編集）" else "▶ 上級者向け設定（配列JSONを直接編集）"
        }
        parent.addView(toggle)
        parent.addView(body)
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
            setPadding(dp(14), dp(12), dp(14), dp(12))
            setOnClickListener { onClick() }
            val textCol = LinearLayout(this@SettingsActivity).apply { orientation = LinearLayout.VERTICAL }
            textCol.addView(TextView(this@SettingsActivity).apply {
                text = title
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
            })
            textCol.addView(TextView(this@SettingsActivity).apply {
                text = subtitle
                textSize = 12f
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
            })
            addView(textCol, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(TextView(this@SettingsActivity).apply {
                text = "›"
                textSize = 24f
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
                setPadding(dp(8), 0, 0, 0)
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
                dp(16).toFloat()
            )
            setPadding(dp(16), dp(14), dp(16), dp(14))
            addView(TextView(this@SettingsActivity).apply {
                text = title
                textSize = 16.5f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_fg))
                setPadding(0, 0, 0, dp(6))
            })
        }
    }

    private fun cardLayoutParams() = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.MATCH_PARENT,
        LinearLayout.LayoutParams.WRAP_CONTENT
    ).apply { topMargin = dp(12) }

    private fun caption(text: String): TextView = TextView(this).apply {
        this.text = text
        textSize = 12.5f
        setTextColor(ContextCompat.getColor(this@SettingsActivity, R.color.th_key_sub))
        setPadding(0, dp(2), 0, dp(6))
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
