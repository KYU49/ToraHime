package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Typeface
import android.os.Bundle
import android.provider.Settings
import android.util.TypedValue
import android.view.Gravity
import android.view.inputmethod.InputMethodManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.EngineMode
import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * 寅姫 (ToraHime) Settings & Calibration Activity:
 * - Enable/select IME
 * - Runtime engine mode switcher (Hybrid / MitsumeOnly / NagamochiOnly / LexiconOnly)
 * - In-app Hugging Face model downloader (Mitsume & Nagamochi)
 * - Declarative JSON layout switcher/editor + 12-key empty flick slot customizer
 * - Interactive 12-key Power-Voronoi & flick-angle distortion calibrator
 * - History / privacy controls
 */
class SettingsActivity : AppCompatActivity() {

    private lateinit var prefs: PrefsStore
    private lateinit var modelManager: ModelManager
    private lateinit var calibratorView: DistortionCalibratorView
    private lateinit var selectedKeyLabel: TextView
    private lateinit var scaleXBar: SeekBar
    private lateinit var scaleYBar: SeekBar
    private lateinit var rotBar: SeekBar
    private lateinit var weightBar: SeekBar
    private lateinit var deadzoneBar: SeekBar
    private var suppressSliderCallback = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        modelManager = ModelManager(this)
        ToraHimeNative.ensureLoaded()

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val p = dp(16)
            setPadding(p, p, p, dp(32))
        }

        root.addView(TextView(this).apply {
            text = getString(R.string.settings_title)
            textSize = 22f
            typeface = Typeface.DEFAULT_BOLD
        })
        root.addView(sectionCaption("Pure Rust SIMD 変換エンジン（Mitsume × Nagamochi）"))

        addImeSetupSection(root)
        addEngineModeSection(root)
        addModelManagerSection(root)
        addLayoutAndFlickSection(root)
        addDistortionSection(root)
        addHistoryPrivacySection(root)

        setContentView(ScrollView(this).apply {
            fitsSystemWindows = true
            addView(root)
        })
    }

    private fun addImeSetupSection(parent: LinearLayout) {
        parent.addView(sectionHeader("1. キーボード有効化"))
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(Button(this).apply {
            text = "IMEを有効にする"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        row.addView(Button(this).apply {
            text = "入力方法を切替"
            setOnClickListener {
                val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                imm?.showInputMethodPicker()
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        parent.addView(row)
    }

    private fun addEngineModeSection(parent: LinearLayout) {
        parent.addView(sectionHeader("2. 変換エンジンモード"))
        val rg = RadioGroup(this)
        val current = prefs.engineMode
        for (mode in EngineMode.entries) {
            val rb = RadioButton(this).apply {
                text = mode.displayLabel
                isChecked = mode == current
                setOnClickListener {
                    prefs.engineMode = mode
                    if (ToraHimeNative.ensureLoaded()) {
                        ToraHimeNative.setMode(mode.wireName)
                    }
                    toast("モード変更: ${mode.displayLabel}")
                }
            }
            rg.addView(rb)
        }
        parent.addView(rg)
    }

    private fun addModelManagerSection(parent: LinearLayout) {
        parent.addView(sectionHeader("3. 変換モデル管理（Hugging Face）"))
        parent.addView(sectionCaption("モデル重みはGit/APKに含めず、端末内に直接ダウンロードします。"))
        for (spec in modelManager.availableModels) {
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setPadding(dp(10), dp(10), dp(10), dp(10))
                setBackgroundColor(0x14808080)
            }
            val title = TextView(this).apply {
                text = "${spec.title} (${spec.sizeHint})"
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
            }
            val license = sectionCaption(spec.licenseNote)
            val status = TextView(this).apply {
                text = if (modelManager.isDownloaded(spec)) "状態: ダウンロード済み" else "状態: 未ダウンロード"
                textSize = 12f
            }
            val bar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
                max = 100
                visibility = ProgressBar.GONE
            }
            val btnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
            val dlBtn = Button(this).apply {
                text = if (modelManager.isDownloaded(spec)) "読み込み" else "ダウンロード"
                setOnClickListener {
                    if (modelManager.isDownloaded(spec)) {
                        loadModelIntoNative(spec)
                        return@setOnClickListener
                    }
                    isEnabled = false
                    bar.visibility = ProgressBar.VISIBLE
                    lifecycleScope.launch {
                        val res = modelManager.download(spec) { file, pct ->
                            runOnUiThread {
                                status.text = "取得中: $file ($pct%)"
                                bar.progress = pct
                            }
                        }
                        isEnabled = true
                        bar.visibility = ProgressBar.GONE
                        res.onSuccess {
                            status.text = "状態: ダウンロード済み"
                            text = "読み込み"
                            loadModelIntoNative(spec)
                        }.onFailure { e ->
                            status.text = "失敗: ${e.message}"
                            toast("ダウンロード失敗: ${e.message}")
                        }
                    }
                }
            }
            val delBtn = Button(this).apply {
                text = "削除"
                setOnClickListener {
                    modelManager.delete(spec)
                    status.text = "状態: 未ダウンロード"
                    dlBtn.text = "ダウンロード"
                }
            }
            btnRow.addView(dlBtn, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.4f))
            btnRow.addView(delBtn, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            card.addView(title)
            card.addView(license)
            card.addView(status)
            card.addView(bar)
            card.addView(btnRow)
            parent.addView(card, LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(8) })
        }
    }

    private fun loadModelIntoNative(spec: ModelSpec) {
        lifecycleScope.launch(Dispatchers.IO) {
            val ok = if (ToraHimeNative.ensureLoaded()) {
                if (spec.isNagamochiGguf) {
                    val file = java.io.File(modelManager.modelDir(spec), "model-Q5_K_M.gguf")
                    ToraHimeNative.loadNagamochiGguf(file.absolutePath, true)
                } else {
                    ToraHimeNative.loadMitsume(modelManager.modelDir(spec).absolutePath)
                }
            } else false
            withContext(Dispatchers.Main) {
                toast(if (ok) "${spec.title} を読み込みました" else "${spec.title} の読み込みに失敗")
            }
        }
    }

    private fun addLayoutAndFlickSection(parent: LinearLayout) {
        parent.addView(sectionHeader("4. 配列プリセット・JSON編集・空きフリック割当"))

        val presetRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        presetRow.addView(Button(this).apply {
            text = "QWERTY: 標準"
            setOnClickListener {
                prefs.activeQwertyPreset = "default_qwerty.json"
                prefs.customQwertyLayoutJson = null
                val j = prefs.loadQwertyLayoutJson()
                if (ToraHimeNative.ensureLoaded()) ToraHimeNative.setLayoutJson("qwerty", j)
                toast("QWERTYをGboard標準に設定")
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        presetRow.addView(Button(this).apply {
            text = "QWERTY: コンパクト"
            setOnClickListener {
                prefs.activeQwertyPreset = "compact_qwerty.json"
                prefs.customQwertyLayoutJson = null
                val j = prefs.loadQwertyLayoutJson()
                if (ToraHimeNative.ensureLoaded()) ToraHimeNative.setLayoutJson("qwerty", j)
                toast("QWERTYをコンパクト配列に設定")
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        parent.addView(presetRow)

        val jsonRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        jsonRow.addView(Button(this).apply {
            text = "12キー JSON編集"
            setOnClickListener { openLayoutJsonEditor("12key") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        jsonRow.addView(Button(this).apply {
            text = "QWERTY JSON編集"
            setOnClickListener { openLayoutJsonEditor("qwerty") }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        parent.addView(jsonRow)

        // Empty flick slot assigner
        parent.addView(sectionCaption("12キー空きフリック割り当て（例: や左/右、わ下、゛゜小）"))
        val spec12 = ConversionStateParser.parseLayout(prefs.load12KeyLayoutJson())
        val keySpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@SettingsActivity,
                android.R.layout.simple_spinner_dropdown_item,
                spec12.keys.map { "${it.label} (${it.id})" }
            )
        }
        val dirs = listOf(FlickDirection.LEFT, FlickDirection.UP, FlickDirection.RIGHT, FlickDirection.DOWN)
        val dirSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@SettingsActivity,
                android.R.layout.simple_spinner_dropdown_item,
                dirs.map { "${it.jaLabel} (${it.jsonKey})" }
            )
        }
        val input = EditText(this).apply {
            hint = "割り当てる文字（空欄で解除）"
        }
        val assignBtn = Button(this).apply {
            text = "フリック枠に保存"
            setOnClickListener {
                val key = spec12.keys.getOrNull(keySpinner.selectedItemPosition) ?: return@setOnClickListener
                val dir = dirs.getOrNull(dirSpinner.selectedItemPosition) ?: return@setOnClickListener
                val txt = input.text?.toString()
                val updated = ConversionStateParser.assignFlickSlotInJson(
                    prefs.load12KeyLayoutJson(), key.id, dir, txt.takeIf { !it.isNullOrEmpty() }
                )
                prefs.custom12KeyLayoutJson = updated
                if (ToraHimeNative.ensureLoaded()) ToraHimeNative.setLayoutJson("12key", updated)
                toast("${key.label}・${dir.jaLabel} -> ${if (txt.isNullOrEmpty()) "解除" else txt}")
            }
        }
        parent.addView(keySpinner)
        parent.addView(dirSpinner)
        parent.addView(input)
        parent.addView(assignBtn)
    }

    private fun openLayoutJsonEditor(kind: String) {
        val current = if (kind == "qwerty") prefs.loadQwertyLayoutJson() else prefs.load12KeyLayoutJson()
        val editor = EditText(this).apply {
            setText(current)
            textSize = 11f
            typeface = Typeface.MONOSPACE
            minLines = 12
        }
        AlertDialog.Builder(this)
            .setTitle(if (kind == "qwerty") "QWERTY配列 JSON" else "12キー配列 JSON")
            .setView(ScrollView(this).apply { addView(editor) })
            .setPositiveButton("保存") { _, _ ->
                val text = editor.text.toString()
                runCatching { ConversionStateParser.parseLayout(text) }.onSuccess {
                    if (kind == "qwerty") prefs.customQwertyLayoutJson = text else prefs.custom12KeyLayoutJson = text
                    if (ToraHimeNative.ensureLoaded()) ToraHimeNative.setLayoutJson(kind, text)
                    toast("レイアウトを保存しました")
                }.onFailure { e ->
                    toast("JSONエラー: ${e.message}")
                }
            }
            .setNeutralButton("初期値へ戻す") { _, _ ->
                if (kind == "qwerty") prefs.customQwertyLayoutJson = null else prefs.custom12KeyLayoutJson = null
                val def = if (kind == "qwerty") prefs.loadQwertyLayoutJson() else prefs.load12KeyLayoutJson()
                if (ToraHimeNative.ensureLoaded()) ToraHimeNative.setLayoutJson(kind, def)
                toast("初期配列に戻しました")
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun addDistortionSection(parent: LinearLayout) {
        parent.addView(sectionHeader("5. 12キー形状・フリック方向歪み設定"))
        parent.addView(sectionCaption("キーをタップで選択・ドラッグで中心移動、オレンジの丸をドラッグでフリック方向境界を歪ませます。"))

        val spec12 = ConversionStateParser.parseLayout(prefs.load12KeyLayoutJson())
        val currentDist = prefs.distortionJson
            ?: (if (ToraHimeNative.ensureLoaded()) ToraHimeNative.getDistortionJson() else "{}")
        val polys = if (ToraHimeNative.ensureLoaded()) {
            ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
        } else emptyList()

        selectedKeyLabel = TextView(this).apply {
            text = "選択中キー: -"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
        }
        calibratorView = DistortionCalibratorView(this).apply {
            onSelectionChanged = { keyId, data ->
                selectedKeyLabel.text = "選択中キー: ${spec12.findKey(keyId)?.label ?: keyId} ($keyId)"
                syncSlidersFrom(data)
            }
            onDistortionChanged = { json ->
                prefs.distortionJson = json
                if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.setDistortionJson(json)
                    val updatedPolys = ConversionStateParser.parsePolygons(
                        ToraHimeNative.getDistortionPolygonsJson(60, 40)
                    )
                    updatePolygons(updatedPolys)
                }
            }
        }
        parent.addView(selectedKeyLabel)
        parent.addView(calibratorView, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, dp(240)
        ).apply { topMargin = dp(6); bottomMargin = dp(8) })

        scaleXBar = addSlider(parent, "横スケール (Scale X)") { p ->
            calibratorView.updateSelectedDistortion { it.scaleX = 0.6f + p / 100f }
        }
        scaleYBar = addSlider(parent, "縦スケール (Scale Y)") { p ->
            calibratorView.updateSelectedDistortion { it.scaleY = 0.6f + p / 100f }
        }
        rotBar = addSlider(parent, "回転 (Rotation)") { p ->
            calibratorView.updateSelectedDistortion { it.rotationRad = (p - 50) / 50f * 0.6f }
        }
        weightBar = addSlider(parent, "領域の広さ (Voronoi Weight)") { p ->
            calibratorView.updateSelectedDistortion { it.voronoiWeight = (p - 50) / 50f * 0.02f }
        }
        deadzoneBar = addSlider(parent, "フリック判定距離 (Deadzone)") { p ->
            calibratorView.updateSelectedDistortion { it.deadzoneRadius = 0.015f + p / 100f * 0.105f }
        }
        calibratorView.bind(spec12, currentDist, polys)

        parent.addView(Switch(this).apply {
            text = "オンライン自動適応（EMA）"
            isChecked = calibratorView.getAdaptive()
            setOnCheckedChangeListener { _, checked -> calibratorView.setAdaptive(checked) }
        })
        parent.addView(Switch(this).apply {
            text = "歪みセル境界をキーボード上に表示"
            isChecked = prefs.showWarpedKeycaps
            setOnCheckedChangeListener { _, checked -> prefs.showWarpedKeycaps = checked }
        })
        parent.addView(Button(this).apply {
            text = "歪み設定をリセット"
            setOnClickListener {
                val resetJson = if (ToraHimeNative.ensureLoaded()) ToraHimeNative.resetDistortion() else "{}"
                prefs.distortionJson = resetJson
                val p = if (ToraHimeNative.ensureLoaded()) {
                    ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
                } else emptyList()
                calibratorView.bind(spec12, resetJson, p)
                toast("歪み設定を初期化しました")
            }
        })
    }

    private fun syncSlidersFrom(d: KeyDistortionData) {
        suppressSliderCallback = true
        scaleXBar.progress = ((d.scaleX - 0.6f) * 100f).toInt().coerceIn(0, 100)
        scaleYBar.progress = ((d.scaleY - 0.6f) * 100f).toInt().coerceIn(0, 100)
        rotBar.progress = (d.rotationRad / 0.6f * 50f + 50f).toInt().coerceIn(0, 100)
        weightBar.progress = (d.voronoiWeight / 0.02f * 50f + 50f).toInt().coerceIn(0, 100)
        deadzoneBar.progress = ((d.deadzoneRadius - 0.015f) / 0.105f * 100f).toInt().coerceIn(0, 100)
        suppressSliderCallback = false
    }

    private fun addSlider(parent: LinearLayout, label: String, onChange: (Int) -> Unit): SeekBar {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        row.addView(TextView(this).apply {
            text = label
            textSize = 12f
        }, LinearLayout.LayoutParams(dp(150), LinearLayout.LayoutParams.WRAP_CONTENT))
        val bar = SeekBar(this).apply {
            max = 100
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                    if (fromUser && !suppressSliderCallback) onChange(progress)
                }
                override fun onStartTrackingTouch(sb: SeekBar?) = Unit
                override fun onStopTrackingTouch(sb: SeekBar?) = Unit
            })
        }
        row.addView(bar, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        parent.addView(row)
        return bar
    }

    private fun addHistoryPrivacySection(parent: LinearLayout) {
        parent.addView(sectionHeader("6. 履歴・プライバシー"))
        parent.addView(Switch(this).apply {
            text = "シークレットモード（Nagamochi学習停止）"
            isChecked = prefs.incognitoMode
            setOnCheckedChangeListener { _, checked ->
                prefs.incognitoMode = checked
                if (ToraHimeNative.ensureLoaded()) ToraHimeNative.setIncognito(checked)
            }
        })
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(Button(this).apply {
            text = "直前の確定を戻す"
            setOnClickListener {
                val ok = ToraHimeNative.ensureLoaded() && ToraHimeNative.undoLastCommit()
                toast(if (ok) "直前の確定履歴を巻き戻しました" else "戻せる履歴がありません")
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        row.addView(Button(this).apply {
            text = "履歴を全消去"
            setOnClickListener {
                if (ToraHimeNative.ensureLoaded()) ToraHimeNative.clearHistory()
                toast("Nagamochi履歴を消去しました")
            }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        parent.addView(row)
    }

    private fun sectionHeader(title: String): TextView = TextView(this).apply {
        text = title
        textSize = 17f
        typeface = Typeface.DEFAULT_BOLD
        setPadding(0, dp(18), 0, dp(6))
    }

    private fun sectionCaption(msg: String): TextView = TextView(this).apply {
        text = msg
        textSize = 12f
        alpha = 0.78f
        setPadding(0, dp(2), 0, dp(6))
    }

    private fun toast(msg: String) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
