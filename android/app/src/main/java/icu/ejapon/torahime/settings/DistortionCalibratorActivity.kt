package icu.ejapon.torahime.settings

import android.app.AlertDialog
import android.graphics.Typeface
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import icu.ejapon.torahime.ui.Flick12KeyView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/**
 * Guided typing auto-calibrator for per-key 12-key flick distortion:
 * - Bottom-docked `capturePad` at exact full-width × 248dp matching the real IME position & size.
 * - Multiple named profiles via `DistortionProfileStore` (create / rename / switch / delete).
 * - Non-destructive online adaptation: `adaptive_delta` never overwrites baseline `per_key`, and
 *   can be reset independently back to the measured baseline.
 */
class DistortionCalibratorActivity : AppCompatActivity() {

    private data class PromptItem(
        val ch: String,
        val expectedKeyId: String,
        val keyLabel: String,
        val expectedDir: FlickDirection
    )

    private lateinit var prefs: PrefsStore
    private lateinit var profileStore: DistortionProfileStore
    private lateinit var layoutSpec: KeyboardLayoutSpec

    private lateinit var modeToggleBtn: Button
    private lateinit var profileSpinner: Spinner
    private var suppressSpinnerCallback = false
    private var profileList: List<NamedDistortionProfile> = emptyList()

    private lateinit var calibrationSection: LinearLayout
    private lateinit var previewSection: LinearLayout
    private lateinit var bottomDock: LinearLayout

    private lateinit var promptCounter: TextView
    private lateinit var promptCharView: TextView
    private lateinit var promptHintView: TextView
    private lateinit var promptErrorView: TextView
    private lateinit var promptProgress: ProgressBar
    private lateinit var capturePad: Flick12KeyView

    private lateinit var resultSummary: TextView
    private lateinit var previewView: DistortionCalibratorView
    private lateinit var fineTuneBody: LinearLayout
    private lateinit var manualSelectedLabel: TextView
    private lateinit var warpedSwitch: Switch
    private lateinit var adaptiveSwitch: Switch

    private val quickCourse = "あいうえおかきくけこさしすせそやゆよわをんー"
    private val fullCourse = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんー"
    private var currentCourseChars: String = fullCourse
    private var isCalibratingMode: Boolean = true

    private var prompts: List<PromptItem> = emptyList()
    private var promptIdx: Int = 0
    private val recordedStrokes = ArrayList<JSONObject>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        profileStore = DistortionProfileStore(prefs)
        ToraHimeNative.ensureLoaded()
        val j12 = prefs.load12KeyLayoutJson()
        layoutSpec = ConversionStateParser.parseLayout(j12)
        ToraHimeNative.setLayoutJson("12key", j12)
        val initialProfile = profileStore.getActiveProfile()
        if (initialProfile.distortionJson.isNotBlank()) {
            ToraHimeNative.setDistortionJson(initialProfile.distortionJson)
        } else {
            ToraHimeNative.resetDistortion()
        }

        val outerRoot = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_bg))
        }

        val topContent = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(16))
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
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_fg))
            setOnClickListener { finish() }
        }, LinearLayout.LayoutParams(dp(44), dp(44)))
        header.addView(TextView(this).apply {
            text = "フリックの歪み調整"
            textSize = 18f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_fg))
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        modeToggleBtn = Button(this).apply {
            text = "プレビュー・管理"
            textSize = 12f
            setOnClickListener { setCalibratingMode(!isCalibratingMode) }
        }
        header.addView(modeToggleBtn)
        topContent.addView(header)

        // Named profile selector bar
        val profileCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(12).toFloat()
            )
            setPadding(dp(10), dp(8), dp(10), dp(8))
        }
        val spinnerRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        spinnerRow.addView(TextView(this).apply {
            text = "パターン："
            textSize = 12.5f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_fg))
        })
        profileSpinner = Spinner(this).apply {
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                    if (suppressSpinnerCallback) return
                    val chosen = profileList.getOrNull(pos) ?: return
                    val active = profileStore.getActiveProfile()
                    if (chosen.id != active.id) {
                        val switched = profileStore.setActiveProfile(chosen.id)
                        applyProfileJsonToNativeAndUi(switched.distortionJson)
                    }
                }
                override fun onNothingSelected(p: AdapterView<*>?) = Unit
            }
        }
        spinnerRow.addView(profileSpinner, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        profileCard.addView(spinnerRow)

        val profileBtnRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        profileBtnRow.addView(Button(this).apply {
            text = "+新規"
            textSize = 11.5f
            setOnClickListener { promptCreateProfile() }
        }, LinearLayout.LayoutParams(0, dp(36), 1f).apply { marginEnd = dp(3) })
        profileBtnRow.addView(Button(this).apply {
            text = "名前変更"
            textSize = 11.5f
            setOnClickListener { promptRenameProfile() }
        }, LinearLayout.LayoutParams(0, dp(36), 1f).apply {
            marginStart = dp(3)
            marginEnd = dp(3)
        })
        profileBtnRow.addView(Button(this).apply {
            text = "削除"
            textSize = 11.5f
            setOnClickListener { confirmDeleteProfile() }
        }, LinearLayout.LayoutParams(0, dp(36), 0.9f).apply { marginStart = dp(3) })
        profileCard.addView(profileBtnRow, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })
        topContent.addView(profileCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })

        // === Calibration Section (top prompt info; pad is pinned to screen bottom!) ===
        calibrationSection = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        calibrationSection.addView(TextView(this).apply {
            text = "下のキーボードは実際のIMEと同じ最下部・同じ高さに固定されています。いつもの持ち方で入力してください。"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(8), dp(4), dp(6))
        })

        val courseRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        courseRow.addView(Button(this).apply {
            text = "フル (46文字・基本)"
            textSize = 12f
            setOnClickListener { startCourse(fullCourse) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.15f).apply { marginEnd = dp(4) })
        courseRow.addView(Button(this).apply {
            text = "クイック (22文字)"
            textSize = 12f
            setOnClickListener { startCourse(quickCourse) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        calibrationSection.addView(courseRow)

        val promptCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(10), dp(14), dp(10))
        }
        promptCounter = TextView(this).apply {
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_sub))
            gravity = Gravity.CENTER
        }
        promptCharView = TextView(this).apply {
            textSize = 46f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_accent_fg))
            gravity = Gravity.CENTER
        }
        promptHintView = TextView(this).apply {
            textSize = 14f
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_fg))
            gravity = Gravity.CENTER
            setPadding(0, dp(2), 0, dp(6))
        }
        promptErrorView = TextView(this).apply {
            visibility = View.GONE
            textSize = 12.5f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(0xFFC5221F.toInt())
            background = EdgeToEdgeHelper.roundedCard(0xFFFCE8E6.toInt(), dp(8).toFloat())
            setPadding(dp(10), dp(6), dp(10), dp(6))
        }
        promptProgress = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
        }
        val padActions = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        padActions.addView(Button(this).apply {
            text = "やり直す"
            setOnClickListener { startCourse(currentCourseChars) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
        padActions.addView(Button(this).apply {
            text = "ここまでで計算"
            setOnClickListener { finishAndFit() }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))

        promptCard.addView(promptCounter)
        promptCard.addView(promptCharView)
        promptCard.addView(promptHintView)
        promptCard.addView(promptErrorView, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(6) })
        promptCard.addView(promptProgress, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(6) })
        promptCard.addView(padActions)

        calibrationSection.addView(promptCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        topContent.addView(calibrationSection)

        // === Preview / Management Section ===
        previewSection = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
        }
        val resultCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(14), dp(14), dp(14))
        }
        resultSummary = TextView(this).apply {
            text = "現在の歪みプレビュー"
            textSize = 14f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_fg))
            setPadding(0, 0, 0, dp(8))
        }
        previewView = DistortionCalibratorView(this).apply {
            interactiveEditEnabled = false
            onSelectionChanged = { kid, _ ->
                val label = layoutSpec.findKey(kid)?.label ?: kid
                manualSelectedLabel.text = "選択中: 「$label」"
            }
            onDistortionChanged = { json ->
                profileStore.updateActiveDistortionJson(json)
                if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.setDistortionJson(json)
                    refreshPolygons()
                }
            }
        }
        resultCard.addView(resultSummary)
        resultCard.addView(previewView, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            dp(228)
        ))
        resultCard.addView(Button(this).apply {
            text = "再計測する"
            setOnClickListener {
                startCourse(currentCourseChars)
                setCalibratingMode(true)
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        previewSection.addView(resultCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(10) })

        val optCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(12), dp(14), dp(12))
        }
        warpedSwitch = Switch(this).apply {
            text = "キーボードに歪んだ枠と文字の傾きを表示"
            isChecked = prefs.showWarpedKeycaps
            setOnCheckedChangeListener { _, checked ->
                prefs.showWarpedKeycaps = checked
                capturePad.showWarpedOverlay = checked
            }
        }
        adaptiveSwitch = Switch(this).apply {
            text = "普段の入力で自動最適化（元の測定値は上書きしない）"
            isChecked = true
            setOnCheckedChangeListener { _, checked ->
                previewView.setAdaptive(checked)
            }
        }
        optCard.addView(warpedSwitch)
        optCard.addView(adaptiveSwitch, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(6) })
        optCard.addView(Button(this).apply {
            text = "自動最適化のみリセット（元の測定値に戻す）"
            setOnClickListener {
                lifecycleScope.launch(Dispatchers.IO) {
                    val baseOnly = ToraHimeNative.resetDistortionAdaptation()
                    if (baseOnly.isNotBlank()) {
                        profileStore.updateActiveDistortionJson(baseOnly)
                    }
                    val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
                    withContext(Dispatchers.Main) {
                        previewView.bind(layoutSpec, baseOnly, polys)
                        capturePad.updatePolygons(polys)
                        resultSummary.text = "自動最適化分のみリセットし、元の測定値に戻しました"
                        Toast.makeText(this@DistortionCalibratorActivity, "元の測定値に戻しました", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        optCard.addView(Button(this).apply {
            text = "このプロファイルを初期化"
            setOnClickListener {
                lifecycleScope.launch(Dispatchers.IO) {
                    val fresh = ToraHimeNative.resetDistortion()
                    profileStore.updateActiveDistortionJson(fresh)
                    val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
                    withContext(Dispatchers.Main) {
                        previewView.bind(layoutSpec, fresh, polys)
                        capturePad.updatePolygons(polys)
                        resultSummary.text = "このプロファイルを初期状態にリセットしました"
                        Toast.makeText(this@DistortionCalibratorActivity, "初期化しました", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(4) })
        previewSection.addView(optCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(10) })

        val fineToggle = TextView(this).apply {
            text = "▶ 手動で微調整（上級者向け）"
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_sub))
            setPadding(dp(6), dp(14), dp(6), dp(8))
        }
        fineTuneBody = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(12), dp(14), dp(12))
        }
        manualSelectedLabel = TextView(this).apply {
            text = "上のプレビューでキーを選んで中心やオレンジ色の角度ハンドルをドラッグできます。"
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_sub))
        }
        fineTuneBody.addView(manualSelectedLabel)
        fineTuneBody.addView(Button(this).apply {
            text = "選択中のキーだけリセット"
            setOnClickListener {
                previewView.resetSelectedKey()
                refreshPolygons()
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        fineToggle.setOnClickListener {
            val open = fineTuneBody.visibility != View.VISIBLE
            fineTuneBody.visibility = if (open) View.VISIBLE else View.GONE
            previewView.interactiveEditEnabled = open
            previewView.invalidate()
            fineToggle.text = if (open) "▼ 手動で微調整（上級者向け）" else "▶ 手動で微調整（上級者向け）"
        }
        previewSection.addView(fineToggle)
        previewSection.addView(fineTuneBody)
        topContent.addView(previewSection)

        val topScroll = ScrollView(this).apply {
            addView(topContent)
        }
        outerRoot.addView(topScroll, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f
        ))

        // Bottom-pinned exact IME-sized capture pad (no horizontal/bottom padding!)
        bottomDock = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_bg))
        }
        capturePad = Flick12KeyView(this).apply {
            captureOnlyForCalibration = true
            showWarpedOverlay = prefs.showWarpedKeycaps
            setLayout(layoutSpec)
            onRawStroke = { _, tx, ty, dx, dy -> handleCapturedStroke(tx, ty, dx, dy) }
        }
        bottomDock.addView(capturePad, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            dp(248)
        ))
        outerRoot.addView(bottomDock, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ))

        setContentView(outerRoot)
        EdgeToEdgeHelper.enable(this, outerRoot)

        refreshProfileSpinner()
        loadCurrentProfileIntoPreview()
        startCourse(fullCourse)
        setCalibratingMode(true)
    }

    private fun setCalibratingMode(calibrating: Boolean) {
        isCalibratingMode = calibrating
        calibrationSection.visibility = if (calibrating) View.VISIBLE else View.GONE
        bottomDock.visibility = if (calibrating) View.VISIBLE else View.GONE
        previewSection.visibility = if (calibrating) View.GONE else View.VISIBLE
        modeToggleBtn.text = if (calibrating) "プレビュー・管理" else "計測に戻る"
    }

    private fun refreshProfileSpinner() {
        profileList = profileStore.listProfiles()
        val activeId = profileStore.getActiveProfile().id
        val names = profileList.map { it.name }
        suppressSpinnerCallback = true
        profileSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, names)
        val idx = profileList.indexOfFirst { it.id == activeId }.coerceAtLeast(0)
        profileSpinner.setSelection(idx)
        suppressSpinnerCallback = false
    }

    private fun applyProfileJsonToNativeAndUi(distJson: String) {
        lifecycleScope.launch(Dispatchers.IO) {
            val effectiveJson = if (distJson.isNotBlank()) {
                ToraHimeNative.setDistortionJson(distJson)
                distJson
            } else {
                ToraHimeNative.resetDistortion()
            }
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            withContext(Dispatchers.Main) {
                previewView.bind(layoutSpec, effectiveJson, polys)
                adaptiveSwitch.isChecked = previewView.getAdaptive()
                capturePad.updatePolygons(polys)
            }
        }
    }

    private fun promptCreateProfile() {
        val edit = EditText(this).apply {
            hint = "例：片手右手・寝転び・左手"
            setSingleLine(true)
        }
        AlertDialog.Builder(this)
            .setTitle("新しい歪みパターンを作成")
            .setView(edit)
            .setPositiveButton("作成") { _, _ ->
                val p = profileStore.createProfile(edit.text.toString(), "")
                refreshProfileSpinner()
                applyProfileJsonToNativeAndUi(p.distortionJson)
                startCourse(currentCourseChars)
                setCalibratingMode(true)
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun promptRenameProfile() {
        val active = profileStore.getActiveProfile()
        val edit = EditText(this).apply {
            setText(active.name)
            setSingleLine(true)
        }
        AlertDialog.Builder(this)
            .setTitle("パターン名を変更")
            .setView(edit)
            .setPositiveButton("保存") { _, _ ->
                if (profileStore.renameProfile(active.id, edit.text.toString())) {
                    refreshProfileSpinner()
                }
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun confirmDeleteProfile() {
        val active = profileStore.getActiveProfile()
        if (profileStore.listProfiles().size <= 1) {
            Toast.makeText(this, "最後のパターンは削除できません", Toast.LENGTH_SHORT).show()
            return
        }
        AlertDialog.Builder(this)
            .setTitle("「${active.name}」を削除しますか？")
            .setPositiveButton("削除") { _, _ ->
                if (profileStore.deleteProfile(active.id)) {
                    refreshProfileSpinner()
                    applyProfileJsonToNativeAndUi(profileStore.getActiveProfile().distortionJson)
                }
            }
            .setNegativeButton("キャンセル", null)
            .show()
    }

    private fun buildPrompts(chars: String): List<PromptItem> {
        val out = ArrayList<PromptItem>()
        for (c in chars) {
            val s = c.toString()
            var found: PromptItem? = null
            for (k in layoutSpec.keys) {
                val fm = k.flick ?: continue
                for (dir in FlickDirection.entries) {
                    val act = fm.get(dir)
                    if (act?.type == "text" && act.value == s) {
                        found = PromptItem(s, k.id, k.label, dir)
                        break
                    }
                }
                if (found != null) break
            }
            if (found != null) out.add(found)
        }
        return out
    }

    private fun startCourse(chars: String) {
        currentCourseChars = chars
        prompts = buildPrompts(chars)
        promptIdx = 0
        recordedStrokes.clear()
        promptErrorView.visibility = View.GONE
        renderCurrentPrompt()
    }

    private fun dirHint(dir: FlickDirection): String = when (dir) {
        FlickDirection.CENTER -> "タップ"
        FlickDirection.LEFT -> "← 左へフリック"
        FlickDirection.UP -> "↑ 上へフリック"
        FlickDirection.RIGHT -> "→ 右へフリック"
        FlickDirection.DOWN -> "↓ 下へフリック"
    }

    private fun renderCurrentPrompt() {
        val p = prompts.getOrNull(promptIdx) ?: return
        promptCounter.text = "${promptIdx + 1} / ${prompts.size}"
        promptCharView.text = p.ch
        promptHintView.text = "「${p.keyLabel}」キーを ${dirHint(p.expectedDir)}"
        promptProgress.progress = if (prompts.isEmpty()) 0 else ((promptIdx * 100) / prompts.size)
    }

    private fun handleCapturedStroke(tx: Float, ty: Float, dx: Float, dy: Float) {
        val p = prompts.getOrNull(promptIdx) ?: return
        val expectedKey = layoutSpec.findKey(p.expectedKeyId)
        if (expectedKey != null) {
            when (val res = CalibrationStrokeValidator.validate(expectedKey, p.expectedDir, tx, ty, dx, dy)) {
                is StrokeValidationResult.Invalid -> {
                    promptErrorView.text = "⚠ ${res.message}"
                    promptErrorView.visibility = View.VISIBLE
                    capturePad.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                    return
                }
                StrokeValidationResult.Valid -> {
                    promptErrorView.visibility = View.GONE
                }
            }
        }
        recordedStrokes.add(
            JSONObject().apply {
                put("expected_key_id", p.expectedKeyId)
                put("expected_dir", p.expectedDir.jsonKey)
                put("touch_x", tx.toDouble())
                put("touch_y", ty.toDouble())
                put("dx", dx.toDouble())
                put("dy", dy.toDouble())
            }
        )
        promptIdx++
        if (promptIdx >= prompts.size) {
            finishAndFit()
        } else {
            renderCurrentPrompt()
        }
    }

    private fun finishAndFit() {
        if (recordedStrokes.isEmpty()) {
            Toast.makeText(this, "まずは数文字入力してください", Toast.LENGTH_SHORT).show()
            return
        }
        val arr = JSONArray()
        recordedStrokes.forEach { arr.put(it) }
        val payload = arr.toString()
        val count = recordedStrokes.size
        val profileName = profileStore.getActiveProfile().name

        setCalibratingMode(false)
        resultSummary.text = "自動調整を計算中..."
        lifecycleScope.launch(Dispatchers.IO) {
            val fittedJson = ToraHimeNative.fitDistortionFromStrokesJson(payload)
            if (fittedJson.isNotBlank() && fittedJson != "{}") {
                profileStore.updateActiveDistortionJson(fittedJson)
            }
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            withContext(Dispatchers.Main) {
                previewView.bind(layoutSpec, fittedJson, polys)
                adaptiveSwitch.isChecked = previewView.getAdaptive()
                capturePad.updatePolygons(polys)
                resultSummary.text = "✓ 「$profileName」に${count}件の入力から自動調整を保存しました！"
                Toast.makeText(this@DistortionCalibratorActivity, "自動調整を保存しました", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun loadCurrentProfileIntoPreview() {
        val active = profileStore.getActiveProfile()
        val distJson = active.distortionJson.ifBlank { ToraHimeNative.getDistortionJson() }
        lifecycleScope.launch(Dispatchers.IO) {
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            withContext(Dispatchers.Main) {
                previewView.bind(layoutSpec, distJson, polys)
                adaptiveSwitch.isChecked = previewView.getAdaptive()
                capturePad.updatePolygons(polys)
            }
        }
    }

    private fun refreshPolygons() {
        lifecycleScope.launch(Dispatchers.IO) {
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            withContext(Dispatchers.Main) {
                previewView.updatePolygons(polys)
                capturePad.updatePolygons(polys)
            }
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
