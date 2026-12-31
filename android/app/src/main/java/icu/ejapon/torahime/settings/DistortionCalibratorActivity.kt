package icu.ejapon.torahime.settings

import android.graphics.Typeface
import android.os.Bundle
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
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
 * Guided typing auto-calibrator for per-key 12-key flick distortion.
 * Prompts the user to type/flick specific characters (Full 46-char course by default),
 * rejects obviously wrong-key or wrong-direction swipes, fits Power-Voronoi + twist via Rust,
 * and previews the resulting warped outer borders & tilted character labels immediately.
 */
class DistortionCalibratorActivity : AppCompatActivity() {

    private data class PromptItem(
        val ch: String,
        val expectedKeyId: String,
        val keyLabel: String,
        val expectedDir: FlickDirection
    )

    private lateinit var prefs: PrefsStore
    private lateinit var layoutSpec: KeyboardLayoutSpec
    private lateinit var promptCounter: TextView
    private lateinit var promptCharView: TextView
    private lateinit var promptHintView: TextView
    private lateinit var promptErrorView: TextView
    private lateinit var promptProgress: ProgressBar
    private lateinit var captureCard: LinearLayout
    private lateinit var capturePad: Flick12KeyView
    private lateinit var resultCard: LinearLayout
    private lateinit var resultSummary: TextView
    private lateinit var previewView: DistortionCalibratorView
    private lateinit var fineTuneBody: LinearLayout
    private lateinit var manualSelectedLabel: TextView
    private lateinit var warpedSwitch: Switch
    private lateinit var adaptiveSwitch: Switch

    private val quickCourse = "あいうえおかきくけこさしすせそやゆよわをんー"
    private val fullCourse = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんー"
    private var currentCourseChars: String = fullCourse

    private var prompts: List<PromptItem> = emptyList()
    private var promptIdx: Int = 0
    private val recordedStrokes = ArrayList<JSONObject>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = PrefsStore(this)
        ToraHimeNative.ensureLoaded()
        val j12 = prefs.load12KeyLayoutJson()
        layoutSpec = ConversionStateParser.parseLayout(j12)
        ToraHimeNative.setLayoutJson("12key", j12)
        prefs.distortionJson?.let { ToraHimeNative.setDistortionJson(it) }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_bg))
            val p = dp(16)
            setPadding(p, dp(10), p, dp(28))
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
            text = "フリックの歪み自動調整"
            textSize = 19f
            typeface = Typeface.DEFAULT_BOLD
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_fg))
        })
        root.addView(header)

        root.addView(TextView(this).apply {
            text = "表示された文字をいつも通りの持ち方で入力するだけで、押し位置のズレやフリックの傾きを自動調整します。明らかに違うキーや方向の入力はエラーとなりやり直しになります。"
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_sub))
            setPadding(dp(4), dp(4), dp(4), dp(12))
        })

        // Course selector (Full 46 chars first as default)
        val courseRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        courseRow.addView(Button(this).apply {
            text = "フル (46文字・基本)"
            setOnClickListener { startCourse(fullCourse) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.15f).apply { marginEnd = dp(4) })
        courseRow.addView(Button(this).apply {
            text = "クイック (22文字)"
            setOnClickListener { startCourse(quickCourse) }
        }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = dp(4) })
        root.addView(courseRow)

        // Capture Card
        captureCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(14), dp(14), dp(14))
        }
        promptCounter = TextView(this).apply {
            textSize = 12f
            setTextColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_sub))
            gravity = Gravity.CENTER
        }
        promptCharView = TextView(this).apply {
            textSize = 48f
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
        capturePad = Flick12KeyView(this).apply {
            captureOnlyForCalibration = true
            showWarpedOverlay = prefs.showWarpedKeycaps
            setLayout(layoutSpec)
            onRawStroke = { _, tx, ty, dx, dy -> handleCapturedStroke(tx, ty, dx, dy) }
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

        captureCard.addView(promptCounter)
        captureCard.addView(promptCharView)
        captureCard.addView(promptHintView)
        captureCard.addView(promptErrorView, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(8) })
        captureCard.addView(promptProgress, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { bottomMargin = dp(10) })
        captureCard.addView(capturePad, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            dp(248)
        ))
        captureCard.addView(padActions, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        root.addView(captureCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(12) })

        // Preview / Result Card
        resultCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = EdgeToEdgeHelper.roundedCard(
                ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_key_bg),
                dp(14).toFloat()
            )
            setPadding(dp(14), dp(14), dp(14), dp(14))
        }
        resultSummary = TextView(this).apply {
            text = "現在の歪みプレビュー（上のボタンから自動計測できます）"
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
                prefs.distortionJson = json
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
            setOnClickListener { startCourse(currentCourseChars) }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        root.addView(resultCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(12) })

        // Options Card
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
            text = "普段の入力で少しずつ自動微調整 (EMA)"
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
            text = "歪みをリセット"
            setOnClickListener {
                lifecycleScope.launch(Dispatchers.IO) {
                    val fresh = ToraHimeNative.resetDistortion()
                    prefs.distortionJson = fresh
                    val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
                    withContext(Dispatchers.Main) {
                        previewView.bind(layoutSpec, fresh, polys)
                        capturePad.updatePolygons(polys)
                        resultSummary.text = "歪みを初期状態にリセットしました"
                        Toast.makeText(this@DistortionCalibratorActivity, "リセットしました", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        }, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(8) })
        root.addView(optCard, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply { topMargin = dp(12) })

        // Collapsed manual fine-tune toggle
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
        root.addView(fineToggle)
        root.addView(fineTuneBody)

        val scroll = ScrollView(this).apply {
            setBackgroundColor(ContextCompat.getColor(this@DistortionCalibratorActivity, R.color.th_bg))
            addView(root)
        }
        setContentView(scroll)
        EdgeToEdgeHelper.enable(this, scroll)

        loadCurrentProfileIntoPreview()
        startCourse(fullCourse)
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
        captureCard.visibility = View.VISIBLE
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

        captureCard.visibility = View.GONE
        resultSummary.text = "自動調整を計算中..."
        lifecycleScope.launch(Dispatchers.IO) {
            val fittedJson = ToraHimeNative.fitDistortionFromStrokesJson(payload)
            if (fittedJson.isNotBlank() && fittedJson != "{}") {
                prefs.distortionJson = fittedJson
            }
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            withContext(Dispatchers.Main) {
                previewView.bind(layoutSpec, fittedJson, polys)
                adaptiveSwitch.isChecked = previewView.getAdaptive()
                capturePad.updatePolygons(polys)
                resultSummary.text = "✓ ${count}件の入力から自動調整しました！外枠と文字の傾きに反映済み"
                Toast.makeText(this@DistortionCalibratorActivity, "自動調整を保存しました", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun loadCurrentProfileIntoPreview() {
        val distJson = prefs.distortionJson ?: ToraHimeNative.getDistortionJson()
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
