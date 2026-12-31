package icu.ejapon.torahime

import android.content.Context
import android.content.Intent
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.LiveConversionState
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import icu.ejapon.torahime.settings.ModelManager
import icu.ejapon.torahime.settings.PrefsStore
import icu.ejapon.torahime.settings.SettingsActivity
import icu.ejapon.torahime.ui.CandidatePopupWindow
import icu.ejapon.torahime.ui.EmojiSymbolPanelView
import icu.ejapon.torahime.ui.Flick12KeyView
import icu.ejapon.torahime.ui.LiveConversionBarView
import icu.ejapon.torahime.ui.QwertyGlideView
import java.util.concurrent.Executors

/**
 * 寅姫 (ToraHime) Android InputMethodService.
 *
 * - Fetches bidirectional surrounding text (`left_context` + `right_context`) excluding composing span.
 * - `🌐` switches directly between 2 modes: Japanese 12-key Flick ↔ Seamless JP/EN QWERTY Glide.
 * - `🌐` long-press opens the system IME picker.
 * - `☆123` is full 1-cell width: tap opens Symbols, long-press opens Emoji.
 * - Runs all Rust neural inference on a dedicated single-thread executor so UI stays responsive.
 */
class ToraHimeImeService : InputMethodService() {

    private enum class PanelMode { TWELVE_KEY, QWERTY, SYMBOLS, EMOJI }

    private val engineExec = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    private lateinit var prefs: PrefsStore
    private lateinit var modelManager: ModelManager
    private lateinit var barView: LiveConversionBarView
    private lateinit var flick12KeyView: Flick12KeyView
    private lateinit var qwertyGlideView: QwertyGlideView
    private lateinit var emojiSymbolPanel: EmojiSymbolPanelView
    private lateinit var bodyContainer: FrameLayout
    private lateinit var candidatePopup: CandidatePopupWindow

    private var activeKeyboardMode: PanelMode = PanelMode.TWELVE_KEY
    private var currentPanel: PanelMode = PanelMode.TWELVE_KEY
    private var currentState: LiveConversionState = LiveConversionState()
    private var hasUndoableCommit = false

    override fun onCreate() {
        super.onCreate()
        prefs = PrefsStore(this)
        modelManager = ModelManager(this)
        candidatePopup = CandidatePopupWindow(this)
        initEngineAsync()
    }

    override fun onCreateInputView(): View {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        barView = LiveConversionBarView(this).apply {
            onToggleBoundary = { displayIdx ->
                runEngine({ ToraHimeNative.toggleBoundary(displayIdx) }, ::applyStateJson)
            }
            onSegmentTapped = { segIdx, screenX, anchor ->
                engineExec.execute {
                    if (!ToraHimeNative.ensureLoaded()) return@execute
                    val cands = ConversionStateParser.parseCandidates(ToraHimeNative.segmentCandidates(segIdx))
                    mainHandler.post {
                        candidatePopup.show(anchor, screenX, cands) { surface ->
                            runEngine({ ToraHimeNative.selectCandidate(segIdx, surface) }, ::applyStateJson)
                        }
                    }
                }
            }
            onCommitClicked = { commitCurrent() }
            onCommitDirect = { word ->
                engineExec.execute {
                    if (!ToraHimeNative.ensureLoaded()) return@execute
                    val committed = ToraHimeNative.commitDirect(word)
                    mainHandler.post {
                        if (committed.isNotEmpty()) {
                            currentInputConnection?.commitText(committed, 1)
                            hasUndoableCommit = true
                            currentState = LiveConversionState()
                            barView.updateState(currentState, true)
                        }
                    }
                }
            }
            onUndoClicked = {
                engineExec.execute {
                    if (ToraHimeNative.ensureLoaded()) {
                        ToraHimeNative.undoLastCommit()
                    }
                    mainHandler.post {
                        hasUndoableCommit = false
                        barView.updateState(currentState, false)
                    }
                }
            }
            onOpenSettingsClicked = {
                val intent = Intent(this@ToraHimeImeService, SettingsActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(intent)
            }
        }
        root.addView(barView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(48)))

        val kbHeight = dp(248)
        bodyContainer = FrameLayout(this)

        flick12KeyView = Flick12KeyView(this).apply {
            onKeyAction = ::handleAction
            onLongPressAction = ::handleAction
            onDistortionUpdated = {
                engineExec.execute {
                    if (ToraHimeNative.ensureLoaded()) {
                        prefs.distortionJson = ToraHimeNative.getDistortionJson()
                    }
                }
            }
        }
        qwertyGlideView = QwertyGlideView(this).apply {
            onKeyAction = ::handleAction
            onLongPressAction = ::handleAction
            onGlidePoints = { pointsJson ->
                engineExec.execute {
                    if (!ToraHimeNative.ensureLoaded()) return@execute
                    val resp = ToraHimeNative.decodeGlideJson(pointsJson)
                    val obj = runCatching { org.json.JSONObject(resp) }.getOrNull()
                    val stateStr = obj?.optJSONObject("state")?.toString() ?: "{}"
                    mainHandler.post { applyStateJson(stateStr) }
                }
            }
        }
        emojiSymbolPanel = EmojiSymbolPanelView(this).apply {
            onInsertText = { txt ->
                if (currentState.reading.isNotEmpty()) {
                    commitCurrent {
                        currentInputConnection?.commitText(txt, 1)
                    }
                } else {
                    currentInputConnection?.commitText(txt, 1)
                }
            }
            onBackspace = { handleBackspace() }
            onClose = { showPanel(activeKeyboardMode) }
        }

        bodyContainer.addView(flick12KeyView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        bodyContainer.addView(qwertyGlideView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        bodyContainer.addView(emojiSymbolPanel, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        root.addView(bodyContainer, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, kbHeight))

        reloadLayoutsFromPrefs()
        showPanel(activeKeyboardMode)
        return root
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        reloadLayoutsFromPrefs()
        syncSurroundingContext()
        val mode = prefs.engineMode
        val incog = prefs.incognitoMode
        engineExec.execute {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setMode(mode.wireName)
                ToraHimeNative.setIncognito(incog)
            }
        }
    }

    override fun onUpdateSelection(
        oldSelStart: Int, oldSelEnd: Int,
        newSelStart: Int, newSelEnd: Int,
        candidatesStart: Int, candidatesEnd: Int
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        if (currentState.reading.isEmpty()) {
            syncSurroundingContext()
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        candidatePopup.dismiss()
        super.onFinishInputView(finishingInput)
    }

    override fun onDestroy() {
        candidatePopup.dismiss()
        engineExec.shutdown()
        super.onDestroy()
    }

    private fun initEngineAsync() {
        val mDir = modelManager.findBestMitsumeDir()
        val ngFile = modelManager.findNagamochiGguf()
        val dist = prefs.distortionJson
        val l12 = prefs.load12KeyLayoutJson()
        val lq = prefs.loadQwertyLayoutJson()
        val mode = prefs.engineMode
        val incog = prefs.incognitoMode

        engineExec.execute {
            if (!ToraHimeNative.ensureLoaded()) return@execute
            ToraHimeNative.setLayoutJson("12key", l12)
            ToraHimeNative.setLayoutJson("qwerty", lq)
            if (!dist.isNullOrEmpty()) {
                ToraHimeNative.setDistortionJson(dist)
            }
            ToraHimeNative.setMode(mode.wireName)
            ToraHimeNative.setIncognito(incog)
            if (mDir != null) {
                ToraHimeNative.loadMitsume(mDir.absolutePath)
            }
            if (ngFile != null) {
                ToraHimeNative.loadNagamochiGguf(ngFile.absolutePath, true)
            }
            val polysJson = ToraHimeNative.getDistortionPolygonsJson(60, 40)
            val polys = ConversionStateParser.parsePolygons(polysJson)
            mainHandler.post {
                if (::flick12KeyView.isInitialized) {
                    flick12KeyView.updatePolygons(polys)
                }
            }
        }
    }

    private fun reloadLayoutsFromPrefs() {
        if (!::flick12KeyView.isInitialized) return
        val j12 = prefs.load12KeyLayoutJson()
        val jq = prefs.loadQwertyLayoutJson()
        val s12 = ConversionStateParser.parseLayout(j12)
        val sq = ConversionStateParser.parseLayout(jq)
        flick12KeyView.showWarpedOverlay = prefs.showWarpedKeycaps
        flick12KeyView.setLayout(s12)
        qwertyGlideView.setLayout(sq)
        val dist = prefs.distortionJson
        engineExec.execute {
            if (!ToraHimeNative.ensureLoaded()) return@execute
            ToraHimeNative.setLayoutJson("12key", j12)
            ToraHimeNative.setLayoutJson("qwerty", jq)
            if (!dist.isNullOrEmpty()) {
                ToraHimeNative.setDistortionJson(dist)
            }
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            mainHandler.post { flick12KeyView.updatePolygons(polys) }
        }
    }

    private fun showPanel(mode: PanelMode) {
        currentPanel = mode
        if (mode == PanelMode.TWELVE_KEY || mode == PanelMode.QWERTY) {
            activeKeyboardMode = mode
        }
        flick12KeyView.visibility = if (mode == PanelMode.TWELVE_KEY) View.VISIBLE else View.GONE
        qwertyGlideView.visibility = if (mode == PanelMode.QWERTY) View.VISIBLE else View.GONE
        emojiSymbolPanel.visibility = if (mode == PanelMode.SYMBOLS || mode == PanelMode.EMOJI) View.VISIBLE else View.GONE
        if (mode == PanelMode.SYMBOLS) emojiSymbolPanel.showMode(false)
        if (mode == PanelMode.EMOJI) emojiSymbolPanel.showMode(true)
    }

    private fun syncSurroundingContext() {
        val ic = currentInputConnection ?: return
        val (left, right) = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val st = ic.getSurroundingText(120, 40, 0)
            if (st != null) {
                val txt = st.text?.toString().orEmpty()
                val selS = st.selectionStart.coerceIn(0, txt.length)
                val selE = st.selectionEnd.coerceIn(selS, txt.length)
                txt.substring(0, selS) to txt.substring(selE)
            } else {
                "" to ""
            }
        } else {
            val l = ic.getTextBeforeCursor(120, 0)?.toString().orEmpty()
            val r = ic.getTextAfterCursor(40, 0)?.toString().orEmpty()
            l to r
        }
        engineExec.execute {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.updateContext(left, right)
            }
        }
    }

    private fun handleAction(action: KeyAction) {
        when (action.type) {
            "text" -> {
                val v = action.value.orEmpty()
                if (v.isNotEmpty()) {
                    runEngine({ ToraHimeNative.appendKana(v) }, ::applyStateJson)
                }
            }
            "romaji" -> {
                val v = action.value.orEmpty()
                if (v.isNotEmpty()) {
                    runEngine({ ToraHimeNative.appendRomaji(v) }, ::applyStateJson)
                }
            }
            "modifier_cycle" -> runEngine({ ToraHimeNative.cycleModifier() }, ::applyStateJson)
            "backspace" -> handleBackspace()
            "enter" -> {
                if (currentState.displayText.isNotEmpty() || currentState.reading.isNotEmpty()) {
                    commitCurrent()
                } else {
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
                }
            }
            "space" -> {
                if (currentState.displayText.isNotEmpty() || currentState.reading.isNotEmpty()) {
                    commitCurrent { currentInputConnection?.commitText(" ", 1) }
                } else {
                    currentInputConnection?.commitText(" ", 1)
                }
            }
            "cursor_left" -> sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_LEFT)
            "cursor_right" -> sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_RIGHT)
            "undo" -> {
                engineExec.execute {
                    if (ToraHimeNative.ensureLoaded()) ToraHimeNative.undoLastCommit()
                }
            }
            "globe_switch" -> {
                // Direct 2-mode switch: 12-key Flick ↔ Seamless JP/EN QWERTY Glide.
                val next = if (activeKeyboardMode == PanelMode.TWELVE_KEY) PanelMode.QWERTY else PanelMode.TWELVE_KEY
                showPanel(next)
            }
            "open_symbols" -> showPanel(PanelMode.SYMBOLS)
            "open_emoji" -> showPanel(PanelMode.EMOJI)
            "custom_command" -> {
                if (action.value == "open_ime_picker") {
                    val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                    imm?.showInputMethodPicker()
                }
            }
        }
    }

    private fun handleBackspace() {
        if (currentState.reading.isNotEmpty() || currentState.rawRomaji.isNotEmpty()) {
            runEngine({ ToraHimeNative.backspace() }, ::applyStateJson)
        } else {
            currentInputConnection?.deleteSurroundingText(1, 0)
        }
    }

    private fun commitCurrent(after: (() -> Unit)? = null) {
        candidatePopup.dismiss()
        engineExec.execute {
            if (!ToraHimeNative.ensureLoaded()) return@execute
            val committed = ToraHimeNative.commit()
            mainHandler.post {
                val ic = currentInputConnection
                if (committed.isNotEmpty()) {
                    ic?.commitText(committed, 1)
                    hasUndoableCommit = true
                } else {
                    ic?.finishComposingText()
                }
                currentState = LiveConversionState()
                barView.updateState(currentState, hasUndoableCommit)
                after?.invoke()
            }
        }
    }

    private fun runEngine(work: () -> String, onDone: (String) -> Unit) {
        engineExec.execute {
            if (!ToraHimeNative.ensureLoaded()) return@execute
            val json = work()
            mainHandler.post { onDone(json) }
        }
    }

    private fun applyStateJson(json: String) {
        val state = ConversionStateParser.parseLiveState(json)
        currentState = state
        barView.updateState(state, hasUndoableCommit)
        val ic = currentInputConnection ?: return
        if (state.displayText.isNotEmpty()) {
            ic.setComposingText(state.displayText, 1)
        } else {
            ic.finishComposingText()
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
