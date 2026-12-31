package icu.ejapon.torahime

import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.TypedValue
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import icu.ejapon.torahime.clipboard.ClipboardStore
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.EngineMode
import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import icu.ejapon.torahime.model.LiveConversionState
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import icu.ejapon.torahime.settings.ModelManager
import icu.ejapon.torahime.settings.PrefsStore
import icu.ejapon.torahime.settings.SettingsActivity
import icu.ejapon.torahime.ui.CandidatePopupWindow
import icu.ejapon.torahime.ui.ClipboardPanelView
import icu.ejapon.torahime.ui.DeleteSweepCalculator
import icu.ejapon.torahime.ui.DeleteSweepDirection
import icu.ejapon.torahime.ui.EmojiSymbolPanelView
import icu.ejapon.torahime.ui.Flick12KeyView
import icu.ejapon.torahime.ui.LiveConversionBarView
import icu.ejapon.torahime.ui.QwertyGlideView
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/**
 * 寅姫 (ToraHime) Android InputMethodService.
 *
 * - Bottom-left `あa` tap toggles 12-key JP ↔ 12-key EN; long-press switches to/from QWERTY.
 * - Top conversion bar hosts a compact `🌐` system IME picker next to `⚙`.
 * - Two-stage live conversion: `*Fast` JNI immediately + 180ms debounced `refineLive()` coalesced by `inputGen`.
 * - Cursor-preserving composing management: external cursor moves / `←`/`→` cancel composing cleanly with
 *   `finishComposingText()` (never overwriting cursor position with stale async results).
 */
class ToraHimeImeService : InputMethodService() {

    private enum class PanelMode { TWELVE_KEY_JA, TWELVE_KEY_EN, QWERTY, SYMBOLS, EMOJI, CLIPBOARD }

    private val engineExec = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val inputGen = AtomicLong(0L)

    private lateinit var prefs: PrefsStore
    private lateinit var modelManager: ModelManager
    private lateinit var clipboardStore: ClipboardStore
    private lateinit var barView: LiveConversionBarView
    private lateinit var flick12KeyView: Flick12KeyView
    private lateinit var qwertyGlideView: QwertyGlideView
    private lateinit var emojiSymbolPanel: EmojiSymbolPanelView
    private lateinit var clipboardPanel: ClipboardPanelView
    private lateinit var bodyContainer: FrameLayout
    private lateinit var candidatePopup: CandidatePopupWindow

    private var layout12KeyJa: KeyboardLayoutSpec? = null
    private var layout12KeyEn: KeyboardLayoutSpec? = null
    private var activeKeyboardMode: PanelMode = PanelMode.TWELVE_KEY_JA
    private var lastTwelveKeyMode: PanelMode = PanelMode.TWELVE_KEY_JA
    private var currentPanel: PanelMode = PanelMode.TWELVE_KEY_JA
    private var currentState: LiveConversionState = LiveConversionState()
    private var hasUndoableCommit = false
    private var enShiftActive = false
    private var lastSetComposingLen = -1
    private var lastSetComposingCursor = -1
    private var lastComposingStart = -1
    private var expectingSelectionSelfUpdate = false
    private var hasPendingComposing = false

    private var sweepDir: DeleteSweepDirection? = null
    private var sweepBuffer: String = ""
    private var sweepSelectedChars: Int = 0

    private val refineRunnable = Runnable {
        val gen = inputGen.get()
        val mode = prefs.engineMode
        if (mode != EngineMode.HYBRID && mode != EngineMode.NAGAMOCHI_ONLY) return@Runnable
        if (currentState.reading.isEmpty()) return@Runnable
        engineExec.execute {
            if (!ToraHimeNative.ensureLoaded()) return@execute
            if (gen != inputGen.get()) return@execute
            val json = ToraHimeNative.refineLive()
            mainHandler.post { applyStateJson(json, gen) }
        }
    }

    override fun onCreate() {
        super.onCreate()
        prefs = PrefsStore(this)
        modelManager = ModelManager(this)
        clipboardStore = ClipboardStore(this, prefs)
        clipboardStore.startListening()
        candidatePopup = CandidatePopupWindow(this)
        initEngineAsync()
    }

    override fun onCreateInputView(): View {
        val isDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        window?.window?.let { w ->
            @Suppress("DEPRECATION")
            w.navigationBarColor = ContextCompat.getColor(this, R.color.th_bg)
            WindowInsetsControllerCompat(w, w.decorView).isAppearanceLightNavigationBars = !isDark
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@ToraHimeImeService, R.color.th_bg))
        }
        // Apply Android 15 navigation bar / display cutout insets cleanly at the bottom and sides.
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout()
            )
            v.setPadding(bars.left, 0, bars.right, bars.bottom)
            insets
        }

        barView = LiveConversionBarView(this).apply {
            onToggleReadingBoundary = { readingIdx ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.toggleBoundaryReading(readingIdx) }) { json ->
                    applyStateJson(json, gen)
                    scheduleRefineIfNeeded()
                }
            }
            onToggleBoundary = { displayIdx ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.toggleBoundary(displayIdx) }) { json ->
                    applyStateJson(json, gen)
                    scheduleRefineIfNeeded()
                }
            }
            onSegmentTapped = { segIdx, screenX, anchor ->
                engineExec.execute {
                    if (!ToraHimeNative.ensureLoaded()) return@execute
                    val cands = ConversionStateParser.parseCandidates(ToraHimeNative.segmentCandidates(segIdx))
                    mainHandler.post {
                        candidatePopup.show(
                            anchor = anchor,
                            screenX = screenX,
                            candidates = cands
                        ) { surface ->
                            mainHandler.removeCallbacks(refineRunnable)
                            val gen = inputGen.incrementAndGet()
                            hasPendingComposing = true
                            runEngine({ ToraHimeNative.selectCandidate(segIdx, surface) }) { j ->
                                applyStateJson(j, gen)
                                scheduleRefineIfNeeded()
                            }
                        }
                    }
                }
            }
            onCommitClicked = { commitCurrent() }
            onCommitDirect = { word ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                engineExec.execute {
                    if (!ToraHimeNative.ensureLoaded()) return@execute
                    val committed = ToraHimeNative.commitDirect(word)
                    mainHandler.post {
                        if (gen != inputGen.get()) return@post
                        if (committed.isNotEmpty()) {
                            currentInputConnection?.commitText(committed, 1)
                            hasUndoableCommit = true
                            hasPendingComposing = false
                            currentState = LiveConversionState()
                            lastSetComposingLen = -1
                            barView.updateState(currentState, true, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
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
                        barView.updateState(currentState, false, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
                    }
                }
            }
            onOpenSettingsClicked = {
                val intent = Intent(this@ToraHimeImeService, SettingsActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(intent)
            }
            onOpenImePickerClicked = {
                val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                imm?.showInputMethodPicker()
            }
            onOpenClipboardClicked = {
                clipboardStore.syncFromSystemClipboard()
                clipboardPanel.refresh(clipboardStore.getEntries(), prefs.clipboardPolicy())
                showPanel(PanelMode.CLIPBOARD)
            }
        }
        root.addView(barView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(58)))

        val kbHeight = dp(248)
        bodyContainer = FrameLayout(this)

        flick12KeyView = Flick12KeyView(this).apply {
            onKeyAction = ::handleAction
            onLongPressAction = ::handleAction
            onDeleteSweepStart = ::startDeleteSweep
            onDeleteSweepMove = ::updateDeleteSweep
            onDeleteSweepEnd = ::finishDeleteSweep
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
            onDeleteSweepStart = ::startDeleteSweep
            onDeleteSweepMove = ::updateDeleteSweep
            onDeleteSweepEnd = ::finishDeleteSweep
            onGlidePoints = { pointsJson ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                hasPendingComposing = true
                engineExec.execute {
                    if (!ToraHimeNative.ensureLoaded()) return@execute
                    val resp = ToraHimeNative.decodeGlideJson(pointsJson)
                    val obj = runCatching { org.json.JSONObject(resp) }.getOrNull()
                    val stateStr = obj?.optJSONObject("state")?.toString() ?: "{}"
                    mainHandler.post {
                        applyStateJson(stateStr, gen)
                        scheduleRefineIfNeeded()
                    }
                }
            }
        }
        emojiSymbolPanel = EmojiSymbolPanelView(this).apply {
            onInsertText = { txt ->
                if (currentState.reading.isNotEmpty() || currentState.displayText.isNotEmpty()) {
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
        clipboardPanel = ClipboardPanelView(this).apply {
            onInsertText = { txt ->
                if (currentState.reading.isNotEmpty() || currentState.displayText.isNotEmpty()) {
                    commitCurrent {
                        currentInputConnection?.commitText(txt, 1)
                        showPanel(activeKeyboardMode)
                    }
                } else {
                    currentInputConnection?.commitText(txt, 1)
                    showPanel(activeKeyboardMode)
                }
            }
            onTogglePin = { id ->
                val updated = clipboardStore.togglePin(id)
                refresh(updated, prefs.clipboardPolicy())
            }
            onDeleteItem = { id ->
                val updated = clipboardStore.delete(id)
                refresh(updated, prefs.clipboardPolicy())
            }
            onClearUnpinned = {
                val updated = clipboardStore.clearUnpinned()
                refresh(updated, prefs.clipboardPolicy())
            }
            onClose = { showPanel(activeKeyboardMode) }
        }

        bodyContainer.addView(flick12KeyView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        bodyContainer.addView(qwertyGlideView, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        bodyContainer.addView(emojiSymbolPanel, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        bodyContainer.addView(clipboardPanel, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, kbHeight))
        root.addView(bodyContainer, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, kbHeight))

        reloadLayoutsFromPrefs()
        showPanel(activeKeyboardMode)
        ViewCompat.requestApplyInsets(root)
        return root
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        if (!restarting) {
            cancelComposingLocalAndNative()
        }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        reloadLayoutsFromPrefs()
        syncSurroundingContext()
        clipboardStore.syncFromSystemClipboard()
        val mode = prefs.engineMode
        val incog = prefs.incognitoMode
        val bestMitsumeDir = modelManager.findBestMitsumeDir()
        engineExec.execute {
            val liteDict = modelManager.ensureBundledLiteLexicon()
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setMode(mode.wireName)
                ToraHimeNative.setIncognito(incog)
                val status = runCatching {
                    org.json.JSONObject(ToraHimeNative.getStatusJson())
                }.getOrNull()
                if (status?.optBoolean("mitsume_dict_loaded", false) != true) {
                    if (bestMitsumeDir != null) {
                        ToraHimeNative.loadMitsume(bestMitsumeDir.absolutePath)
                    } else if (liteDict != null) {
                        ToraHimeNative.loadLexicon(liteDict.absolutePath)
                    }
                }
            }
        }
    }

    override fun onUpdateSelection(
        oldSelStart: Int, oldSelEnd: Int,
        newSelStart: Int, newSelEnd: Int,
        candidatesStart: Int, candidatesEnd: Int
    ) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)

        if (candidatesStart >= 0) {
            lastComposingStart = candidatesStart
        }

        val hasComposing = currentState.displayText.isNotEmpty() || currentState.reading.isNotEmpty()
        if (!hasComposing) {
            expectingSelectionSelfUpdate = false
            syncSurroundingContext()
            return
        }

        // Ignore the expected async selection callback matching our own composing text/cursor update.
        val expectedCursorAbs = if (candidatesStart >= 0 && lastSetComposingCursor >= 0) {
            candidatesStart + lastSetComposingCursor
        } else {
            candidatesEnd
        }
        if (expectingSelectionSelfUpdate &&
            newSelStart == newSelEnd &&
            candidatesStart >= 0 &&
            candidatesEnd >= 0 &&
            (candidatesEnd - candidatesStart) == lastSetComposingLen &&
            newSelStart == expectedCursorAbs
        ) {
            expectingSelectionSelfUpdate = false
            return
        }

        // User tapped or moved cursor externally outside the composing span (or field dropped composing span).
        val movedOutsideComposing = candidatesStart < 0 ||
            candidatesEnd < 0 ||
            newSelStart < candidatesStart ||
            newSelEnd > candidatesEnd
        if (movedOutsideComposing) {
            expectingSelectionSelfUpdate = false
            // Never commitText or setComposingText here — finish composing in place so cursor stays put!
            cancelComposingLocalAndNative(finishInInputConnection = true)
            syncSurroundingContext()
        } else if (newSelStart == newSelEnd) {
            // User tapped inside the active composing span — sync cursor without committing!
            expectingSelectionSelfUpdate = false
            val relPos = newSelStart - candidatesStart
            if (relPos != lastSetComposingCursor) {
                lastSetComposingCursor = relPos
                val gen = inputGen.incrementAndGet()
                runEngine({ ToraHimeNative.setCursorByDisplay(relPos) }) { json ->
                    if (gen != inputGen.get()) return@runEngine
                    val st = ConversionStateParser.parseLiveState(json)
                    currentState = st
                    barView.updateState(st, hasUndoableCommit, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
                }
            }
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        if (sweepDir != null) {
            finishDeleteSweep(cancelled = true)
        }
        mainHandler.removeCallbacks(refineRunnable)
        inputGen.incrementAndGet()
        candidatePopup.dismiss()
        super.onFinishInputView(finishingInput)
    }

    override fun onDestroy() {
        clipboardStore.stopListening()
        mainHandler.removeCallbacks(refineRunnable)
        inputGen.incrementAndGet()
        candidatePopup.dismiss()
        engineExec.shutdown()
        super.onDestroy()
    }

    private fun cancelComposingLocalAndNative(finishInInputConnection: Boolean = false) {
        mainHandler.removeCallbacks(refineRunnable)
        inputGen.incrementAndGet()
        candidatePopup.dismiss()
        expectingSelectionSelfUpdate = false
        hasPendingComposing = false
        lastSetComposingLen = -1
        lastSetComposingCursor = -1
        lastComposingStart = -1
        currentState = LiveConversionState()
        if (finishInInputConnection) {
            currentInputConnection?.finishComposingText()
        }
        if (::barView.isInitialized) {
            barView.updateState(currentState, hasUndoableCommit, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
        }
        engineExec.execute {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.clearComposing()
            }
        }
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
            val liteDict = modelManager.ensureBundledLiteLexicon()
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
            } else if (liteDict != null) {
                ToraHimeNative.loadLexicon(liteDict.absolutePath)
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
        val j12En = prefs.load12KeyEnLayoutJson()
        val jq = prefs.loadQwertyLayoutJson()
        layout12KeyJa = ConversionStateParser.parseLayout(j12)
        layout12KeyEn = ConversionStateParser.parseLayout(j12En)
        val sq = ConversionStateParser.parseLayout(jq)

        flick12KeyView.showWarpedOverlay = prefs.showWarpedKeycaps
        apply12KeyLayoutForMode()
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
            mainHandler.post {
                if (::flick12KeyView.isInitialized) {
                    flick12KeyView.updatePolygons(polys)
                }
            }
        }
    }

    private fun apply12KeyLayoutForMode() {
        val isEn = activeKeyboardMode == PanelMode.TWELVE_KEY_EN
        flick12KeyView.isEnglishMode = isEn
        val spec = if (isEn) layout12KeyEn else layout12KeyJa
        if (spec != null) {
            flick12KeyView.setLayout(spec)
        }
        if (::barView.isInitialized) {
            barView.updateState(currentState, hasUndoableCommit, isEn)
        }
    }

    private fun showPanel(mode: PanelMode) {
        currentPanel = mode
        if (mode == PanelMode.TWELVE_KEY_JA || mode == PanelMode.TWELVE_KEY_EN) {
            lastTwelveKeyMode = mode
            activeKeyboardMode = mode
            apply12KeyLayoutForMode()
        } else if (mode == PanelMode.QWERTY) {
            activeKeyboardMode = mode
            if (::barView.isInitialized) {
                barView.updateState(currentState, hasUndoableCommit, false)
            }
        }
        flick12KeyView.visibility =
            if (mode == PanelMode.TWELVE_KEY_JA || mode == PanelMode.TWELVE_KEY_EN) View.VISIBLE else View.GONE
        qwertyGlideView.visibility = if (mode == PanelMode.QWERTY) View.VISIBLE else View.GONE
        emojiSymbolPanel.visibility =
            if (mode == PanelMode.SYMBOLS || mode == PanelMode.EMOJI) View.VISIBLE else View.GONE
        clipboardPanel.visibility = if (mode == PanelMode.CLIPBOARD) View.VISIBLE else View.GONE
        if (mode == PanelMode.SYMBOLS) emojiSymbolPanel.showMode(false)
        if (mode == PanelMode.EMOJI) emojiSymbolPanel.showMode(true)
    }

    private fun startDeleteSweep(dir: DeleteSweepDirection) {
        mainHandler.removeCallbacks(refineRunnable)
        candidatePopup.dismiss()
        sweepDir = dir
        val ic = currentInputConnection
        sweepBuffer = when (dir) {
            DeleteSweepDirection.BACKWARD -> ic?.getTextBeforeCursor(80, 0)?.toString().orEmpty()
            DeleteSweepDirection.FORWARD -> ic?.getTextAfterCursor(80, 0)?.toString().orEmpty()
        }
        val stepPx = 18f * resources.displayMetrics.density
        sweepSelectedChars = DeleteSweepCalculator.computeDeleteCharCount(sweepBuffer, 0f, stepPx, dir)
        barView.showDeleteSweepPreview(sweepBuffer, sweepSelectedChars, dir)
    }

    private fun updateDeleteSweep(deltaPx: Float) {
        val dir = sweepDir ?: return
        val stepPx = 18f * resources.displayMetrics.density
        val nextCount = DeleteSweepCalculator.computeDeleteCharCount(sweepBuffer, deltaPx, stepPx, dir)
        if (nextCount != sweepSelectedChars) {
            sweepSelectedChars = nextCount
            barView.showDeleteSweepPreview(sweepBuffer, sweepSelectedChars, dir)
        }
    }

    private fun finishDeleteSweep(cancelled: Boolean) {
        val dir = sweepDir ?: return
        val count = sweepSelectedChars
        sweepDir = null
        sweepBuffer = ""
        sweepSelectedChars = 0
        barView.clearDeleteSweepPreview()

        val hadComposing = currentState.displayText.isNotEmpty() || currentState.reading.isNotEmpty() || hasPendingComposing
        if (!cancelled && count > 0) {
            val ic = currentInputConnection
            if (hadComposing) {
                cancelComposingLocalAndNative(finishInInputConnection = true)
            }
            if (dir == DeleteSweepDirection.BACKWARD) {
                ic?.deleteSurroundingText(count, 0)
            } else {
                ic?.deleteSurroundingText(0, count)
            }
            syncSurroundingContext()
            if (!hadComposing) {
                barView.updateState(currentState, hasUndoableCommit, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
            }
        } else {
            barView.updateState(currentState, hasUndoableCommit, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
        }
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

    private fun scheduleRefineIfNeeded() {
        mainHandler.removeCallbacks(refineRunnable)
        val mode = prefs.engineMode
        if (mode == EngineMode.HYBRID || mode == EngineMode.NAGAMOCHI_ONLY) {
            mainHandler.postDelayed(refineRunnable, 180L)
        }
    }

    private fun handleAction(action: KeyAction) {
        when (action.type) {
            "text" -> {
                val v = action.value.orEmpty()
                if (v.isEmpty()) return
                if (currentPanel == PanelMode.TWELVE_KEY_EN) {
                    val out = if (enShiftActive) {
                        enShiftActive = false
                        v.uppercase()
                    } else {
                        v
                    }
                    if (currentState.reading.isNotEmpty() || currentState.displayText.isNotEmpty()) {
                        commitCurrent { currentInputConnection?.commitText(out, 1) }
                    } else {
                        currentInputConnection?.commitText(out, 1)
                    }
                    return
                }
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.appendKanaFast(v) }) { json ->
                    applyStateJson(json, gen)
                    scheduleRefineIfNeeded()
                }
            }
            "romaji" -> {
                val v = action.value.orEmpty()
                if (v.isEmpty()) return
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.appendRomajiFast(v) }) { json ->
                    applyStateJson(json, gen)
                    scheduleRefineIfNeeded()
                }
            }
            "modifier_cycle" -> {
                mainHandler.removeCallbacks(refineRunnable)
                val gen = inputGen.incrementAndGet()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.cycleModifierFast() }) { json ->
                    applyStateJson(json, gen)
                    scheduleRefineIfNeeded()
                }
            }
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
            "cursor_left" -> {
                if (currentState.displayText.isNotEmpty() || currentState.reading.isNotEmpty() || hasPendingComposing) {
                    val gen = inputGen.incrementAndGet()
                    runEngine({ ToraHimeNative.moveCursor(-1) }) { json ->
                        applyStateJson(json, gen)
                    }
                } else {
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_LEFT)
                }
            }
            "cursor_right" -> {
                if (currentState.displayText.isNotEmpty() || currentState.reading.isNotEmpty() || hasPendingComposing) {
                    val gen = inputGen.incrementAndGet()
                    runEngine({ ToraHimeNative.moveCursor(1) }) { json ->
                        applyStateJson(json, gen)
                    }
                } else {
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_RIGHT)
                }
            }
            "undo" -> {
                engineExec.execute {
                    if (ToraHimeNative.ensureLoaded()) ToraHimeNative.undoLastCommit()
                }
            }
            "globe_switch" -> {
                // Tap `あa`: toggle 12-key JP ↔ 12-key EN; from QWERTY return to last 12-key mode.
                when (activeKeyboardMode) {
                    PanelMode.TWELVE_KEY_JA -> {
                        if (currentState.reading.isNotEmpty() || currentState.displayText.isNotEmpty()) {
                            commitCurrent { showPanel(PanelMode.TWELVE_KEY_EN) }
                        } else {
                            showPanel(PanelMode.TWELVE_KEY_EN)
                        }
                    }
                    PanelMode.TWELVE_KEY_EN -> showPanel(PanelMode.TWELVE_KEY_JA)
                    else -> showPanel(lastTwelveKeyMode)
                }
            }
            "open_symbols" -> showPanel(PanelMode.SYMBOLS)
            "open_emoji" -> showPanel(PanelMode.EMOJI)
            "custom_command" -> {
                when (action.value) {
                    "switch_qwerty" -> showPanel(PanelMode.QWERTY)
                    "switch_12key" -> showPanel(lastTwelveKeyMode)
                    "case_toggle" -> toggleEnglishCase()
                    "delete_word" -> deleteWordBackward()
                    "open_ime_picker", "ime_picker" -> {
                        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                        imm?.showInputMethodPicker()
                    }
                }
            }
        }
    }

    private fun toggleEnglishCase() {
        val ic = currentInputConnection ?: return
        val prev = ic.getTextBeforeCursor(1, 0)?.toString().orEmpty()
        if (prev.length == 1 && prev[0] in 'a'..'z') {
            ic.deleteSurroundingText(1, 0)
            ic.commitText(prev.uppercase(), 1)
        } else if (prev.length == 1 && prev[0] in 'A'..'Z') {
            ic.deleteSurroundingText(1, 0)
            ic.commitText(prev.lowercase(), 1)
        } else {
            enShiftActive = !enShiftActive
        }
    }

    private fun deleteWordBackward() {
        if (currentState.reading.isNotEmpty() || currentState.rawRomaji.isNotEmpty()) {
            cancelComposingLocalAndNative(finishInInputConnection = false)
            currentInputConnection?.setComposingText("", 1)
            currentInputConnection?.finishComposingText()
            return
        }
        val ic = currentInputConnection ?: return
        val before = ic.getTextBeforeCursor(32, 0)?.toString().orEmpty()
        if (before.isEmpty()) return
        var idx = before.length
        while (idx > 0 && before[idx - 1].isWhitespace()) idx--
        while (idx > 0 && !before[idx - 1].isWhitespace()) idx--
        ic.deleteSurroundingText(before.length - idx, 0)
    }

    private fun handleBackspace() {
        if (currentState.reading.isNotEmpty() || currentState.rawRomaji.isNotEmpty()) {
            mainHandler.removeCallbacks(refineRunnable)
            val gen = inputGen.incrementAndGet()
            hasPendingComposing = true
            runEngine({ ToraHimeNative.backspaceFast() }) { json ->
                applyStateJson(json, gen)
                if (currentState.reading.isNotEmpty()) {
                    scheduleRefineIfNeeded()
                }
            }
        } else {
            val ic = currentInputConnection
            val sel = ic?.getSelectedText(0)
            if (!sel.isNullOrEmpty()) {
                ic.commitText("", 1)
            } else {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
            }
        }
    }

    private fun commitCurrent(after: (() -> Unit)? = null) {
        mainHandler.removeCallbacks(refineRunnable)
        val gen = inputGen.incrementAndGet()
        candidatePopup.dismiss()
        engineExec.execute {
            if (!ToraHimeNative.ensureLoaded()) return@execute
            val committed = ToraHimeNative.commit()
            mainHandler.post {
                if (gen != inputGen.get()) return@post
                expectingSelectionSelfUpdate = false
                hasPendingComposing = false
                lastSetComposingLen = -1
                lastSetComposingCursor = -1
                lastComposingStart = -1
                val ic = currentInputConnection
                if (committed.isNotEmpty()) {
                    ic?.commitText(committed, 1)
                    hasUndoableCommit = true
                } else {
                    ic?.finishComposingText()
                }
                currentState = LiveConversionState()
                barView.updateState(currentState, hasUndoableCommit, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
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

    private fun applyStateJson(json: String, gen: Long) {
        if (gen != inputGen.get()) return
        val prevDisplay = currentState.displayText
        val state = ConversionStateParser.parseLiveState(json)
        currentState = state
        hasPendingComposing = state.displayText.isNotEmpty() || state.reading.isNotEmpty()
        barView.updateState(state, hasUndoableCommit, activeKeyboardMode == PanelMode.TWELVE_KEY_EN)
        val ic = currentInputConnection ?: return
        if (state.displayText.isNotEmpty()) {
            val targetCursor = state.cursorDisplayPos.coerceIn(0, state.displayText.length)
            if (state.displayText != prevDisplay ||
                lastSetComposingLen != state.displayText.length ||
                lastSetComposingCursor != targetCursor
            ) {
                expectingSelectionSelfUpdate = true
                lastSetComposingLen = state.displayText.length
                lastSetComposingCursor = targetCursor
                if (targetCursor == state.displayText.length) {
                    ic.setComposingText(state.displayText, 1)
                } else {
                    ic.beginBatchEdit()
                    ic.setComposingText(state.displayText, 1)
                    val compStart = runCatching {
                        ic.getExtractedText(ExtractedTextRequest(), 0)?.let { et ->
                            if (et.selectionEnd >= state.displayText.length) {
                                et.selectionEnd - state.displayText.length
                            } else {
                                -1
                            }
                        } ?: -1
                    }.getOrDefault(-1).takeIf { it >= 0 } ?: lastComposingStart
                    if (compStart >= 0) {
                        lastComposingStart = compStart
                        ic.setSelection(compStart + targetCursor, compStart + targetCursor)
                    }
                    ic.endBatchEdit()
                }
            }
        } else {
            // Clear composing text explicitly before finishComposingText(), otherwise the last char gets committed!
            if (prevDisplay.isNotEmpty() || lastSetComposingLen > 0) {
                ic.setComposingText("", 1)
            }
            expectingSelectionSelfUpdate = false
            hasPendingComposing = false
            lastSetComposingLen = -1
            lastSetComposingCursor = -1
            lastComposingStart = -1
            ic.finishComposingText()
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
