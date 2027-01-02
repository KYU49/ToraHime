package icu.ejapon.torahime

import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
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
import icu.ejapon.torahime.settings.AddonDictionaryManager
import icu.ejapon.torahime.settings.DistortionProfileStore
import icu.ejapon.torahime.settings.ModelManager
import icu.ejapon.torahime.settings.PrefsStore
import icu.ejapon.torahime.settings.SettingsActivity
import icu.ejapon.torahime.ui.CandidatePopupWindow
import icu.ejapon.torahime.ui.ClipboardPanelView
import icu.ejapon.torahime.ui.DeleteSweepCalculator
import icu.ejapon.torahime.ui.DeleteSweepDirection
import icu.ejapon.torahime.ui.EmojiSymbolPanelView
import icu.ejapon.torahime.ui.Flick12KeyView
import icu.ejapon.torahime.ui.FlickPetalOverlayView
import icu.ejapon.torahime.ui.FrequentSymbolStore
import icu.ejapon.torahime.ui.LiveConversionBarView
import icu.ejapon.torahime.ui.QwertyGlideView
import icu.ejapon.torahime.ui.QwertyLayoutComposer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * 寅姫 (ToraHime) Android InputMethodService.
 *
 * - Bottom-left `あa` tap toggles 12-key JP ↔ 12-key EN without committing; long-press switches to/from QWERTY.
 * - Symbols/Emoji panels also open without committing composing text.
 * - Full-IME non-touchable `FlickPetalOverlayView` prevents top-row UP flick petal clipping.
 * - Two-stage live conversion: coalesced Pruner-only `*Only` + `convertLiveFast()` immediately,
 *   plus cancellable debounced `refineLiveForGen(gen)` guarded by lock-free `AtomicLong` / `AtomicBool`.
 * - Selection sync routed through `ComposingSelectionPolicy` with `setComposingRegion` so mid-phrase
 *   taps and cursor moves never jump or trigger premature commits, while cleared editors reset cleanly.
 */
class ToraHimeImeService : InputMethodService() {

    private enum class PanelMode { TWELVE_KEY_JA, TWELVE_KEY_EN, QWERTY, SYMBOLS, EMOJI, CLIPBOARD }

    private val engineExec = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private val inputGen = AtomicLong(0L)
    private val inFlightKeystrokes = AtomicInteger(0)
    private val addonUpdateInFlight = AtomicBoolean(false)

    private lateinit var prefs: PrefsStore
    private lateinit var distortionProfileStore: DistortionProfileStore
    private lateinit var modelManager: ModelManager
    private lateinit var addonDictionaryManager: AddonDictionaryManager
    private lateinit var clipboardStore: ClipboardStore
    private lateinit var barView: LiveConversionBarView
    private lateinit var flick12KeyView: Flick12KeyView
    private lateinit var qwertyGlideView: QwertyGlideView
    private lateinit var emojiSymbolPanel: EmojiSymbolPanelView
    private lateinit var clipboardPanel: ClipboardPanelView
    private lateinit var bodyContainer: FrameLayout
    private lateinit var outerFrameRef: FrameLayout
    private lateinit var petalOverlay: FlickPetalOverlayView
    private lateinit var candidatePopup: CandidatePopupWindow

    private var layout12KeyJa: KeyboardLayoutSpec? = null
    private var layout12KeyEn: KeyboardLayoutSpec? = null
    private var activeKeyboardMode: PanelMode = PanelMode.TWELVE_KEY_JA
    private var lastTwelveKeyMode: PanelMode = PanelMode.TWELVE_KEY_JA
    private var currentPanel: PanelMode = PanelMode.TWELVE_KEY_JA
    private var qwertyEnglishMode: Boolean = false
    private var isPasswordField: Boolean = false
    private var currentKbHeight: Int = 0
    private var currentState: LiveConversionState = LiveConversionState()
    private var hasUndoableCommit = false
    private var lastCommittedText: String = ""
    private var lastCommittedStandaloneIText: String = ""
    private var lastSweepDeleted: String = ""
    private var lastSweepDir: DeleteSweepDirection? = null
    private var enShiftActive = false
    private var lastSetComposingLen = -1
    private var lastSetComposingCursor = -1
    private var lastComposingStart = -1
    private var expectingSelectionSelfUpdate = false
    private var selfUpdateIgnoreUntilMs: Long = 0L
    private var hasPendingComposing = false

    private var sweepDir: DeleteSweepDirection? = null
    private var sweepBuffer: String = ""
    private var sweepSelectedChars: Int = 0

    private val refineRunnable = Runnable {
        val gen = inputGen.get()
        val mode = prefs.engineMode
        if (mode != EngineMode.MITSUME_ONLY &&
            mode != EngineMode.HYBRID &&
            mode != EngineMode.NAGAMOCHI_ONLY &&
            mode != EngineMode.TORAHIME_ENGINE_ONLY
        ) {
            return@Runnable
        }
        val rLen = currentState.reading.codePointCount(0, currentState.reading.length)
        if (rLen == 0) return@Runnable
        if (rLen == 1 && currentState.displayText == currentState.reading) return@Runnable
        safeExec {
            if (!ToraHimeNative.ensureLoaded()) return@safeExec
            if (gen != inputGen.get()) return@safeExec
            val json = ToraHimeNative.refineLiveForGen(gen)
            if (json.isNotEmpty()) {
                mainHandler.post { applyStateJson(json, gen) }
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        prefs = PrefsStore(this)
        distortionProfileStore = DistortionProfileStore(prefs)
        modelManager = ModelManager(this)
        addonDictionaryManager = AddonDictionaryManager(this, prefs)
        clipboardStore = ClipboardStore(this, prefs)
        clipboardStore.startListening()
        candidatePopup = CandidatePopupWindow(this)
        initEngineAsync()
    }

    override fun onEvaluateFullscreenMode(): Boolean = false

    override fun onCreateInputView(): View {
        val isDark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        window?.window?.let { w ->
            @Suppress("DEPRECATION")
            w.navigationBarColor = ContextCompat.getColor(this, R.color.th_bg)
            WindowInsetsControllerCompat(w, w.decorView).isAppearanceLightNavigationBars = !isDark
        }

        val outerFrame = FrameLayout(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT
            )
            setBackgroundColor(ContextCompat.getColor(this@ToraHimeImeService, R.color.th_bg))
        }
        outerFrameRef = outerFrame
        // Apply Android 15 navigation bar / display cutout insets cleanly at the bottom and sides.
        ViewCompat.setOnApplyWindowInsetsListener(outerFrame) { v, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout()
            )
            v.setPadding(bars.left, 0, bars.right, bars.bottom)
            insets
        }

        val mainColumn = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(ContextCompat.getColor(this@ToraHimeImeService, R.color.th_bg))
        }

        barView = LiveConversionBarView(this).apply {
            onToggleReadingBoundary = { readingIdx ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = bumpInputGen()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.toggleBoundaryReading(readingIdx) }) { json ->
                    applyStateJson(json, gen)
                    if (prefs.engineMode != EngineMode.NAGAMOCHI_ONLY &&
                        prefs.engineMode != EngineMode.TORAHIME_ENGINE_ONLY
                    ) {
                        scheduleRefineIfNeeded()
                    }
                }
            }
            onToggleBoundary = { displayIdx ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = bumpInputGen()
                hasPendingComposing = true
                runEngine({ ToraHimeNative.toggleBoundary(displayIdx) }) { json ->
                    applyStateJson(json, gen)
                    if (prefs.engineMode != EngineMode.NAGAMOCHI_ONLY &&
                        prefs.engineMode != EngineMode.TORAHIME_ENGINE_ONLY
                    ) {
                        scheduleRefineIfNeeded()
                    }
                }
            }
            onSegmentTapped = { segIdx, screenX, _ ->
                val segSnapshot = currentState.segments.getOrNull(segIdx)
                safeExec {
                    if (!ToraHimeNative.ensureLoaded()) return@safeExec
                    val cands = ConversionStateParser.parseCandidates(ToraHimeNative.segmentCandidates(segIdx))
                    mainHandler.post {
                        if (!::barView.isInitialized) return@post
                        candidatePopup.show(
                            anchor = barView,
                            screenX = screenX,
                            candidates = cands,
                            reading = segSnapshot?.reading.orEmpty(),
                            selectedSurface = segSnapshot?.surface
                        ) { surface ->
                            mainHandler.removeCallbacks(refineRunnable)
                            val gen = bumpInputGen()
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
                val gen = bumpInputGen()
                safeExec {
                    if (!ToraHimeNative.ensureLoaded()) return@safeExec
                    val committed = ToraHimeNative.commitDirect(word)
                    mainHandler.post {
                        if (gen != inputGen.get()) return@post
                        if (committed.isNotEmpty()) {
                            runCatching { currentInputConnection?.commitText(committed, 1) }
                            hasUndoableCommit = true
                            lastCommittedText = committed
                            lastCommittedStandaloneIText = ""
                            lastSweepDeleted = ""
                            lastSweepDir = null
                            hasPendingComposing = false
                            currentState = LiveConversionState()
                            lastSetComposingLen = -1
                            lastSetComposingCursor = -1
                            lastComposingStart = -1
                            refreshBar()
                        }
                    }
                }
            }
            onUndoClicked = { handleUndo() }
            onOpenSettingsClicked = {
                val intent = Intent(this@ToraHimeImeService, SettingsActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                runCatching { startActivity(intent) }
            }
            onOpenImePickerClicked = {
                val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                runCatching { imm?.showInputMethodPicker() }
            }
            onOpenClipboardClicked = {
                clipboardStore.syncFromSystemClipboard()
                clipboardPanel.refresh(clipboardStore.getEntries(), prefs.clipboardPolicy())
                showPanel(PanelMode.CLIPBOARD)
            }
        }
        val barHeight = dp(58)
        val kbHeight = dp(248)
        currentKbHeight = kbHeight
        val totalImeHeight = barHeight + kbHeight
        mainColumn.addView(barView, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, barHeight))

        bodyContainer = FrameLayout(this)

        petalOverlay = FlickPetalOverlayView(this)

        flick12KeyView = Flick12KeyView(this).apply {
            this.petalOverlay = this@ToraHimeImeService.petalOverlay
            onKeyAction = ::handleAction
            onLongPressAction = ::handleAction
            onDeleteSweepStart = ::startDeleteSweep
            onDeleteSweepMove = ::updateDeleteSweep
            onDeleteSweepEnd = ::finishDeleteSweep
            onDistortionUpdated = {
                safeExec {
                    if (ToraHimeNative.ensureLoaded()) {
                        val updated = ToraHimeNative.getDistortionJson()
                        if (updated.isNotBlank()) {
                            distortionProfileStore.updateActiveDistortionJson(updated)
                        }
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
            onGlidePointsWithShift = { pointsJson, hadShift ->
                mainHandler.removeCallbacks(refineRunnable)
                val gen = bumpInputGen()
                val wasEmpty = !isComposingActive()
                val pendingI = lastCommittedStandaloneIText
                val preferEn = qwertyEnglishMode
                hasPendingComposing = true
                clearPostCommitUndo()
                safeExec {
                    if (!ToraHimeNative.ensureLoaded()) return@safeExec
                    val resp = ToraHimeNative.decodeGlideWithOptionsJson(pointsJson, preferEn, hadShift)
                    val obj = runCatching { org.json.JSONObject(resp) }.getOrNull()
                    val topLang = obj?.optJSONArray("candidates")?.optJSONObject(0)?.optString("lang").orEmpty()
                    val stateStr = obj?.optJSONObject("state")?.toString() ?: "{}"
                    mainHandler.post {
                        if (gen != inputGen.get()) return@post
                        if (wasEmpty && pendingI.isNotEmpty() && topLang.equals("English", ignoreCase = true)) {
                            val ic = currentInputConnection
                            val before = runCatching {
                                ic?.getTextBeforeCursor(pendingI.length, 0)?.toString()
                            }.getOrNull()
                            if (ic != null && before == pendingI) {
                                val repl = if (prefs.glideAutoSpace) "I " else "I"
                                runCatching {
                                    ic.beginBatchEdit()
                                    ic.deleteSurroundingText(pendingI.length, 0)
                                    ic.commitText(repl, 1)
                                    ic.endBatchEdit()
                                }
                            }
                        }
                        applyStateJson(stateStr, gen)
                        scheduleRefineIfNeeded()
                    }
                }
            }
        }
        emojiSymbolPanel = EmojiSymbolPanelView(this).apply {
            frequentStore = FrequentSymbolStore(prefs)
            isIncognitoProvider = { prefs.incognitoMode }
            onInsertText = { catId, txt ->
                if (catId == "symbols" || catId == "numbers" || isComposingActive()) {
                    dispatchCoalescedEdit({ ToraHimeNative.appendKanaOnly(txt) }, scheduleRefine = true)
                } else {
                    clearPostCommitUndo()
                    runCatching { currentInputConnection?.commitText(txt, 1) }
                }
            }
            onBackspace = { handleBackspace() }
            onClose = { showPanel(activeKeyboardMode) }
        }
        clipboardPanel = ClipboardPanelView(this).apply {
            onInsertText = { txt ->
                if (isComposingActive()) {
                    commitCurrent {
                        runCatching { currentInputConnection?.commitText(txt, 1) }
                        showPanel(activeKeyboardMode)
                    }
                } else {
                    clearPostCommitUndo()
                    runCatching { currentInputConnection?.commitText(txt, 1) }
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
        mainColumn.addView(bodyContainer, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, kbHeight))

        outerFrame.addView(mainColumn, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, totalImeHeight))
        outerFrame.addView(petalOverlay, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, totalImeHeight))

        reloadLayoutsFromPrefs()
        showPanel(activeKeyboardMode)
        ViewCompat.requestApplyInsets(outerFrame)
        return outerFrame
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        isPasswordField = QwertyLayoutComposer.isPasswordInputType(attribute?.inputType ?: 0)
        clearPostCommitUndo()
        cancelComposingLocalAndNative(finishInInputConnection = false)
    }

    override fun onFinishInput() {
        clearPostCommitUndo()
        cancelComposingLocalAndNative(finishInInputConnection = false)
        super.onFinishInput()
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        isPasswordField = QwertyLayoutComposer.isPasswordInputType(info?.inputType ?: 0)
        reloadLayoutsFromPrefs()
        syncSurroundingContext()
        clipboardStore.syncFromSystemClipboard()
        val mode = prefs.engineMode
        val incog = prefs.incognitoMode
        val userDict = prefs.userDictTsv
        val symWidth = prefs.symbolWidthConfigJson
        val typoJson = prefs.typoProfileJson
        val glideCfg = prefs.glideConfigJson()
        val bestMitsumeDir = modelManager.findBestMitsumeDir()
        val teFile = modelManager.findTorahimeEngineGguf(prefs.activeTorahimeEngineModelId)
        safeExec {
            val liteDict = modelManager.ensureBundledLiteLexicon()
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.setMode(mode.wireName)
                ToraHimeNative.setIncognito(incog)
                ToraHimeNative.setGlideConfigJson(glideCfg)
                if (!userDict.isNullOrEmpty()) {
                    ToraHimeNative.setUserDictTsv(userDict)
                }
                addonDictionaryManager.syncToNative()
                if (!symWidth.isNullOrEmpty()) {
                    ToraHimeNative.setSymbolWidthConfigJson(symWidth)
                }
                if (!typoJson.isNullOrEmpty()) {
                    ToraHimeNative.setTypoProfileJson(typoJson)
                }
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
                if (status?.optBoolean("torahime_engine_loaded", false) != true && teFile != null) {
                    ToraHimeNative.loadTorahimeEngineGguf(teFile.absolutePath, true)
                }
            }
        }
        maybeAutoUpdateAddonDicts()
    }

    private fun maybeAutoUpdateAddonDicts() {
        if (prefs.incognitoMode) return
        if (!AddonDictionaryManager.shouldAutoCheck(
                mode = prefs.addonDictAutoUpdateMode,
                nowMs = System.currentTimeMillis(),
                lastCheckMs = prefs.addonDictLastCheckMs,
                isUnmeteredNetwork = addonDictionaryManager.isUnmeteredNetwork(),
                isIncognito = prefs.incognitoMode
            )
        ) {
            return
        }
        if (!addonUpdateInFlight.compareAndSet(false, true)) return
        Thread {
            try {
                val summary = kotlinx.coroutines.runBlocking {
                    addonDictionaryManager.checkAndUpdateInstalled(force = false)
                }
                if (summary.updatedCount > 0) {
                    safeExec {
                        if (ToraHimeNative.ensureLoaded()) {
                            addonDictionaryManager.syncToNative()
                        }
                    }
                }
            } catch (_: Throwable) {
                // Silent background update failure; retry on next eligible window.
            } finally {
                addonUpdateInFlight.set(false)
            }
        }.apply {
            isDaemon = true
            name = "torahime-addon-upd"
            start()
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

        var editorTextLength: Int? = null
        var extractedSliceMatchesDisplay = false
        val mayNeedExtracted = candidatesStart < 0 ||
            candidatesEnd < 0 ||
            (candidatesStart == 0 && candidatesEnd == 0 && newSelStart == 0 && newSelEnd == 0)
        if (mayNeedExtracted) {
            val et = runCatching {
                currentInputConnection?.getExtractedText(ExtractedTextRequest(), 0)
            }.getOrNull()
            val extracted = et?.text?.toString()
            if (et != null && extracted != null) {
                val baseOffset = et.startOffset.coerceAtLeast(0)
                editorTextLength = baseOffset + extracted.length
                val disp = currentState.displayText
                val relStart = lastComposingStart - baseOffset
                if (lastComposingStart >= 0 && relStart >= 0 && relStart + disp.length <= extracted.length) {
                    extractedSliceMatchesDisplay =
                        extracted.substring(relStart, relStart + disp.length) == disp
                }
            }
        }

        val action = ComposingSelectionPolicy.decide(
            oldSelStart = oldSelStart,
            oldSelEnd = oldSelEnd,
            newSelStart = newSelStart,
            newSelEnd = newSelEnd,
            candidatesStart = candidatesStart,
            candidatesEnd = candidatesEnd,
            displayText = currentState.displayText,
            lastComposingStart = lastComposingStart,
            lastSetComposingLen = lastSetComposingLen,
            lastSetComposingCursor = lastSetComposingCursor,
            expectingSelfUpdate = expectingSelectionSelfUpdate,
            nowMs = SystemClock.uptimeMillis(),
            selfUpdateIgnoreUntilMs = selfUpdateIgnoreUntilMs,
            inFlightKeystrokes = inFlightKeystrokes.get(),
            editorTextLength = editorTextLength,
            extractedSliceMatchesDisplay = extractedSliceMatchesDisplay
        )

        when (action) {
            ComposingSelectionPolicy.SelectionAction.Ignore -> {
                expectingSelectionSelfUpdate = false
            }
            is ComposingSelectionPolicy.SelectionAction.SyncCursor -> {
                expectingSelectionSelfUpdate = false
                if (action.relPos != lastSetComposingCursor) {
                    lastSetComposingCursor = action.relPos
                    val gen = bumpInputGen()
                    runEngine({ ToraHimeNative.setCursorByDisplay(action.relPos) }) { json ->
                        if (gen != inputGen.get()) return@runEngine
                        val st = ConversionStateParser.parseLiveState(json)
                        currentState = st
                        refreshBar()
                    }
                }
            }
            is ComposingSelectionPolicy.SelectionAction.ReattachAndSyncCursor -> {
                expectingSelectionSelfUpdate = false
                selfUpdateIgnoreUntilMs = SystemClock.uptimeMillis() + 180L
                val dispLen = currentState.displayText.length
                if (lastComposingStart >= 0 && dispLen > 0) {
                    runCatching {
                        currentInputConnection?.setComposingRegion(lastComposingStart, lastComposingStart + dispLen)
                    }
                }
                lastSetComposingCursor = action.relPos
                val gen = bumpInputGen()
                runEngine({ ToraHimeNative.setCursorByDisplay(action.relPos) }) { json ->
                    if (gen != inputGen.get()) return@runEngine
                    val st = ConversionStateParser.parseLiveState(json)
                    currentState = st
                    refreshBar()
                }
            }
            is ComposingSelectionPolicy.SelectionAction.CancelComposing -> {
                clearPostCommitUndo()
                cancelComposingLocalAndNative(finishInInputConnection = action.finishInIc)
                syncSurroundingContext()
            }
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        if (sweepDir != null) {
            finishDeleteSweep(cancelled = true)
        }
        mainHandler.removeCallbacks(refineRunnable)
        bumpInputGen()
        candidatePopup.dismiss()
        if (::petalOverlay.isInitialized) {
            petalOverlay.clear()
        }
        if (finishingInput) {
            clearPostCommitUndo()
            cancelComposingLocalAndNative(finishInInputConnection = false)
        }
        super.onFinishInputView(finishingInput)
    }

    override fun onDestroy() {
        clipboardStore.stopListening()
        mainHandler.removeCallbacks(refineRunnable)
        bumpInputGen()
        candidatePopup.dismiss()
        engineExec.shutdown()
        super.onDestroy()
    }

    private fun shouldShowBarUndo(): Boolean =
        hasUndoableCommit && activeKeyboardMode == PanelMode.QWERTY

    private fun isComposingActive(): Boolean =
        currentState.reading.isNotEmpty() || currentState.displayText.isNotEmpty() || hasPendingComposing

    private fun clearPostCommitUndo() {
        hasUndoableCommit = false
        lastCommittedText = ""
        lastCommittedStandaloneIText = ""
        lastSweepDeleted = ""
        lastSweepDir = null
    }

    private fun refreshBar() {
        if (::barView.isInitialized) {
            val isEnBar = activeKeyboardMode == PanelMode.TWELVE_KEY_EN ||
                (activeKeyboardMode == PanelMode.QWERTY && prefs.qwertyGlobeSwitchesLang && qwertyEnglishMode)
            barView.updateState(currentState, shouldShowBarUndo(), isEnBar)
        }
    }

    private fun bumpInputGen(): Long {
        val gen = inputGen.incrementAndGet()
        if (ToraHimeNative.isLoaded()) {
            ToraHimeNative.setInputGen(gen)
        }
        return gen
    }

    private fun safeExec(work: () -> Unit) {
        runCatching {
            engineExec.execute {
                runCatching(work)
            }
        }
    }

    private fun cancelComposingLocalAndNative(finishInInputConnection: Boolean = false) {
        mainHandler.removeCallbacks(refineRunnable)
        bumpInputGen()
        candidatePopup.dismiss()
        expectingSelectionSelfUpdate = false
        selfUpdateIgnoreUntilMs = 0L
        hasPendingComposing = false
        lastSetComposingLen = -1
        lastSetComposingCursor = -1
        lastComposingStart = -1
        currentState = LiveConversionState()
        if (finishInInputConnection) {
            runCatching { currentInputConnection?.finishComposingText() }
        }
        refreshBar()
        safeExec {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.clearComposing()
            }
        }
    }

    private fun initEngineAsync() {
        val mDir = modelManager.findBestMitsumeDir()
        val ngFile = modelManager.findNagamochiGguf()
        val teFile = modelManager.findTorahimeEngineGguf(prefs.activeTorahimeEngineModelId)
        val dist = distortionProfileStore.getActiveProfile().distortionJson
        val userDict = prefs.userDictTsv
        val symWidth = prefs.symbolWidthConfigJson
        val typoJson = prefs.typoProfileJson
        val glideCfg = prefs.glideConfigJson()
        val l12 = prefs.load12KeyLayoutJson()
        val lq = prefs.loadQwertyLayoutJson()
        val mode = prefs.engineMode
        val incog = prefs.incognitoMode

        safeExec {
            val liteDict = modelManager.ensureBundledLiteLexicon()
            if (!ToraHimeNative.ensureLoaded()) return@safeExec
            ToraHimeNative.setLayoutJson("12key", l12)
            ToraHimeNative.setLayoutJson("qwerty", lq)
            if (dist.isNotBlank()) {
                ToraHimeNative.setDistortionJson(dist)
            } else {
                ToraHimeNative.resetDistortion()
            }
            if (!userDict.isNullOrEmpty()) {
                ToraHimeNative.setUserDictTsv(userDict)
            }
            addonDictionaryManager.syncToNative()
            if (!symWidth.isNullOrEmpty()) {
                ToraHimeNative.setSymbolWidthConfigJson(symWidth)
            }
            if (!typoJson.isNullOrEmpty()) {
                ToraHimeNative.setTypoProfileJson(typoJson)
            }
            ToraHimeNative.setGlideConfigJson(glideCfg)
            ToraHimeNative.setMode(mode.wireName)
            ToraHimeNative.setIncognito(incog)
            if (mDir != null) {
                ToraHimeNative.loadMitsume(mDir.absolutePath)
            } else if (liteDict != null) {
                ToraHimeNative.loadLexicon(liteDict.absolutePath)
            }
            if (teFile != null) {
                ToraHimeNative.loadTorahimeEngineGguf(teFile.absolutePath, true)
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
        layout12KeyJa = runCatching { ConversionStateParser.parseLayout(j12) }.getOrNull()
        layout12KeyEn = runCatching { ConversionStateParser.parseLayout(j12En) }.getOrNull()
        val sq = runCatching { ConversionStateParser.parseLayout(jq) }.getOrNull()

        flick12KeyView.showWarpedOverlay = prefs.showWarpedKeycaps
        apply12KeyLayoutForMode()
        qwertyGlideView.qwertyGlobeSwitchesLang = prefs.qwertyGlobeSwitchesLang
        qwertyGlideView.isEnglishInputMode = qwertyEnglishMode
        qwertyGlideView.symbolStyle = prefs.qwertySymbolStyle
        qwertyGlideView.showNumberRow = shouldShowQwertyNumberRow()
        qwertyGlideView.preserveCustomLongPress = prefs.customQwertyLayoutJson != null
        if (sq != null) {
            qwertyGlideView.setLayout(sq)
        } else {
            qwertyGlideView.invalidate()
        }
        updateKeyboardHeight()
        val dist = distortionProfileStore.getActiveProfile().distortionJson
        safeExec {
            if (!ToraHimeNative.ensureLoaded()) return@safeExec
            ToraHimeNative.setLayoutJson("12key", j12)
            ToraHimeNative.setLayoutJson("qwerty", jq)
            if (dist.isNotBlank()) {
                ToraHimeNative.setDistortionJson(dist)
            } else {
                ToraHimeNative.resetDistortion()
            }
            val polys = ConversionStateParser.parsePolygons(ToraHimeNative.getDistortionPolygonsJson(60, 40))
            mainHandler.post {
                if (::flick12KeyView.isInitialized) {
                    flick12KeyView.updatePolygons(polys)
                }
            }
        }
    }

    private fun shouldShowQwertyNumberRow(): Boolean =
        QwertyLayoutComposer.shouldShowNumberRow(prefs.qwertyNumberRowMode, isPasswordField)

    private fun updateKeyboardHeight() {
        if (!::bodyContainer.isInitialized || !::outerFrameRef.isInitialized) return
        val barHeight = dp(58)
        val targetKbHeight = if (currentPanel == PanelMode.QWERTY && shouldShowQwertyNumberRow()) {
            dp(292)
        } else {
            dp(248)
        }
        if (currentKbHeight == targetKbHeight) return
        currentKbHeight = targetKbHeight
        val totalHeight = barHeight + targetKbHeight
        bodyContainer.layoutParams = (bodyContainer.layoutParams as LinearLayout.LayoutParams).apply {
            height = targetKbHeight
        }
        qwertyGlideView.layoutParams = (qwertyGlideView.layoutParams as FrameLayout.LayoutParams).apply {
            height = targetKbHeight
        }
        // Keep outerFrameRef WRAP_CONTENT so bottom nav/cutout padding stays intact.
        val mainCol = outerFrameRef.getChildAt(0)
        mainCol?.layoutParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            totalHeight
        )
        petalOverlay.layoutParams = FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            totalHeight
        )
        outerFrameRef.requestLayout()
    }

    private fun apply12KeyLayoutForMode() {
        val isEn = activeKeyboardMode == PanelMode.TWELVE_KEY_EN
        flick12KeyView.isEnglishMode = isEn
        val spec = if (isEn) layout12KeyEn else layout12KeyJa
        if (spec != null) {
            flick12KeyView.setLayout(spec)
        }
        refreshBar()
    }

    private fun showPanel(mode: PanelMode) {
        if (::petalOverlay.isInitialized) {
            petalOverlay.clear()
        }
        currentPanel = mode
        if (mode == PanelMode.TWELVE_KEY_JA || mode == PanelMode.TWELVE_KEY_EN) {
            if (::qwertyGlideView.isInitialized) {
                qwertyGlideView.resetSymbolPage()
            }
            lastTwelveKeyMode = mode
            activeKeyboardMode = mode
            apply12KeyLayoutForMode()
        } else if (mode == PanelMode.QWERTY) {
            activeKeyboardMode = mode
            qwertyGlideView.qwertyGlobeSwitchesLang = prefs.qwertyGlobeSwitchesLang
            qwertyGlideView.isEnglishInputMode = qwertyEnglishMode
            qwertyGlideView.symbolStyle = prefs.qwertySymbolStyle
            qwertyGlideView.showNumberRow = shouldShowQwertyNumberRow()
            qwertyGlideView.preserveCustomLongPress = prefs.customQwertyLayoutJson != null
            qwertyGlideView.invalidate()
            refreshBar()
        }
        flick12KeyView.visibility =
            if (mode == PanelMode.TWELVE_KEY_JA || mode == PanelMode.TWELVE_KEY_EN) View.VISIBLE else View.GONE
        qwertyGlideView.visibility = if (mode == PanelMode.QWERTY) View.VISIBLE else View.GONE
        emojiSymbolPanel.visibility =
            if (mode == PanelMode.SYMBOLS || mode == PanelMode.EMOJI) View.VISIBLE else View.GONE
        clipboardPanel.visibility = if (mode == PanelMode.CLIPBOARD) View.VISIBLE else View.GONE
        if (mode == PanelMode.SYMBOLS) emojiSymbolPanel.showMode(false)
        if (mode == PanelMode.EMOJI) emojiSymbolPanel.showMode(true)
        updateKeyboardHeight()
    }

    private fun startDeleteSweep(dir: DeleteSweepDirection) {
        mainHandler.removeCallbacks(refineRunnable)
        candidatePopup.dismiss()
        sweepDir = dir
        val ic = currentInputConnection
        sweepBuffer = runCatching {
            when (dir) {
                DeleteSweepDirection.BACKWARD -> ic?.getTextBeforeCursor(80, 0)?.toString().orEmpty()
                DeleteSweepDirection.FORWARD -> ic?.getTextAfterCursor(80, 0)?.toString().orEmpty()
            }
        }.getOrDefault("")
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
        val buf = sweepBuffer
        sweepDir = null
        sweepBuffer = ""
        sweepSelectedChars = 0
        barView.clearDeleteSweepPreview()

        val hadComposing = isComposingActive()
        if (!cancelled && count > 0) {
            val safeCount = count.coerceAtMost(buf.length)
            val deletedChunk = if (dir == DeleteSweepDirection.BACKWARD) {
                buf.takeLast(safeCount)
            } else {
                buf.take(safeCount)
            }
            val ic = currentInputConnection
            if (hadComposing) {
                cancelComposingLocalAndNative(finishInInputConnection = true)
            }
            runCatching {
                if (dir == DeleteSweepDirection.BACKWARD) {
                    ic?.deleteSurroundingText(count, 0)
                } else {
                    ic?.deleteSurroundingText(0, count)
                }
            }
            hasUndoableCommit = false
            lastCommittedText = ""
            lastSweepDeleted = deletedChunk
            lastSweepDir = dir
            syncSurroundingContext()
            if (!hadComposing) {
                refreshBar()
            }
        } else {
            refreshBar()
        }
    }

    private fun syncSurroundingContext() {
        val ic = currentInputConnection ?: return
        val (left, right) = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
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
        }.getOrDefault("" to "")
        safeExec {
            if (ToraHimeNative.ensureLoaded()) {
                ToraHimeNative.updateContext(left, right)
            }
        }
    }

    private fun scheduleRefineIfNeeded() {
        mainHandler.removeCallbacks(refineRunnable)
        val rLen = currentState.reading.codePointCount(0, currentState.reading.length)
        if (rLen == 0) return
        if (rLen == 1 && currentState.displayText == currentState.reading) return
        val delayMs = when (prefs.engineMode) {
            EngineMode.MITSUME_ONLY -> 130L
            EngineMode.HYBRID, EngineMode.NAGAMOCHI_ONLY, EngineMode.TORAHIME_ENGINE_ONLY -> 150L
            EngineMode.LEXICON_ONLY -> return
        }
        mainHandler.postDelayed(refineRunnable, delayMs)
    }

    private fun dispatchCoalescedEdit(mutate: () -> Unit, scheduleRefine: Boolean = true) {
        mainHandler.removeCallbacks(refineRunnable)
        val gen = bumpInputGen()
        hasPendingComposing = true
        clearPostCommitUndo()
        inFlightKeystrokes.incrementAndGet()
        safeExec {
            try {
                if (!ToraHimeNative.ensureLoaded()) return@safeExec
                mutate()
                val json = if (gen == inputGen.get()) ToraHimeNative.convertLiveFast() else ""
                if (json.isNotEmpty()) {
                    mainHandler.post {
                        if (gen == inputGen.get()) {
                            applyStateJson(json, gen)
                            if (scheduleRefine) scheduleRefineIfNeeded()
                        }
                    }
                }
            } finally {
                inFlightKeystrokes.decrementAndGet()
            }
        }
    }

    private fun applyWidthIfNeeded(text: String, stateName: String): String {
        if (text.isEmpty() || text == "ー" || !ToraHimeNative.isLoaded()) return text
        val hasCandidateChar = text.any { c ->
            c.code in 0x20..0x7E ||
                c.code in 0xFF01..0xFF5E ||
                c == '。' || c == '、' || c == '〜' || c == '　' || c == '−'
        }
        return if (hasCandidateChar) {
            ToraHimeNative.applySymbolWidth(text, stateName)
        } else {
            text
        }
    }

    private fun handleAction(action: KeyAction) {
        when (action.type) {
            "symbol_text" -> {
                val raw = action.value.orEmpty()
                if (raw.isEmpty()) return
                dispatchCoalescedEdit({ ToraHimeNative.appendKanaOnly(raw) }, scheduleRefine = true)
            }
            "text" -> {
                val raw = action.value.orEmpty()
                if (raw.isEmpty()) return
                if (currentPanel == PanelMode.TWELVE_KEY_EN) {
                    val cased = if (enShiftActive) {
                        enShiftActive = false
                        raw.uppercase()
                    } else {
                        raw
                    }
                    val out = applyWidthIfNeeded(cased, "english")
                    if (isComposingActive()) {
                        dispatchCoalescedEdit({ ToraHimeNative.appendKanaOnly(out) }, scheduleRefine = true)
                    } else {
                        clearPostCommitUndo()
                        runCatching { currentInputConnection?.commitText(out, 1) }
                    }
                    return
                }
                if (currentPanel == PanelMode.QWERTY && qwertyEnglishMode && !isComposingActive()) {
                    val out = applyWidthIfNeeded(raw, "english")
                    clearPostCommitUndo()
                    runCatching { currentInputConnection?.commitText(out, 1) }
                    return
                }
                val stateName = if (isComposingActive()) "composing" else "pre_composition"
                val v = applyWidthIfNeeded(raw, stateName)
                dispatchCoalescedEdit({ ToraHimeNative.appendKanaOnly(v) }, scheduleRefine = true)
            }
            "romaji" -> {
                val v = action.value.orEmpty()
                if (v.isEmpty()) return
                if (currentPanel == PanelMode.QWERTY && qwertyEnglishMode) {
                    if (isComposingActive()) {
                        dispatchCoalescedEdit({ ToraHimeNative.appendKanaOnly(v) }, scheduleRefine = true)
                    } else {
                        clearPostCommitUndo()
                        runCatching { currentInputConnection?.commitText(v, 1) }
                    }
                    return
                }
                dispatchCoalescedEdit({ ToraHimeNative.appendRomajiOnly(v) }, scheduleRefine = true)
            }
            "modifier_cycle" -> {
                dispatchCoalescedEdit({ ToraHimeNative.cycleModifierOnly() }, scheduleRefine = true)
            }
            "backspace" -> handleBackspace()
            "enter" -> {
                if (isComposingActive()) {
                    commitCurrent()
                } else {
                    clearPostCommitUndo()
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
                }
            }
            "space" -> {
                val spState = when {
                    currentPanel == PanelMode.TWELVE_KEY_EN ||
                        (currentPanel == PanelMode.QWERTY && qwertyEnglishMode) -> "english"
                    isComposingActive() -> "composing"
                    else -> "pre_composition"
                }
                val sp = applyWidthIfNeeded(" ", spState)
                if (isComposingActive()) {
                    commitCurrent(trailingText = sp)
                } else {
                    clearPostCommitUndo()
                    runCatching { currentInputConnection?.commitText(sp, 1) }
                }
            }
            "cursor_left" -> {
                if (isComposingActive()) {
                    mainHandler.removeCallbacks(refineRunnable)
                    val gen = bumpInputGen()
                    runEngine({ ToraHimeNative.moveCursor(-1) }) { json ->
                        applyStateJson(json, gen)
                    }
                } else {
                    clearPostCommitUndo()
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_LEFT)
                }
            }
            "cursor_right" -> {
                if (isComposingActive()) {
                    mainHandler.removeCallbacks(refineRunnable)
                    val gen = bumpInputGen()
                    runEngine({ ToraHimeNative.moveCursor(1) }) { json ->
                        applyStateJson(json, gen)
                    }
                } else {
                    clearPostCommitUndo()
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_RIGHT)
                }
            }
            "cursor_up" -> {
                clearPostCommitUndo()
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_UP)
            }
            "cursor_down" -> {
                clearPostCommitUndo()
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_DOWN)
            }
            "undo" -> handleUndo()
            "globe_switch" -> {
                // Switch JP ↔ EN without committing composing text!
                when (activeKeyboardMode) {
                    PanelMode.TWELVE_KEY_JA -> showPanel(PanelMode.TWELVE_KEY_EN)
                    PanelMode.TWELVE_KEY_EN -> showPanel(PanelMode.TWELVE_KEY_JA)
                    PanelMode.QWERTY -> {
                        if (prefs.qwertyGlobeSwitchesLang) {
                            qwertyEnglishMode = !qwertyEnglishMode
                            qwertyGlideView.isEnglishInputMode = qwertyEnglishMode
                            qwertyGlideView.invalidate()
                            refreshBar()
                        } else {
                            showPanel(lastTwelveKeyMode)
                        }
                    }
                    else -> showPanel(lastTwelveKeyMode)
                }
            }
            "open_symbols", "open_symbols_panel" -> showPanel(PanelMode.SYMBOLS)
            "open_emoji" -> showPanel(PanelMode.EMOJI)
            "custom_command" -> {
                when (action.value) {
                    "switch_qwerty" -> showPanel(PanelMode.QWERTY)
                    "switch_12key" -> showPanel(lastTwelveKeyMode)
                    "case_toggle" -> toggleEnglishCase()
                    "delete_word" -> deleteWordBackward()
                    "open_ime_picker", "ime_picker" -> {
                        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                        runCatching { imm?.showInputMethodPicker() }
                    }
                }
            }
        }
    }

    private fun handleUndo() {
        mainHandler.removeCallbacks(refineRunnable)
        candidatePopup.dismiss()
        if (isComposingActive()) {
            val gen = bumpInputGen()
            inFlightKeystrokes.incrementAndGet()
            safeExec {
                try {
                    if (!ToraHimeNative.ensureLoaded()) return@safeExec
                    val json = ToraHimeNative.undoComposing()
                    if (json.isNotEmpty()) {
                        mainHandler.post {
                            if (gen == inputGen.get()) {
                                applyStateJson(json, gen)
                                scheduleRefineIfNeeded()
                            }
                        }
                    }
                } finally {
                    inFlightKeystrokes.decrementAndGet()
                }
            }
            return
        }

        if (hasUndoableCommit && lastCommittedText.isNotEmpty()) {
            val expected = lastCommittedText
            val gen = bumpInputGen()
            safeExec {
                if (!ToraHimeNative.ensureLoaded()) return@safeExec
                val json = ToraHimeNative.reconvertLastCommit()
                mainHandler.post {
                    if (gen != inputGen.get()) return@post
                    if (json.isEmpty()) {
                        hasUndoableCommit = false
                        lastCommittedText = ""
                        lastCommittedStandaloneIText = ""
                        refreshBar()
                        return@post
                    }
                    val ic = currentInputConnection
                    val before = runCatching {
                        ic?.getTextBeforeCursor(expected.length, 0)?.toString()
                    }.getOrNull()
                    if (ic == null || before != expected) {
                        // Editor changed externally — drop restored native composing state so buffers stay aligned.
                        safeExec {
                            if (ToraHimeNative.ensureLoaded()) ToraHimeNative.clearComposing()
                        }
                        hasUndoableCommit = false
                        lastCommittedText = ""
                        lastCommittedStandaloneIText = ""
                        refreshBar()
                        return@post
                    }
                    val st = ConversionStateParser.parseLiveState(json)
                    if (st.displayText.isEmpty()) {
                        hasUndoableCommit = false
                        lastCommittedText = ""
                        lastCommittedStandaloneIText = ""
                        refreshBar()
                        return@post
                    }
                    hasUndoableCommit = false
                    lastCommittedText = ""
                    lastCommittedStandaloneIText = ""
                    currentState = st
                    hasPendingComposing = true
                    val targetCursor = st.cursorDisplayPos.coerceIn(0, st.displayText.length)
                    expectingSelectionSelfUpdate = true
                    selfUpdateIgnoreUntilMs = SystemClock.uptimeMillis() + 180L
                    lastSetComposingLen = st.displayText.length
                    lastSetComposingCursor = targetCursor
                    val absCursorBefore = runCatching {
                        ic.getExtractedText(ExtractedTextRequest(), 0)?.let { et ->
                            et.startOffset.coerceAtLeast(0) + et.selectionEnd
                        }
                    }.getOrNull()
                    val compStart = ComposingSelectionPolicy.computeReconvertComposingStart(
                        absCursorBefore,
                        expected.length
                    )
                    runCatching {
                        ic.beginBatchEdit()
                        ic.finishComposingText()
                        ic.deleteSurroundingText(expected.length, 0)
                        ic.setComposingText(st.displayText, 1)
                        if (compStart >= 0) {
                            lastComposingStart = compStart
                            if (targetCursor < st.displayText.length) {
                                ic.setSelection(compStart + targetCursor, compStart + targetCursor)
                                ic.setComposingRegion(compStart, compStart + st.displayText.length)
                            }
                        }
                        ic.endBatchEdit()
                    }
                    refreshBar()
                }
            }
            return
        }

        if (lastSweepDeleted.isNotEmpty()) {
            val txt = lastSweepDeleted
            val dir = lastSweepDir
            lastSweepDeleted = ""
            lastSweepDir = null
            runCatching {
                val ic = currentInputConnection ?: return@runCatching
                if (dir == DeleteSweepDirection.FORWARD) {
                    val posBefore = runCatching {
                        ic.getExtractedText(ExtractedTextRequest(), 0)?.let { et ->
                            et.startOffset.coerceAtLeast(0) + et.selectionStart
                        }
                    }.getOrNull() ?: -1
                    ic.beginBatchEdit()
                    ic.commitText(txt, 1)
                    if (posBefore >= 0) {
                        ic.setSelection(posBefore, posBefore)
                    }
                    ic.endBatchEdit()
                } else {
                    ic.commitText(txt, 1)
                }
            }
            refreshBar()
        }
    }

    private fun toggleEnglishCase() {
        if (isComposingActive()) {
            dispatchCoalescedEdit({ ToraHimeNative.cycleModifierOnly() }, scheduleRefine = true)
            return
        }
        val ic = currentInputConnection ?: return
        runCatching {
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
    }

    private fun deleteWordBackward() {
        if (isComposingActive() || currentState.rawRomaji.isNotEmpty()) {
            cancelComposingLocalAndNative(finishInInputConnection = false)
            runCatching {
                currentInputConnection?.setComposingText("", 1)
                currentInputConnection?.finishComposingText()
            }
            return
        }
        val ic = currentInputConnection ?: return
        runCatching {
            val before = ic.getTextBeforeCursor(32, 0)?.toString().orEmpty()
            if (before.isEmpty()) return@runCatching
            var idx = before.length
            while (idx > 0 && before[idx - 1].isWhitespace()) idx--
            while (idx > 0 && !before[idx - 1].isWhitespace()) idx--
            ic.deleteSurroundingText(before.length - idx, 0)
        }
    }

    private fun handleBackspace() {
        if (isComposingActive() || currentState.rawRomaji.isNotEmpty()) {
            dispatchCoalescedEdit({ ToraHimeNative.backspaceOnly() }, scheduleRefine = true)
        } else {
            clearPostCommitUndo()
            val ic = currentInputConnection
            val sel = runCatching { ic?.getSelectedText(0) }.getOrNull()
            if (!sel.isNullOrEmpty()) {
                runCatching { ic?.commitText("", 1) }
            } else {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
            }
        }
    }

    private fun commitCurrent(trailingText: String = "", after: (() -> Unit)? = null) {
        mainHandler.removeCallbacks(refineRunnable)
        val gen = bumpInputGen()
        candidatePopup.dismiss()
        safeExec {
            if (!ToraHimeNative.ensureLoaded()) return@safeExec
            val committed = ToraHimeNative.commit()
            if (!prefs.incognitoMode && committed.isNotEmpty()) {
                val tp = ToraHimeNative.getTypoProfileJson()
                if (tp.isNotBlank() && tp != prefs.typoProfileJson) {
                    prefs.typoProfileJson = tp
                }
            }
            mainHandler.post {
                if (gen != inputGen.get()) return@post
                expectingSelectionSelfUpdate = false
                selfUpdateIgnoreUntilMs = 0L
                hasPendingComposing = false
                lastSetComposingLen = -1
                lastSetComposingCursor = -1
                lastComposingStart = -1
                val ic = currentInputConnection
                val fullText = committed + trailingText
                if (committed.isNotEmpty()) {
                    runCatching { ic?.commitText(fullText, 1) }
                    hasUndoableCommit = true
                    lastCommittedText = fullText
                    lastCommittedStandaloneIText = if (
                        committed == "い" &&
                        (trailingText.isEmpty() || trailingText == " " || trailingText == "　")
                    ) {
                        fullText
                    } else {
                        ""
                    }
                    lastSweepDeleted = ""
                    lastSweepDir = null
                } else if (trailingText.isNotEmpty()) {
                    runCatching { ic?.commitText(trailingText, 1) }
                    hasUndoableCommit = false
                    lastCommittedText = ""
                    lastCommittedStandaloneIText = ""
                } else {
                    runCatching { ic?.finishComposingText() }
                }
                currentState = LiveConversionState()
                refreshBar()
                after?.invoke()
            }
        }
    }

    private fun runEngine(work: () -> String, onDone: (String) -> Unit) {
        safeExec {
            if (!ToraHimeNative.ensureLoaded()) return@safeExec
            val json = work()
            mainHandler.post { onDone(json) }
        }
    }

    private fun resolveComposingStart(ic: android.view.inputmethod.InputConnection, dispLen: Int): Int {
        if (lastComposingStart >= 0) return lastComposingStart
        return runCatching {
            ic.getExtractedText(ExtractedTextRequest(), 0)?.let { et ->
                val absEnd = et.startOffset.coerceAtLeast(0) + et.selectionEnd
                if (absEnd >= dispLen) absEnd - dispLen else -1
            } ?: -1
        }.getOrDefault(-1)
    }

    private fun applyStateJson(json: String, gen: Long) {
        if (gen != inputGen.get()) return
        val prevDisplay = currentState.displayText
        val state = ConversionStateParser.parseLiveState(json)
        currentState = state
        hasPendingComposing = state.displayText.isNotEmpty() || state.reading.isNotEmpty()
        refreshBar()
        val ic = currentInputConnection ?: return
        if (state.displayText.isNotEmpty()) {
            val dispLen = state.displayText.length
            val targetCursor = state.cursorDisplayPos.coerceIn(0, dispLen)
            val textChanged = state.displayText != prevDisplay || lastSetComposingLen != dispLen
            val cursorChanged = lastSetComposingCursor != targetCursor
            if (!textChanged && !cursorChanged) return

            expectingSelectionSelfUpdate = true
            selfUpdateIgnoreUntilMs = SystemClock.uptimeMillis() + 180L
            lastSetComposingLen = dispLen
            lastSetComposingCursor = targetCursor

            if (!textChanged) {
                val compStart = resolveComposingStart(ic, dispLen)
                if (compStart >= 0) {
                    lastComposingStart = compStart
                    runCatching {
                        ic.beginBatchEdit()
                        ic.setSelection(compStart + targetCursor, compStart + targetCursor)
                        ic.setComposingRegion(compStart, compStart + dispLen)
                        ic.endBatchEdit()
                    }
                }
            } else if (targetCursor == dispLen) {
                runCatching { ic.setComposingText(state.displayText, 1) }
            } else {
                val compStart = if (lastComposingStart >= 0) {
                    lastComposingStart
                } else {
                    resolveComposingStart(ic, prevDisplay.length)
                }
                runCatching {
                    ic.beginBatchEdit()
                    ic.setComposingText(state.displayText, 1)
                    if (compStart >= 0) {
                        lastComposingStart = compStart
                        ic.setSelection(compStart + targetCursor, compStart + targetCursor)
                        ic.setComposingRegion(compStart, compStart + dispLen)
                    }
                    ic.endBatchEdit()
                }
            }
        } else {
            // Clear composing text explicitly before finishComposingText(), otherwise the last char gets committed!
            if (prevDisplay.isNotEmpty() || lastSetComposingLen > 0) {
                runCatching { ic.setComposingText("", 1) }
            }
            expectingSelectionSelfUpdate = false
            selfUpdateIgnoreUntilMs = 0L
            hasPendingComposing = false
            lastSetComposingLen = -1
            lastSetComposingCursor = -1
            lastComposingStart = -1
            runCatching { ic.finishComposingText() }
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
