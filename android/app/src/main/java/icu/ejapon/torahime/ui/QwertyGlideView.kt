package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Typeface
import android.os.Handler
import android.os.Looper
import android.view.MotionEvent
import android.view.View
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.hypot
import kotlin.math.min

/**
 * Gboard-styled seamless Japanese/English QWERTY keyboard with 120Hz Glide (swipe) trail rendering,
 * Japanese keyboard symbol sub-labels on keycaps, and PC JIS 109A symbol layout on `?123`.
 *
 * Key invariants:
 * - Bottom-left `あa` sits at locked rect `(0.00..0.20, 0.75..1.00)` with identical geometry/icon to 12-key.
 * - Declaratively driven by JSON layout so QWERTY key positions can be customized cleanly after testing.
 */
class QwertyGlideView(context: Context) : View(context) {
    var onKeyAction: ((KeyAction) -> Unit)? = null
    var onLongPressAction: ((KeyAction) -> Unit)? = null
    var onGlidePoints: ((String) -> Unit)? = null
    var onGlidePointsWithShift: ((pointsJson: String, shiftWasActive: Boolean) -> Unit)? = null
    var onDeleteSweepStart: ((DeleteSweepDirection) -> Unit)? = null
    var onDeleteSweepMove: ((deltaPx: Float) -> Unit)? = null
    var onDeleteSweepEnd: ((cancelled: Boolean) -> Unit)? = null
    var qwertyGlobeSwitchesLang: Boolean = false
    var isEnglishInputMode: Boolean = false
    var symbolStyle: QwertySymbolStyle = QwertySymbolStyle.JIS
        set(value) {
            if (field != value) {
                field = value
                keysDirty = true
                invalidate()
            }
        }
    var showNumberRow: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                keysDirty = true
                invalidate()
            }
        }
    var preserveCustomLongPress: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                keysDirty = true
                invalidate()
            }
        }

    private var layoutSpec: KeyboardLayoutSpec? = null
    private var cachedKeys: List<KeySpec> = emptyList()
    private var keysDirty: Boolean = true
    private var symbolPage: Int = 0 // 0 = QWERTY, 1 = symbol screen
    private var symShiftActive: Boolean = false
    private var shiftState: QwertyShiftState = QwertyShiftState.OFF
    private var activeKey: KeySpec? = null
    private var longPressFired = false
    private var isRepeatingBackspace = false
    private var deleteSweepDir: DeleteSweepDirection? = null
    private var downPxX = 0f
    private var downPxY = 0f
    private var lastTouchX = 0f
    private var deleteSweepOriginX = 0f
    private var deleteSweepOriginY = 0f

    private data class TrailPt(val x: Float, val y: Float, val tMs: Long)
    private val trail = ArrayList<TrailPt>(64)
    private var totalPathDist = 0f
    private var isGliding = false

    private val handler = Handler(Looper.getMainLooper())
    private val longPressRunnable = Runnable {
        val k = activeKey ?: return@Runnable
        val lp = k.longPress ?: return@Runnable
        if (!isGliding) {
            longPressFired = true
            onLongPressAction?.invoke(lp)
            if (symbolPage == 0 && shiftState == QwertyShiftState.SHIFT_ONCE && k.role == KeyRole.CHARACTER) {
                shiftState = shiftState.onKeyConsumed()
                keysDirty = true
            }
            invalidate()
        }
    }
    private val shiftLongPressRunnable = Runnable {
        if (symbolPage == 0 && activeKey?.tap?.type == "shift" && !isGliding) {
            longPressFired = true
            performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            shiftState = shiftState.onLongPress()
            keysDirty = true
            invalidate()
        }
    }
    private val repeatBackspaceRunnable = object : Runnable {
        override fun run() {
            val k = activeKey ?: return
            if (k.tap.type == "backspace" && deleteSweepDir == null) {
                if (!isRepeatingBackspace) {
                    isRepeatingBackspace = true
                    longPressFired = true
                    performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                }
                onKeyAction?.invoke(KeyAction("backspace"))
                handler.postDelayed(this, 65L)
            }
        }
    }

    private val density = resources.displayMetrics.density
    private val gap = 2.6f * density
    private val corner = 7f * density

    private val bgColor = ContextCompat.getColor(context, R.color.th_bg)
    private val keyBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_bg)
    }
    private val fnBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fn_bg)
    }
    private val accentBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_bg)
    }
    private val pressedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_pressed)
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textAlign = Paint.Align.CENTER
        textSize = 18f * density
    }
    private val subLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textAlign = Paint.Align.RIGHT
        textSize = 9.5f * density
    }
    private val accentLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_fg)
        textAlign = Paint.Align.CENTER
        textSize = 15f * density
        typeface = Typeface.DEFAULT_BOLD
    }
    private val mutedAaPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textAlign = Paint.Align.CENTER
        textSize = 13f * density
    }
    private val trailPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        strokeWidth = 6.5f * density
        color = ContextCompat.getColor(context, R.color.th_glide_trail)
        alpha = 185
    }
    private val trailPath = Path()

    fun setLayout(spec: KeyboardLayoutSpec) {
        layoutSpec = spec
        keysDirty = true
        invalidate()
    }

    fun resetSymbolPage() {
        if (symbolPage != 0 || symShiftActive) {
            symbolPage = 0
            symShiftActive = false
            keysDirty = true
            invalidate()
        }
    }

    fun resetShiftState() {
        if (shiftState != QwertyShiftState.OFF) {
            shiftState = QwertyShiftState.OFF
            keysDirty = true
            invalidate()
        }
    }

    override fun onDetachedFromWindow() {
        handler.removeCallbacks(longPressRunnable)
        handler.removeCallbacks(shiftLongPressRunnable)
        handler.removeCallbacks(repeatBackspaceRunnable)
        super.onDetachedFromWindow()
    }

    private fun activeKeys(spec: KeyboardLayoutSpec): List<KeySpec> {
        if (keysDirty) {
            cachedKeys = if (symbolPage == 1) {
                QwertyLayoutComposer.symbolPageKeys(symbolStyle, symShiftActive)
            } else {
                QwertyLayoutComposer.composeMainKeys(
                    base = spec,
                    style = symbolStyle,
                    shiftActive = shiftState.shiftsSymbols,
                    showNumberRow = showNumberRow,
                    preserveCustomLongPress = preserveCustomLongPress
                )
            }
            keysDirty = false
        }
        return cachedKeys
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawColor(bgColor)
        val spec = layoutSpec ?: return
        val w = width.toFloat()
        val h = height.toFloat()
        val r = RectF()
        val keys = activeKeys(spec)

        for (k in keys) {
            val isNumRow = symbolPage == 0 && showNumberRow && k.rect.y < 0.01f
            val isNarrow = k.rect.w < 0.088f
            val hGap = if (isNarrow) 1.2f * density else gap
            val vGap = if (isNumRow) 1.6f * density else gap
            r.set(
                k.rect.x * w + hGap,
                k.rect.y * h + vGap,
                (k.rect.x + k.rect.w) * w - hGap,
                (k.rect.y + k.rect.h) * h - vGap
            )
            val isPressed = activeKey?.id == k.id && !isGliding
            val isSymShiftOn = symbolPage == 1 && k.tap.type == "sym_shift" && symShiftActive
            val isShiftHighlighted = symbolPage == 0 && k.tap.type == "shift" && shiftState != QwertyShiftState.OFF
            val paint = when {
                isPressed -> pressedPaint
                k.role == KeyRole.PRIMARY_ACTION -> accentBgPaint
                isShiftHighlighted -> accentBgPaint
                isSymShiftOn -> accentBgPaint
                k.role == KeyRole.CHARACTER || k.role == KeyRole.SPACE -> keyBgPaint
                else -> fnBgPaint
            }
            // Identical corner rounding for locked あa key across 12-key and QWERTY.
            val keyCorner = if (k.role == KeyRole.GLOBE) min(8f * density * 1.4f, r.height() * 0.35f) else corner
            canvas.drawRoundRect(r, keyCorner, keyCorner, paint)

            if (k.role == KeyRole.GLOBE) {
                val aaMode = when {
                    !qwertyGlobeSwitchesLang -> 2
                    isEnglishInputMode -> 1
                    else -> 0
                }
                canvas.drawAaToggleLabel(r.centerX(), r.centerY(), density, aaMode, accentLabelPaint, mutedAaPaint)
                continue
            }

            val hasSub = (symbolPage == 0 || symbolPage == 1) &&
                k.role == KeyRole.CHARACTER &&
                !k.subLabel.isNullOrEmpty()
            if (hasSub) {
                when {
                    isNumRow && isNarrow -> {
                        subLabelPaint.textSize = 7.5f * density
                        canvas.drawText(k.subLabel!!, r.right - 1.6f * density, r.top + 8.0f * density, subLabelPaint)
                    }
                    isNumRow -> {
                        subLabelPaint.textSize = 8.0f * density
                        canvas.drawText(k.subLabel!!, r.right - 2.5f * density, r.top + 8.5f * density, subLabelPaint)
                    }
                    isNarrow -> {
                        subLabelPaint.textSize = 8.5f * density
                        canvas.drawText(k.subLabel!!, r.right - 2.0f * density, r.top + 9.5f * density, subLabelPaint)
                    }
                    else -> {
                        subLabelPaint.textSize = 9.5f * density
                        canvas.drawText(k.subLabel!!, r.right - 3.5f * density, r.top + 10.5f * density, subLabelPaint)
                    }
                }
            }

            val displayLabel = when {
                symbolPage == 0 && isEnglishInputMode && k.role == KeyRole.SPACE -> "English"
                symbolPage == 0 && shiftState.isUppercaseLetters && k.tap.type == "romaji" && k.label.length == 1 -> k.label.uppercase()
                else -> k.label
            }
            val tp = if (k.role == KeyRole.PRIMARY_ACTION || isSymShiftOn || isShiftHighlighted) accentLabelPaint else labelPaint
            tp.textSize = when {
                k.role == KeyRole.SYMBOLS -> 13.5f * density
                k.role == KeyRole.FUNCTION -> if (isNarrow) 12.5f * density else 13.5f * density
                k.role == KeyRole.PRIMARY_ACTION -> 16f * density
                k.role == KeyRole.SPACE -> 13f * density
                k.role == KeyRole.CHARACTER && isNumRow && isNarrow -> 13.5f * density
                k.role == KeyRole.CHARACTER && isNumRow -> 15.5f * density
                k.role == KeyRole.CHARACTER && isNarrow -> 15.5f * density
                k.role == KeyRole.CHARACTER -> 18f * density
                else -> 16f * density
            }
            val baselineNudge = when {
                isNumRow && hasSub -> 3.0f * density
                isNarrow && hasSub -> 2.5f * density
                symbolPage == 1 && hasSub -> 1.5f * density
                else -> 0f
            }
            val fm = tp.fontMetrics
            canvas.drawText(displayLabel, r.centerX(), r.centerY() - (fm.ascent + fm.descent) * 0.5f + baselineNudge, tp)

            if (symbolPage == 0 && k.tap.type == "shift" && shiftState == QwertyShiftState.CAPS_LOCK) {
                val barW = 13f * density
                val barH = 2.4f * density
                val barY = r.centerY() + 10.5f * density
                canvas.drawRect(
                    r.centerX() - barW * 0.5f,
                    barY - barH * 0.5f,
                    r.centerX() + barW * 0.5f,
                    barY + barH * 0.5f,
                    accentLabelPaint
                )
            }
        }

        if (isGliding && trail.size >= 2) {
            trailPath.reset()
            trailPath.moveTo(trail[0].x * w, trail[0].y * h)
            for (i in 1 until trail.size) {
                trailPath.lineTo(trail[i].x * w, trail[i].y * h)
            }
            canvas.drawPath(trailPath, trailPaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val spec = layoutSpec ?: return false
        val keys = activeKeys(spec)
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val nx = (event.x / w).coerceIn(0f, 0.9999f)
        val ny = (event.y / h).coerceIn(0f, 0.9999f)
        val now = event.eventTime

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                longPressFired = false
                isRepeatingBackspace = false
                deleteSweepDir = null
                isGliding = false
                totalPathDist = 0f
                downPxX = event.x
                downPxY = event.y
                lastTouchX = event.x
                trail.clear()
                trail.add(TrailPt(nx, ny, now))

                activeKey = keys.firstOrNull { it.rect.contains(nx, ny) }
                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(shiftLongPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                if (activeKey?.tap?.type == "backspace") {
                    handler.postDelayed(repeatBackspaceRunnable, 380L)
                } else if (symbolPage == 0 && activeKey?.tap?.type == "shift") {
                    handler.postDelayed(shiftLongPressRunnable, 380L)
                } else if (activeKey?.longPress != null) {
                    handler.postDelayed(longPressRunnable, 380L)
                }
                invalidate()
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                lastTouchX = event.x
                if (isRepeatingBackspace) {
                    return true
                }
                if (deleteSweepDir != null) {
                    val delta = if (deleteSweepDir == DeleteSweepDirection.FORWARD) {
                        event.y - deleteSweepOriginY
                    } else {
                        event.x - deleteSweepOriginX
                    }
                    onDeleteSweepMove?.invoke(delta)
                    return true
                }
                val dxPx = event.x - downPxX
                val dyPx = event.y - downPxY
                if (activeKey?.tap?.type == "shift" && hypot(dxPx, dyPx) > 24f * density) {
                    handler.removeCallbacks(shiftLongPressRunnable)
                }
                if (activeKey?.tap?.type == "backspace") {
                    val thresh = 16f * density
                    if (DeleteSweepCalculator.isUpwardForwardDeleteGesture(dxPx, dyPx, thresh)) {
                        handler.removeCallbacks(repeatBackspaceRunnable)
                        deleteSweepDir = DeleteSweepDirection.FORWARD
                        longPressFired = true
                        deleteSweepOriginX = event.x
                        deleteSweepOriginY = event.y
                        performHapticFeedback(android.view.HapticFeedbackConstants.KEYBOARD_TAP)
                        onDeleteSweepStart?.invoke(DeleteSweepDirection.FORWARD)
                        invalidate()
                        return true
                    } else if (DeleteSweepCalculator.isLeftwardBackwardDeleteGesture(dxPx, dyPx, thresh)) {
                        handler.removeCallbacks(repeatBackspaceRunnable)
                        deleteSweepDir = DeleteSweepDirection.BACKWARD
                        longPressFired = true
                        deleteSweepOriginX = event.x
                        deleteSweepOriginY = event.y
                        performHapticFeedback(android.view.HapticFeedbackConstants.KEYBOARD_TAP)
                        onDeleteSweepStart?.invoke(DeleteSweepDirection.BACKWARD)
                        invalidate()
                        return true
                    } else if (hypot(dxPx, dyPx) > thresh) {
                        handler.removeCallbacks(repeatBackspaceRunnable)
                    }
                }
                val last = trail.lastOrNull()
                if (last != null) {
                    val d = hypot(nx - last.x, ny - last.y)
                    if (d > 0.004f) {
                        totalPathDist += d
                        trail.add(TrailPt(nx, ny, now))
                    }
                }
                // Only start glide on romaji letter keys (never on number row, PC symbols, symbol pages, 🌐, ?123, space, enter).
                if (symbolPage == 0 && !isGliding && activeKey?.tap?.type == "romaji" && totalPathDist > 0.06f) {
                    isGliding = true
                    handler.removeCallbacks(longPressRunnable)
                    handler.removeCallbacks(shiftLongPressRunnable)
                    handler.removeCallbacks(repeatBackspaceRunnable)
                }
                invalidate()
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(shiftLongPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                isRepeatingBackspace = false
                if (deleteSweepDir != null) {
                    deleteSweepDir = null
                    trail.clear()
                    totalPathDist = 0f
                    isGliding = false
                    activeKey = null
                    longPressFired = false
                    onDeleteSweepEnd?.invoke(event.actionMasked == MotionEvent.ACTION_CANCEL)
                    invalidate()
                    return true
                }
                if (event.actionMasked == MotionEvent.ACTION_UP && !longPressFired) {
                    if (symbolPage == 0 && isGliding && trail.size >= 3) {
                        val arr = JSONArray()
                        for (p in trail) {
                            arr.put(
                                JSONObject().apply {
                                    put("x", p.x.toDouble())
                                    put("y", QwertyLayoutComposer.toGlideNormalizedY(p.y, showNumberRow).toDouble())
                                    put("t_ms", p.tMs)
                                }
                            )
                        }
                        val hadShift = shiftState.isUppercaseLetters
                        if (shiftState == QwertyShiftState.SHIFT_ONCE) {
                            shiftState = shiftState.onKeyConsumed()
                            keysDirty = true
                        }
                        val cb = onGlidePointsWithShift
                        if (cb != null) {
                            cb.invoke(arr.toString(), hadShift)
                        } else {
                            onGlidePoints?.invoke(arr.toString())
                        }
                    } else {
                        val key = activeKey
                        if (key != null) {
                            when (key.tap.type) {
                                "shift" -> {
                                    shiftState = shiftState.onTap()
                                    keysDirty = true
                                }
                                "open_symbols" -> {
                                    if (symbolPage == 0) {
                                        symbolPage = 1
                                        keysDirty = true
                                    } else {
                                        onKeyAction?.invoke(key.tap)
                                    }
                                }
                                "sym_shift" -> {
                                    symShiftActive = !symShiftActive
                                    keysDirty = true
                                }
                                "sym_back" -> {
                                    symbolPage = 0
                                    symShiftActive = false
                                    keysDirty = true
                                }
                                else -> {
                                    val act = when {
                                        symbolPage == 0 && shiftState == QwertyShiftState.CAPS_LOCK && key.tap.type == "romaji" && key.tap.value != null -> {
                                            KeyAction("caps_alpha", key.tap.value.uppercase())
                                        }
                                        symbolPage == 0 && shiftState == QwertyShiftState.SHIFT_ONCE && key.tap.type == "romaji" && key.tap.value != null -> {
                                            shiftState = QwertyShiftState.OFF
                                            keysDirty = true
                                            KeyAction("romaji", key.tap.value.uppercase())
                                        }
                                        symbolPage == 0 && shiftState == QwertyShiftState.SHIFT_ONCE && key.role == KeyRole.CHARACTER -> {
                                            shiftState = QwertyShiftState.OFF
                                            keysDirty = true
                                            key.tap
                                        }
                                        symbolPage == 0 && isEnglishInputMode && key.id == "comma" -> KeyAction("text", ",")
                                        symbolPage == 0 && isEnglishInputMode && key.id == "period" -> KeyAction("text", ".")
                                        else -> key.tap
                                    }
                                    onKeyAction?.invoke(act)
                                }
                            }
                        }
                    }
                }
                trail.clear()
                totalPathDist = 0f
                isGliding = false
                activeKey = null
                longPressFired = false
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
