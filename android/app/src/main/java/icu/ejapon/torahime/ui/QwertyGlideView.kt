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
 * Gboard-styled seamless Japanese/English QWERTY keyboard with 120Hz Glide (swipe) trail rendering.
 *
 * Key invariants:
 * - Bottom-left `🌐` sits at locked rect `(0.00..0.20, 0.75..1.00)` with identical geometry/icon to 12-key.
 * - Declaratively driven by JSON layout so QWERTY key positions can be customized cleanly after testing.
 */
class QwertyGlideView(context: Context) : View(context) {
    var onKeyAction: ((KeyAction) -> Unit)? = null
    var onLongPressAction: ((KeyAction) -> Unit)? = null
    var onGlidePoints: ((String) -> Unit)? = null
    var onDeleteSweepStart: ((DeleteSweepDirection) -> Unit)? = null
    var onDeleteSweepMove: ((deltaPx: Float) -> Unit)? = null
    var onDeleteSweepEnd: ((cancelled: Boolean) -> Unit)? = null

    private var layoutSpec: KeyboardLayoutSpec? = null
    private var shiftActive = false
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
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawColor(bgColor)
        val spec = layoutSpec ?: return
        val w = width.toFloat()
        val h = height.toFloat()
        val r = RectF()

        for (k in spec.keys) {
            r.set(
                k.rect.x * w + gap,
                k.rect.y * h + gap,
                (k.rect.x + k.rect.w) * w - gap,
                (k.rect.y + k.rect.h) * h - gap
            )
            val isPressed = activeKey?.id == k.id && !isGliding
            val paint = when {
                isPressed -> pressedPaint
                k.role == KeyRole.PRIMARY_ACTION -> accentBgPaint
                k.tap.type == "shift" && shiftActive -> accentBgPaint
                k.role == KeyRole.CHARACTER || k.role == KeyRole.SPACE -> keyBgPaint
                else -> fnBgPaint
            }
            // Identical corner rounding for locked あa key across 12-key and QWERTY.
            val keyCorner = if (k.role == KeyRole.GLOBE) min(8f * density * 1.4f, r.height() * 0.35f) else corner
            canvas.drawRoundRect(r, keyCorner, keyCorner, paint)

            if (k.role == KeyRole.GLOBE) {
                canvas.drawAaToggleLabel(r.centerX(), r.centerY(), density, 2, accentLabelPaint, mutedAaPaint)
                continue
            }

            val displayLabel = if (shiftActive && k.role == KeyRole.CHARACTER && k.label.length == 1) {
                k.label.uppercase()
            } else {
                k.label
            }
            val tp = if (k.role == KeyRole.PRIMARY_ACTION) accentLabelPaint else labelPaint
            tp.textSize = when (k.role) {
                KeyRole.SYMBOLS -> 14f * density
                KeyRole.FUNCTION -> 14f * density
                KeyRole.PRIMARY_ACTION -> 16f * density
                KeyRole.SPACE -> 13f * density
                KeyRole.CHARACTER -> 18f * density
                else -> 16f * density
            }
            val fm = tp.fontMetrics
            canvas.drawText(displayLabel, r.centerX(), r.centerY() - (fm.ascent + fm.descent) * 0.5f, tp)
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

                activeKey = spec.keys.firstOrNull { it.rect.contains(nx, ny) }
                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                if (activeKey?.tap?.type == "backspace") {
                    handler.postDelayed(repeatBackspaceRunnable, 380L)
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
                // Only start glide when originating on a character key (never on 🌐, ☆123, space, enter).
                if (!isGliding && activeKey?.role == KeyRole.CHARACTER && totalPathDist > 0.06f) {
                    isGliding = true
                    handler.removeCallbacks(longPressRunnable)
                    handler.removeCallbacks(repeatBackspaceRunnable)
                }
                invalidate()
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                handler.removeCallbacks(longPressRunnable)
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
                    if (isGliding && trail.size >= 3) {
                        val arr = JSONArray()
                        for (p in trail) {
                            arr.put(
                                JSONObject().apply {
                                    put("x", p.x.toDouble())
                                    put("y", p.y.toDouble())
                                    put("t_ms", p.tMs)
                                }
                            )
                        }
                        onGlidePoints?.invoke(arr.toString())
                    } else {
                        val key = activeKey
                        if (key != null) {
                            if (key.tap.type == "shift") {
                                shiftActive = !shiftActive
                            } else {
                                val act = if (shiftActive && key.tap.type == "romaji" && key.tap.value != null) {
                                    shiftActive = false
                                    KeyAction("romaji", key.tap.value.uppercase())
                                } else {
                                    key.tap
                                }
                                onKeyAction?.invoke(act)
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
