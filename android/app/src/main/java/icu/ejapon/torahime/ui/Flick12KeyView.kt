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
import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyPolygon
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import kotlin.math.min

/**
 * Gboard-styled Japanese 12-key Flick keyboard driven declaratively by `KeyboardLayoutSpec` JSON
 * and Rust `DistortionProfile` (Power-Voronoi hit test + per-key warped flick sector boundaries).
 *
 * Key invariants:
 * - Bottom-left `🌐` sits at locked rect `(0.00..0.20, 0.75..1.00)` identically to `QwertyGlideView`.
 * - `☆123` is full 1-cell width (20%): tap opens Symbols, long-press opens Emoji.
 * - Empty flick slots freely display & trigger user-assigned custom actions.
 */
class Flick12KeyView(context: Context) : View(context) {
    var onKeyAction: ((KeyAction) -> Unit)? = null
    var onLongPressAction: ((KeyAction) -> Unit)? = null
    var onDistortionUpdated: (() -> Unit)? = null

    private var layoutSpec: KeyboardLayoutSpec? = null
    private var warpedPolygons: List<KeyPolygon> = emptyList()
    var showWarpedOverlay: Boolean = false
        set(value) {
            field = value
            invalidate()
        }

    private var activeKey: KeySpec? = null
    private var activeDir: FlickDirection = FlickDirection.CENTER
    private var downNormX = 0f
    private var downNormY = 0f
    private var longPressFired = false
    private var strokesSinceSave = 0

    private val handler = Handler(Looper.getMainLooper())
    private val longPressRunnable = Runnable {
        val k = activeKey ?: return@Runnable
        val lp = k.longPress ?: return@Runnable
        if (activeDir == FlickDirection.CENTER) {
            longPressFired = true
            onLongPressAction?.invoke(lp)
            if (lp.type == "backspace") {
                handler.postDelayed(repeatBackspaceRunnable, 60L)
            }
            invalidate()
        }
    }
    private val repeatBackspaceRunnable = object : Runnable {
        override fun run() {
            val k = activeKey
            if (k != null && k.tap.type == "backspace") {
                onKeyAction?.invoke(KeyAction("backspace"))
                handler.postDelayed(this, 60L)
            }
        }
    }

    private val density = resources.displayMetrics.density
    private val gap = 3.5f * density
    private val corner = 8f * density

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
    private val warpStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.3f * density
        color = ContextCompat.getColor(context, R.color.th_divider)
        alpha = 110
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textAlign = Paint.Align.CENTER
        textSize = 21f * density
    }
    private val accentLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_fg)
        textAlign = Paint.Align.CENTER
        textSize = 18f * density
        typeface = Typeface.DEFAULT_BOLD
    }
    private val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textAlign = Paint.Align.CENTER
        textSize = 9.5f * density
    }
    private val popupPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_popup_bg)
        setShadowLayer(6f * density, 0f, 2f * density, 0x44000000)
    }
    private val popupHighlightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_bg)
    }
    private val popupTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textAlign = Paint.Align.CENTER
        textSize = 19f * density
    }

    init {
        setLayerType(LAYER_TYPE_SOFTWARE, null)
    }

    fun setLayout(spec: KeyboardLayoutSpec, polygons: List<KeyPolygon> = emptyList()) {
        layoutSpec = spec
        warpedPolygons = polygons
        invalidate()
    }

    fun updatePolygons(polygons: List<KeyPolygon>) {
        warpedPolygons = polygons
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
            val isPressed = activeKey?.id == k.id
            val paint = when {
                isPressed -> pressedPaint
                k.role == KeyRole.PRIMARY_ACTION -> accentBgPaint
                k.role == KeyRole.CHARACTER -> keyBgPaint
                else -> fnBgPaint
            }
            val keyCorner = if (k.role == KeyRole.GLOBE) min(corner * 1.4f, r.height() * 0.35f) else corner
            canvas.drawRoundRect(r, keyCorner, keyCorner, paint)

            val cx = r.centerX()
            val cy = r.centerY()
            val tp = if (k.role == KeyRole.PRIMARY_ACTION) accentLabelPaint else labelPaint
            tp.textSize = when (k.role) {
                KeyRole.GLOBE -> 20f * density
                KeyRole.SYMBOLS -> 14f * density
                KeyRole.FUNCTION -> 14f * density
                KeyRole.PRIMARY_ACTION -> 16f * density
                else -> 21f * density
            }
            val fm = tp.fontMetrics
            val yOffset = if (!k.subLabel.isNullOrEmpty()) -5f * density else 0f
            canvas.drawText(k.label, cx, cy - (fm.ascent + fm.descent) * 0.5f + yOffset, tp)

            if (!k.subLabel.isNullOrEmpty()) {
                val sfm = subPaint.fontMetrics
                canvas.drawText(
                    k.subLabel,
                    cx,
                    r.bottom - 6f * density - sfm.descent,
                    subPaint
                )
            }
        }

        // Optional visual Power-Voronoi warped cell boundaries.
        if (showWarpedOverlay && warpedPolygons.isNotEmpty()) {
            val path = Path()
            for (poly in warpedPolygons) {
                if (poly.points.size < 3) continue
                path.reset()
                path.moveTo(poly.points[0].first * w, poly.points[0].second * h)
                for (i in 1 until poly.points.size) {
                    path.lineTo(poly.points[i].first * w, poly.points[i].second * h)
                }
                path.close()
                canvas.drawPath(path, warpStrokePaint)
            }
        }

        // Draw 5-way Gboard flick flower popup around active key (including user-assigned custom empty slots).
        val ak = activeKey
        val fm = ak?.flick
        if (ak != null && fm != null && !longPressFired) {
            drawFlickPetalPopup(canvas, ak, fm, w, h)
        }
    }

    private fun drawFlickPetalPopup(
        canvas: Canvas,
        k: KeySpec,
        fm: icu.ejapon.torahime.model.FlickMap,
        w: Float,
        h: Float
    ) {
        val petalW = min(k.rect.w * w * 0.88f, 54f * density)
        val petalH = min(k.rect.h * h * 0.88f, 48f * density)
        val cx = k.rect.cx * w
        val cy = k.rect.cy * h
        val dist = petalH * 0.96f

        fun drawPetal(dir: FlickDirection, px: Float, py: Float) {
            val lbl = fm.labelFor(dir) ?: return
            val pr = RectF(px - petalW * 0.5f, py - petalH * 0.5f, px + petalW * 0.5f, py + petalH * 0.5f)
            val p = if (activeDir == dir) popupHighlightPaint else popupPaint
            canvas.drawRoundRect(pr, 9f * density, 9f * density, p)
            val tfm = popupTextPaint.fontMetrics
            canvas.drawText(lbl.take(3), px, py - (tfm.ascent + tfm.descent) * 0.5f, popupTextPaint)
        }

        drawPetal(FlickDirection.CENTER, cx, cy)
        drawPetal(FlickDirection.UP, cx, cy - dist)
        drawPetal(FlickDirection.DOWN, cx, cy + dist)
        drawPetal(FlickDirection.LEFT, cx - petalW * 1.02f, cy)
        drawPetal(FlickDirection.RIGHT, cx + petalW * 1.02f, cy)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val spec = layoutSpec ?: return false
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val nx = (event.x / w).coerceIn(0f, 0.9999f)
        val ny = (event.y / h).coerceIn(0f, 0.9999f)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                longPressFired = false
                downNormX = nx
                downNormY = ny
                activeDir = FlickDirection.CENTER

                val resolvedId = if (ToraHimeNative.ensureLoaded()) {
                    ToraHimeNative.resolve12KeyTouch(nx, ny)
                } else ""
                val key = spec.findKey(resolvedId)
                    ?: spec.keys.firstOrNull { it.rect.contains(nx, ny) }
                activeKey = key

                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                if (key?.longPress != null) {
                    handler.postDelayed(longPressRunnable, 380L)
                } else if (key?.tap?.type == "backspace") {
                    handler.postDelayed(repeatBackspaceRunnable, 400L)
                }
                invalidate()
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                val key = activeKey ?: return true
                val dx = nx - downNormX
                val dy = ny - downNormY
                val nextDir = if (ToraHimeNative.ensureLoaded()) {
                    FlickDirection.fromCode(ToraHimeNative.resolve12KeyFlickDir(key.id, dx, dy))
                } else {
                    FlickDirection.CENTER
                }
                if (nextDir != activeDir) {
                    activeDir = nextDir
                    if (nextDir != FlickDirection.CENTER) {
                        handler.removeCallbacks(longPressRunnable)
                    }
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                val key = activeKey
                val dx = nx - downNormX
                val dy = ny - downNormY
                if (event.actionMasked == MotionEvent.ACTION_UP && key != null && !longPressFired) {
                    val act = if (ToraHimeNative.ensureLoaded()) {
                        val json = ToraHimeNative.handle12KeyAction(key.id, downNormX, downNormY, dx, dy)
                        icu.ejapon.torahime.model.ConversionStateParser.parseKeyAction(json)
                    } else {
                        key.flick?.get(activeDir) ?: key.tap
                    }
                    if (act != null && act.type != "none") {
                        onKeyAction?.invoke(act)
                    }
                    strokesSinceSave++
                    if (strokesSinceSave >= 20) {
                        strokesSinceSave = 0
                        onDistortionUpdated?.invoke()
                    }
                }
                activeKey = null
                activeDir = FlickDirection.CENTER
                longPressFired = false
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
