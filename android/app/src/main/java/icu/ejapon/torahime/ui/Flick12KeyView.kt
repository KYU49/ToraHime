package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.CornerPathEffect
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
import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.FlickMap
import icu.ejapon.torahime.model.KeyAction
import icu.ejapon.torahime.model.KeyPolygon
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import icu.ejapon.torahime.nativebridge.ToraHimeNative
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.min

/**
 * Shared renderer for the locked bottom-left `あa` key across 12-key JP, 12-key EN, and QWERTY.
 * @param mode 0 = JP emphasized (`あ`), 1 = EN emphasized (`a`), 2 = balanced seamless JP/EN.
 */
internal fun Canvas.drawAaToggleLabel(
    cx: Float,
    cy: Float,
    density: Float,
    mode: Int,
    activePaint: Paint,
    mutedPaint: Paint
) {
    val activeSize = 19f * density
    val mutedSize = 13f * density
    val balancedSize = 15.5f * density

    val jaPaint = if (mode == 1) mutedPaint else activePaint
    val enPaint = if (mode == 0) mutedPaint else activePaint
    jaPaint.textSize = when (mode) {
        0 -> activeSize
        1 -> mutedSize
        else -> balancedSize
    }
    enPaint.textSize = when (mode) {
        1 -> activeSize
        0 -> mutedSize
        else -> balancedSize
    }
    jaPaint.typeface = if (mode == 0 || mode == 2) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
    enPaint.typeface = if (mode == 1 || mode == 2) Typeface.DEFAULT_BOLD else Typeface.DEFAULT

    val jaW = jaPaint.measureText("あ")
    val enW = enPaint.measureText("a")
    val sep = 1.5f * density
    val startX = cx - (jaW + sep + enW) * 0.5f

    val jaFm = jaPaint.fontMetrics
    val enFm = enPaint.fontMetrics
    val jaBase = cy - (jaFm.ascent + jaFm.descent) * 0.5f
    val enBase = cy - (enFm.ascent + enFm.descent) * 0.5f

    val prevJaAlign = jaPaint.textAlign
    val prevEnAlign = enPaint.textAlign
    jaPaint.textAlign = Paint.Align.LEFT
    enPaint.textAlign = Paint.Align.LEFT
    drawText("あ", startX, jaBase, jaPaint)
    drawText("a", startX + jaW + sep, enBase, enPaint)
    jaPaint.textAlign = prevJaAlign
    enPaint.textAlign = prevEnAlign
}

/**
 * Hardware-accelerated Gboard-styled Japanese/English 12-key Flick keyboard driven declaratively
 * by `KeyboardLayoutSpec` JSON and Rust `DistortionProfile`.
 *
 * Key invariants:
 * - Bottom-left `あa` sits at locked rect `(0.00..0.20, 0.75..1.00)` identically to `QwertyGlideView`.
 * - Tap `あa` toggles JP ↔ EN; long-press `あa` switches to QWERTY.
 * - `☆123` is full 1-cell width (20%): tap opens the Symbol palette on the last opened tab (no long-press).
 * - All 20 keys deform smoothly with the calibrated Power-Voronoi convex hull (only `globe` label
 *   remains anchored/unrotated) and the unpressed board is cached in an offscreen `Bitmap`.
 */
class Flick12KeyView(context: Context) : View(context) {
    var onKeyAction: ((KeyAction) -> Unit)? = null
    var onLongPressAction: ((KeyAction) -> Unit)? = null
    var onDistortionUpdated: (() -> Unit)? = null
    var onRawStroke: ((keyId: String, tx: Float, ty: Float, dx: Float, dy: Float) -> Unit)? = null
    var onDeleteSweepStart: ((DeleteSweepDirection) -> Unit)? = null
    var onDeleteSweepMove: ((deltaPx: Float) -> Unit)? = null
    var onDeleteSweepEnd: ((cancelled: Boolean) -> Unit)? = null

    var captureOnlyForCalibration: Boolean = false
    var petalOverlay: FlickPetalOverlayView? = null
    var isEnglishMode: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                baseDirty = true
                invalidate()
            }
        }
    var showWarpedOverlay: Boolean = true
        set(value) {
            if (field != value) {
                field = value
                baseDirty = true
                invalidate()
            }
        }

    private var layoutSpec: KeyboardLayoutSpec? = null
    private var warpedPolygons: List<KeyPolygon> = emptyList()
    private val polygonById = HashMap<String, KeyPolygon>()
    private val polygonByOrder = ArrayList<KeyPolygon>()
    private var hasActiveDistortion: Boolean = false
    private val viewLoc = IntArray(2)

    private var cachedBaseBitmap: Bitmap? = null
    private var baseDirty: Boolean = true

    private var activeKey: KeySpec? = null
    private var activeKeyIdx: Int = -1
    private var activeDir: FlickDirection = FlickDirection.CENTER
    private var downNormX = 0f
    private var downNormY = 0f
    private var downPxX = 0f
    private var downPxY = 0f
    private var lastTouchX = 0f
    private var longPressFired = false
    private var isRepeatingBackspace = false
    private var isRepeatingCursor = false
    private var deleteSweepDir: DeleteSweepDirection? = null
    private var deleteSweepOriginX = 0f
    private var deleteSweepOriginY = 0f
    private var strokesSinceSave = 0

    private fun isArrowKey(k: KeySpec?): Boolean =
        k?.tap?.type == "cursor_left" || k?.tap?.type == "cursor_right"

    private val handler = Handler(Looper.getMainLooper())
    private val longPressRunnable = Runnable {
        if (captureOnlyForCalibration) return@Runnable
        val k = activeKey ?: return@Runnable
        val lp = k.longPress ?: return@Runnable
        if (activeDir == FlickDirection.CENTER || k.flick == null) {
            longPressFired = true
            performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            petalOverlay?.clear()
            onLongPressAction?.invoke(lp)
            invalidate()
        }
    }
    private val repeatBackspaceRunnable = object : Runnable {
        override fun run() {
            if (captureOnlyForCalibration) return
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
    private val repeatCursorRunnable = object : Runnable {
        override fun run() {
            if (captureOnlyForCalibration) return
            val k = activeKey ?: return
            if (isArrowKey(k)) {
                if (!isRepeatingCursor) {
                    isRepeatingCursor = true
                    longPressFired = true
                    performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                }
                val act = k.flick?.get(activeDir) ?: k.tap
                if (act.type != "none") {
                    onKeyAction?.invoke(act)
                }
                handler.postDelayed(this, 65L)
            }
        }
    }

    private val density = resources.displayMetrics.density
    private val gap = 3.5f * density
    private val corner = 8f * density
    private val insetPx = 2.5f * density
    private val reusableRect = RectF()
    private val reusablePath = Path()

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
        strokeWidth = 1.25f * density
        color = ContextCompat.getColor(context, R.color.th_divider)
        alpha = 115
        pathEffect = CornerPathEffect(8f * density)
    }
    private val warpedFillCornerEffect = CornerPathEffect(8f * density)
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
    private val mutedAaPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textAlign = Paint.Align.CENTER
        textSize = 13f * density
    }
    private val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textAlign = Paint.Align.CENTER
        textSize = 9.5f * density
    }
    private val popupShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x26000000
    }
    private val popupPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_popup_bg)
    }
    private val popupHighlightPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_bg)
    }
    private val popupTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textAlign = Paint.Align.CENTER
        textSize = 19f * density
    }

    fun setLayout(spec: KeyboardLayoutSpec, polygons: List<KeyPolygon> = warpedPolygons) {
        layoutSpec = spec
        setPolygonsInternal(polygons)
        baseDirty = true
        invalidate()
    }

    fun updatePolygons(polygons: List<KeyPolygon>) {
        setPolygonsInternal(polygons)
        baseDirty = true
        invalidate()
    }

    private fun setPolygonsInternal(polygons: List<KeyPolygon>) {
        warpedPolygons = polygons
        polygonById.clear()
        polygonByOrder.clear()
        var active = false
        for (p in polygons) {
            polygonById[p.keyId] = p
            polygonByOrder.add(p)
            if (p.vertices.size >= 3 && (kotlin.math.abs(p.rotationRad) > 0.01f || p.vertices.size != 4)) {
                active = true
            }
        }
        if (!active) {
            val spec = layoutSpec
            if (spec != null) {
                for (i in spec.keys.indices) {
                    val k = spec.keys[i]
                    val p = polygonById[k.id] ?: polygonByOrder.getOrNull(i) ?: continue
                    if (p.vertices.size >= 3 && hypot(p.centroid.first - k.rect.cx, p.centroid.second - k.rect.cy) > 0.004f) {
                        active = true
                        break
                    }
                }
            }
        }
        hasActiveDistortion = active
    }

    private fun warpedPolygonFor(idx: Int, k: KeySpec): KeyPolygon? {
        if (!showWarpedOverlay) return null
        val p = polygonById[k.id] ?: polygonByOrder.getOrNull(idx) ?: return null
        return p.takeIf {
            it.vertices.size >= 3 && (
                kotlin.math.abs(it.rotationRad) > 0.01f ||
                    hypot(it.centroid.first - k.rect.cx, it.centroid.second - k.rect.cy) > 0.004f ||
                    it.vertices.size != 4
                )
        }
    }

    private fun recycleBaseBitmap() {
        cachedBaseBitmap?.recycle()
        cachedBaseBitmap = null
        baseDirty = true
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w != oldw || h != oldh) {
            recycleBaseBitmap()
        }
    }

    override fun onDetachedFromWindow() {
        handler.removeCallbacks(longPressRunnable)
        handler.removeCallbacks(repeatBackspaceRunnable)
        handler.removeCallbacks(repeatCursorRunnable)
        petalOverlay?.clear()
        recycleBaseBitmap()
        super.onDetachedFromWindow()
    }

    private fun ensureBaseBitmap(spec: KeyboardLayoutSpec, wi: Int, hi: Int): Bitmap? {
        if (wi <= 0 || hi <= 0) return null
        val existing = cachedBaseBitmap
        if (existing != null && !existing.isRecycled && !baseDirty && existing.width == wi && existing.height == hi) {
            return existing
        }
        existing?.recycle()
        val bmp = runCatching { Bitmap.createBitmap(wi, hi, Bitmap.Config.ARGB_8888) }.getOrNull() ?: return null
        val bc = Canvas(bmp)
        bc.drawColor(bgColor)
        val wf = wi.toFloat()
        val hf = hi.toFloat()
        for (idx in spec.keys.indices) {
            drawSingleKey(bc, idx, spec.keys[idx], isPressed = false, wf, hf)
        }
        cachedBaseBitmap = bmp
        baseDirty = false
        return bmp
    }

    private fun drawSingleKey(
        canvas: Canvas,
        idx: Int,
        k: KeySpec,
        isPressed: Boolean,
        w: Float,
        h: Float
    ) {
        val fillPaint = when {
            isPressed -> pressedPaint
            k.role == KeyRole.PRIMARY_ACTION -> accentBgPaint
            k.role == KeyRole.CHARACTER -> keyBgPaint
            else -> fnBgPaint
        }

        val poly = warpedPolygonFor(idx, k)
        val cx: Float
        val cy: Float
        val rotDeg: Float
        val cellBottom: Float
        if (poly != null) {
            val pcx = poly.centroid.first * w
            val pcy = poly.centroid.second * h
            reusablePath.reset()
            for (i in poly.vertices.indices) {
                val vx = poly.vertices[i].first * w
                val vy = poly.vertices[i].second * h
                val dx = vx - pcx
                val dy = vy - pcy
                val d = hypot(dx, dy).coerceAtLeast(1f)
                val shrink = (insetPx / d).coerceAtMost(0.32f)
                val ix = vx - dx * shrink
                val iy = vy - dy * shrink
                if (i == 0) reusablePath.moveTo(ix, iy) else reusablePath.lineTo(ix, iy)
            }
            reusablePath.close()

            val prevEffect = fillPaint.pathEffect
            fillPaint.pathEffect = warpedFillCornerEffect
            canvas.drawPath(reusablePath, fillPaint)
            fillPaint.pathEffect = prevEffect
            canvas.drawPath(reusablePath, warpStrokePaint)

            cx = pcx
            cy = pcy
            rotDeg = if (k.role == KeyRole.GLOBE) 0f else Math.toDegrees(poly.rotationRad.toDouble()).toFloat()
            cellBottom = (k.rect.y + k.rect.h) * h - gap
        } else {
            reusableRect.set(
                k.rect.x * w + gap,
                k.rect.y * h + gap,
                (k.rect.x + k.rect.w) * w - gap,
                (k.rect.y + k.rect.h) * h - gap
            )
            val keyCorner = if (k.role == KeyRole.GLOBE) min(corner * 1.4f, reusableRect.height() * 0.35f) else corner
            canvas.drawRoundRect(reusableRect, keyCorner, keyCorner, fillPaint)
            cx = reusableRect.centerX()
            cy = reusableRect.centerY()
            rotDeg = 0f
            cellBottom = reusableRect.bottom
        }

        if (k.role == KeyRole.GLOBE) {
            val mode = if (isEnglishMode) 1 else 0
            canvas.drawAaToggleLabel(cx, cy, density, mode, accentLabelPaint, mutedAaPaint)
            return
        }

        val tp = if (k.role == KeyRole.PRIMARY_ACTION) accentLabelPaint else labelPaint
        tp.textSize = when (k.role) {
            KeyRole.SYMBOLS -> 14f * density
            KeyRole.FUNCTION -> 14f * density
            KeyRole.PRIMARY_ACTION -> 16f * density
            KeyRole.CHARACTER -> if (k.label.length >= 3) 14.5f * density else 21f * density
            else -> 16f * density
        }
        val fm = tp.fontMetrics
        val yOffset = if (!k.subLabel.isNullOrEmpty()) -5f * density else 0f

        if (rotDeg != 0f) {
            canvas.save()
            canvas.rotate(rotDeg, cx, cy)
        }
        canvas.drawText(k.label, cx, cy - (fm.ascent + fm.descent) * 0.5f + yOffset, tp)
        if (!k.subLabel.isNullOrEmpty()) {
            val sfm = subPaint.fontMetrics
            canvas.drawText(
                k.subLabel,
                cx,
                (if (poly != null) cy + k.rect.h * h * 0.36f else cellBottom - 6f * density) - sfm.descent,
                subPaint
            )
        }
        if (k.role == KeyRole.CHARACTER && k.label.length < 3) {
            val leftHint = k.flick?.left?.let { sideHintLabel(it, k) }
            val rightHint = k.flick?.right?.let { sideHintLabel(it, k) }
            if (leftHint != null || rightHint != null) {
                val sfm = subPaint.fontMetrics
                val sideOffsetX = min(k.rect.w * w * 0.34f, 24f * density)
                val sideY = cy - (sfm.ascent + sfm.descent) * 0.5f + yOffset
                if (leftHint != null) {
                    canvas.drawText(leftHint, cx - sideOffsetX, sideY, subPaint)
                }
                if (rightHint != null) {
                    canvas.drawText(rightHint, cx + sideOffsetX, sideY, subPaint)
                }
            }
        }
        if (rotDeg != 0f) {
            canvas.restore()
        }
    }

    private fun sideHintLabel(act: KeyAction, k: KeySpec): String? {
        if (act.type != "text") return null
        val v = act.value?.takeIf { it.isNotEmpty() } ?: return null
        if (v == k.label || v == k.subLabel) return null
        val isSymbolOrBracket = v.any { c ->
            c !in '\u3041'..'\u309F' &&
                c !in '\u30A1'..'\u30FA' &&
                !c.isLetterOrDigit()
        }
        return if (isSymbolOrBracket) v.take(1) else null
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val spec = layoutSpec ?: run {
            canvas.drawColor(bgColor)
            return
        }
        val wi = width
        val hi = height
        val w = wi.toFloat()
        val h = hi.toFloat()

        val bmp = ensureBaseBitmap(spec, wi, hi)
        if (bmp != null) {
            canvas.drawBitmap(bmp, 0f, 0f, null)
        } else {
            canvas.drawColor(bgColor)
            for (idx in spec.keys.indices) {
                drawSingleKey(canvas, idx, spec.keys[idx], isPressed = false, w, h)
            }
        }

        val ak = activeKey
        if (ak != null && activeKeyIdx in spec.keys.indices) {
            drawSingleKey(canvas, activeKeyIdx, ak, isPressed = true, w, h)
        }

        // Draw inline only when no full-IME overlay is attached (e.g. standalone preview).
        if (petalOverlay == null) {
            val fm = ak?.flick
            if (ak != null && fm != null && (!longPressFired || isRepeatingCursor) && !captureOnlyForCalibration && ak.tap.type != "backspace") {
                drawFlickPetalPopup(canvas, activeKeyIdx, ak, fm, w, h)
            }
        }
    }

    private fun updatePetalOverlay() {
        val overlay = petalOverlay ?: return
        val spec = layoutSpec
        val ak = activeKey
        val fm = ak?.flick
        if (spec == null || ak == null || fm == null || activeKeyIdx !in spec.keys.indices ||
            captureOnlyForCalibration || ak.tap.type == "backspace" ||
            (longPressFired && !isRepeatingCursor)
        ) {
            overlay.clear()
            return
        }
        val w = width.toFloat()
        val h = height.toFloat()
        val poly = if (showWarpedOverlay && ak.role != KeyRole.GLOBE) {
            polygonById[ak.id] ?: polygonByOrder.getOrNull(activeKeyIdx)
        } else null
        val localCx = (poly?.centroid?.first ?: ak.rect.cx) * w
        val localCy = (poly?.centroid?.second ?: ak.rect.cy) * h
        val rotDeg = if (poly != null) Math.toDegrees(poly.rotationRad.toDouble()).toFloat() else 0f
        getLocationOnScreen(viewLoc)
        overlay.show(
            FlickPetalOverlayView.PetalSpec(
                anchorScreenX = viewLoc[0] + localCx,
                anchorScreenY = viewLoc[1] + localCy,
                keyWidthPx = ak.rect.w * w,
                keyHeightPx = ak.rect.h * h,
                flickMap = fm,
                activeDir = activeDir,
                rotationDeg = rotDeg
            )
        )
    }

    private fun drawFlickPetalPopup(
        canvas: Canvas,
        idx: Int,
        k: KeySpec,
        fm: FlickMap,
        w: Float,
        h: Float
    ) {
        val petalW = min(k.rect.w * w * 0.88f, 54f * density)
        val petalH = min(k.rect.h * h * 0.88f, 48f * density)
        val poly = if (showWarpedOverlay && k.role != KeyRole.GLOBE) {
            polygonById[k.id] ?: polygonByOrder.getOrNull(idx)
        } else null
        var cx = (poly?.centroid?.first ?: k.rect.cx) * w
        val cy = (poly?.centroid?.second ?: k.rect.cy) * h
        val rotDeg = if (poly != null) Math.toDegrees(poly.rotationRad.toDouble()).toFloat() else 0f
        val dist = petalH * 0.96f
        val rad = 9f * density
        val shOff = 2.5f * density
        val edgePad = 3f * density

        // Clamp horizontally so side-column keys (`left`/`right`) never push flick petals off-screen.
        var minPetalX = cx - petalW * 0.5f
        var maxPetalX = cx + petalW * 0.5f
        if (fm.left != null) minPetalX = minOf(minPetalX, cx - petalW * 1.02f - petalW * 0.5f)
        if (fm.right != null) maxPetalX = maxOf(maxPetalX, cx + petalW * 1.02f + petalW * 0.5f)
        if (minPetalX < edgePad) {
            cx += (edgePad - minPetalX)
        } else if (maxPetalX > w - edgePad) {
            cx -= (maxPetalX - (w - edgePad))
        }

        if (rotDeg != 0f) {
            canvas.save()
            canvas.rotate(rotDeg, cx, cy)
        }

        fun drawPetal(dir: FlickDirection, px: Float, py: Float) {
            val lbl = fm.labelFor(dir) ?: return
            reusableRect.set(px - petalW * 0.5f, py - petalH * 0.5f + shOff, px + petalW * 0.5f, py + petalH * 0.5f + shOff)
            canvas.drawRoundRect(reusableRect, rad, rad, popupShadowPaint)
            reusableRect.set(px - petalW * 0.5f, py - petalH * 0.5f, px + petalW * 0.5f, py + petalH * 0.5f)
            val p = if (activeDir == dir) popupHighlightPaint else popupPaint
            canvas.drawRoundRect(reusableRect, rad, rad, p)
            val tfm = popupTextPaint.fontMetrics
            canvas.drawText(lbl.take(3), px, py - (tfm.ascent + tfm.descent) * 0.5f, popupTextPaint)
        }

        drawPetal(FlickDirection.CENTER, cx, cy)
        drawPetal(FlickDirection.UP, cx, cy - dist)
        drawPetal(FlickDirection.DOWN, cx, cy + dist)
        drawPetal(FlickDirection.LEFT, cx - petalW * 1.02f, cy)
        drawPetal(FlickDirection.RIGHT, cx + petalW * 1.02f, cy)

        if (rotDeg != 0f) {
            canvas.restore()
        }
    }

    private fun resolveLocalFlickDir(dx: Float, dy: Float): FlickDirection {
        if (hypot(dx, dy) < 0.045f) return FlickDirection.CENTER
        val a = atan2(dy, dx)
        return when {
            a >= -PI * 0.25 && a < PI * 0.25 -> FlickDirection.RIGHT
            a >= PI * 0.25 && a < PI * 0.75 -> FlickDirection.DOWN
            a >= -PI * 0.75 && a < -PI * 0.25 -> FlickDirection.UP
            else -> FlickDirection.LEFT
        }
    }

    private fun distortionKeyIdFor(idx: Int, k: KeySpec): String =
        if (isEnglishMode) polygonByOrder.getOrNull(idx)?.keyId ?: k.id else k.id

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val spec = layoutSpec ?: return false
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val nx = (event.x / w).coerceIn(0f, 0.9999f)
        val ny = (event.y / h).coerceIn(0f, 0.9999f)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                longPressFired = false
                isRepeatingBackspace = false
                isRepeatingCursor = false
                deleteSweepDir = null
                downNormX = nx
                downNormY = ny
                downPxX = event.x
                downPxY = event.y
                lastTouchX = event.x
                activeDir = FlickDirection.CENTER

                val useRustResolve = !captureOnlyForCalibration &&
                    (!isEnglishMode || hasActiveDistortion) &&
                    ToraHimeNative.ensureLoaded()
                val key = if (useRustResolve) {
                    val resolvedId = ToraHimeNative.resolve12KeyTouch(nx, ny)
                    spec.findKey(resolvedId)
                        ?: run {
                            val cellIdx = polygonByOrder.indexOfFirst { it.keyId == resolvedId }
                            spec.keys.getOrNull(cellIdx)
                        }
                        ?: spec.keys.firstOrNull { it.rect.contains(nx, ny) }
                } else {
                    spec.keys.firstOrNull { it.rect.contains(nx, ny) }
                }
                activeKey = key
                activeKeyIdx = if (key != null) spec.keys.indexOf(key) else -1

                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                handler.removeCallbacks(repeatCursorRunnable)
                if (!captureOnlyForCalibration) {
                    if (isArrowKey(key)) {
                        handler.postDelayed(repeatCursorRunnable, 380L)
                    } else if (key?.tap?.type == "backspace") {
                        handler.postDelayed(repeatBackspaceRunnable, 380L)
                    } else if (key?.longPress != null) {
                        handler.postDelayed(longPressRunnable, 380L)
                    }
                }
                updatePetalOverlay()
                invalidate()
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                lastTouchX = event.x
                val key = activeKey ?: return true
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
                if (!captureOnlyForCalibration && key.tap.type == "backspace") {
                    val thresh = 16f * density
                    if (DeleteSweepCalculator.isUpwardForwardDeleteGesture(dxPx, dyPx, thresh)) {
                        handler.removeCallbacks(repeatBackspaceRunnable)
                        petalOverlay?.clear()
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
                        petalOverlay?.clear()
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
                if (key.flick == null && key.longPress != null) {
                    activeDir = FlickDirection.CENTER
                    if (hypot(dxPx, dyPx) > 24f * density) {
                        handler.removeCallbacks(longPressRunnable)
                    }
                    return true
                }
                val dx = nx - downNormX
                val dy = ny - downNormY
                val useRustDir = !captureOnlyForCalibration &&
                    (!isEnglishMode || hasActiveDistortion) &&
                    ToraHimeNative.ensureLoaded()
                val nextDir = if (useRustDir) {
                    val distKeyId = distortionKeyIdFor(activeKeyIdx, key)
                    FlickDirection.fromCode(ToraHimeNative.resolve12KeyFlickDir(distKeyId, dx, dy))
                } else {
                    resolveLocalFlickDir(dx, dy)
                }
                if (nextDir != activeDir) {
                    activeDir = nextDir
                    if (isArrowKey(key)) {
                        if (!isRepeatingCursor && nextDir != FlickDirection.CENTER && !captureOnlyForCalibration) {
                            handler.removeCallbacks(repeatCursorRunnable)
                            handler.postDelayed(repeatCursorRunnable, 260L)
                        }
                    } else if (nextDir != FlickDirection.CENTER) {
                        handler.removeCallbacks(longPressRunnable)
                    }
                    updatePetalOverlay()
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                handler.removeCallbacks(longPressRunnable)
                handler.removeCallbacks(repeatBackspaceRunnable)
                handler.removeCallbacks(repeatCursorRunnable)
                isRepeatingBackspace = false
                isRepeatingCursor = false
                petalOverlay?.clear()
                if (deleteSweepDir != null) {
                    deleteSweepDir = null
                    activeKey = null
                    activeKeyIdx = -1
                    activeDir = FlickDirection.CENTER
                    longPressFired = false
                    onDeleteSweepEnd?.invoke(event.actionMasked == MotionEvent.ACTION_CANCEL)
                    invalidate()
                    return true
                }
                val key = activeKey
                val dx = nx - downNormX
                val dy = ny - downNormY
                if (event.actionMasked == MotionEvent.ACTION_UP && key != null && !longPressFired) {
                    if (captureOnlyForCalibration) {
                        onRawStroke?.invoke(key.id, downNormX, downNormY, dx, dy)
                    } else if (!isEnglishMode && ToraHimeNative.ensureLoaded()) {
                        val json = ToraHimeNative.handle12KeyAction(key.id, downNormX, downNormY, dx, dy)
                        val act = ConversionStateParser.parseKeyAction(json)
                        if (act != null && act.type != "none") {
                            onKeyAction?.invoke(act)
                        }
                        strokesSinceSave++
                        if (strokesSinceSave >= 20) {
                            strokesSinceSave = 0
                            onDistortionUpdated?.invoke()
                        }
                    } else {
                        val finalDir = if (hasActiveDistortion && ToraHimeNative.ensureLoaded()) {
                            FlickDirection.fromCode(
                                ToraHimeNative.resolve12KeyFlickDir(distortionKeyIdFor(activeKeyIdx, key), dx, dy)
                            )
                        } else {
                            resolveLocalFlickDir(dx, dy)
                        }
                        val act = key.flick?.get(finalDir) ?: if (finalDir == FlickDirection.CENTER) key.tap else null
                        if (act != null && act.type != "none") {
                            onKeyAction?.invoke(act)
                        }
                    }
                }
                activeKey = null
                activeKeyIdx = -1
                activeDir = FlickDirection.CENTER
                longPressFired = false
                invalidate()
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
