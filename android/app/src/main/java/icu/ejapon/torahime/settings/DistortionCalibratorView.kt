package icu.ejapon.torahime.settings

import android.content.Context
import android.graphics.Canvas
import android.graphics.CornerPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.KeyPolygon
import icu.ejapon.torahime.model.KeyRole
import icu.ejapon.torahime.model.KeySpec
import icu.ejapon.torahime.model.KeyboardLayoutSpec
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

data class KeyDistortionData(
    var centerOffsetX: Float = 0f,
    var centerOffsetY: Float = 0f,
    var scaleX: Float = 1f,
    var scaleY: Float = 1f,
    var rotationRad: Float = 0f,
    var voronoiWeight: Float = 0f,
    // Screen coords (+x right, +y down): [right_to_down, down_to_left, left_to_up, up_to_right]
    var flickBoundaries: FloatArray = floatArrayOf(
        (PI * 0.25).toFloat(),
        (PI * 0.75).toFloat(),
        (-PI * 0.75).toFloat(),
        (-PI * 0.25).toFloat()
    ),
    var deadzoneRadius: Float = 0.045f
)

/**
 * Interactive 12-key warped-shape & flick-direction distortion preview/fine-tuner.
 * - Renders convex-hull outer key borders inset slightly toward each cell centroid, plus tilted labels
 *   matching the live keyboard (`Flick12KeyView`).
 * - Tap a key to select it; drag inside the key body to shift center offset; drag orange handles to twist rays.
 */
class DistortionCalibratorView(context: Context) : View(context) {
    var onSelectionChanged: ((keyId: String, dist: KeyDistortionData) -> Unit)? = null
    var onDistortionChanged: ((distortionJson: String) -> Unit)? = null
    var interactiveEditEnabled: Boolean = true

    private var layoutSpec: KeyboardLayoutSpec? = null
    private var polygons: List<KeyPolygon> = emptyList()
    private val polygonById = HashMap<String, KeyPolygon>()
    private var adaptiveEnabled: Boolean = true
    private var learningRate: Float = 0.08f
    private val perKey = LinkedHashMap<String, KeyDistortionData>()
    private var adaptiveDeltaJson: JSONObject? = null

    private var selectedKeyId: String = "ka"
    private var dragMode: DragMode = DragMode.NONE
    private var activeRayIdx: Int = -1

    private enum class DragMode { NONE, CENTER, RAY }

    private val density = resources.displayMetrics.density
    private val insetPx = 2.5f * density
    private val cornerEffect = CornerPathEffect(7f * density)
    private val reusablePath = Path()
    private val reusableRect = RectF()

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_bg)
    }
    private val cellFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_bg)
        pathEffect = cornerEffect
    }
    private val fnFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fn_bg)
        pathEffect = cornerEffect
    }
    private val selectedFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_bg)
        pathEffect = cornerEffect
    }
    private val cellStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * density
        color = ContextCompat.getColor(context, R.color.th_divider)
        alpha = 155
        pathEffect = cornerEffect
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textAlign = Paint.Align.CENTER
        textSize = 15f * density
    }
    private val subtleRayPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.0f * density
        color = 0xFFE65100.toInt()
        alpha = 70
    }
    private val rayPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * density
        color = 0xFFE65100.toInt()
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFE65100.toInt()
    }
    private val deadzonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = 0xFF0B57D0.toInt()
    }

    fun bind(layout: KeyboardLayoutSpec, distJson: String, warpedPolygons: List<KeyPolygon>) {
        layoutSpec = layout
        setPolygonsInternal(warpedPolygons)
        loadDistortionJson(distJson)
        if (layout.findKey(selectedKeyId) == null) {
            selectedKeyId = layout.keys.firstOrNull { it.role == KeyRole.CHARACTER }?.id
                ?: layout.keys.firstOrNull()?.id
                ?: ""
        }
        invalidate()
        getDistortion(selectedKeyId).let { onSelectionChanged?.invoke(selectedKeyId, it) }
    }

    fun updatePolygons(warpedPolygons: List<KeyPolygon>) {
        setPolygonsInternal(warpedPolygons)
        invalidate()
    }

    private fun setPolygonsInternal(warpedPolygons: List<KeyPolygon>) {
        polygons = warpedPolygons
        polygonById.clear()
        for (p in warpedPolygons) polygonById[p.keyId] = p
    }

    fun setAdaptive(enabled: Boolean) {
        adaptiveEnabled = enabled
        emitJson()
    }

    fun getAdaptive(): Boolean = adaptiveEnabled

    fun getSelectedKeyId(): String = selectedKeyId

    fun getSelectedDistortion(): KeyDistortionData = getDistortion(selectedKeyId)

    fun resetSelectedKey() {
        if (perKey.remove(selectedKeyId) != null) {
            emitJson()
            invalidate()
        }
    }

    fun updateSelectedDistortion(mutator: (KeyDistortionData) -> Unit) {
        val d = getOrCreate(selectedKeyId)
        mutator(d)
        d.centerOffsetX = d.centerOffsetX.coerceIn(-0.08f, 0.08f)
        d.centerOffsetY = d.centerOffsetY.coerceIn(-0.08f, 0.08f)
        d.scaleX = d.scaleX.coerceIn(0.6f, 1.6f)
        d.scaleY = d.scaleY.coerceIn(0.6f, 1.6f)
        d.rotationRad = d.rotationRad.coerceIn(-0.6f, 0.6f)
        d.voronoiWeight = d.voronoiWeight.coerceIn(-0.02f, 0.02f)
        d.deadzoneRadius = d.deadzoneRadius.coerceIn(0.015f, 0.12f)
        emitJson()
        invalidate()
    }

    fun loadDistortionJson(jsonStr: String) {
        perKey.clear()
        adaptiveDeltaJson = null
        val obj = runCatching { JSONObject(jsonStr) }.getOrNull() ?: return
        adaptiveEnabled = obj.optBoolean("adaptive_enabled", true)
        learningRate = obj.optDouble("learning_rate", 0.08).toFloat()
        adaptiveDeltaJson = obj.optJSONObject("adaptive_delta")?.let { JSONObject(it.toString()) }
        val pk = obj.optJSONObject("per_key") ?: return
        val keys = pk.keys()
        while (keys.hasNext()) {
            val id = keys.next()
            val ko = pk.optJSONObject(id) ?: continue
            val co = ko.optJSONArray("center_offset")
            val sc = ko.optJSONArray("scale")
            val fb = ko.optJSONArray("flick_boundaries")
            val data = KeyDistortionData(
                centerOffsetX = co?.optDouble(0, 0.0)?.toFloat() ?: 0f,
                centerOffsetY = co?.optDouble(1, 0.0)?.toFloat() ?: 0f,
                scaleX = sc?.optDouble(0, 1.0)?.toFloat() ?: 1f,
                scaleY = sc?.optDouble(1, 1.0)?.toFloat() ?: 1f,
                rotationRad = ko.optDouble("rotation_rad", 0.0).toFloat(),
                voronoiWeight = ko.optDouble("voronoi_weight", 0.0).toFloat(),
                flickBoundaries = if (fb != null && fb.length() == 4) {
                    FloatArray(4) { i -> fb.optDouble(i, 0.0).toFloat() }
                } else KeyDistortionData().flickBoundaries,
                deadzoneRadius = ko.optDouble("deadzone_radius", 0.045).toFloat()
            )
            perKey[id] = data
        }
    }

    fun toDistortionJson(): String {
        val pk = JSONObject()
        for ((id, d) in perKey) {
            pk.put(
                id,
                JSONObject().apply {
                    put("center_offset", JSONArray().put(d.centerOffsetX.toDouble()).put(d.centerOffsetY.toDouble()))
                    put("scale", JSONArray().put(d.scaleX.toDouble()).put(d.scaleY.toDouble()))
                    put("rotation_rad", d.rotationRad.toDouble())
                    put("voronoi_weight", d.voronoiWeight.toDouble())
                    put(
                        "flick_boundaries",
                        JSONArray().apply {
                            d.flickBoundaries.forEach { put(it.toDouble()) }
                        }
                    )
                    put("deadzone_radius", d.deadzoneRadius.toDouble())
                }
            )
        }
        return JSONObject().apply {
            put("layout_id", layoutSpec?.id ?: "default_12key")
            put("adaptive_enabled", adaptiveEnabled)
            put("learning_rate", learningRate.toDouble())
            put("per_key", pk)
            adaptiveDeltaJson?.let { put("adaptive_delta", JSONObject(it.toString())) }
        }.toString(2)
    }

    private fun getDistortion(id: String): KeyDistortionData = perKey[id] ?: KeyDistortionData()

    private fun getOrCreate(id: String): KeyDistortionData =
        perKey.getOrPut(id) { KeyDistortionData() }

    private fun emitJson() {
        onDistortionChanged?.invoke(toDistortionJson())
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        canvas.drawRoundRect(0f, 0f, w, h, 10f * density, 10f * density, bgPaint)
        val spec = layoutSpec ?: return

        val fm = labelPaint.fontMetrics
        for (k in spec.keys) {
            val isSel = interactiveEditEnabled && k.id == selectedKeyId
            val poly = polygonById[k.id]?.takeIf { it.vertices.size >= 3 }
            val fillPaint = when {
                isSel -> selectedFillPaint
                k.role == KeyRole.CHARACTER -> cellFillPaint
                else -> fnFillPaint
            }

            val cx: Float
            val cy: Float
            val d = getDistortion(k.id)
            if (poly != null) {
                val pcx = poly.centroid.first * w
                val pcy = poly.centroid.second * h
                reusablePath.reset()
                for (i in poly.vertices.indices) {
                    val vx = poly.vertices[i].first * w
                    val vy = poly.vertices[i].second * h
                    val dx = vx - pcx
                    val dy = vy - pcy
                    val dist = hypot(dx, dy).coerceAtLeast(1f)
                    val shrink = (insetPx / dist).coerceAtMost(0.32f)
                    val ix = vx - dx * shrink
                    val iy = vy - dy * shrink
                    if (i == 0) reusablePath.moveTo(ix, iy) else reusablePath.lineTo(ix, iy)
                }
                reusablePath.close()
                canvas.drawPath(reusablePath, fillPaint)
                canvas.drawPath(reusablePath, cellStrokePaint)
                cx = pcx
                cy = pcy
            } else {
                reusableRect.set(
                    k.rect.x * w + insetPx,
                    k.rect.y * h + insetPx,
                    (k.rect.x + k.rect.w) * w - insetPx,
                    (k.rect.y + k.rect.h) * h - insetPx
                )
                canvas.drawRoundRect(reusableRect, 6f * density, 6f * density, fillPaint)
                canvas.drawRoundRect(reusableRect, 6f * density, 6f * density, cellStrokePaint)
                cx = reusableRect.centerX()
                cy = reusableRect.centerY()
            }

            // Faint flick boundary preview rays for warped character keys.
            if (!isSel && k.role == KeyRole.CHARACTER && perKey.containsKey(k.id)) {
                val miniLen = minOf(k.rect.w * w, k.rect.h * h) * 0.42f
                for (i in 0 until 4) {
                    val ang = d.flickBoundaries[i] + d.rotationRad
                    canvas.drawLine(cx, cy, cx + cos(ang) * miniLen, cy + sin(ang) * miniLen, subtleRayPaint)
                }
            }

            val rotDeg = if (k.role != KeyRole.GLOBE) {
                Math.toDegrees((poly?.rotationRad ?: d.rotationRad).toDouble()).toFloat()
            } else 0f
            if (rotDeg != 0f) {
                canvas.save()
                canvas.rotate(rotDeg, cx, cy)
            }
            labelPaint.textSize = if (k.label.length >= 3) 10.5f * density else 15f * density
            canvas.drawText(k.label, cx, cy - (fm.ascent + fm.descent) * 0.5f, labelPaint)
            if (rotDeg != 0f) {
                canvas.restore()
            }
        }

        if (!interactiveEditEnabled) return
        val sk = spec.findKey(selectedKeyId) ?: return
        val sd = getDistortion(sk.id)
        val poly = polygonById[sk.id]
        val cx = (poly?.centroid?.first ?: (sk.rect.cx + sd.centerOffsetX)) * w
        val cy = (poly?.centroid?.second ?: (sk.rect.cy + sd.centerOffsetY)) * h
        val rayLen = minOf(w, h) * 0.24f

        canvas.drawCircle(cx, cy, sd.deadzoneRadius * h, deadzonePaint)
        for (i in 0 until 4) {
            val angle = sd.flickBoundaries[i] + sd.rotationRad
            val ex = cx + cos(angle) * rayLen
            val ey = cy + sin(angle) * rayLen
            canvas.drawLine(cx, cy, ex, ey, rayPaint)
            canvas.drawCircle(ex, ey, 7.5f * density, handlePaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!interactiveEditEnabled) return false
        val spec = layoutSpec ?: return false
        val w = width.toFloat().coerceAtLeast(1f)
        val h = height.toFloat().coerceAtLeast(1f)
        val px = event.x
        val py = event.y
        val nx = (px / w).coerceIn(0f, 1f)
        val ny = (py / h).coerceIn(0f, 1f)

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                val sk = spec.findKey(selectedKeyId)
                if (sk != null) {
                    val sd = getDistortion(sk.id)
                    val cx = (sk.rect.cx + sd.centerOffsetX) * w
                    val cy = (sk.rect.cy + sd.centerOffsetY) * h
                    val rayLen = minOf(w, h) * 0.24f
                    for (i in 0 until 4) {
                        val angle = sd.flickBoundaries[i] + sd.rotationRad
                        val ex = cx + cos(angle) * rayLen
                        val ey = cy + sin(angle) * rayLen
                        if (hypot(px - ex, py - ey) <= 20f * density) {
                            dragMode = DragMode.RAY
                            activeRayIdx = i
                            return true
                        }
                    }
                }
                val hit: KeySpec? = spec.keys.firstOrNull { it.rect.contains(nx, ny) }
                if (hit != null) {
                    selectedKeyId = hit.id
                    dragMode = DragMode.CENTER
                    onSelectionChanged?.invoke(selectedKeyId, getDistortion(selectedKeyId))
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                val sk = spec.findKey(selectedKeyId) ?: return true
                when (dragMode) {
                    DragMode.CENTER -> {
                        updateSelectedDistortion { d ->
                            d.centerOffsetX = (nx - sk.rect.cx).coerceIn(-0.08f, 0.08f)
                            d.centerOffsetY = (ny - sk.rect.cy).coerceIn(-0.08f, 0.08f)
                        }
                    }
                    DragMode.RAY -> {
                        if (activeRayIdx in 0..3) {
                            val sd = getOrCreate(selectedKeyId)
                            val cx = (sk.rect.cx + sd.centerOffsetX) * w
                            val cy = (sk.rect.cy + sd.centerOffsetY) * h
                            val angle = atan2(py - cy, px - cx) - sd.rotationRad
                            updateSelectedDistortion { d ->
                                d.flickBoundaries[activeRayIdx] = angle
                            }
                        }
                    }
                    DragMode.NONE -> Unit
                }
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                dragMode = DragMode.NONE
                activeRayIdx = -1
                return true
            }
        }
        return super.onTouchEvent(event)
    }
}
