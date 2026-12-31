package icu.ejapon.torahime.settings

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.KeyPolygon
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
 * Interactive 12-key shape & flick-direction distortion calibrator.
 * - Renders live Power-Voronoi warped cell polygons from the Rust engine.
 * - Tap a key to select it; drag inside the key body to shift its effective center (`center_offset`).
 * - Drag any of the 4 circular angle handles on the selected key to twist/skew flick sector boundaries.
 */
class DistortionCalibratorView(context: Context) : View(context) {
    var onSelectionChanged: ((keyId: String, dist: KeyDistortionData) -> Unit)? = null
    var onDistortionChanged: ((distortionJson: String) -> Unit)? = null

    private var layoutSpec: KeyboardLayoutSpec? = null
    private var polygons: List<KeyPolygon> = emptyList()
    private var adaptiveEnabled: Boolean = true
    private var learningRate: Float = 0.08f
    private val perKey = LinkedHashMap<String, KeyDistortionData>()

    private var selectedKeyId: String = "ka"
    private var dragMode: DragMode = DragMode.NONE
    private var activeRayIdx: Int = -1

    private enum class DragMode { NONE, CENTER, RAY }

    private val density = resources.displayMetrics.density
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_bg)
    }
    private val cellFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_bg)
    }
    private val selectedFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_bg)
    }
    private val cellStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = ContextCompat.getColor(context, R.color.th_divider)
        alpha = 180
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textAlign = Paint.Align.CENTER
        textSize = 14f * density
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
        polygons = warpedPolygons
        loadDistortionJson(distJson)
        if (layout.findKey(selectedKeyId) == null) {
            selectedKeyId = layout.keys.firstOrNull()?.id ?: ""
        }
        invalidate()
        getDistortion(selectedKeyId).let { onSelectionChanged?.invoke(selectedKeyId, it) }
    }

    fun updatePolygons(warpedPolygons: List<KeyPolygon>) {
        polygons = warpedPolygons
        invalidate()
    }

    fun setAdaptive(enabled: Boolean) {
        adaptiveEnabled = enabled
        emitJson()
    }

    fun getAdaptive(): Boolean = adaptiveEnabled

    fun getSelectedKeyId(): String = selectedKeyId

    fun getSelectedDistortion(): KeyDistortionData = getDistortion(selectedKeyId)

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
        val obj = runCatching { JSONObject(jsonStr) }.getOrNull() ?: return
        adaptiveEnabled = obj.optBoolean("adaptive_enabled", true)
        learningRate = obj.optDouble("learning_rate", 0.08).toFloat()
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
        canvas.drawRect(0f, 0f, w, h, bgPaint)
        val spec = layoutSpec ?: return

        if (polygons.isNotEmpty()) {
            val path = Path()
            for (poly in polygons) {
                if (poly.points.size < 3) continue
                path.reset()
                path.moveTo(poly.points[0].first * w, poly.points[0].second * h)
                for (i in 1 until poly.points.size) {
                    path.lineTo(poly.points[i].first * w, poly.points[i].second * h)
                }
                path.close()
                canvas.drawPath(path, if (poly.keyId == selectedKeyId) selectedFillPaint else cellFillPaint)
                canvas.drawPath(path, cellStrokePaint)
            }
        } else {
            val rf = RectF()
            for (k in spec.keys) {
                rf.set(k.rect.x * w, k.rect.y * h, (k.rect.x + k.rect.w) * w, (k.rect.y + k.rect.h) * h)
                canvas.drawRect(rf, if (k.id == selectedKeyId) selectedFillPaint else cellFillPaint)
                canvas.drawRect(rf, cellStrokePaint)
            }
        }

        val fm = labelPaint.fontMetrics
        for (k in spec.keys) {
            val d = getDistortion(k.id)
            val cx = (k.rect.cx + d.centerOffsetX) * w
            val cy = (k.rect.cy + d.centerOffsetY) * h
            canvas.drawText(k.label, cx, cy - (fm.ascent + fm.descent) * 0.5f, labelPaint)
        }

        val sk = spec.findKey(selectedKeyId) ?: return
        val sd = getDistortion(sk.id)
        val cx = (sk.rect.cx + sd.centerOffsetX) * w
        val cy = (sk.rect.cy + sd.centerOffsetY) * h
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
                        if (hypot(px - ex, py - ey) <= 18f * density) {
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
