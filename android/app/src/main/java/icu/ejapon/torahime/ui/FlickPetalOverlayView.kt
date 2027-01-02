package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.view.View
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.FlickDirection
import icu.ejapon.torahime.model.FlickMap
import kotlin.math.min

/**
 * Full-IME non-touchable overlay that renders the 5-way Gboard flick flower popup
 * above sibling views (including `LiveConversionBarView`), preventing top-row UP petal clipping.
 */
class FlickPetalOverlayView(context: Context) : View(context) {

    data class PetalSpec(
        val anchorScreenX: Float,
        val anchorScreenY: Float,
        val keyWidthPx: Float,
        val keyHeightPx: Float,
        val flickMap: FlickMap,
        val activeDir: FlickDirection,
        val rotationDeg: Float
    )

    private var spec: PetalSpec? = null
    private val density = resources.displayMetrics.density
    private val reusableRect = RectF()
    private val myLoc = IntArray(2)

    private val popupShadowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x2A000000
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

    init {
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
    }

    fun show(next: PetalSpec) {
        spec = next
        invalidate()
    }

    fun clear() {
        if (spec != null) {
            spec = null
            invalidate()
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = getDefaultSize(suggestedMinimumWidth, widthMeasureSpec)
        val heightMode = MeasureSpec.getMode(heightMeasureSpec)
        val heightSize = MeasureSpec.getSize(heightMeasureSpec)
        val height = when (heightMode) {
            MeasureSpec.EXACTLY -> heightSize
            MeasureSpec.AT_MOST -> min(suggestedMinimumHeight, heightSize)
            else -> suggestedMinimumHeight
        }
        setMeasuredDimension(width, height)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val s = spec ?: return
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        getLocationOnScreen(myLoc)
        var cx = s.anchorScreenX - myLoc[0]
        var cy = s.anchorScreenY - myLoc[1]
        val fm = s.flickMap

        val petalW = min(s.keyWidthPx * 0.88f, 54f * density)
        val petalH = min(s.keyHeightPx * 0.88f, 48f * density)
        val dist = petalH * 0.96f
        val rad = 9f * density
        val shOff = 2.5f * density
        val edgePad = 3f * density

        // Clamp horizontally AND vertically so top-row UP petals and side-column petals stay fully visible.
        var minPetalX = cx - petalW * 0.5f
        var maxPetalX = cx + petalW * 0.5f
        if (fm.left != null) minPetalX = minOf(minPetalX, cx - petalW * 1.02f - petalW * 0.5f)
        if (fm.right != null) maxPetalX = maxOf(maxPetalX, cx + petalW * 1.02f + petalW * 0.5f)
        if (minPetalX < edgePad) {
            cx += (edgePad - minPetalX)
        } else if (maxPetalX > w - edgePad) {
            cx -= (maxPetalX - (w - edgePad))
        }

        var minPetalY = cy - petalH * 0.5f
        var maxPetalY = cy + petalH * 0.5f
        if (fm.up != null) minPetalY = minOf(minPetalY, cy - dist - petalH * 0.5f)
        if (fm.down != null) maxPetalY = maxOf(maxPetalY, cy + dist + petalH * 0.5f)
        if (minPetalY < edgePad) {
            cy += (edgePad - minPetalY)
        } else if (maxPetalY > h - edgePad) {
            cy -= (maxPetalY - (h - edgePad))
        }

        if (s.rotationDeg != 0f) {
            canvas.save()
            canvas.rotate(s.rotationDeg, cx, cy)
        }

        fun drawPetal(dir: FlickDirection, px: Float, py: Float) {
            val lbl = fm.labelFor(dir) ?: return
            reusableRect.set(
                px - petalW * 0.5f,
                py - petalH * 0.5f + shOff,
                px + petalW * 0.5f,
                py + petalH * 0.5f + shOff
            )
            canvas.drawRoundRect(reusableRect, rad, rad, popupShadowPaint)
            reusableRect.set(
                px - petalW * 0.5f,
                py - petalH * 0.5f,
                px + petalW * 0.5f,
                py + petalH * 0.5f
            )
            val p = if (s.activeDir == dir) popupHighlightPaint else popupPaint
            canvas.drawRoundRect(reusableRect, rad, rad, p)
            val tfm = popupTextPaint.fontMetrics
            canvas.drawText(lbl.take(3), px, py - (tfm.ascent + tfm.descent) * 0.5f, popupTextPaint)
        }

        drawPetal(FlickDirection.CENTER, cx, cy)
        drawPetal(FlickDirection.UP, cx, cy - dist)
        drawPetal(FlickDirection.DOWN, cx, cy + dist)
        drawPetal(FlickDirection.LEFT, cx - petalW * 1.02f, cy)
        drawPetal(FlickDirection.RIGHT, cx + petalW * 1.02f, cy)

        if (s.rotationDeg != 0f) {
            canvas.restore()
        }
    }
}
