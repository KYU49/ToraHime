package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.TextPaint
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.LiveConversionState
import icu.ejapon.torahime.model.LiveSegment
import kotlin.math.abs

/**
 * Real-time Japanese conversion bar replacing the traditional candidate strip.
 * Renders live converted text with crisp vertical `|` segment dividers:
 * - Tap an existing `|` to merge adjacent segments.
 * - Tap an inter-character gap inside a segment to insert `|` and split.
 * - Tap a segment body to open its alternate candidate popup.
 * - Pinned right-side `確定` button commits immediately; optional English suggestion chip appears on QWERTY.
 */
class LiveConversionBarView(context: Context) : LinearLayout(context) {

    var onToggleBoundary: ((Int) -> Unit)? = null
    var onSegmentTapped: ((segIdx: Int, anchorX: Int, anchorView: View) -> Unit)? = null
    var onCommitClicked: (() -> Unit)? = null
    var onCommitDirect: ((String) -> Unit)? = null
    var onUndoClicked: (() -> Unit)? = null
    var onOpenSettingsClicked: (() -> Unit)? = null

    private val scrollView: HorizontalScrollView
    private val textCanvas: ConversionStripCanvas
    private val englishChip: TextView
    private val commitBtn: TextView
    private val undoBtn: TextView

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setBackgroundColor(ContextCompat.getColor(context, R.color.th_bar_bg))
        val padH = dp(6)
        setPadding(padH, dp(4), padH, dp(4))

        val settingsIcon = TextView(context).apply {
            text = "⚙"
            textSize = 18f
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
            setPadding(dp(8), dp(6), dp(8), dp(6))
            setOnClickListener { onOpenSettingsClicked?.invoke() }
        }
        addView(settingsIcon, LayoutParams(LayoutParams.WRAP_CONTENT, dp(38)))

        englishChip = TextView(context).apply {
            visibility = GONE
            textSize = 13f
            setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
            setBackgroundColor(ContextCompat.getColor(context, R.color.th_key_accent_bg))
            setPadding(dp(10), dp(4), dp(10), dp(4))
            setOnClickListener {
                val word = text?.toString().orEmpty()
                if (word.isNotEmpty()) onCommitDirect?.invoke(word)
            }
        }
        addView(englishChip, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
            marginEnd = dp(6)
        })

        textCanvas = ConversionStripCanvas(context).apply {
            onTapBoundary = { idx -> onToggleBoundary?.invoke(idx) }
            onTapSegment = { segIdx, rawX -> onSegmentTapped?.invoke(segIdx, rawX, this) }
        }
        scrollView = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            addView(textCanvas, FrameLayoutLayoutParams())
        }
        addView(scrollView, LayoutParams(0, dp(42), 1f))

        undoBtn = TextView(context).apply {
            text = context.getString(R.string.undo_button)
            textSize = 12f
            visibility = GONE
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_fg))
            setPadding(dp(8), dp(4), dp(8), dp(4))
            setOnClickListener { onUndoClicked?.invoke() }
        }
        addView(undoBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(36)).apply {
            marginStart = dp(4)
        })

        commitBtn = TextView(context).apply {
            text = context.getString(R.string.commit_button)
            textSize = 13f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_key_accent_bg),
                dp(18).toFloat()
            )
            setPadding(dp(14), dp(6), dp(14), dp(6))
            setOnClickListener { onCommitClicked?.invoke() }
        }
        addView(commitBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(34)).apply {
            marginStart = dp(6)
        })
    }

    fun updateState(state: LiveConversionState, showUndo: Boolean) {
        val en = state.englishSuggestion
        if (!en.isNullOrEmpty()) {
            englishChip.text = en
            englishChip.visibility = VISIBLE
        } else {
            englishChip.visibility = GONE
        }
        undoBtn.visibility = if (showUndo && state.displayText.isEmpty()) VISIBLE else GONE
        commitBtn.alpha = if (state.displayText.isNotEmpty()) 1.0f else 0.45f
        textCanvas.setConversion(state.displayText, state.segments)
        scrollView.post {
            scrollView.fullScroll(View.FOCUS_RIGHT)
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    private fun FrameLayoutLayoutParams() = android.widget.FrameLayout.LayoutParams(
        android.widget.FrameLayout.LayoutParams.WRAP_CONTENT,
        android.widget.FrameLayout.LayoutParams.MATCH_PARENT
    )
}

private class ConversionStripCanvas(context: Context) : View(context) {
    var onTapBoundary: ((Int) -> Unit)? = null
    var onTapSegment: ((segIdx: Int, screenX: Int) -> Unit)? = null

    private var displayText: String = ""
    private var segments: List<LiveSegment> = emptyList()
    private var charEdges: FloatArray = floatArrayOf(0f)

    private val density = resources.displayMetrics.density
    private val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textSize = 20f * resources.displayMetrics.scaledDensity
    }
    private val hintPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textSize = 13f * resources.displayMetrics.scaledDensity
    }
    private val dividerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_divider)
        strokeWidth = 2.2f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val segBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_bg)
    }

    private var downX = 0f
    private var downY = 0f
    private val touchSlop = 10f * density
    private val padH = 12f * density
    private val dividerGap = 10f * density
    private val divRadius = 14f * density
    private val splitRadius = 9f * density

    fun setConversion(text: String, segs: List<LiveSegment>) {
        displayText = text
        segments = segs
        recomputeEdges()
        requestLayout()
        invalidate()
    }

    private fun recomputeEdges() {
        val len = displayText.length
        val edges = FloatArray(len + 1)
        val dividerSet = HashSet<Int>()
        for (i in 0 until segments.size - 1) {
            dividerSet.add(segments[i].displayEnd)
        }
        var curX = padH
        edges[0] = curX
        for (i in 0 until len) {
            val w = textPaint.measureText(displayText, i, i + 1)
            curX += w
            if (dividerSet.contains(i + 1)) {
                // Center the edge inside the divider spacing so tapping `|` hits cleanly.
                edges[i + 1] = curX + dividerGap * 0.5f
                curX += dividerGap
            } else {
                edges[i + 1] = curX
            }
        }
        charEdges = edges
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val minW = if (displayText.isEmpty()) (180f * density).toInt() else 0
        val w = (charEdges.lastOrNull() ?: 0f) + padH
        val h = MeasureSpec.getSize(heightMeasureSpec)
        setMeasuredDimension(maxOf(minW, w.toInt()), h)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val cy = height * 0.5f
        if (displayText.isEmpty()) {
            val hint = "寅姫 — 入力するとここにリアルタイム変換（｜で文節編集）"
            val fm = hintPaint.fontMetrics
            canvas.drawText(hint, padH, cy - (fm.ascent + fm.descent) * 0.5f, hintPaint)
            return
        }

        val fm = textPaint.fontMetrics
        val baseline = cy - (fm.ascent + fm.descent) * 0.5f
        val rect = RectF()
        val dividerSet = HashSet<Int>()
        for (i in 0 until segments.size - 1) {
            dividerSet.add(segments[i].displayEnd)
        }

        // Draw subtle rounded pill behind each segment for crisp visual grouping.
        for (seg in segments) {
            val ds = seg.displayStart.coerceIn(0, charEdges.size - 1)
            val de = seg.displayEnd.coerceIn(0, charEdges.size - 1)
            val left = charEdges[ds] + if (ds > 0) dividerGap * 0.35f else 0f
            val right = charEdges[de] - if (dividerSet.contains(de)) dividerGap * 0.35f else 0f
            if (right > left) {
                rect.set(left - 2f * density, 4f * density, right + 2f * density, height - 4f * density)
                canvas.drawRoundRect(rect, 8f * density, 8f * density, segBgPaint)
            }
        }

        // Draw characters.
        var curX = padH
        for (i in displayText.indices) {
            val ch = displayText.substring(i, i + 1)
            val w = textPaint.measureText(ch)
            canvas.drawText(ch, curX, baseline, textPaint)
            curX += w
            if (dividerSet.contains(i + 1)) {
                val divX = curX + dividerGap * 0.5f
                canvas.drawLine(divX, 7f * density, divX, height - 7f * density, dividerPaint)
                curX += dividerGap
            }
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                return true
            }
            MotionEvent.ACTION_UP -> {
                if (abs(event.x - downX) < touchSlop && abs(event.y - downY) < touchSlop) {
                    handleTap(event.x)
                    performClick()
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()

    private fun handleTap(x: Float) {
        when (val res = LiveBarHitTest.resolveBarTap(x, charEdges, segments, divRadius, splitRadius)) {
            is BarTapResult.ToggleBoundary -> onTapBoundary?.invoke(res.displayCharIdx)
            is BarTapResult.OpenSegmentCandidates -> {
                val loc = IntArray(2)
                getLocationOnScreen(loc)
                onTapSegment?.invoke(res.segmentIndex, loc[0] + x.toInt())
            }
            BarTapResult.None -> Unit
        }
    }
}

class RoundedPillDrawable(color: Int, private val radius: Float) :
    android.graphics.drawable.GradientDrawable() {
    init {
        setColor(color)
        cornerRadius = radius
    }
}
