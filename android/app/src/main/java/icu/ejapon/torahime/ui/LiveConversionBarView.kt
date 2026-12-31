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
 * Two-row real-time Japanese conversion bar:
 * - **Top row**: smaller reading (読みがな) with `|` dividers & faint `·` gap hints — strictly for boundary editing.
 * - **Bottom row**: converted surface text pills — strictly for tapping to open segment candidates.
 * - Left compact vertical stack hosts `⚙` (settings) and `🌐` (system IME picker) to maximize bar width.
 */
class LiveConversionBarView(context: Context) : LinearLayout(context) {

    var onToggleReadingBoundary: ((Int) -> Unit)? = null
    var onToggleBoundary: ((Int) -> Unit)? = null
    var onSegmentTapped: ((segIdx: Int, anchorX: Int, anchorView: View) -> Unit)? = null
    var onCommitClicked: (() -> Unit)? = null
    var onCommitDirect: ((String) -> Unit)? = null
    var onUndoClicked: (() -> Unit)? = null
    var onOpenSettingsClicked: (() -> Unit)? = null
    var onOpenImePickerClicked: (() -> Unit)? = null

    private val scrollView: HorizontalScrollView
    private val textCanvas: ConversionStripCanvas
    private val englishChip: TextView
    private val commitBtn: TextView
    private val undoBtn: TextView
    private var lastReadingLen = 0

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setBackgroundColor(ContextCompat.getColor(context, R.color.th_bar_bg))
        setPadding(dp(4), dp(3), dp(4), dp(3))

        val leftStack = LinearLayout(context).apply {
            orientation = VERTICAL
            gravity = Gravity.CENTER
        }
        val settingsIcon = TextView(context).apply {
            text = "⚙"
            textSize = 15f
            gravity = Gravity.CENTER
            contentDescription = "設定を開く"
            setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
            setOnClickListener { onOpenSettingsClicked?.invoke() }
        }
        val imePickerIcon = TextView(context).apply {
            text = "🌐"
            textSize = 13f
            gravity = Gravity.CENTER
            contentDescription = "キーボードを切替"
            setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
            setOnClickListener { onOpenImePickerClicked?.invoke() }
        }
        leftStack.addView(settingsIcon, LayoutParams(dp(36), dp(28)))
        leftStack.addView(imePickerIcon, LayoutParams(dp(36), dp(28)))
        addView(leftStack, LayoutParams(dp(36), LayoutParams.WRAP_CONTENT))

        englishChip = TextView(context).apply {
            visibility = GONE
            textSize = 13f
            setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_key_accent_bg),
                dp(12).toFloat()
            )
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
            onTapReadingBoundary = { rPos -> onToggleReadingBoundary?.invoke(rPos) }
            onTapSegment = { segIdx, rawX -> onSegmentTapped?.invoke(segIdx, rawX, this) }
        }
        scrollView = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            addView(textCanvas, FrameLayoutLayoutParams())
        }
        addView(scrollView, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))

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
        addView(commitBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(36)).apply {
            marginStart = dp(6)
        })
    }

    fun updateState(state: LiveConversionState, showUndo: Boolean, isEnglish12Key: Boolean = false) {
        val en = state.englishSuggestion
        if (!en.isNullOrEmpty()) {
            englishChip.text = en
            englishChip.visibility = VISIBLE
        } else {
            englishChip.visibility = GONE
        }
        undoBtn.visibility = if (showUndo && state.displayText.isEmpty()) VISIBLE else GONE
        commitBtn.alpha = if (state.displayText.isNotEmpty()) 1.0f else 0.45f
        textCanvas.hintText = if (isEnglish12Key) {
            "12キー英語 — あa長押しでQWERTY"
        } else {
            "上: 読みの区切り(｜)編集 ／ 下: 変換候補タップ"
        }
        val shouldScrollRight = state.reading.length > lastReadingLen
        lastReadingLen = state.reading.length
        textCanvas.setConversion(state.reading, state.displayText, state.segments)
        if (shouldScrollRight) {
            scrollView.post {
                scrollView.fullScroll(View.FOCUS_RIGHT)
            }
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
    var onTapReadingBoundary: ((Int) -> Unit)? = null
    var onTapSegment: ((segIdx: Int, screenX: Int) -> Unit)? = null
    var hintText: String = "上: 読みの区切り(｜)編集 ／ 下: 変換候補タップ"

    private data class SegColLayout(
        val colLeft: Float,
        val colRight: Float,
        val readText: String,
        val readStartX: Float,
        val readCharWidths: FloatArray,
        val surface: String
    )

    private var readingText: String = ""
    private var displayText: String = ""
    private var segLayouts: List<SegColLayout> = emptyList()
    private var readingSlots: List<ReadingBoundarySlot> = emptyList()
    private var segmentCols: List<SegmentColumnBounds> = emptyList()
    private var contentEndX: Float = 0f

    private val density = resources.displayMetrics.density
    private val sp19 = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 19f, resources.displayMetrics)
    private val sp12 = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 12f, resources.displayMetrics)

    private val surfacePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textSize = sp19
        textAlign = Paint.Align.CENTER
    }
    private val readingPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textSize = sp12
        textAlign = Paint.Align.LEFT
    }
    private val hintPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textSize = sp12
    }
    private val topStripBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x121A73E8
    }
    private val dividerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_divider)
        strokeWidth = 2.6f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val splitHintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        alpha = 115
    }
    private val segBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_bg)
    }

    private val reusableRect = RectF()
    private var downX = 0f
    private var downY = 0f
    private val touchSlop = 14f * density
    private val padH = 8f * density
    private val colPadH = 4f * density
    private val minColW = 26f * density
    private val readingCharGap = 3.5f * density
    private val segDividerGap = 14f * density
    private val existingDividerRadiusPx = 18f * density
    private val gapSnapRadiusPx = 22f * density
    private val segmentTapPadPx = 6f * density

    fun setConversion(reading: String, text: String, segs: List<LiveSegment>) {
        readingText = reading
        displayText = text
        recomputeLayout(segs)
        requestLayout()
        invalidate()
    }

    private fun recomputeLayout(segs: List<LiveSegment>) {
        if (segs.isEmpty()) {
            segLayouts = emptyList()
            readingSlots = emptyList()
            segmentCols = emptyList()
            contentEndX = padH * 2f
            return
        }
        val totalReadingLen = readingText.codePointCount(0, readingText.length)
        val layouts = ArrayList<SegColLayout>(segs.size)
        val slots = ArrayList<ReadingBoundarySlot>(totalReadingLen + segs.size)
        val cols = ArrayList<SegmentColumnBounds>(segs.size)

        var curX = padH
        for ((idx, seg) in segs.withIndex()) {
            val rText = seg.reading.ifEmpty { seg.surface }
            val rLen = rText.length
            val charWidths = FloatArray(rLen)
            var readW = 0f
            for (k in 0 until rLen) {
                val w = readingPaint.measureText(rText, k, k + 1)
                charWidths[k] = w
                readW += w
                if (k < rLen - 1) readW += readingCharGap
            }
            val surfW = surfacePaint.measureText(seg.surface)
            val colW = maxOf(readW, surfW, minColW) + colPadH * 2f
            val colLeft = curX
            val colRight = curX + colW
            val readStartX = colLeft + (colW - readW) * 0.5f

            layouts.add(
                SegColLayout(
                    colLeft = colLeft,
                    colRight = colRight,
                    readText = rText,
                    readStartX = readStartX,
                    readCharWidths = charWidths,
                    surface = seg.surface
                )
            )
            cols.add(SegmentColumnBounds(segmentIndex = idx, leftX = colLeft, rightX = colRight))

            // Record internal kana gaps strictly inside this segment for inserting `|`.
            var rx = readStartX
            for (k in 0 until rLen - 1) {
                rx += charWidths[k]
                val gapX = rx + readingCharGap * 0.5f
                val rPos = seg.readingStart + k + 1
                if (rPos in 1 until totalReadingLen && rPos < seg.readingEnd) {
                    slots.add(ReadingBoundarySlot(readingPos = rPos, x = gapX, isExistingDivider = false))
                }
                rx += readingCharGap
            }

            if (idx < segs.size - 1) {
                val divX = colRight + segDividerGap * 0.5f
                if (seg.readingEnd in 1 until totalReadingLen) {
                    slots.add(ReadingBoundarySlot(readingPos = seg.readingEnd, x = divX, isExistingDivider = true))
                }
                curX = colRight + segDividerGap
            } else {
                curX = colRight
            }
        }
        segLayouts = layouts
        readingSlots = slots
        segmentCols = cols
        contentEndX = curX + padH
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val minW = if (displayText.isEmpty() && readingText.isEmpty()) (220f * density).toInt() else 0
        val h = MeasureSpec.getSize(heightMeasureSpec)
        setMeasuredDimension(maxOf(minW, contentEndX.toInt()), h)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val h = height.toFloat()
        if (segLayouts.isEmpty()) {
            val fm = hintPaint.fontMetrics
            canvas.drawText(hintText, padH, h * 0.5f - (fm.ascent + fm.descent) * 0.5f, hintPaint)
            return
        }

        val splitY = h * 0.44f
        val topCy = (splitY + 1f * density) * 0.5f
        val botTop = splitY + 2f * density
        val botBottom = h - 2f * density
        val botCy = (botTop + botBottom) * 0.5f

        val readFm = readingPaint.fontMetrics
        val readBase = topCy - (readFm.ascent + readFm.descent) * 0.5f
        val surfFm = surfacePaint.fontMetrics
        val surfBase = botCy - (surfFm.ascent + surfFm.descent) * 0.5f

        // Subtle tinted strip behind the TOP reading/boundary zone.
        val firstLeft = segLayouts.first().colLeft
        val lastRight = segLayouts.last().colRight
        reusableRect.set(firstLeft - 2f * density, 2f * density, lastRight + 2f * density, splitY - 2f * density)
        canvas.drawRoundRect(reusableRect, 6f * density, 6f * density, topStripBgPaint)

        // Draw each segment column: reading text on top, clean rounded candidate pill on bottom.
        for (col in segLayouts) {
            var rx = col.readStartX
            for (k in col.readText.indices) {
                canvas.drawText(col.readText, k, k + 1, rx, readBase, readingPaint)
                rx += col.readCharWidths[k]
                if (k < col.readText.length - 1) {
                    val dotX = rx + readingCharGap * 0.5f
                    canvas.drawCircle(dotX, topCy, 1.3f * density, splitHintPaint)
                    rx += readingCharGap
                }
            }

            reusableRect.set(col.colLeft, botTop, col.colRight, botBottom)
            canvas.drawRoundRect(reusableRect, 8f * density, 8f * density, segBgPaint)
            canvas.drawText(col.surface, (col.colLeft + col.colRight) * 0.5f, surfBase, surfacePaint)
        }

        // Bold vertical `|` dividers strictly inside the TOP reading zone.
        for (slot in readingSlots) {
            if (!slot.isExistingDivider) continue
            canvas.drawLine(slot.x, 4f * density, slot.x, splitY - 4f * density, dividerPaint)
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
                    handleTap(event.x, event.y)
                    performClick()
                }
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun performClick(): Boolean = super.performClick()

    private fun handleTap(x: Float, y: Float) {
        val splitY = height * 0.44f
        when (
            val res = LiveBarHitTest.resolveTwoRowTap(
                tapX = x,
                tapY = y,
                splitY = splitY,
                readingSlots = readingSlots,
                segmentCols = segmentCols,
                existingDividerRadiusPx = existingDividerRadiusPx,
                gapSnapRadiusPx = gapSnapRadiusPx,
                segmentTapPadPx = segmentTapPadPx
            )
        ) {
            is BarTapResult.ToggleReadingBoundary -> onTapReadingBoundary?.invoke(res.readingPos)
            is BarTapResult.ToggleBoundary -> onTapReadingBoundary?.invoke(res.displayCharIdx)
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
