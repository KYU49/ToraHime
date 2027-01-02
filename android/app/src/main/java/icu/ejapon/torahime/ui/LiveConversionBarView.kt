package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.text.TextPaint
import android.text.TextUtils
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
 * Compact 2-row real-time Japanese conversion bar:
 * - **Top row** (`11sp`): reading (読みがな) with crisp `|` dividers & faint `·` gap hints — strictly for boundary editing.
 * - **Bottom row** (`16sp`): converted surface pills — strictly for tapping to open segment candidates.
 * - Left compact stack (`30dp`) hosts `⚙` and `🌐` so long Japanese phrases fit comfortably on screen.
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
    var onOpenClipboardClicked: (() -> Unit)? = null

    private val scrollView: HorizontalScrollView
    private val textCanvas: ConversionStripCanvas
    private val englishChip: TextView
    private val clipboardBtn: TextView
    private val commitBtn: TextView
    private val undoBtn: TextView
    private var lastReadingLen = 0
    private var lastCursorReadingPos = -1

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setBackgroundColor(ContextCompat.getColor(context, R.color.th_bar_bg))
        setPadding(dp(2), dp(2), dp(3), dp(2))

        val settingsIcon = TextView(context).apply {
            text = "⚙"
            textSize = 16f
            gravity = Gravity.CENTER
            contentDescription = "設定を開く"
            setTextColor(ContextCompat.getColor(context, R.color.th_key_sub))
            setOnClickListener { onOpenSettingsClicked?.invoke() }
        }
        addView(settingsIcon, LayoutParams(dp(32), LayoutParams.MATCH_PARENT))

        englishChip = TextView(context).apply {
            visibility = GONE
            textSize = 12f
            setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_key_accent_bg),
                dp(10).toFloat()
            )
            setPadding(dp(8), dp(3), dp(8), dp(3))
            setOnClickListener {
                val word = text?.toString().orEmpty()
                if (word.isNotEmpty()) onCommitDirect?.invoke(word)
            }
        }
        addView(englishChip, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
            marginEnd = dp(4)
        })

        textCanvas = ConversionStripCanvas(context).apply {
            onTapReadingBoundary = { rPos -> onToggleReadingBoundary?.invoke(rPos) }
            onTapSegment = { segIdx, rawX -> onSegmentTapped?.invoke(segIdx, rawX, this) }
        }
        scrollView = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            isFillViewport = true
            addView(textCanvas, FrameLayoutLayoutParams())
        }
        addView(scrollView, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))

        undoBtn = TextView(context).apply {
            text = context.getString(R.string.undo_button)
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            visibility = GONE
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_fg))
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_key_fn_bg),
                dp(14).toFloat()
            )
            setPadding(dp(8), dp(2), dp(8), dp(2))
            setOnClickListener { onUndoClicked?.invoke() }
        }
        addView(undoBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(32)).apply {
            marginStart = dp(2)
        })

        clipboardBtn = TextView(context).apply {
            text = "📋"
            textSize = 14f
            gravity = Gravity.CENTER
            contentDescription = "クリップボード"
            setOnClickListener { onOpenClipboardClicked?.invoke() }
        }
        addView(clipboardBtn, LayoutParams(dp(30), dp(32)).apply {
            marginStart = dp(2)
        })

        commitBtn = TextView(context).apply {
            text = context.getString(R.string.commit_button)
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(ContextCompat.getColor(context, R.color.th_key_accent_fg))
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_key_accent_bg),
                dp(16).toFloat()
            )
            setPadding(dp(10), dp(2), dp(10), dp(2))
            setOnClickListener { onCommitClicked?.invoke() }
        }
        addView(commitBtn, LayoutParams(LayoutParams.WRAP_CONTENT, dp(32)).apply {
            marginStart = dp(4)
        })
    }

    fun updateState(
        state: LiveConversionState,
        showUndo: Boolean,
        isEnglish12Key: Boolean = false,
        hintMode: EmptyBarHintMode = if (isEnglish12Key) EmptyBarHintMode.TWELVE_KEY_EN else EmptyBarHintMode.JAPANESE
    ) {
        val en = state.englishSuggestion
        if (!en.isNullOrEmpty()) {
            englishChip.text = en
            englishChip.visibility = VISIBLE
        } else {
            englishChip.visibility = GONE
        }
        undoBtn.visibility = if (showUndo && state.displayText.isEmpty()) VISIBLE else GONE
        clipboardBtn.visibility = if (state.displayText.isEmpty()) VISIBLE else GONE
        commitBtn.visibility = VISIBLE
        commitBtn.alpha = if (state.displayText.isNotEmpty()) 1.0f else 0.45f
        textCanvas.hintMode = hintMode
        val shouldScrollRight = state.reading.length > lastReadingLen && state.cursorReadingPos >= state.reading.length
        val cursorMoved = state.cursorReadingPos != lastCursorReadingPos
        lastReadingLen = state.reading.length
        lastCursorReadingPos = state.cursorReadingPos
        textCanvas.clearDeleteSweepPreview()
        val caretX = textCanvas.setConversion(
            state.reading,
            state.displayText,
            state.segments,
            state.cursorReadingPos,
            state.cursorDisplayPos
        )
        if (caretX != null && (cursorMoved || shouldScrollRight)) {
            scrollView.post {
                val viewW = scrollView.width
                if (viewW > 0) {
                    val left = scrollView.scrollX
                    val right = left + viewW
                    val margin = dp(24)
                    if (caretX < left + margin) {
                        scrollView.scrollTo((caretX - margin).toInt().coerceAtLeast(0), 0)
                    } else if (caretX > right - margin) {
                        scrollView.scrollTo((caretX - viewW + margin).toInt().coerceAtLeast(0), 0)
                    }
                }
            }
        } else if (shouldScrollRight) {
            scrollView.post {
                scrollView.fullScroll(View.FOCUS_RIGHT)
            }
        } else if (state.segments.isEmpty()) {
            scrollView.scrollTo(0, 0)
            scrollView.post {
                if (lastReadingLen == 0) {
                    scrollView.scrollTo(0, 0)
                }
            }
        }
    }

    fun showDeleteSweepPreview(fullText: String, deleteCharCount: Int, direction: DeleteSweepDirection) {
        englishChip.visibility = GONE
        undoBtn.visibility = GONE
        clipboardBtn.visibility = GONE
        commitBtn.visibility = GONE
        val focusX = textCanvas.showDeleteSweepPreview(fullText, deleteCharCount, direction)
        scrollView.post {
            val viewW = scrollView.width
            if (viewW > 0) {
                val target = (focusX - viewW * 0.55f).toInt().coerceAtLeast(0)
                scrollView.scrollTo(target, 0)
            } else {
                scrollView.fullScroll(if (direction == DeleteSweepDirection.BACKWARD) View.FOCUS_RIGHT else View.FOCUS_LEFT)
            }
        }
    }

    fun clearDeleteSweepPreview() {
        textCanvas.clearDeleteSweepPreview()
        commitBtn.visibility = VISIBLE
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
    var hintMode: EmptyBarHintMode = EmptyBarHintMode.JAPANESE

    private data class SegColLayout(
        val colLeft: Float,
        val colRight: Float,
        val readStart: Int,
        val readEnd: Int,
        val displayStart: Int,
        val displayEnd: Int,
        val readText: String,
        val readStartX: Float,
        val readCharWidths: FloatArray,
        val surface: String,
        val locked: Boolean
    )

    private var readingText: String = ""
    private var displayText: String = ""
    private var cursorReadingPos: Int = 0
    private var cursorDisplayPos: Int = 0
    private var segLayouts: List<SegColLayout> = emptyList()
    private var readingSlots: List<ReadingBoundarySlot> = emptyList()
    private var segmentCols: List<SegmentColumnBounds> = emptyList()
    private var contentEndX: Float = 0f

    private var sweepMode: Boolean = false
    private var sweepText: String = ""
    private var sweepDeleteCount: Int = 0
    private var sweepDir: DeleteSweepDirection = DeleteSweepDirection.BACKWARD
    private var sweepContentWidth: Float = 0f

    private val density = resources.displayMetrics.density
    private val sp16 = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 16f, resources.displayMetrics)
    private val sp11 = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 11f, resources.displayMetrics)
    private val sp105 = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 10.5f, resources.displayMetrics)
    private val sp85 = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 8.5f, resources.displayMetrics)

    private val surfacePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textSize = sp16
        textAlign = Paint.Align.CENTER
    }
    private val readingPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textSize = sp11
        textAlign = Paint.Align.LEFT
    }
    private val hintPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        textSize = sp11
    }
    private val sweepHintPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFC5221F.toInt()
        textSize = sp105
        typeface = Typeface.DEFAULT_BOLD
        textAlign = Paint.Align.LEFT
    }
    private val sweepKeepPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_fg)
        textSize = sp16
        textAlign = Paint.Align.LEFT
    }
    private val sweepDelPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFB31412.toInt()
        textSize = sp16
        textAlign = Paint.Align.LEFT
        isStrikeThruText = true
    }
    private val sweepDelBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFFAD2CF.toInt()
    }
    private val sweepCursorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF1A73E8.toInt()
        strokeWidth = 2.2f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val lockedUnderlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_accent_fg)
        alpha = 150
        strokeWidth = 1.6f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val topStripBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0x121A73E8
    }
    private val dividerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_divider)
        strokeWidth = 2.0f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val splitHintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_sub)
        alpha = 110
    }
    private val segBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = ContextCompat.getColor(context, R.color.th_key_bg)
    }

    private val reusableRect = RectF()
    private var downX = 0f
    private var downY = 0f
    private val touchSlop = 14f * density
    private val padH = 4f * density
    private val colPadH = 2.5f * density
    private val minColW = 18f * density
    private val readingCharGap = 1.5f * density
    private val segDividerGap = 7f * density
    private val existingDividerRadiusPx = 14f * density
    private val gapSnapRadiusPx = 16f * density
    private val segmentTapPadPx = 3.5f * density

    fun setConversion(
        reading: String,
        text: String,
        segs: List<LiveSegment>,
        cursorR: Int = reading.length,
        cursorD: Int = text.length
    ): Float? {
        readingText = reading
        displayText = text
        cursorReadingPos = cursorR.coerceIn(0, reading.codePointCount(0, reading.length))
        cursorDisplayPos = cursorD.coerceIn(0, text.codePointCount(0, text.length))
        recomputeLayout(segs)
        requestLayout()
        invalidate()
        return if (segs.isNotEmpty()) {
            computeReadingCaretX(cursorReadingPos)
        } else {
            null
        }
    }

    private fun computeReadingCaretX(rPos: Int): Float? {
        if (segLayouts.isEmpty()) return null
        if (rPos <= 0) return segLayouts.first().colLeft
        for ((idx, col) in segLayouts.withIndex()) {
            if (rPos <= col.readStart) return col.colLeft
            if (rPos == col.readEnd) {
                return if (idx < segLayouts.lastIndex) col.colRight + segDividerGap * 0.5f else col.colRight
            }
            if (rPos < col.readEnd) {
                val off = (rPos - col.readStart).coerceIn(0, col.readCharWidths.size)
                var rx = col.readStartX
                for (k in 0 until off) {
                    rx += col.readCharWidths[k]
                    if (k < col.readCharWidths.size - 1) rx += readingCharGap
                }
                return rx - readingCharGap * 0.5f
            }
        }
        return segLayouts.last().colRight
    }

    private fun computeSurfaceCaretX(dPos: Int): Float? {
        if (segLayouts.isEmpty()) return null
        if (dPos <= 0) return segLayouts.first().colLeft
        for ((idx, col) in segLayouts.withIndex()) {
            if (dPos <= col.displayStart) return col.colLeft
            if (dPos == col.displayEnd) {
                return if (idx < segLayouts.lastIndex) col.colRight + segDividerGap * 0.5f else col.colRight
            }
            if (dPos < col.displayEnd) {
                val sLen = col.surface.length
                val off = (dPos - col.displayStart).coerceIn(0, sLen)
                val totalW = surfacePaint.measureText(col.surface)
                val startX = (col.colLeft + col.colRight) * 0.5f - totalW * 0.5f
                return startX + surfacePaint.measureText(col.surface, 0, off)
            }
        }
        return segLayouts.last().colRight
    }

    fun showDeleteSweepPreview(fullText: String, deleteCharCount: Int, direction: DeleteSweepDirection): Float {
        sweepMode = true
        sweepText = fullText
        sweepDeleteCount = deleteCharCount.coerceIn(0, fullText.length)
        sweepDir = direction
        val disp = fullText.replace('\n', '↵')
        val totalTextW = sweepKeepPaint.measureText(disp)
        val statusText = sweepStatusText()
        val statusW = sweepHintPaint.measureText(statusText)
        sweepContentWidth = maxOf(totalTextW, statusW) + padH * 2f + 16f * density
        val focusX = when (direction) {
            DeleteSweepDirection.BACKWARD -> {
                val cut = (disp.length - sweepDeleteCount).coerceIn(0, disp.length)
                padH + 4f * density + sweepKeepPaint.measureText(disp, 0, cut)
            }
            DeleteSweepDirection.FORWARD -> {
                val cut = sweepDeleteCount.coerceIn(0, disp.length)
                padH + 4f * density + sweepKeepPaint.measureText(disp, 0, cut)
            }
        }
        requestLayout()
        invalidate()
        return focusX
    }

    fun clearDeleteSweepPreview() {
        if (!sweepMode) return
        sweepMode = false
        sweepText = ""
        sweepDeleteCount = 0
        sweepContentWidth = 0f
        requestLayout()
        invalidate()
    }

    private fun sweepStatusText(): String = when {
        sweepText.isEmpty() -> "削除する文字がありません"
        sweepDeleteCount == 0 -> "削除キャンセル（離しても消えません）"
        sweepDir == DeleteSweepDirection.BACKWARD -> "← スワイプで前削除・離すと ${sweepDeleteCount}文字を削除"
        else -> "↑ 上スワイプで後削除・離すとカーソル後 ${sweepDeleteCount}文字を削除"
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
            val badge = WidthBadgeClassifier.classify(seg.surface)
            val badgePad = if (badge != null) 7f * density else 0f
            val surfW = surfacePaint.measureText(seg.surface) + badgePad
            val colW = maxOf(readW, surfW, minColW) + colPadH * 2f
            val colLeft = curX
            val colRight = curX + colW
            val readStartX = colLeft + (colW - readW) * 0.5f

            layouts.add(
                SegColLayout(
                    colLeft = colLeft,
                    colRight = colRight,
                    readStart = seg.readingStart,
                    readEnd = seg.readingEnd,
                    displayStart = seg.displayStart,
                    displayEnd = seg.displayEnd,
                    readText = rText,
                    readStartX = readStartX,
                    readCharWidths = charWidths,
                    surface = seg.surface,
                    locked = seg.locked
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
        val h = MeasureSpec.getSize(heightMeasureSpec)
        val wMode = MeasureSpec.getMode(widthMeasureSpec)
        val wSize = MeasureSpec.getSize(widthMeasureSpec)
        if (sweepMode) {
            val desired = maxOf((180f * density).toInt(), sweepContentWidth.toInt())
            val finalW = if (wMode == MeasureSpec.EXACTLY) maxOf(wSize, desired) else desired
            setMeasuredDimension(finalW, h)
            return
        }
        if (segLayouts.isEmpty()) {
            // Return 0 on UNSPECIFIED so HorizontalScrollView(isFillViewport = true) re-measures
            // this canvas to the exact live viewport width (even as `戻す` toggles).
            val finalW = when (wMode) {
                MeasureSpec.EXACTLY, MeasureSpec.AT_MOST -> wSize
                else -> 0
            }
            setMeasuredDimension(finalW, h)
            return
        }
        val desired = contentEndX.toInt()
        val finalW = if (wMode == MeasureSpec.EXACTLY) maxOf(wSize, desired) else desired
        setMeasuredDimension(finalW, h)
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val h = height.toFloat()
        if (sweepMode) {
            drawDeleteSweep(canvas, h)
            return
        }
        if (segLayouts.isEmpty()) {
            val availW = (width - padH * 2f).coerceAtLeast(0f)
            val availH = (h - 4f * density).coerceAtLeast(0f)
            val gap = 2f * density
            val prevSize = hintPaint.textSize
            try {
                val spec = EmptyBarHintLayout.hintSpec(hintMode)
                val resolved = EmptyBarHintLayout.resolve(
                    spec = spec,
                    availableWidthPx = availW,
                    availableHeightPx = availH,
                    baseTextSizePx = sp11,
                    minTextSizePx = sp85,
                    lineGapPx = gap,
                    measureWidthAtSize = { txt, sz ->
                        hintPaint.textSize = sz
                        hintPaint.measureText(txt)
                    },
                    measureLineHeightAtSize = { sz ->
                        hintPaint.textSize = sz
                        val m = hintPaint.fontMetrics
                        m.descent - m.ascent
                    }
                )
                hintPaint.textSize = resolved.textSizePx
                val fm = hintPaint.fontMetrics
                if (resolved.lines.size == 1) {
                    val line = resolved.lines[0]
                    val drawText = if (resolved.needsEllipsis) {
                        TextUtils.ellipsize(line, hintPaint, availW, TextUtils.TruncateAt.END).toString()
                    } else {
                        line
                    }
                    canvas.drawText(drawText, padH, h * 0.5f - (fm.ascent + fm.descent) * 0.5f, hintPaint)
                } else if (resolved.lines.size >= 2) {
                    val lineH = fm.descent - fm.ascent
                    val totalH = lineH * 2f + gap
                    val topY = (h - totalH) * 0.5f
                    val draw0 = if (resolved.needsEllipsis) {
                        TextUtils.ellipsize(resolved.lines[0], hintPaint, availW, TextUtils.TruncateAt.END).toString()
                    } else {
                        resolved.lines[0]
                    }
                    val draw1 = if (resolved.needsEllipsis) {
                        TextUtils.ellipsize(resolved.lines[1], hintPaint, availW, TextUtils.TruncateAt.END).toString()
                    } else {
                        resolved.lines[1]
                    }
                    canvas.drawText(draw0, padH, topY - fm.ascent, hintPaint)
                    canvas.drawText(draw1, padH, topY + lineH + gap - fm.ascent, hintPaint)
                }
            } finally {
                hintPaint.textSize = prevSize
            }
            return
        }

        val splitY = h * 0.44f
        val topCy = (splitY + 1f * density) * 0.5f
        val botTop = splitY + 1.5f * density
        val botBottom = h - 1.5f * density
        val botCy = (botTop + botBottom) * 0.5f

        val readFm = readingPaint.fontMetrics
        val readBase = topCy - (readFm.ascent + readFm.descent) * 0.5f
        val surfFm = surfacePaint.fontMetrics
        val surfBase = botCy - (surfFm.ascent + surfFm.descent) * 0.5f

        // Subtle tinted strip behind the TOP reading/boundary zone.
        val firstLeft = segLayouts.first().colLeft
        val lastRight = segLayouts.last().colRight
        reusableRect.set(firstLeft - 2f * density, 1.5f * density, lastRight + 2f * density, splitY - 1.5f * density)
        canvas.drawRoundRect(reusableRect, 5f * density, 5f * density, topStripBgPaint)

        // Draw each segment column: reading text on top, clean rounded candidate pill on bottom.
        for (col in segLayouts) {
            var rx = col.readStartX
            for (k in col.readText.indices) {
                canvas.drawText(col.readText, k, k + 1, rx, readBase, readingPaint)
                rx += col.readCharWidths[k]
                if (k < col.readText.length - 1) {
                    val dotX = rx + readingCharGap * 0.5f
                    canvas.drawCircle(dotX, topCy, 1.1f * density, splitHintPaint)
                    rx += readingCharGap
                }
            }

            reusableRect.set(col.colLeft, botTop, col.colRight, botBottom)
            canvas.drawRoundRect(reusableRect, 7f * density, 7f * density, segBgPaint)
            if (col.locked) {
                val uy = botBottom - 2.2f * density
                canvas.drawLine(col.colLeft + 4f * density, uy, col.colRight - 4f * density, uy, lockedUnderlinePaint)
            }
            val badge = WidthBadgeClassifier.classify(col.surface)
            val textCx = (col.colLeft + col.colRight) * 0.5f - (if (badge != null) 2.5f * density else 0f)
            canvas.drawText(col.surface, textCx, surfBase, surfacePaint)
            if (badge != null) {
                val prevColor = splitHintPaint.color
                val prevAlpha = splitHintPaint.alpha
                val prevSize = splitHintPaint.textSize
                val prevAlign = splitHintPaint.textAlign
                val prevType = splitHintPaint.typeface
                splitHintPaint.color = if (badge == "半") 0xFF174EA6.toInt() else 0xFFB06000.toInt()
                splitHintPaint.alpha = 230
                splitHintPaint.textSize = 7.5f * density
                splitHintPaint.textAlign = Paint.Align.RIGHT
                splitHintPaint.typeface = Typeface.DEFAULT_BOLD
                canvas.drawText(badge, col.colRight - 2f * density, botTop + 7.5f * density, splitHintPaint)
                splitHintPaint.color = prevColor
                splitHintPaint.alpha = prevAlpha
                splitHintPaint.textSize = prevSize
                splitHintPaint.textAlign = prevAlign
                splitHintPaint.typeface = prevType
            }
        }

        // Bold vertical `|` dividers strictly inside the TOP reading zone.
        for (slot in readingSlots) {
            if (!slot.isExistingDivider) continue
            canvas.drawLine(slot.x, 3.5f * density, slot.x, splitY - 3.5f * density, dividerPaint)
        }

        // Crisp blue editing caret on both top reading row and bottom surface row when editing mid-phrase.
        val totalRLen = readingText.codePointCount(0, readingText.length)
        if (cursorReadingPos < totalRLen) {
            computeReadingCaretX(cursorReadingPos)?.let { cx ->
                canvas.drawLine(cx, 2.5f * density, cx, splitY - 2.5f * density, sweepCursorPaint)
            }
            computeSurfaceCaretX(cursorDisplayPos)?.let { sx ->
                canvas.drawLine(sx, botTop + 2f * density, sx, botBottom - 2f * density, sweepCursorPaint)
            }
        }
    }

    private fun drawDeleteSweep(canvas: Canvas, h: Float) {
        val splitY = h * 0.38f
        val topCy = (splitY + 1f * density) * 0.5f
        val botTop = splitY + 1.5f * density
        val botBottom = h - 2f * density
        val botCy = (botTop + botBottom) * 0.5f

        val isCancelOrEmpty = sweepText.isEmpty() || sweepDeleteCount == 0
        sweepHintPaint.color = if (isCancelOrEmpty) {
            ContextCompat.getColor(context, R.color.th_key_sub)
        } else {
            0xFFC5221F.toInt()
        }
        val hintFm = sweepHintPaint.fontMetrics
        canvas.drawText(
            sweepStatusText(),
            padH + 2f * density,
            topCy - (hintFm.ascent + hintFm.descent) * 0.5f,
            sweepHintPaint
        )

        val disp = sweepText.replace('\n', '↵')
        if (disp.isEmpty()) return

        val fm = sweepKeepPaint.fontMetrics
        val base = botCy - (fm.ascent + fm.descent) * 0.5f
        var x = padH + 4f * density

        if (sweepDir == DeleteSweepDirection.BACKWARD) {
            val cut = (disp.length - sweepDeleteCount).coerceIn(0, disp.length)
            if (cut > 0) {
                val kept = disp.substring(0, cut)
                canvas.drawText(kept, x, base, sweepKeepPaint)
                x += sweepKeepPaint.measureText(kept)
            }
            if (cut < disp.length) {
                val del = disp.substring(cut)
                val delW = sweepDelPaint.measureText(del)
                reusableRect.set(x - 1f * density, botTop + 1f * density, x + delW + 1f * density, botBottom - 1f * density)
                canvas.drawRoundRect(reusableRect, 5f * density, 5f * density, sweepDelBgPaint)
                canvas.drawText(del, x, base, sweepDelPaint)
                x += delW
            }
            canvas.drawLine(x + 2f * density, botTop + 2f * density, x + 2f * density, botBottom - 2f * density, sweepCursorPaint)
        } else {
            val cut = sweepDeleteCount.coerceIn(0, disp.length)
            canvas.drawLine(x, botTop + 2f * density, x, botBottom - 2f * density, sweepCursorPaint)
            x += 3f * density
            if (cut > 0) {
                val del = disp.substring(0, cut)
                val delW = sweepDelPaint.measureText(del)
                reusableRect.set(x - 1f * density, botTop + 1f * density, x + delW + 1f * density, botBottom - 1f * density)
                canvas.drawRoundRect(reusableRect, 5f * density, 5f * density, sweepDelBgPaint)
                canvas.drawText(del, x, base, sweepDelPaint)
                x += delW
            }
            if (cut < disp.length) {
                val kept = disp.substring(cut)
                canvas.drawText(kept, x, base, sweepKeepPaint)
            }
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (sweepMode) return false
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
