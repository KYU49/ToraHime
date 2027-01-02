package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.PopupWindow
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.CandidateItem

/**
 * Pure Kotlin flow-wrap row packer for the multi-column candidate pill grid (JVM-testable).
 * Returns inclusive/exclusive index ranges (`IntRange`) describing items placed on each row.
 */
object CandidateFlowPacker {
    fun packRows(widths: IntArray, maxWidth: Int, hGap: Int): List<IntRange> {
        if (widths.isEmpty()) return emptyList()
        val limit = maxWidth.coerceAtLeast(1)
        val gap = hGap.coerceAtLeast(0)
        val rows = ArrayList<IntRange>()
        var rowStart = 0
        var rowWidth = 0
        for (i in widths.indices) {
            val w = widths[i].coerceAtLeast(0)
            if (i == rowStart) {
                rowWidth = w
            } else if (rowWidth + gap + w <= limit) {
                rowWidth += gap + w
            } else {
                rows.add(rowStart until i)
                rowStart = i
                rowWidth = w
            }
        }
        rows.add(rowStart until widths.size)
        return rows
    }
}

private class CandidateWrapLayout(
    context: Context,
    private val hGap: Int,
    private val vGap: Int
) : ViewGroup(context) {

    private var cachedRows: List<IntRange> = emptyList()
    private var cachedRowHeights: IntArray = IntArray(0)

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val availW = (MeasureSpec.getSize(widthMeasureSpec) - paddingLeft - paddingRight).coerceAtLeast(1)
        val count = childCount
        val widths = IntArray(count)
        val heights = IntArray(count)
        val childWSpec = MeasureSpec.makeMeasureSpec(availW, MeasureSpec.AT_MOST)
        val childHSpec = MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED)
        for (i in 0 until count) {
            val child = getChildAt(i)
            child.measure(childWSpec, childHSpec)
            widths[i] = child.measuredWidth
            heights[i] = child.measuredHeight
        }
        val rows = CandidateFlowPacker.packRows(widths, availW, hGap)
        val rowHeights = IntArray(rows.size)
        var totalH = paddingTop + paddingBottom
        for (r in rows.indices) {
            var rh = 0
            for (i in rows[r]) {
                if (heights[i] > rh) rh = heights[i]
            }
            rowHeights[r] = rh
            totalH += rh
            if (r > 0) totalH += vGap
        }
        cachedRows = rows
        cachedRowHeights = rowHeights
        setMeasuredDimension(
            resolveSize(availW + paddingLeft + paddingRight, widthMeasureSpec),
            resolveSize(totalH, heightMeasureSpec)
        )
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        var y = paddingTop
        for (rowIdx in cachedRows.indices) {
            val range = cachedRows[rowIdx]
            val rh = cachedRowHeights[rowIdx]
            var x = paddingLeft
            for (i in range) {
                val child = getChildAt(i)
                val cw = child.measuredWidth
                val ch = child.measuredHeight
                val top = y + (rh - ch) / 2
                child.layout(x, top, x + cw, top + ch)
                x += cw + hGap
            }
            y += rh + vGap
        }
    }
}

/**
 * Full-width multi-column flow-wrap candidate pill picker displayed above `LiveConversionBarView`.
 * Removes internal engine badges (`mitsume`/`hybrid`) so users can scan and tap candidates quickly.
 */
class CandidatePopupWindow(private val context: Context) {
    private var popup: PopupWindow? = null

    fun show(
        anchor: View,
        screenX: Int,
        candidates: List<CandidateItem>,
        reading: String = "",
        selectedSurface: String? = null,
        canSplit: Boolean = false,
        canMergeRight: Boolean = false,
        onSplit: (() -> Unit)? = null,
        onMergeRight: (() -> Unit)? = null,
        onSelected: (String) -> Unit
    ) {
        dismiss()
        val shown = candidates.distinctBy { it.text }.take(36)
        if (shown.isEmpty() && !canSplit && !canMergeRight) return

        val dm = context.resources.displayMetrics
        val density = dm.density
        fun dp(v: Float): Int = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, dm).toInt()

        val fg = ContextCompat.getColor(context, R.color.th_key_fg)
        val sub = ContextCompat.getColor(context, R.color.th_key_sub)
        val pillBg = ContextCompat.getColor(context, R.color.th_key_bg)
        val accentBg = ContextCompat.getColor(context, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(context, R.color.th_key_accent_fg)

        val root = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_popup_bg),
                dp(14f).toFloat()
            )
            elevation = dp(8f).toFloat()
            setPadding(dp(8f), dp(6f), dp(8f), dp(8f))
        }

        // Compact header showing reading + candidate count + close button.
        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(4f), 0, 0, dp(6f))
        }
        val titleText = if (reading.isNotEmpty()) {
            "「$reading」の候補 (${shown.size})"
        } else {
            "候補 (${shown.size})"
        }
        header.addView(
            TextView(context).apply {
                text = titleText
                textSize = 11.5f
                typeface = Typeface.DEFAULT_BOLD
                setTextColor(sub)
                maxLines = 1
            },
            LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        )
        header.addView(
            TextView(context).apply {
                text = "✕"
                textSize = 14f
                typeface = Typeface.DEFAULT_BOLD
                gravity = Gravity.CENTER
                setTextColor(sub)
                setPadding(dp(10f), dp(4f), dp(6f), dp(4f))
                contentDescription = "閉じる"
                setOnClickListener { dismiss() }
            },
            LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT)
        )
        root.addView(header, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))

        if ((canSplit && onSplit != null) || (canMergeRight && onMergeRight != null)) {
            val actionRow = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, 0, 0, dp(6f))
            }
            if (canSplit && onSplit != null) {
                actionRow.addView(TextView(context).apply {
                    text = "｜分割"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(accentFg)
                    background = RoundedPillDrawable(accentBg, dp(10f).toFloat())
                    setPadding(dp(10f), dp(6f), dp(10f), dp(6f))
                    setOnClickListener {
                        dismiss()
                        onSplit()
                    }
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = if (canMergeRight && onMergeRight != null) dp(4f) else 0
                })
            }
            if (canMergeRight && onMergeRight != null) {
                actionRow.addView(TextView(context).apply {
                    text = "結合"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(accentFg)
                    background = RoundedPillDrawable(accentBg, dp(10f).toFloat())
                    setPadding(dp(10f), dp(6f), dp(10f), dp(6f))
                    setOnClickListener {
                        dismiss()
                        onMergeRight()
                    }
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = if (canSplit && onSplit != null) dp(4f) else 0
                })
            }
            root.addView(actionRow, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))
        }

        val wrap = CandidateWrapLayout(context, hGap = dp(6f), vGap = dp(6f))
        val minW = dp(50f)
        val minH = dp(38f)
        val padH = dp(12f)
        val padV = dp(6f)
        val pillRadius = dp(10f).toFloat()

        for (c in shown) {
            val isSelected = selectedSurface != null && c.text == selectedSurface
            val badge = WidthBadgeClassifier.classify(c.text)
            val pill = TextView(context).apply {
                text = c.text
                textSize = 16.5f
                gravity = Gravity.CENTER
                minimumWidth = minW
                minimumHeight = minH
                typeface = if (isSelected) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setTextColor(if (isSelected) accentFg else fg)
                background = RoundedPillDrawable(if (isSelected) accentBg else pillBg, pillRadius)
                setPadding(padH, padV, if (badge != null) padH + dp(7f) else padH, padV)
                setOnClickListener {
                    dismiss()
                    onSelected(c.text)
                }
            }
            if (badge != null) {
                val frame = android.widget.FrameLayout(context)
                frame.addView(
                    pill,
                    android.widget.FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT
                    )
                )
                val badgeBgColor = if (badge == "半") 0xFFD2E3FC.toInt() else 0xFFFEEFC3.toInt()
                val badgeFgColor = if (badge == "半") 0xFF174EA6.toInt() else 0xFFB06000.toInt()
                val badgeTv = TextView(context).apply {
                    text = badge
                    textSize = 8.5f
                    typeface = Typeface.DEFAULT_BOLD
                    setTextColor(badgeFgColor)
                    background = RoundedPillDrawable(badgeBgColor, dp(4f).toFloat())
                    setPadding(dp(2.5f), dp(0.5f), dp(2.5f), dp(0.5f))
                }
                frame.addView(
                    badgeTv,
                    android.widget.FrameLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        Gravity.TOP or Gravity.END
                    ).apply {
                        topMargin = dp(2f)
                        marginEnd = dp(2.5f)
                    }
                )
                wrap.addView(frame)
            } else {
                wrap.addView(pill)
            }
        }

        val scroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = true
            addView(wrap, ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT))
        }
        root.addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))

        val marginH = dp(6f)
        val widthPx = (dm.widthPixels - marginH * 2).coerceAtLeast(dp(240f))
        val maxH = dp(220f)

        root.measure(
            View.MeasureSpec.makeMeasureSpec(widthPx, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(maxH, View.MeasureSpec.AT_MOST)
        )
        val h = root.measuredHeight.coerceAtMost(maxH)

        if (!anchor.isAttachedToWindow || anchor.windowToken == null) return
        val loc = IntArray(2)
        anchor.getLocationOnScreen(loc)
        val x = ((dm.widthPixels - widthPx) / 2).coerceAtLeast(0)
        val y = (loc[1] - h - (4f * density).toInt()).coerceAtLeast(8)

        runCatching {
            popup = PopupWindow(root, widthPx, h, true).apply {
                setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
                isOutsideTouchable = true
                showAtLocation(anchor, Gravity.NO_GRAVITY, x, y)
            }
        }
    }

    fun dismiss() {
        runCatching { popup?.dismiss() }
        popup = null
    }
}
