package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.widget.LinearLayout
import android.widget.PopupWindow
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import icu.ejapon.torahime.R
import icu.ejapon.torahime.model.CandidateItem

/**
 * Floating segment candidate picker displayed above `LiveConversionBarView`.
 * Optionally exposes quick `｜分割` / `結合` boundary actions at the top of the popup.
 */
class CandidatePopupWindow(private val context: Context) {
    private var popup: PopupWindow? = null

    fun show(
        anchor: View,
        screenX: Int,
        candidates: List<CandidateItem>,
        canSplit: Boolean = false,
        canMergeRight: Boolean = false,
        onSplit: (() -> Unit)? = null,
        onMergeRight: (() -> Unit)? = null,
        onSelected: (String) -> Unit
    ) {
        dismiss()
        if (candidates.isEmpty() && !canSplit && !canMergeRight) return
        val density = context.resources.displayMetrics.density
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = RoundedPillDrawable(
                ContextCompat.getColor(context, R.color.th_popup_bg),
                12f * density
            )
            elevation = 8f * density
            val p = (6f * density).toInt()
            setPadding(p, p, p, p)
        }
        val fg = ContextCompat.getColor(context, R.color.th_key_fg)
        val sub = ContextCompat.getColor(context, R.color.th_key_sub)
        val accentBg = ContextCompat.getColor(context, R.color.th_key_accent_bg)
        val accentFg = ContextCompat.getColor(context, R.color.th_key_accent_fg)

        if ((canSplit && onSplit != null) || (canMergeRight && onMergeRight != null)) {
            val actionRow = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, 0, 0, (6f * density).toInt())
            }
            if (canSplit && onSplit != null) {
                actionRow.addView(TextView(context).apply {
                    text = "｜分割"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(accentFg)
                    background = RoundedPillDrawable(accentBg, 10f * density)
                    setPadding((10f * density).toInt(), (6f * density).toInt(), (10f * density).toInt(), (6f * density).toInt())
                    setOnClickListener {
                        dismiss()
                        onSplit()
                    }
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = if (canMergeRight && onMergeRight != null) (4f * density).toInt() else 0
                })
            }
            if (canMergeRight && onMergeRight != null) {
                actionRow.addView(TextView(context).apply {
                    text = "結合"
                    textSize = 12f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    setTextColor(accentFg)
                    background = RoundedPillDrawable(accentBg, 10f * density)
                    setPadding((10f * density).toInt(), (6f * density).toInt(), (10f * density).toInt(), (6f * density).toInt())
                    setOnClickListener {
                        dismiss()
                        onMergeRight()
                    }
                }, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginStart = if (canSplit && onSplit != null) (4f * density).toInt() else 0
                })
            }
            container.addView(actionRow)
        }

        for (c in candidates.take(12)) {
            val row = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                val ph = (12f * density).toInt()
                val pv = (8f * density).toInt()
                setPadding(ph, pv, ph, pv)
                setOnClickListener {
                    dismiss()
                    onSelected(c.text)
                }
            }
            val label = TextView(context).apply {
                text = c.text
                textSize = 17f
                setTextColor(fg)
            }
            val badge = TextView(context).apply {
                text = c.source
                textSize = 10f
                setTextColor(sub)
                setPadding((8f * density).toInt(), 0, 0, 0)
            }
            row.addView(label, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            row.addView(badge)
            container.addView(row)
        }

        val scroll = ScrollView(context).apply {
            addView(container)
        }
        val maxH = TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, 240f, context.resources.displayMetrics
        ).toInt()
        val widthPx = TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, 212f, context.resources.displayMetrics
        ).toInt()

        scroll.measure(
            View.MeasureSpec.makeMeasureSpec(widthPx, View.MeasureSpec.AT_MOST),
            View.MeasureSpec.makeMeasureSpec(maxH, View.MeasureSpec.AT_MOST)
        )
        val h = scroll.measuredHeight.coerceAtMost(maxH)

        val loc = IntArray(2)
        anchor.getLocationOnScreen(loc)
        val x = (screenX - widthPx / 2).coerceAtLeast(8)
        val y = (loc[1] - h - (4f * density).toInt()).coerceAtLeast(8)

        popup = PopupWindow(scroll, widthPx, h, true).apply {
            setBackgroundDrawable(ColorDrawable(Color.TRANSPARENT))
            isOutsideTouchable = true
            showAtLocation(anchor, Gravity.NO_GRAVITY, x, y)
        }
    }

    fun dismiss() {
        popup?.dismiss()
        popup = null
    }
}
