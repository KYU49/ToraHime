package icu.ejapon.torahime.ui

import android.content.Context
import android.graphics.Color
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
 * Selecting an alternate candidate notifies the Rust engine as an explicit user correction
 * so Nagamochi caches an LRU post-correction state snapshot.
 */
class CandidatePopupWindow(private val context: Context) {
    private var popup: PopupWindow? = null

    fun show(
        anchor: View,
        screenX: Int,
        candidates: List<CandidateItem>,
        onSelected: (String) -> Unit
    ) {
        dismiss()
        if (candidates.isEmpty()) return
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
            TypedValue.COMPLEX_UNIT_DIP, 220f, context.resources.displayMetrics
        ).toInt()
        val widthPx = TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP, 200f, context.resources.displayMetrics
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
