package icu.ejapon.torahime.settings

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Outline
import android.graphics.Rect
import android.os.Build
import android.util.TypedValue
import android.view.MotionEvent
import android.view.VelocityTracker
import android.view.View
import android.view.ViewConfiguration
import android.view.ViewGroup
import android.view.ViewOutlineProvider
import android.view.animation.PathInterpolator
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.SeekBar
import android.widget.Switch
import kotlin.math.abs
import kotlin.math.roundToLong

/**
 * Master-detail sliding container:
 * - Left pane renders the persistent icon rail plus category headings.
 * - Right elevated detail drawer peeks from the right edge when retracted (`progress = 0f`)
 *   and slides left over the headings when open (`progress = 1f`), leaving only the icon rail.
 */
class SettingsRailDrawerLayout(context: Context) : FrameLayout(context) {

    val railWidthPx: Int = dp(64)
    val desiredPeekWidthPx: Int = dp(52)
    val minPeekWidthPx: Int = dp(32)
    private val cornerRadiusPx: Int = dp(22)
    private val grabEdgeSlopPx: Int = dp(28)

    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private val flingThresholdPxPerSec = dp(360).toFloat()

    private var menuPane: View? = null
    private var detailDrawer: View? = null
    private var metrics = DrawerMetrics(railWidthPx, desiredPeekWidthPx, 0, 0)

    private var progressValue: Float = 0f
    private var targetOpen: Boolean = false
    private var animator: ValueAnimator? = null

    private var downX = 0f
    private var downY = 0f
    private var downRawX = 0f
    private var downRawY = 0f
    private var dragStartProgress = 0f
    private var dragStartOpen = false
    private var startedOnPeek = false
    private var isDragging = false
    private var verticalScrollLocked = false
    private var velocityTracker: VelocityTracker? = null
    private val locBuffer = IntArray(2)

    var onProgressChanged: ((Float) -> Unit)? = null
    var onDrawerStateChanged: ((Boolean) -> Unit)? = null

    var progress: Float
        get() = progressValue
        set(value) {
            val clamped = value.coerceIn(0f, 1f)
            progressValue = clamped
            applyTranslation()
            onProgressChanged?.invoke(clamped)
        }

    val isDrawerOpen: Boolean
        get() = targetOpen

    fun attachPanes(menu: View, detail: View) {
        removeAllViews()
        menuPane = menu
        detailDrawer = detail

        detail.elevation = dp(12).toFloat()
        detail.outlineProvider = object : ViewOutlineProvider() {
            override fun getOutline(view: View, outline: Outline) {
                outline.setRoundRect(
                    0,
                    0,
                    view.width + cornerRadiusPx,
                    view.height,
                    cornerRadiusPx.toFloat()
                )
            }
        }
        detail.clipToOutline = true

        addView(menu, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        addView(detail, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        requestLayout()
    }

    fun setDrawerOpen(open: Boolean, animate: Boolean = true) {
        val stateChanged = targetOpen != open
        targetOpen = open
        if (stateChanged) {
            onDrawerStateChanged?.invoke(open)
        }
        updateGestureExclusion()

        val dest = if (open) 1f else 0f
        animator?.cancel()
        if (!animate || abs(dest - progressValue) < 0.001f) {
            progress = dest
            return
        }

        val start = progressValue
        val dist = abs(dest - start)
        val duration = (160L + (100f * dist).roundToLong()).coerceIn(160L, 260L)
        animator = ValueAnimator.ofFloat(start, dest).apply {
            this.duration = duration
            interpolator = PathInterpolator(0.2f, 0f, 0f, 1f)
            addUpdateListener { anim ->
                progress = anim.animatedValue as Float
            }
            start()
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val totalW = MeasureSpec.getSize(widthMeasureSpec)
        val totalH = MeasureSpec.getSize(heightMeasureSpec)
        val innerW = (totalW - paddingLeft - paddingRight).coerceAtLeast(0)
        val innerH = (totalH - paddingTop - paddingBottom).coerceAtLeast(0)

        metrics = SettingsDrawerMath.computeMetrics(
            totalWidthPx = innerW,
            railWidthPx = railWidthPx,
            desiredPeekPx = desiredPeekWidthPx,
            minPeekPx = minPeekWidthPx
        )

        menuPane?.measure(
            MeasureSpec.makeMeasureSpec(innerW, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec(innerH, MeasureSpec.EXACTLY)
        )
        detailDrawer?.measure(
            MeasureSpec.makeMeasureSpec(metrics.detailWidthPx, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec(innerH, MeasureSpec.EXACTLY)
        )
        setMeasuredDimension(totalW, totalH)
    }

    override fun onLayout(changed: Boolean, left: Int, top: Int, right: Int, bottom: Int) {
        val innerW = (right - left - paddingLeft - paddingRight).coerceAtLeast(0)
        val innerH = (bottom - top - paddingTop - paddingBottom).coerceAtLeast(0)

        menuPane?.layout(
            paddingLeft,
            paddingTop,
            paddingLeft + innerW,
            paddingTop + innerH
        )
        detailDrawer?.layout(
            paddingLeft + metrics.railWidthPx,
            paddingTop,
            paddingLeft + innerW,
            paddingTop + innerH
        )
        applyTranslation()
        updateGestureExclusion()
    }

    override fun onInterceptTouchEvent(ev: MotionEvent): Boolean {
        val detail = detailDrawer ?: return false
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = ev.x
                downY = ev.y
                downRawX = ev.rawX
                downRawY = ev.rawY
                isDragging = false
                verticalScrollLocked = false
                startedOnPeek = false
                dragStartProgress = progressValue
                dragStartOpen = progressValue >= 0.5f

                initVelocityTracker(ev)

                val visualDrawerLeft = paddingLeft + metrics.railWidthPx + detail.translationX
                if (progressValue < 0.5f && ev.x >= visualDrawerLeft) {
                    animator?.cancel()
                    startedOnPeek = true
                    return true
                }
                return false
            }

            MotionEvent.ACTION_MOVE -> {
                velocityTracker?.addMovement(ev)
                if (verticalScrollLocked) return false

                val dx = ev.x - downX
                val dy = ev.y - downY
                if (progressValue < 0.5f) {
                    if (abs(dy) > touchSlop && abs(dy) >= abs(dx)) {
                        verticalScrollLocked = true
                        return false
                    }
                    if (dx < -touchSlop && abs(dx) > abs(dy) * 1.25f) {
                        startDrag()
                        return true
                    }
                } else {
                    if (abs(dy) > touchSlop && abs(dy) > abs(dx) * 1.1f) {
                        verticalScrollLocked = true
                        return false
                    }
                    if (dx > touchSlop && abs(dx) > abs(dy) * 1.25f) {
                        val inGrabEdge = downX < paddingLeft + metrics.railWidthPx + grabEdgeSlopPx
                        if (inGrabEdge || !isInsideHorizontalInteractiveControl(detail, downRawX, downRawY)) {
                            startDrag()
                            return true
                        }
                    }
                }
                return false
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                recycleVelocityTracker()
                return false
            }
        }
        return false
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(ev: MotionEvent): Boolean {
        if (detailDrawer == null) return false
        when (ev.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                initVelocityTracker(ev)
                return startedOnPeek || isDragging
            }

            MotionEvent.ACTION_MOVE -> {
                velocityTracker?.addMovement(ev)
                val dx = ev.x - downX
                val dy = ev.y - downY
                if (!isDragging && abs(dx) > touchSlop && abs(dx) > abs(dy)) {
                    startDrag()
                }
                if (isDragging) {
                    progress = SettingsDrawerMath.progressForDrag(
                        startProgress = dragStartProgress,
                        deltaXPx = dx,
                        maxOffsetPx = metrics.maxOffsetPx
                    )
                    return true
                }
                return startedOnPeek
            }

            MotionEvent.ACTION_UP -> {
                velocityTracker?.addMovement(ev)
                velocityTracker?.computeCurrentVelocity(1000)
                val vx = velocityTracker?.xVelocity ?: 0f
                val wasPeekTap = startedOnPeek && !isDragging
                val wasDragging = isDragging
                isDragging = false
                startedOnPeek = false
                recycleVelocityTracker()

                if (wasPeekTap) {
                    setDrawerOpen(true, animate = true)
                    return true
                }
                if (wasDragging) {
                    val shouldOpen = SettingsDrawerMath.resolveSettleOpen(
                        currentProgress = progressValue,
                        velocityXPxPerSec = vx,
                        flingThresholdPxPerSec = flingThresholdPxPerSec,
                        startedOpen = dragStartOpen
                    )
                    setDrawerOpen(shouldOpen, animate = true)
                    return true
                }
                return false
            }

            MotionEvent.ACTION_CANCEL -> {
                val wasDragging = isDragging
                isDragging = false
                startedOnPeek = false
                recycleVelocityTracker()
                if (wasDragging) {
                    setDrawerOpen(targetOpen, animate = true)
                    return true
                }
                return false
            }
        }
        return super.onTouchEvent(ev)
    }

    override fun onDetachedFromWindow() {
        animator?.cancel()
        animator = null
        recycleVelocityTracker()
        super.onDetachedFromWindow()
    }

    private fun startDrag() {
        animator?.cancel()
        isDragging = true
        dragStartProgress = progressValue
        dragStartOpen = progressValue >= 0.5f
        parent?.requestDisallowInterceptTouchEvent(true)
    }

    private fun applyTranslation() {
        val detail = detailDrawer ?: return
        detail.translationX = SettingsDrawerMath.translationXForProgress(progressValue, metrics.maxOffsetPx)
    }

    private fun updateGestureExclusion() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return
        if (width <= 0 || height <= 0 || targetOpen || metrics.peekWidthPx <= 0) {
            systemGestureExclusionRects = emptyList()
            return
        }
        val innerH = (height - paddingTop - paddingBottom).coerceAtLeast(0)
        val stripH = minOf(dp(180), innerH)
        val centerY = paddingTop + innerH / 2
        val rect = Rect(
            (width - metrics.peekWidthPx).coerceAtLeast(0),
            (centerY - stripH / 2).coerceAtLeast(0),
            width,
            (centerY + stripH / 2).coerceAtMost(height)
        )
        systemGestureExclusionRects = listOf(rect)
    }

    private fun initVelocityTracker(ev: MotionEvent) {
        recycleVelocityTracker()
        velocityTracker = VelocityTracker.obtain().also { it.addMovement(ev) }
    }

    private fun recycleVelocityTracker() {
        velocityTracker?.recycle()
        velocityTracker = null
    }

    private fun isInsideHorizontalInteractiveControl(root: View, rawX: Float, rawY: Float): Boolean {
        if (root.visibility != View.VISIBLE) return false
        root.getLocationOnScreen(locBuffer)
        val left = locBuffer[0].toFloat()
        val top = locBuffer[1].toFloat()
        val right = left + root.width
        val bottom = top + root.height
        if (rawX < left || rawX > right || rawY < top || rawY > bottom) return false

        if (root is Switch || root is SeekBar) return true
        if (root is EditText && root.canScrollHorizontally(-1)) return true

        if (root is ViewGroup) {
            for (i in root.childCount - 1 downTo 0) {
                if (isInsideHorizontalInteractiveControl(root.getChildAt(i), rawX, rawY)) {
                    return true
                }
            }
        }
        return false
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()
}
