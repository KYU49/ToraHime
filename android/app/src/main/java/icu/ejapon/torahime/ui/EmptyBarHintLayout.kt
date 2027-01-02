package icu.ejapon.torahime.ui

enum class EmptyBarHintMode {
    JAPANESE,
    TWELVE_KEY_EN,
    QWERTY_EN
}

data class EmptyBarHintSpec(
    val singleLine: String,
    val line1: String,
    val line2: String
)

/**
 * Pure layout resolver for the empty-state hint displayed in `LiveConversionBarView`.
 * Keeps hints unclipped on narrow viewports (e.g. when `戻す` is visible or on large font scales)
 * by wrapping onto two rows and shrinking down to `minTextSizePx` before ever ellipsizing.
 */
object EmptyBarHintLayout {

    data class ResolvedHint(
        val lines: List<String>,
        val textSizePx: Float,
        val needsEllipsis: Boolean
    )

    fun hintSpec(mode: EmptyBarHintMode): EmptyBarHintSpec = when (mode) {
        EmptyBarHintMode.JAPANESE -> EmptyBarHintSpec(
            singleLine = "上: 読みの区切り(｜) ／ 下: 変換タップ",
            line1 = "上: 読みの区切り(｜)",
            line2 = "下: 変換タップ"
        )
        EmptyBarHintMode.TWELVE_KEY_EN -> EmptyBarHintSpec(
            singleLine = "12キー英語 — あa長押しでQWERTY",
            line1 = "12キー英語",
            line2 = "あa長押しでQWERTY"
        )
        EmptyBarHintMode.QWERTY_EN -> EmptyBarHintSpec(
            singleLine = "QWERTY英語 — 🌐で日本語へ",
            line1 = "QWERTY英語",
            line2 = "🌐で日本語へ"
        )
    }

    fun resolve(
        spec: EmptyBarHintSpec,
        availableWidthPx: Float,
        availableHeightPx: Float,
        baseTextSizePx: Float,
        minTextSizePx: Float,
        lineGapPx: Float,
        measureWidthAtSize: (String, Float) -> Float,
        measureLineHeightAtSize: (Float) -> Float
    ): ResolvedHint {
        if (availableWidthPx <= 0f || availableHeightPx <= 0f) {
            return ResolvedHint(emptyList(), baseTextSizePx, false)
        }
        if (measureWidthAtSize(spec.singleLine, baseTextSizePx) <= availableWidthPx &&
            measureLineHeightAtSize(baseTextSizePx) <= availableHeightPx
        ) {
            return ResolvedHint(listOf(spec.singleLine), baseTextSizePx, false)
        }

        var targetSize = baseTextSizePx
        val maxW = maxOf(
            measureWidthAtSize(spec.line1, targetSize),
            measureWidthAtSize(spec.line2, targetSize)
        )
        if (maxW > availableWidthPx && maxW > 0f) {
            targetSize = minOf(targetSize, baseTextSizePx * (availableWidthPx / maxW))
        }
        val baseLineH = measureLineHeightAtSize(baseTextSizePx)
        if (baseLineH * 2f + lineGapPx > availableHeightPx && baseLineH > 0f) {
            val heightRatio = (availableHeightPx - lineGapPx).coerceAtLeast(1f) / (baseLineH * 2f)
            targetSize = minOf(targetSize, baseTextSizePx * heightRatio)
        }
        targetSize = targetSize.coerceAtLeast(minTextSizePx.coerceAtLeast(1f))

        val finalMaxW = maxOf(
            measureWidthAtSize(spec.line1, targetSize),
            measureWidthAtSize(spec.line2, targetSize)
        )
        return ResolvedHint(
            lines = listOf(spec.line1, spec.line2),
            textSizePx = targetSize,
            needsEllipsis = finalMaxW > availableWidthPx + 0.5f
        )
    }
}
