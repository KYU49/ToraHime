package icu.ejapon.torahime

import kotlin.math.abs

/**
 * Pure Kotlin multi-step undo stack for post-commit editor actions.
 * Keeps Undo (`戻す`) usable even after subsequent cursor moves, spaces, newlines,
 * symbol/emoji/English inserts, deletions, or panel switches.
 */
sealed class PostCommitUndoEntry {
    data class CommittedPhrase(val text: String, val approxStart: Int) : PostCommitUndoEntry()
    data class DirectInsert(val text: String, val approxStart: Int) : PostCommitUndoEntry()
    data class DeletedText(val text: String, val forward: Boolean, val approxPos: Int) : PostCommitUndoEntry()
}

class PostCommitUndoStack(private val maxEntries: Int = 24) {
    private val stack = ArrayDeque<PostCommitUndoEntry>()

    val size: Int get() = stack.size

    fun isEmpty(): Boolean = stack.isEmpty()

    fun isNotEmpty(): Boolean = stack.isNotEmpty()

    fun push(entry: PostCommitUndoEntry) {
        if (maxEntries <= 0) return
        while (stack.size >= maxEntries) {
            stack.removeFirst()
        }
        stack.addLast(entry)
    }

    fun pop(): PostCommitUndoEntry? = if (stack.isEmpty()) null else stack.removeLast()

    fun peek(): PostCommitUndoEntry? = stack.lastOrNull()

    fun clear() {
        stack.clear()
    }

    companion object {
        /**
         * Locates `target` inside `editorText` (starting at `baseOffset`), returning its absolute
         * start index or `-1` if it no longer exists in the editor.
         */
        fun findSpanInEditor(
            editorText: String,
            baseOffset: Int,
            cursorAbs: Int,
            target: String,
            approxStart: Int
        ): Int {
            if (target.isEmpty() || editorText.length < target.length) return -1

            // 1. Fast path: exact recorded absolute start.
            if (approxStart >= baseOffset) {
                val relApprox = approxStart - baseOffset
                if (relApprox >= 0 && relApprox + target.length <= editorText.length &&
                    editorText.regionMatches(relApprox, target, 0, target.length)
                ) {
                    return approxStart
                }
            }

            // 2. Fast path: immediately before cursor when no start anchor was recorded.
            if (approxStart < 0 && cursorAbs >= baseOffset + target.length) {
                val relEnd = cursorAbs - baseOffset
                val relStart = relEnd - target.length
                if (relStart >= 0 && relEnd <= editorText.length &&
                    editorText.regionMatches(relStart, target, 0, target.length)
                ) {
                    return baseOffset + relStart
                }
            }

            // 3. Fallback: nearest matching occurrence to the recorded anchor (or cursor - target.length).
            val anchor = if (approxStart >= 0) {
                approxStart
            } else {
                (cursorAbs - target.length).coerceAtLeast(0)
            }
            var bestAbs = -1
            var bestDist = Int.MAX_VALUE
            var searchFrom = 0
            while (searchFrom <= editorText.length - target.length) {
                val idx = editorText.indexOf(target, startIndex = searchFrom)
                if (idx < 0) break
                val candAbs = baseOffset + idx
                val dist = abs(candAbs - anchor)
                if (dist < bestDist) {
                    bestDist = dist
                    bestAbs = candAbs
                }
                searchFrom = idx + 1
            }
            return bestAbs
        }
    }
}
