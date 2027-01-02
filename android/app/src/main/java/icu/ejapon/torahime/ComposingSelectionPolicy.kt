package icu.ejapon.torahime

/**
 * Pure Kotlin decision helper for `InputMethodService.onUpdateSelection` (JVM-testable).
 * Prevents spurious commits or cursor jumps while editing inside an active composing span
 * and detects apps that silently clear the editor (e.g., chat Send button).
 */
object ComposingSelectionPolicy {

    sealed class SelectionAction {
        data object Ignore : SelectionAction()
        data class SyncCursor(val relPos: Int) : SelectionAction()
        data class ReattachAndSyncCursor(val relPos: Int) : SelectionAction()
        data class CancelComposing(val finishInIc: Boolean) : SelectionAction()
    }

    fun decide(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
        displayText: String,
        lastComposingStart: Int,
        lastSetComposingLen: Int,
        lastSetComposingCursor: Int,
        expectingSelfUpdate: Boolean,
        nowMs: Long,
        selfUpdateIgnoreUntilMs: Long,
        inFlightKeystrokes: Int,
        editorTextLength: Int? = null,
        extractedSliceMatchesDisplay: Boolean = false
    ): SelectionAction {
        if (displayText.isEmpty()) {
            return SelectionAction.Ignore
        }

        // 1. Editor cleared externally (e.g., chat Send destroyed/emptied the input box).
        if (editorTextLength == 0) {
            return SelectionAction.CancelComposing(finishInIc = false)
        }

        // 2. Exact match with our own last `setComposingText` / `setSelection`.
        val expectedCursorAbs = if (candidatesStart >= 0 && lastSetComposingCursor >= 0) {
            candidatesStart + lastSetComposingCursor
        } else {
            candidatesEnd
        }
        if (expectingSelfUpdate &&
            newSelStart == newSelEnd &&
            candidatesStart >= 0 &&
            candidatesEnd >= 0 &&
            (candidatesEnd - candidatesStart) == lastSetComposingLen &&
            newSelStart == expectedCursorAbs
        ) {
            return SelectionAction.Ignore
        }

        // 3. In-flight keystroke or self-update debounce window: ignore stale async callbacks
        //    as long as the cursor stays near the composing range.
        val maxKnownLen = maxOf(displayText.length, lastSetComposingLen.coerceAtLeast(0))
        val approxStart = if (candidatesStart >= 0) candidatesStart else lastComposingStart
        if ((nowMs < selfUpdateIgnoreUntilMs || inFlightKeystrokes > 0) &&
            newSelStart == newSelEnd &&
            approxStart >= 0 &&
            newSelStart in approxStart..(approxStart + maxKnownLen + 4)
        ) {
            return SelectionAction.Ignore
        }

        // 4. Cursor sits inside the active composing span reported by the app.
        if (candidatesStart >= 0 && candidatesEnd >= candidatesStart) {
            if (newSelStart >= candidatesStart && newSelEnd <= candidatesEnd) {
                return if (newSelStart == newSelEnd) {
                    val relPos = (newSelStart - candidatesStart).coerceIn(0, displayText.length)
                    if (relPos == lastSetComposingCursor) SelectionAction.Ignore
                    else SelectionAction.SyncCursor(relPos)
                } else {
                    SelectionAction.Ignore
                }
            }
            return SelectionAction.CancelComposing(finishInIc = true)
        }

        // 5. App dropped the composing span metadata on tap, yet text still matches at `lastComposingStart`.
        if (candidatesStart < 0 &&
            newSelStart == newSelEnd &&
            lastComposingStart >= 0 &&
            extractedSliceMatchesDisplay &&
            newSelStart in lastComposingStart..(lastComposingStart + displayText.length)
        ) {
            val relPos = (newSelStart - lastComposingStart).coerceIn(0, displayText.length)
            return SelectionAction.ReattachAndSyncCursor(relPos)
        }

        // 6. Genuine external cursor move outside the composing span.
        return SelectionAction.CancelComposing(finishInIc = true)
    }

    /**
     * Computes the composing span start offset from the cursor position captured *before*
     * `beginBatchEdit()` deletes `deletedLength` characters (e.g. committed text + trailing space).
     */
    fun computeReconvertComposingStart(absCursorBefore: Int?, deletedLength: Int): Int {
        if (absCursorBefore == null || deletedLength <= 0 || absCursorBefore < deletedLength) {
            return -1
        }
        return absCursorBefore - deletedLength
    }
}
