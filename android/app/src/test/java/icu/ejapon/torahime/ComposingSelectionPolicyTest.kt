package icu.ejapon.torahime

import icu.ejapon.torahime.ComposingSelectionPolicy.SelectionAction
import org.junit.Assert.assertEquals
import org.junit.Test

class ComposingSelectionPolicyTest {

    @Test
    fun ignoresExactSelfUpdateAndInFlightKeystrokes() {
        assertEquals(
            SelectionAction.Ignore,
            ComposingSelectionPolicy.decide(
                oldSelStart = 3, oldSelEnd = 3,
                newSelStart = 5, newSelEnd = 5,
                candidatesStart = 2, candidatesEnd = 5,
                displayText = "今日は",
                lastComposingStart = 2,
                lastSetComposingLen = 3,
                lastSetComposingCursor = 3,
                expectingSelfUpdate = true,
                nowMs = 1000L,
                selfUpdateIgnoreUntilMs = 0L,
                inFlightKeystrokes = 0
            )
        )

        assertEquals(
            SelectionAction.Ignore,
            ComposingSelectionPolicy.decide(
                oldSelStart = 4, oldSelEnd = 4,
                newSelStart = 6, newSelEnd = 6,
                candidatesStart = 2, candidatesEnd = 5,
                displayText = "今日は",
                lastComposingStart = 2,
                lastSetComposingLen = 3,
                lastSetComposingCursor = 2,
                expectingSelfUpdate = false,
                nowMs = 1000L,
                selfUpdateIgnoreUntilMs = 0L,
                inFlightKeystrokes = 1
            )
        )
    }

    @Test
    fun syncsCursorInsideComposingSpanWithoutCommitting() {
        val action = ComposingSelectionPolicy.decide(
            oldSelStart = 6, oldSelEnd = 6,
            newSelStart = 4, newSelEnd = 4,
            candidatesStart = 2, candidatesEnd = 6,
            displayText = "今日はいい",
            lastComposingStart = 2,
            lastSetComposingLen = 5,
            lastSetComposingCursor = 5,
            expectingSelfUpdate = false,
            nowMs = 2000L,
            selfUpdateIgnoreUntilMs = 1000L,
            inFlightKeystrokes = 0
        )
        assertEquals(SelectionAction.SyncCursor(2), action)
    }

    @Test
    fun reattachesWhenAppDropsComposingMetadataButTextMatches() {
        val action = ComposingSelectionPolicy.decide(
            oldSelStart = 7, oldSelEnd = 7,
            newSelStart = 4, newSelEnd = 4,
            candidatesStart = -1, candidatesEnd = -1,
            displayText = "今日はいい",
            lastComposingStart = 2,
            lastSetComposingLen = 5,
            lastSetComposingCursor = 5,
            expectingSelfUpdate = false,
            nowMs = 2000L,
            selfUpdateIgnoreUntilMs = 1000L,
            inFlightKeystrokes = 0,
            editorTextLength = 10,
            extractedSliceMatchesDisplay = true
        )
        assertEquals(SelectionAction.ReattachAndSyncCursor(2), action)
    }

    @Test
    fun cancelsComposingWhenEditorClearedOrMovedOutside() {
        assertEquals(
            SelectionAction.CancelComposing(finishInIc = false),
            ComposingSelectionPolicy.decide(
                oldSelStart = 5, oldSelEnd = 5,
                newSelStart = 0, newSelEnd = 0,
                candidatesStart = -1, candidatesEnd = -1,
                displayText = "こんにちは",
                lastComposingStart = 0,
                lastSetComposingLen = 5,
                lastSetComposingCursor = 5,
                expectingSelfUpdate = false,
                nowMs = 2000L,
                selfUpdateIgnoreUntilMs = 1000L,
                inFlightKeystrokes = 0,
                editorTextLength = 0
            )
        )

        assertEquals(
            SelectionAction.CancelComposing(finishInIc = true),
            ComposingSelectionPolicy.decide(
                oldSelStart = 5, oldSelEnd = 5,
                newSelStart = 12, newSelEnd = 12,
                candidatesStart = 2, candidatesEnd = 7,
                displayText = "こんにちは",
                lastComposingStart = 2,
                lastSetComposingLen = 5,
                lastSetComposingCursor = 5,
                expectingSelfUpdate = false,
                nowMs = 2000L,
                selfUpdateIgnoreUntilMs = 1000L,
                inFlightKeystrokes = 0
            )
        )
    }

    @Test
    fun computesReconvertComposingStartFromPreBatchCursor() {
        // "テスト " has length 4 and cursor at 4 -> composing starts at 0 (not 1).
        assertEquals(0, ComposingSelectionPolicy.computeReconvertComposingStart(4, 4))
        // Mid-document "あいうテスト " -> cursor at 7, deleted 4 -> starts at 3.
        assertEquals(3, ComposingSelectionPolicy.computeReconvertComposingStart(7, 4))
        // Invalid or unavailable offsets return -1.
        assertEquals(-1, ComposingSelectionPolicy.computeReconvertComposingStart(null, 4))
        assertEquals(-1, ComposingSelectionPolicy.computeReconvertComposingStart(2, 4))
        assertEquals(-1, ComposingSelectionPolicy.computeReconvertComposingStart(4, 0))
    }
}
