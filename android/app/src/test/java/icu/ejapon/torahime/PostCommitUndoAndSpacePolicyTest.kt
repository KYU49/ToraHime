package icu.ejapon.torahime

import icu.ejapon.torahime.model.ComposingSpaceAction
import icu.ejapon.torahime.model.EngineMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class PostCommitUndoAndSpacePolicyTest {

    @Test
    fun postCommitUndoStackPreservesLifoOrderAndEnforcesCap() {
        val stack = PostCommitUndoStack(maxEntries = 3)
        assertTrue(stack.isEmpty())
        assertNull(stack.pop())

        val e1 = PostCommitUndoEntry.CommittedPhrase("今日", 0)
        val e2 = PostCommitUndoEntry.DirectInsert(" ", 2)
        val e3 = PostCommitUndoEntry.DeletedText("あ", forward = false, approxPos = 3)
        val e4 = PostCommitUndoEntry.CommittedPhrase("天気", 3)

        stack.push(e1)
        stack.push(e2)
        stack.push(e3)
        stack.push(e4) // evicts e1

        assertEquals(3, stack.size)
        assertTrue(stack.isNotEmpty())
        assertEquals(e4, stack.peek())
        assertEquals(e4, stack.pop())
        assertEquals(e3, stack.pop())
        assertEquals(e2, stack.pop())
        assertTrue(stack.isEmpty())
    }

    @Test
    fun findSpanInEditorHandlesCursorMovesShiftsAndExternalDeletes() {
        // Cursor right after committed phrase
        assertEquals(
            2,
            PostCommitUndoStack.findSpanInEditor(
                editorText = "あいうえお",
                baseOffset = 0,
                cursorAbs = 4,
                target = "うえ",
                approxStart = 2
            )
        )

        // Cursor moved to start of editor (exact approxStart hit)
        assertEquals(
            2,
            PostCommitUndoStack.findSpanInEditor(
                editorText = "あいうえお",
                baseOffset = 0,
                cursorAbs = 0,
                target = "うえ",
                approxStart = 2
            )
        )

        // Text shifted earlier by prepending characters — picks nearest occurrence to approxStart
        assertEquals(
            6,
            PostCommitUndoStack.findSpanInEditor(
                editorText = "abXXcdab",
                baseOffset = 0,
                cursorAbs = 2,
                target = "ab",
                approxStart = 5
            )
        )

        // Non-zero baseOffset window
        assertEquals(
            12,
            PostCommitUndoStack.findSpanInEditor(
                editorText = "ドロワーは",
                baseOffset = 10,
                cursorAbs = 15,
                target = "ワー",
                approxStart = 12
            )
        )

        // Externally deleted
        assertEquals(
            -1,
            PostCommitUndoStack.findSpanInEditor(
                editorText = "こんにちは",
                baseOffset = 0,
                cursorAbs = 5,
                target = "さようなら",
                approxStart = 0
            )
        )
    }

    @Test
    fun composingSpaceActionDefaultsToInsertSpaceAndParsesAllModes() {
        assertEquals(ComposingSpaceAction.INSERT_SPACE, ComposingSpaceAction.fromWire(null))
        assertEquals(ComposingSpaceAction.INSERT_SPACE, ComposingSpaceAction.fromWire("unknown"))
        assertEquals(6, ComposingSpaceAction.entries.size)
        for (action in ComposingSpaceAction.entries) {
            assertEquals(action, ComposingSpaceAction.fromWire(action.wireName))
        }
        assertTrue(EngineMode.TORAHIME_ENGINE_ONLY.isRwkvDirect())
        assertTrue(EngineMode.NAGAMOCHI_ONLY.isRwkvDirect())
        assertFalse(EngineMode.HYBRID.isRwkvDirect())
        assertFalse(EngineMode.MITSUME_ONLY.isRwkvDirect())
        assertFalse(EngineMode.LEXICON_ONLY.isRwkvDirect())
    }

    @Test
    fun settingsAndImeWireSpaceActionAndComposingArrowJumps() {
        val settingsSrc = File("src/main/java/icu/ejapon/torahime/settings/SettingsActivity.kt").readText()
        assertTrue(settingsSrc.contains("composingSpaceAction"))
        assertTrue(settingsSrc.contains("ComposingSpaceAction.entries"))

        val imeSrc = File("src/main/java/icu/ejapon/torahime/ToraHimeImeService.kt").readText()
        assertTrue(imeSrc.contains("postCommitUndoStack"))
        assertTrue(imeSrc.contains("moveCursor(-1_000_000)"))
        assertTrue(imeSrc.contains("moveCursor(1_000_000)"))
        assertTrue(imeSrc.contains("dropLastCommitSnapshot"))
        assertTrue(imeSrc.contains("prefs.composingSpaceAction"))
    }
}
