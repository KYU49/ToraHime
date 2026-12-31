package icu.ejapon.torahime

import icu.ejapon.torahime.clipboard.ClipboardEntry
import icu.ejapon.torahime.clipboard.ClipboardHistoryLogic
import icu.ejapon.torahime.clipboard.ClipboardLimitMode
import icu.ejapon.torahime.clipboard.ClipboardPolicy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ClipboardHistoryLogicTest {

    @Test
    fun durationPolicyExpiresOldUnpinnedButKeepsPinnedLongTerm() {
        val now = 10_000_000_000L
        val oldMs = now - 30L * 24L * 60L * 60_000L // 30 days ago
        val freshMs = now - 10L * 60_000L // 10 min ago
        val policy = ClipboardPolicy(mode = ClipboardLimitMode.DURATION, retentionMinutes = 60L)

        val entries = listOf(
            ClipboardEntry("p1", "長期保存ピン", oldMs, pinned = true),
            ClipboardEntry("u_old", "古いコピー", oldMs, pinned = false),
            ClipboardEntry("u_new", "新しいコピー", freshMs, pinned = false)
        )
        val pruned = ClipboardHistoryLogic.prune(entries, policy, now)
        assertEquals(listOf("p1", "u_new"), pruned.map { it.id })
    }

    @Test
    fun countPolicyCapsUnpinnedButKeepsAllPinned() {
        val now = 1_000_000L
        val policy = ClipboardPolicy(mode = ClipboardLimitMode.COUNT, maxItems = 2)
        val entries = listOf(
            ClipboardEntry("p1", "固定1", now - 9000, pinned = true),
            ClipboardEntry("p2", "固定2", now - 8000, pinned = true),
            ClipboardEntry("u1", "最新", now - 100, pinned = false),
            ClipboardEntry("u2", "2番目", now - 200, pinned = false),
            ClipboardEntry("u3", "あふれる", now - 300, pinned = false)
        )
        val pruned = ClipboardHistoryLogic.prune(entries, policy, now)
        assertEquals(listOf("p2", "p1", "u1", "u2"), pruned.map { it.id })
    }

    @Test
    fun duplicateCopyPreservesPinClearUnpinnedAndJsonRoundtrip() {
        val now = 5_000_000L
        val policy = ClipboardPolicy(mode = ClipboardLimitMode.COUNT, maxItems = 10)
        var list = ClipboardHistoryLogic.recordCopy(emptyList(), "こんにちは", policy, now - 1000)
        val id = list.first().id
        list = ClipboardHistoryLogic.togglePin(list, id, policy, now - 900)
        list = ClipboardHistoryLogic.recordCopy(list, "こんにちは", policy, now)
        assertEquals(1, list.size)
        assertTrue(list.first().pinned)
        assertEquals(now, list.first().timestampMs)

        list = ClipboardHistoryLogic.recordCopy(list, "一時メモ", policy, now + 10)
        val cleared = ClipboardHistoryLogic.clearUnpinned(list)
        assertEquals(listOf("こんにちは"), cleared.map { it.text })

        val roundtrip = ClipboardHistoryLogic.fromJson(ClipboardHistoryLogic.toJson(list))
        assertEquals(list, roundtrip)
    }
}
