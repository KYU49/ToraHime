package icu.ejapon.torahime.clipboard

import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

enum class ClipboardLimitMode(val wireName: String, val label: String) {
    DURATION("duration", "期間で保存"),
    COUNT("count", "個数で制限");

    companion object {
        fun fromWire(value: String?): ClipboardLimitMode =
            entries.firstOrNull { it.wireName == value } ?: DURATION
    }
}

data class ClipboardPolicy(
    val mode: ClipboardLimitMode = ClipboardLimitMode.DURATION,
    val retentionMinutes: Long = 1440L,
    val maxItems: Int = 20
) {
    fun summaryText(): String = when (mode) {
        ClipboardLimitMode.DURATION -> when (retentionMinutes) {
            60L -> "1時間"
            1440L -> "24時間"
            10080L -> "7日間"
            43200L -> "30日間"
            else -> "${retentionMinutes}分"
        }
        ClipboardLimitMode.COUNT -> "最大${maxItems}件"
    }
}

data class ClipboardEntry(
    val id: String,
    val text: String,
    val timestampMs: Long,
    val pinned: Boolean
)

/**
 * Pure Kotlin clipboard history logic supporting retention duration OR max count limits,
 * while ALWAYS preserving pinned entries for long-term storage (JVM-testable).
 */
object ClipboardHistoryLogic {
    private const val DURATION_SAFETY_CAP = 200

    fun prune(
        entries: List<ClipboardEntry>,
        policy: ClipboardPolicy,
        nowMs: Long
    ): List<ClipboardEntry> {
        val pinned = entries.filter { it.pinned }.sortedByDescending { it.timestampMs }
        val unpinnedAll = entries.filter { !it.pinned }.sortedByDescending { it.timestampMs }
        val unpinnedKept = when (policy.mode) {
            ClipboardLimitMode.DURATION -> {
                val maxAgeMs = policy.retentionMinutes.coerceAtLeast(1L) * 60_000L
                unpinnedAll.filter { nowMs - it.timestampMs <= maxAgeMs }.take(DURATION_SAFETY_CAP)
            }
            ClipboardLimitMode.COUNT -> {
                unpinnedAll.take(policy.maxItems.coerceAtLeast(1))
            }
        }
        return pinned + unpinnedKept
    }

    fun recordCopy(
        entries: List<ClipboardEntry>,
        text: String,
        policy: ClipboardPolicy,
        nowMs: Long
    ): List<ClipboardEntry> {
        if (text.isBlank()) return prune(entries, policy, nowMs)
        val existing = entries.firstOrNull { it.text == text }
        val updated = if (existing != null) {
            entries.map {
                if (it.id == existing.id) it.copy(timestampMs = nowMs) else it
            }
        } else {
            entries + ClipboardEntry(
                id = UUID.randomUUID().toString(),
                text = text,
                timestampMs = nowMs,
                pinned = false
            )
        }
        return prune(updated, policy, nowMs)
    }

    fun togglePin(
        entries: List<ClipboardEntry>,
        id: String,
        policy: ClipboardPolicy,
        nowMs: Long
    ): List<ClipboardEntry> {
        val updated = entries.map { e ->
            if (e.id == id) {
                val nextPin = !e.pinned
                // Refresh timestamp on unpin so it doesn't vanish abruptly before the user notices.
                e.copy(pinned = nextPin, timestampMs = if (!nextPin) nowMs else e.timestampMs)
            } else {
                e
            }
        }
        return prune(updated, policy, nowMs)
    }

    fun deleteItem(entries: List<ClipboardEntry>, id: String): List<ClipboardEntry> =
        entries.filterNot { it.id == id }

    fun clearUnpinned(entries: List<ClipboardEntry>): List<ClipboardEntry> =
        entries.filter { it.pinned }

    fun toJson(entries: List<ClipboardEntry>): String {
        val arr = JSONArray()
        for (e in entries) {
            arr.put(
                JSONObject().apply {
                    put("id", e.id)
                    put("text", e.text)
                    put("timestamp_ms", e.timestampMs)
                    put("pinned", e.pinned)
                }
            )
        }
        return arr.toString()
    }

    fun fromJson(json: String?): List<ClipboardEntry> {
        if (json.isNullOrBlank()) return emptyList()
        val arr = runCatching { JSONArray(json) }.getOrNull() ?: return emptyList()
        val out = ArrayList<ClipboardEntry>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.optJSONObject(i) ?: continue
            val text = o.optString("text")
            if (text.isEmpty()) continue
            out.add(
                ClipboardEntry(
                    id = o.optString("id").ifEmpty { UUID.randomUUID().toString() },
                    text = text,
                    timestampMs = o.optLong("timestamp_ms", 0L),
                    pinned = o.optBoolean("pinned", false)
                )
            )
        }
        return out
    }
}
