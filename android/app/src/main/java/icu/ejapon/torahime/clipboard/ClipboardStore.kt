package icu.ejapon.torahime.clipboard

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Build
import icu.ejapon.torahime.settings.PrefsStore

/**
 * Manages Android ClipboardManager listening + persistent history backed by `PrefsStore`
 * and `ClipboardHistoryLogic`. Skips sensitive clips, disabled mode, and incognito mode.
 */
class ClipboardStore(
    private val context: Context,
    private val prefs: PrefsStore
) {
    private val clipboardManager = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
    private var lastCapturedStamp: String? = null
    private var listening = false

    private val listener = ClipboardManager.OnPrimaryClipChangedListener {
        syncFromSystemClipboard()
    }

    fun startListening() {
        if (listening) return
        clipboardManager?.addPrimaryClipChangedListener(listener)
        listening = true
        syncFromSystemClipboard()
    }

    fun stopListening() {
        if (!listening) return
        clipboardManager?.removePrimaryClipChangedListener(listener)
        listening = false
    }

    fun syncFromSystemClipboard() {
        if (!prefs.clipboardEnabled || prefs.incognitoMode) return
        val cm = clipboardManager ?: return
        val clip = runCatching { cm.primaryClip }.getOrNull() ?: return
        val desc = clip.description ?: return

        // Skip password/sensitive clips flagged by Android 13+.
        val isSensitive = desc.extras?.getBoolean(EXTRA_IS_SENSITIVE, false) == true
        if (isSensitive || clip.itemCount == 0) return

        val item: ClipData.Item = clip.getItemAt(0)
        val raw = runCatching { item.coerceToText(context)?.toString() }.getOrNull().orEmpty()
        if (raw.isBlank()) return

        val clipTime = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) desc.timestamp else 0L
        val stamp = "${clipTime}_${raw.hashCode()}"
        if (stamp == lastCapturedStamp) return
        lastCapturedStamp = stamp

        val now = System.currentTimeMillis()
        val policy = prefs.clipboardPolicy()
        val current = ClipboardHistoryLogic.fromJson(prefs.clipboardEntriesJson)
        val updated = ClipboardHistoryLogic.recordCopy(current, raw, policy, now)
        prefs.clipboardEntriesJson = ClipboardHistoryLogic.toJson(updated)
    }

    fun getEntries(): List<ClipboardEntry> {
        val now = System.currentTimeMillis()
        val policy = prefs.clipboardPolicy()
        val current = ClipboardHistoryLogic.fromJson(prefs.clipboardEntriesJson)
        val pruned = ClipboardHistoryLogic.prune(current, policy, now)
        if (pruned.size != current.size) {
            prefs.clipboardEntriesJson = ClipboardHistoryLogic.toJson(pruned)
        }
        return pruned
    }

    fun togglePin(id: String): List<ClipboardEntry> {
        val now = System.currentTimeMillis()
        val policy = prefs.clipboardPolicy()
        val updated = ClipboardHistoryLogic.togglePin(getEntries(), id, policy, now)
        prefs.clipboardEntriesJson = ClipboardHistoryLogic.toJson(updated)
        return updated
    }

    fun delete(id: String): List<ClipboardEntry> {
        val updated = ClipboardHistoryLogic.deleteItem(getEntries(), id)
        prefs.clipboardEntriesJson = ClipboardHistoryLogic.toJson(updated)
        return updated
    }

    fun clearUnpinned(): List<ClipboardEntry> {
        val updated = ClipboardHistoryLogic.clearUnpinned(getEntries())
        prefs.clipboardEntriesJson = ClipboardHistoryLogic.toJson(updated)
        return updated
    }

    fun clearAll() {
        prefs.clipboardEntriesJson = "[]"
    }

    companion object {
        private const val EXTRA_IS_SENSITIVE = "android.content.extra.IS_SENSITIVE"
    }
}
