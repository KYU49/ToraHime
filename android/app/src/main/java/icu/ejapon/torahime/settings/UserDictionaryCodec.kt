package icu.ejapon.torahime.settings

import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.Charset
import java.nio.charset.CodingErrorAction
import java.util.zip.ZipInputStream

/**
 * Pure Kotlin parser/serializer for Mozc TSV, Gboard Dictionary v2 TSV (including `.zip`),
 * and SKK dictionaries with multi-charset auto-detection (UTF-8, UTF-16LE/BE, Shift_JIS/MS932, EUC-JP).
 */
object UserDictionaryCodec {

    data class UserDictRow(
        var reading: String,
        var surface: String,
        var pos: String,
        var comment: String
    ) {
        val isSuppression: Boolean get() = pos == "抑制単語"
    }

    private val BCP47_LANG_RE = Regex("^[a-zA-Z]{2,3}(-[a-zA-Z0-9]{2,8})*$")
    private val SKK_LINE_RE = Regex("""^(\S+)\s+/(.*)/$""")

    fun abbreviatePos(pos: String): String {
        val p = pos.trim()
        return when {
            p == "名詞" -> "名"
            p == "固有名詞" -> "固有"
            p == "人名" -> "人名"
            p == "地名" -> "地名"
            p == "組織" -> "組織"
            p == "感動詞" -> "感動"
            p == "顔文字" -> "顔"
            p == "短縮よみ" -> "短縮"
            p == "抑制単語" -> "抑制"
            p == "助数詞" -> "助数"
            p == "サジェストのみ" -> "補完"
            p.startsWith("動詞") -> "動"
            p.startsWith("形容詞") -> "形"
            p == "副詞" -> "副"
            p == "アルファベット" -> "英"
            p.isEmpty() -> "名"
            else -> p.take(2)
        }
    }

    fun parseImportBytes(bytes: ByteArray): List<UserDictRow> {
        if (bytes.isEmpty()) return emptyList()
        if (isZip(bytes)) {
            val out = ArrayList<UserDictRow>()
            ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
                while (true) {
                    val entry = zis.nextEntry ?: break
                    val name = entry.name
                    val base = name.substringAfterLast('/')
                    if (!entry.isDirectory &&
                        !name.startsWith("__MACOSX/") &&
                        !base.startsWith("._") &&
                        (name.endsWith(".txt", true) ||
                            name.endsWith(".tsv", true) ||
                            name.endsWith(".dict", true) ||
                            base.contains("SKK-JISYO", true) ||
                            !base.contains('.'))
                    ) {
                        val content = zis.readBytes()
                        if (content.isNotEmpty()) {
                            out.addAll(parseDictionaryText(decodeText(content)))
                        }
                    }
                    zis.closeEntry()
                }
            }
            return out
        }
        return parseDictionaryText(decodeText(bytes))
    }

    fun parseDictionaryText(rawText: String): List<UserDictRow> {
        val text = rawText.removePrefix("\uFEFF")
        val out = ArrayList<UserDictRow>()
        var isGboardV2 = false
        for (rawLine in text.lineSequence()) {
            val line = rawLine.trimEnd('\r')
            val trimmed = line.trim()
            if (trimmed.isEmpty()) continue
            if (trimmed.startsWith("#")) {
                if (trimmed.contains("Gboard Dictionary", ignoreCase = true)) {
                    isGboardV2 = true
                }
                continue
            }
            if (trimmed.startsWith(";;")) {
                // SKK comment line
                continue
            }
            if (line.contains('\t')) {
                val cols = line.split('\t')
                if (cols.size < 2) continue
                val reading = cols[0].trim()
                val surface = cols[1].trim()
                if (reading.isEmpty() || surface.isEmpty()) continue

                val col2 = cols.getOrNull(2)?.trim().orEmpty()
                val looksLikeGboardLang = isGboardV2 || (cols.size >= 4 && BCP47_LANG_RE.matches(col2))
                val pos: String
                val comment: String
                if (looksLikeGboardLang) {
                    pos = cols.getOrNull(3)?.trim().orEmpty().ifEmpty { "名詞" }
                    comment = cols.getOrNull(4)?.trim().orEmpty()
                } else {
                    pos = col2.ifEmpty { "名詞" }
                    comment = cols.getOrNull(3)?.trim().orEmpty()
                }
                out.add(UserDictRow(reading, surface, pos, comment))
            } else {
                // SKK dictionary entry: `reading /cand1;annot/cand2/`
                val m = SKK_LINE_RE.matchEntire(trimmed) ?: continue
                val reading = m.groupValues[1].trim()
                if (reading.isEmpty()) continue
                // Skip okuri-ari entries (trailing ASCII letter after kana).
                if (reading.length >= 2 && reading.last() in 'a'..'z' && reading[reading.length - 2].code > 0x7F) {
                    continue
                }
                val body = m.groupValues[2]
                for (tok in body.split('/')) {
                    if (tok.isEmpty()) continue
                    val semiIdx = tok.indexOf(';')
                    val surface = (if (semiIdx >= 0) tok.substring(0, semiIdx) else tok).trim()
                    val annot = if (semiIdx >= 0) tok.substring(semiIdx + 1).trim() else ""
                    if (surface.isEmpty() || surface.startsWith("(") && surface.endsWith(")")) continue
                    out.add(UserDictRow(reading, surface, "名詞", annot))
                }
            }
        }
        return out
    }

    fun serializeMozcTsv(rows: List<UserDictRow>): String {
        val sb = StringBuilder(rows.size * 24)
        for (e in rows) {
            sb.append(e.reading).append('\t').append(e.surface).append('\t').append(e.pos)
            if (e.comment.isNotEmpty()) {
                sb.append('\t').append(e.comment)
            }
            sb.append('\n')
        }
        return sb.toString()
    }

    fun mergeDeduplicated(existing: List<UserDictRow>, incoming: List<UserDictRow>): List<UserDictRow> {
        val seen = LinkedHashMap<Pair<String, String>, UserDictRow>(existing.size + incoming.size)
        for (row in existing) {
            seen[row.reading to row.surface] = row
        }
        for (row in incoming) {
            val key = row.reading to row.surface
            if (!seen.containsKey(key)) {
                seen[key] = row
            }
        }
        return ArrayList(seen.values)
    }

    fun decodeText(bytes: ByteArray): String {
        if (bytes.size >= 3 &&
            bytes[0] == 0xEF.toByte() &&
            bytes[1] == 0xBB.toByte() &&
            bytes[2] == 0xBF.toByte()
        ) {
            return String(bytes, 3, bytes.size - 3, Charsets.UTF_8)
        }
        if (bytes.size >= 2) {
            if (bytes[0] == 0xFF.toByte() && bytes[1] == 0xFE.toByte()) {
                return String(bytes, 2, bytes.size - 2, Charsets.UTF_16LE)
            }
            if (bytes[0] == 0xFE.toByte() && bytes[1] == 0xFF.toByte()) {
                return String(bytes, 2, bytes.size - 2, Charsets.UTF_16BE)
            }
        }
        tryDecodeStrict(bytes, Charsets.UTF_8)?.let { return it }

        // Check SKK coding header comment before falling back across legacy JP encodings.
        val asciiHead = String(bytes, 0, minOf(bytes.size, 256), Charsets.ISO_8859_1)
        val headerOrder = when {
            asciiHead.contains("euc-jp", true) || asciiHead.contains("euc-japan", true) ->
                listOf("EUC-JP", "windows-31j", "Shift_JIS")
            asciiHead.contains("shift_jis", true) || asciiHead.contains("sjis", true) || asciiHead.contains("cp932", true) ->
                listOf("windows-31j", "Shift_JIS", "EUC-JP")
            asciiHead.contains("utf-8", true) ->
                listOf("UTF-8", "EUC-JP", "windows-31j", "Shift_JIS")
            else ->
                listOf("EUC-JP", "windows-31j", "Shift_JIS")
        }
        for (name in headerOrder) {
            val cs = runCatching { Charset.forName(name) }.getOrNull() ?: continue
            tryDecodeStrict(bytes, cs)?.let { return it }
        }
        return String(bytes, Charsets.UTF_8)
    }

    private fun isZip(bytes: ByteArray): Boolean =
        bytes.size >= 4 &&
            bytes[0] == 0x50.toByte() &&
            bytes[1] == 0x4B.toByte() &&
            (bytes[2] == 0x03.toByte() || bytes[2] == 0x05.toByte() || bytes[2] == 0x07.toByte()) &&
            (bytes[3] == 0x04.toByte() || bytes[3] == 0x06.toByte() || bytes[3] == 0x08.toByte())

    private fun tryDecodeStrict(bytes: ByteArray, cs: Charset): String? {
        return try {
            val decoder = cs.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
            decoder.decode(ByteBuffer.wrap(bytes)).toString()
        } catch (_: CharacterCodingException) {
            null
        }
    }
}
