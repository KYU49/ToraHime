package icu.ejapon.torahime.settings

import java.io.BufferedInputStream
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.Charset
import java.nio.charset.CodingErrorAction
import java.util.zip.ZipInputStream

/**
 * Pure Kotlin parser/serializer for Mozc TSV, Gboard Dictionary v2 TSV (including `.zip`),
 * and SKK dictionaries with multi-charset auto-detection (UTF-8, UTF-16LE/BE, Shift_JIS/MS932, EUC-JP)
 * plus low-heap streaming file conversion for large auto-updated dictionaries (e.g. `SKK-JISYO.jawiki`).
 */
object UserDictionaryCodec {

    data class UserDictRow(
        var reading: String,
        var surface: String,
        var pos: String,
        var comment: String
    ) {
        val isSuppression: Boolean get() = pos == "抑制単語"
        val isKaomoji: Boolean get() = pos == "顔文字"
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

    fun isZipHead(head: ByteArray): Boolean =
        head.size >= 4 &&
            head[0] == 0x50.toByte() &&
            head[1] == 0x4B.toByte() &&
            (head[2] == 0x03.toByte() || head[2] == 0x05.toByte() || head[2] == 0x07.toByte()) &&
            (head[3] == 0x04.toByte() || head[3] == 0x06.toByte() || head[3] == 0x08.toByte())

    private fun isQualifyingZipEntry(name: String, isDir: Boolean): Boolean {
        val base = name.substringAfterLast('/')
        return !isDir &&
            !name.startsWith("__MACOSX/") &&
            !base.startsWith("._") &&
            (name.endsWith(".txt", true) ||
                name.endsWith(".tsv", true) ||
                name.endsWith(".dict", true) ||
                base.contains("SKK-JISYO", true) ||
                !base.contains('.'))
    }

    fun parseImportBytes(bytes: ByteArray): List<UserDictRow> {
        if (bytes.isEmpty()) return emptyList()
        if (isZipHead(bytes)) {
            val out = ArrayList<UserDictRow>()
            ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
                while (true) {
                    val entry = zis.nextEntry ?: break
                    if (isQualifyingZipEntry(entry.name, entry.isDirectory)) {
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

    /**
     * Parses a single Mozc TSV, Gboard v2 TSV, or SKK line and invokes [out] for each entry found.
     * Returns the updated `isGboardV2` flag so streaming callers preserve header state across lines.
     */
    fun parseLineInto(
        rawLine: String,
        isGboardV2: Boolean,
        out: (reading: String, surface: String, pos: String, comment: String) -> Unit
    ): Boolean {
        var gboard = isGboardV2
        val line = rawLine.removePrefix("\uFEFF").trimEnd('\r')
        val trimmed = line.trim()
        if (trimmed.isEmpty()) return gboard
        if (trimmed.startsWith("#")) {
            if (trimmed.contains("Gboard Dictionary", ignoreCase = true)) {
                gboard = true
            }
            return gboard
        }
        if (trimmed.startsWith(";;")) {
            return gboard
        }
        if (line.contains('\t')) {
            val cols = line.split('\t')
            if (cols.size < 2) return gboard
            val reading = cols[0].trim()
            val surface = cols[1].trim()
            if (surface.isEmpty()) return gboard

            val col2 = cols.getOrNull(2)?.trim().orEmpty()
            val looksLikeGboardLang = gboard || (cols.size >= 4 && BCP47_LANG_RE.matches(col2))
            val pos: String
            val comment: String
            if (looksLikeGboardLang) {
                pos = cols.getOrNull(3)?.trim().orEmpty().ifEmpty { "名詞" }
                comment = cols.getOrNull(4)?.trim().orEmpty()
            } else {
                pos = col2.ifEmpty { "名詞" }
                comment = cols.getOrNull(3)?.trim().orEmpty()
            }
            if (reading.isEmpty() && pos != "顔文字" && pos != "抑制単語") return gboard
            out(reading, surface, pos, comment)
        } else {
            val m = SKK_LINE_RE.matchEntire(trimmed) ?: return gboard
            val reading = m.groupValues[1].trim()
            if (reading.isEmpty()) return gboard
            // Skip okuri-ari entries (trailing ASCII letter after kana).
            if (reading.length >= 2 && reading.last() in 'a'..'z' && reading[reading.length - 2].code > 0x7F) {
                return gboard
            }
            val body = m.groupValues[2]
            for (tok in body.split('/')) {
                if (tok.isEmpty()) continue
                val semiIdx = tok.indexOf(';')
                val surface = (if (semiIdx >= 0) tok.substring(0, semiIdx) else tok).trim()
                val annot = if (semiIdx >= 0) tok.substring(semiIdx + 1).trim() else ""
                if (surface.isEmpty() || (surface.startsWith("(") && surface.endsWith(")"))) continue
                out(reading, surface, "名詞", annot)
            }
        }
        return gboard
    }

    fun parseDictionaryText(rawText: String): List<UserDictRow> {
        val text = rawText.removePrefix("\uFEFF")
        val out = ArrayList<UserDictRow>()
        var isGboardV2 = false
        for (rawLine in text.lineSequence()) {
            isGboardV2 = parseLineInto(rawLine, isGboardV2) { r, s, p, c ->
                out.add(UserDictRow(r, s, p, c))
            }
        }
        return out
    }

    /**
     * Streams [inputFile] (Mozc TSV, Gboard v2 TSV, SKK, or ZIP of those) directly into normalized
     * UTF-8 Mozc TSV at [outputFile] using constant heap (<1 MB even for 30 MB / 650k-line files).
     * Returns the number of normalized entries written.
     */
    fun streamConvertFileToMozcTsv(inputFile: File, outputFile: File): Int {
        val head = readHeadBytes(inputFile, 8192)
        if (head.isEmpty()) return 0
        var written = 0

        BufferedWriter(
            OutputStreamWriter(FileOutputStream(outputFile), Charsets.UTF_8),
            64 * 1024
        ).use { writer ->
            val emit: (String, String, String, String) -> Unit = { r, s, p, c ->
                writer.write(r)
                writer.write('\t'.code)
                writer.write(s)
                writer.write('\t'.code)
                writer.write(p)
                if (c.isNotEmpty()) {
                    writer.write('\t'.code)
                    writer.write(c)
                }
                writer.write('\n'.code)
                written++
            }

            if (isZipHead(head)) {
                ZipInputStream(BufferedInputStream(FileInputStream(inputFile), 64 * 1024)).use { zis ->
                    while (true) {
                        val entry = zis.nextEntry ?: break
                        if (isQualifyingZipEntry(entry.name, entry.isDirectory)) {
                            val bis = BufferedInputStream(zis, 64 * 1024)
                            bis.mark(8192)
                            val eHeadBuf = ByteArray(8192)
                            val eRead = readFullyUpTo(bis, eHeadBuf)
                            bis.reset()
                            if (eRead > 0) {
                                val cs = detectCharsetFromHead(eHeadBuf.copyOf(eRead))
                                val reader = BufferedReader(InputStreamReader(bis, cs), 64 * 1024)
                                var gboard = false
                                while (true) {
                                    val line = reader.readLine() ?: break
                                    gboard = parseLineInto(line, gboard, emit)
                                }
                            }
                        }
                        zis.closeEntry()
                    }
                }
            } else {
                val cs = detectCharsetFromHead(head)
                BufferedReader(
                    InputStreamReader(BufferedInputStream(FileInputStream(inputFile), 64 * 1024), cs),
                    64 * 1024
                ).use { reader ->
                    var gboard = false
                    while (true) {
                        val line = reader.readLine() ?: break
                        gboard = parseLineInto(line, gboard, emit)
                    }
                }
            }
        }
        return written
    }

    fun detectCharsetFromHead(head: ByteArray): Charset {
        if (head.size >= 3 &&
            head[0] == 0xEF.toByte() &&
            head[1] == 0xBB.toByte() &&
            head[2] == 0xBF.toByte()
        ) {
            return Charsets.UTF_8
        }
        if (head.size >= 2) {
            if (head[0] == 0xFF.toByte() && head[1] == 0xFE.toByte()) {
                return Charsets.UTF_16LE
            }
            if (head[0] == 0xFE.toByte() && head[1] == 0xFF.toByte()) {
                return Charsets.UTF_16BE
            }
        }
        // Trim up to 3 trailing bytes in case an 8 KB chunk split a UTF-8 multibyte character.
        val utf8CheckLen = trimTrailingUtf8Continuation(head)
        if (utf8CheckLen > 0 && tryDecodeStrictSlice(head, utf8CheckLen, Charsets.UTF_8) != null) {
            return Charsets.UTF_8
        }
        val asciiHead = String(head, 0, minOf(head.size, 256), Charsets.ISO_8859_1)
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
            val trimmedLen = if (cs == Charsets.UTF_8) utf8CheckLen else trimTrailingHighBytes(head)
            if (trimmedLen > 0 && tryDecodeStrictSlice(head, trimmedLen, cs) != null) {
                return cs
            }
        }
        return Charsets.UTF_8
    }

    private fun trimTrailingUtf8Continuation(buf: ByteArray): Int {
        var len = buf.size
        var back = 0
        while (len > 0 && back < 4 && (buf[len - 1].toInt() and 0xC0) == 0x80) {
            len--
            back++
        }
        if (len > 0 && back < 4) {
            val lead = buf[len - 1].toInt() and 0xFF
            val expected = when {
                lead and 0xE0 == 0xC0 -> 2
                lead and 0xF0 == 0xE0 -> 3
                lead and 0xF8 == 0xF0 -> 4
                else -> 1
            }
            if (back + 1 < expected) {
                return len - 1
            }
        }
        return buf.size
    }

    private fun trimTrailingHighBytes(buf: ByteArray): Int {
        var len = buf.size
        if (len >= 16 && (buf[len - 1].toInt() and 0x80) != 0) {
            // Trim up to 16 bytes back to nearest ASCII delimiter when probing a truncated sample.
            var i = len - 1
            while (i > len - 16 && (buf[i].toInt() and 0x80) != 0) {
                i--
            }
            if (i > 0) len = i + 1
        }
        return len
    }

    private fun readHeadBytes(file: File, maxBytes: Int): ByteArray {
        FileInputStream(file).use { fis ->
            val buf = ByteArray(maxBytes)
            val n = readFullyUpTo(fis, buf)
            return if (n <= 0) ByteArray(0) else buf.copyOf(n)
        }
    }

    private fun readFullyUpTo(input: java.io.InputStream, buf: ByteArray): Int {
        var total = 0
        while (total < buf.size) {
            val r = input.read(buf, total, buf.size - total)
            if (r <= 0) break
            total += r
        }
        return total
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

    fun extractKaomojiSurfaces(tsv: String): List<String> {
        if (tsv.isBlank()) return emptyList()
        return parseDictionaryText(tsv)
            .filter { it.isKaomoji && it.surface.isNotEmpty() }
            .map { it.surface }
            .distinct()
            .toList()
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
        tryDecodeStrictSlice(bytes, bytes.size, Charsets.UTF_8)?.let { return it }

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
            tryDecodeStrictSlice(bytes, bytes.size, cs)?.let { return it }
        }
        return String(bytes, Charsets.UTF_8)
    }

    private fun tryDecodeStrictSlice(bytes: ByteArray, length: Int, cs: Charset): String? {
        return try {
            val decoder = cs.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
            decoder.decode(ByteBuffer.wrap(bytes, 0, length)).toString()
        } catch (_: CharacterCodingException) {
            null
        }
    }
}
