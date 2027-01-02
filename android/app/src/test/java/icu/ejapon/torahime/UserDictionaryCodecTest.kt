package icu.ejapon.torahime

import icu.ejapon.torahime.settings.UserDictionaryCodec
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.charset.Charset
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class UserDictionaryCodecTest {

    @Test
    fun abbreviatesCommonPosTags() {
        assertEquals("名", UserDictionaryCodec.abbreviatePos("名詞"))
        assertEquals("固有", UserDictionaryCodec.abbreviatePos("固有名詞"))
        assertEquals("抑制", UserDictionaryCodec.abbreviatePos("抑制単語"))
        assertEquals("短縮", UserDictionaryCodec.abbreviatePos("短縮よみ"))
        assertEquals("助数", UserDictionaryCodec.abbreviatePos("助数詞"))
        assertEquals("顔", UserDictionaryCodec.abbreviatePos("顔文字"))
        assertEquals("動", UserDictionaryCodec.abbreviatePos("動詞一段"))
        assertEquals("形", UserDictionaryCodec.abbreviatePos("形容詞"))
        assertEquals("英", UserDictionaryCodec.abbreviatePos("アルファベット"))
        assertEquals("名", UserDictionaryCodec.abbreviatePos(""))
    }

    @Test
    fun parsesGboardV2ZipSkippingMacosxArtifacts() {
        val dictText = "\uFEFF# Gboard Dictionary version:2\n" +
            "なぎ\t凪\tja-JP\t抑制単語\n" +
            "めあど\ttest@example.com\tja-JP\t短縮よみ\n" +
            "かげつれい\tヶ月齢\tja-JP\t助数詞\n"

        val baos = ByteArrayOutputStream()
        ZipOutputStream(baos).use { zos ->
            zos.putNextEntry(ZipEntry("__MACOSX/._dictionary.txt"))
            zos.write("ignored\tignored\tja-JP\t名詞\n".toByteArray(Charsets.UTF_8))
            zos.closeEntry()

            zos.putNextEntry(ZipEntry("dictionary.txt"))
            zos.write(dictText.toByteArray(Charsets.UTF_8))
            zos.closeEntry()
        }

        val rows = UserDictionaryCodec.parseImportBytes(baos.toByteArray())
        assertEquals(3, rows.size)
        assertEquals("なぎ", rows[0].reading)
        assertEquals("凪", rows[0].surface)
        assertEquals("抑制単語", rows[0].pos)
        assertTrue(rows[0].isSuppression)
        assertEquals("短縮よみ", rows[1].pos)
        assertEquals("助数詞", rows[2].pos)
    }

    @Test
    fun parsesMozcTsvSkkShiftJisEucJpAndDeduplicatesOnMerge() {
        val mozc = "ぴかちゅう\tピカチュウ\t固有名詞\tポケモン\n"
        val mozcRows = UserDictionaryCodec.parseImportBytes(mozc.toByteArray(Charsets.UTF_8))
        assertEquals(1, mozcRows.size)
        assertEquals("固有名詞", mozcRows[0].pos)
        assertEquals("ポケモン", mozcRows[0].comment)

        // SKK with trailing space + annotation
        val skk = ";; okuri-ari entries.\n" +
            "ぴかちゅう /ピカチュウ;電気ねずみ/Pikachu/   \n"
        val skkRows = UserDictionaryCodec.parseImportBytes(skk.toByteArray(Charset.forName("EUC-JP")))
        assertEquals(2, skkRows.size)
        assertEquals("ピカチュウ", skkRows[0].surface)
        assertEquals("電気ねずみ", skkRows[0].comment)
        assertEquals("Pikachu", skkRows[1].surface)

        // Shift_JIS TSV
        val sjisBytes = "みーむ\tミーム\t名詞\n".toByteArray(Charset.forName("windows-31j"))
        val sjisRows = UserDictionaryCodec.parseImportBytes(sjisBytes)
        assertEquals(1, sjisRows.size)
        assertEquals("ミーム", sjisRows[0].surface)

        // Merge deduplicates by (reading, surface), preserving existing row metadata.
        val merged = UserDictionaryCodec.mergeDeduplicated(mozcRows, skkRows + sjisRows)
        assertEquals(3, merged.size)
        assertEquals("固有名詞", merged[0].pos)
        assertEquals("Pikachu", merged[1].surface)
        assertEquals("ミーム", merged[2].surface)
    }

    @Test
    fun streamConvertFileToMozcTsvMatchesInMemoryParsing() {
        val tmpDir = kotlin.io.path.createTempDirectory("torahime_codec_test").toFile()
        try {
            val outFile = java.io.File(tmpDir, "out.tsv")

            // 1. UTF-8 SKK (jawiki format)
            val skkUtf8 = ";; okuri-nasi entries.\n" +
                "とらひめ /寅姫/ToraHime;IME/\n" +
                "ああかいぐん /あゝ海軍/\n" +
                "おくr /送る/\n"
            val fUtf8 = java.io.File(tmpDir, "skk_utf8.txt").apply { writeBytes(skkUtf8.toByteArray(Charsets.UTF_8)) }
            val n1 = UserDictionaryCodec.streamConvertFileToMozcTsv(fUtf8, outFile)
            val expected1 = UserDictionaryCodec.serializeMozcTsv(UserDictionaryCodec.parseImportBytes(fUtf8.readBytes()))
            assertEquals(3, n1)
            assertEquals(expected1, outFile.readText(Charsets.UTF_8))

            // 2. EUC-JP SKK
            val skkEuc = ";; -*- coding: euc-jp -*-\n" +
                "とうきょう /東京;首都/Tokyo/\n"
            val fEuc = java.io.File(tmpDir, "skk_euc.txt").apply { writeBytes(skkEuc.toByteArray(Charset.forName("EUC-JP"))) }
            val n2 = UserDictionaryCodec.streamConvertFileToMozcTsv(fEuc, outFile)
            val expected2 = UserDictionaryCodec.serializeMozcTsv(UserDictionaryCodec.parseImportBytes(fEuc.readBytes()))
            assertEquals(2, n2)
            assertEquals(expected2, outFile.readText(Charsets.UTF_8))

            // 3. Mozc TSV
            val mozc = "しんご\t新語\t名詞\tテスト\n"
            val fMozc = java.io.File(tmpDir, "mozc.tsv").apply { writeBytes(mozc.toByteArray(Charsets.UTF_8)) }
            val n3 = UserDictionaryCodec.streamConvertFileToMozcTsv(fMozc, outFile)
            assertEquals(1, n3)
            assertEquals(mozc, outFile.readText(Charsets.UTF_8))

            // 4. ZIP archive
            val fZip = java.io.File(tmpDir, "dict.zip")
            ZipOutputStream(fZip.outputStream()).use { zos ->
                zos.putNextEntry(ZipEntry("__MACOSX/._skip.txt"))
                zos.write("ignored\tignored\t名詞\n".toByteArray(Charsets.UTF_8))
                zos.closeEntry()
                zos.putNextEntry(ZipEntry("jawiki.txt"))
                zos.write(skkUtf8.toByteArray(Charsets.UTF_8))
                zos.closeEntry()
            }
            val n4 = UserDictionaryCodec.streamConvertFileToMozcTsv(fZip, outFile)
            assertEquals(3, n4)
            assertEquals(expected1, outFile.readText(Charsets.UTF_8))
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun supportsEmptyReadingKaomojiAndExtractsDistinctSurfaces() {
        val tsv = "\t( ˘ω˘ )\t顔文字\tねむい\n" +
            "かお\t(・∀・)\t顔文字\n" +
            "\t( ˘ω˘ )\t顔文字\n" +
            "\t無視名詞\t名詞\n" +
            "# Gboard Dictionary version:2\n" +
            "\tヽ(・∀・)ノ\tja-JP\t顔文字\tうれしい\n"
        val rows = UserDictionaryCodec.parseDictionaryText(tsv)
        assertEquals(4, rows.size)
        assertEquals("", rows[0].reading)
        assertEquals("( ˘ω˘ )", rows[0].surface)
        assertTrue(rows[0].isKaomoji)
        assertEquals("ねむい", rows[0].comment)
        assertEquals("かお", rows[1].reading)
        assertEquals("ヽ(・∀・)ノ", rows[3].surface)
        assertTrue(rows[3].isKaomoji)

        val serialized = UserDictionaryCodec.serializeMozcTsv(rows)
        assertTrue(serialized.contains("\t( ˘ω˘ )\t顔文字\tねむい\n"))
        assertTrue(!serialized.contains("無視名詞"))

        val extracted = UserDictionaryCodec.extractKaomojiSurfaces(tsv)
        assertEquals(listOf("( ˘ω˘ )", "(・∀・)", "ヽ(・∀・)ノ"), extracted)
    }
}
