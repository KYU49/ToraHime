package icu.ejapon.torahime

import icu.ejapon.torahime.model.ConversionStateParser
import icu.ejapon.torahime.model.FlickDirection
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ConversionStateParserTest {

    @Test
    fun parsesLiveConversionStateJson() {
        val json = """
            {
              "mode": "hybrid",
              "reading": "きょうは",
              "raw_romaji": "kyouha",
              "display_text": "今日は",
              "segmented_text": "今日|は",
              "segments": [
                {"reading_start":0,"reading_end":3,"reading":"きょう","surface":"今日","display_start":0,"display_end":2},
                {"reading_start":3,"reading_end":4,"reading":"は","surface":"は","display_start":2,"display_end":3}
              ],
              "used_mitsume_neural": true,
              "used_nagamochi": true,
              "used_correction_rag": false,
              "latency_us": 18200,
              "english_suggestion": "hello"
            }
        """.trimIndent()
        val st = ConversionStateParser.parseLiveState(json)
        assertEquals("hybrid", st.mode)
        assertEquals("今日は", st.displayText)
        assertEquals(2, st.segments.size)
        assertEquals("hello", st.englishSuggestion)
        assertTrue(st.usedMitsumeNeural && st.usedNagamochi)
    }

    @Test
    fun assetLayoutsKeepLockedGlobeAndFullWidthSymbolsLongPressEmoji() {
        val l12File = File("src/main/assets/layouts/default_12key.json")
        val lqFile = File("src/main/assets/layouts/default_qwerty.json")
        assertTrue("missing default_12key.json asset", l12File.exists())
        assertTrue("missing default_qwerty.json asset", lqFile.exists())

        val l12 = ConversionStateParser.parseLayout(l12File.readText())
        val lq = ConversionStateParser.parseLayout(lqFile.readText())

        val g12 = l12.globeRect()
        val gq = lq.globeRect()
        assertNotNull(g12)
        assertNotNull(gq)
        assertEquals(0.0f, g12!!.x, 1e-4f)
        assertEquals(0.75f, g12.y, 1e-4f)
        assertEquals(0.20f, g12.w, 1e-4f)
        assertEquals(0.25f, g12.h, 1e-4f)
        assertEquals(g12.x, gq!!.x, 1e-4f)
        assertEquals(g12.y, gq.y, 1e-4f)
        assertEquals(g12.w, gq.w, 1e-4f)
        assertEquals(g12.h, gq.h, 1e-4f)

        val sym = l12.keys.firstOrNull { it.tap.type == "open_symbols" }
        assertNotNull("expected ☆123 key on 12-key layout", sym)
        assertEquals(0.20f, sym!!.rect.w, 1e-4f)
        assertEquals("open_emoji", sym.longPress?.type)

        // Ensure assigning an empty flick slot round-trips cleanly.
        val updated = ConversionStateParser.assignFlickSlotInJson(
            l12File.readText(),
            "ya",
            FlickDirection.LEFT,
            "「"
        )
        val parsed = ConversionStateParser.parseLayout(updated)
        assertEquals("「", parsed.findKey("ya")?.flick?.left?.value)
    }
}
