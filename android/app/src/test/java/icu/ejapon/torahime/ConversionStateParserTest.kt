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
        // Legacy JSON without cursor/frozen/locked fields falls back cleanly to tail positions and false.
        assertEquals(4, st.cursorReadingPos)
        assertEquals(3, st.cursorDisplayPos)
        assertEquals(0, st.frozenReadingLen)
        assertEquals(false, st.segments[0].locked)

        val extended = """
            {
              "mode": "hybrid",
              "reading": "きょうはいい",
              "display_text": "今日はいい",
              "segmented_text": "今日|は|いい",
              "segments": [
                {"reading_start":0,"reading_end":3,"reading":"きょう","surface":"今日","display_start":0,"display_end":2,"locked":true},
                {"reading_start":3,"reading_end":4,"reading":"は","surface":"は","display_start":2,"display_end":3,"locked":false},
                {"reading_start":4,"reading_end":6,"reading":"いい","surface":"いい","display_start":3,"display_end":5,"locked":false}
              ],
              "cursor_reading_pos": 3,
              "cursor_display_pos": 2,
              "frozen_reading_len": 3
            }
        """.trimIndent()
        val stExt = ConversionStateParser.parseLiveState(extended)
        assertTrue(stExt.segments[0].locked)
        assertEquals(false, stExt.segments[1].locked)
        assertEquals(3, stExt.cursorReadingPos)
        assertEquals(2, stExt.cursorDisplayPos)
        assertEquals(3, stExt.frozenReadingLen)
    }

    @Test
    fun assetLayoutsKeepLockedGlobeAndFullWidthSymbolsLongPressEmoji() {
        val l12File = File("src/main/assets/layouts/default_12key.json")
        val l12EnFile = File("src/main/assets/layouts/default_12key_en.json")
        val lqFile = File("src/main/assets/layouts/default_qwerty.json")
        val lqcFile = File("src/main/assets/layouts/compact_qwerty.json")
        assertTrue("missing default_12key.json asset", l12File.exists())
        assertTrue("missing default_12key_en.json asset", l12EnFile.exists())
        assertTrue("missing default_qwerty.json asset", lqFile.exists())
        assertTrue("missing compact_qwerty.json asset", lqcFile.exists())

        val l12 = ConversionStateParser.parseLayout(l12File.readText())
        val l12En = ConversionStateParser.parseLayout(l12EnFile.readText())
        val lq = ConversionStateParser.parseLayout(lqFile.readText())
        val lqc = ConversionStateParser.parseLayout(lqcFile.readText())

        for (lay in listOf(l12, l12En, lq, lqc)) {
            val g = lay.globeRect()
            assertNotNull("missing globe key in ${lay.id}", g)
            assertEquals(0.0f, g!!.x, 1e-4f)
            assertEquals(0.75f, g.y, 1e-4f)
            assertEquals(0.20f, g.w, 1e-4f)
            assertEquals(0.25f, g.h, 1e-4f)
            assertEquals("あa", lay.findKey("globe")?.label)
        }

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

    @Test
    fun parsesKeyPolygonsWithVerticesCentroidAndRotation() {
        val json = """
            [
              {
                "key_id": "ka",
                "centroid": [0.51, 0.14],
                "bounds": [0.40, 0.00, 0.62, 0.26],
                "vertices": [[0.40, 0.00], [0.62, 0.00], [0.62, 0.26], [0.40, 0.26]],
                "flick_boundaries": [0.85, 2.40, -2.30, -0.70],
                "rotation_rad": 0.18
              }
            ]
        """.trimIndent()
        val polys = ConversionStateParser.parsePolygons(json)
        assertEquals(1, polys.size)
        val p = polys[0]
        assertEquals("ka", p.keyId)
        assertEquals(4, p.vertices.size)
        assertEquals(0.51f, p.centroid.first, 1e-4f)
        assertEquals(0.14f, p.centroid.second, 1e-4f)
        assertEquals(0.18f, p.rotationRad, 1e-4f)
        assertEquals(0.85f, p.flickBoundaries[0], 1e-4f)
    }
}
