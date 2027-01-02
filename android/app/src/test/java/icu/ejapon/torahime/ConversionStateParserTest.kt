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
        val lpjFile = File("src/main/assets/layouts/pc_jis_qwerty.json")
        val lpuFile = File("src/main/assets/layouts/pc_us_qwerty.json")
        assertTrue("missing default_12key.json asset", l12File.exists())
        assertTrue("missing default_12key_en.json asset", l12EnFile.exists())
        assertTrue("missing default_qwerty.json asset", lqFile.exists())
        assertTrue("missing compact_qwerty.json asset", lqcFile.exists())
        assertTrue("missing pc_jis_qwerty.json asset", lpjFile.exists())
        assertTrue("missing pc_us_qwerty.json asset", lpuFile.exists())

        val l12 = ConversionStateParser.parseLayout(l12File.readText())
        val l12En = ConversionStateParser.parseLayout(l12EnFile.readText())
        val lq = ConversionStateParser.parseLayout(lqFile.readText())
        val lqc = ConversionStateParser.parseLayout(lqcFile.readText())
        val lpj = ConversionStateParser.parseLayout(lpjFile.readText())
        val lpu = ConversionStateParser.parseLayout(lpuFile.readText())

        for (lay in listOf(l12, l12En, lq, lqc, lpj, lpu)) {
            val g = lay.globeRect()
            assertNotNull("missing globe key in ${lay.id}", g)
            assertEquals(0.0f, g!!.x, 1e-4f)
            assertEquals(0.75f, g.y, 1e-4f)
            assertEquals(0.20f, g.w, 1e-4f)
            assertEquals(0.25f, g.h, 1e-4f)
            assertEquals("あa", lay.findKey("globe")?.label)
            val enter = lay.findKey("enter")?.rect
            assertNotNull("missing enter key in ${lay.id}", enter)
            assertEquals(0.80f, enter!!.x, 1e-4f)
            assertEquals(0.75f, enter.y, 1e-4f)
            assertEquals(0.20f, enter.w, 1e-4f)
            assertEquals(0.25f, enter.h, 1e-4f)
        }

        // Verify default_qwerty.json has JIS long-press symbols.
        assertEquals("!", lq.findKey("a")?.longPress?.value)
        assertEquals("\"", lq.findKey("s")?.longPress?.value)
        assertEquals("-", lq.findKey("z")?.longPress?.value)
        assertEquals("@", lq.findKey("x")?.longPress?.value)

        val sym = l12.keys.firstOrNull { it.tap.type == "open_symbols" }
        assertNotNull("expected ☆123 key on 12-key layout", sym)
        assertEquals(0.20f, sym!!.rect.w, 1e-4f)
        assertEquals(null, sym.longPress)
        assertEquals(null, sym.flick)
        val symEn = l12En.keys.firstOrNull { it.tap.type == "open_symbols" }
        assertNotNull("expected ☆123 key on 12-key EN layout", symEn)
        assertEquals(0.20f, symEn!!.rect.w, 1e-4f)
        assertEquals(null, symEn.longPress)
        assertEquals(null, symEn.flick)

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

    @Test
    fun assetLayoutsHaveCursorFiveWayBracketsAndEnDownDigits() {
        val l12 = ConversionStateParser.parseLayout(File("src/main/assets/layouts/default_12key.json").readText())
        val l12En = ConversionStateParser.parseLayout(File("src/main/assets/layouts/default_12key_en.json").readText())

        for (dirId in listOf("left", "right")) {
            assertEquals("cursor_up", l12.findKey(dirId)?.flick?.up?.type)
            assertEquals("cursor_down", l12.findKey(dirId)?.flick?.down?.type)
            assertEquals("cursor_up", l12En.findKey(dirId)?.flick?.up?.type)
            assertEquals("cursor_down", l12En.findKey(dirId)?.flick?.down?.type)
        }
        assertEquals("（", l12.findKey("ya")?.flick?.left?.value)
        assertEquals("）", l12.findKey("ya")?.flick?.right?.value)

        val downDigits = l12En.keys.mapNotNull { it.flick?.down?.value }.filter { it.length == 1 && it[0] in '0'..'9' }.toSet()
        assertEquals(('0'..'9').map { it.toString() }.toSet(), downDigits)
    }

    @Test
    fun migratesLegacy12KeyLayoutAndBackfillsAllKeyDistortion() {
        val legacyLayout = """
            {
              "id": "default_12key",
              "name": "12Key",
              "kind": "twelve_key",
              "keys": [
                {"id":"left","label":"←","rect":{"x":0,"y":0.25,"w":0.2,"h":0.25},"role":"function","tap":{"type":"cursor_left"}},
                {"id":"right","label":"→","rect":{"x":0.8,"y":0.25,"w":0.2,"h":0.25},"role":"function","tap":{"type":"cursor_right"}},
                {"id":"symbols","label":"☆123","rect":{"x":0,"y":0.5,"w":0.2,"h":0.25},"role":"symbols","tap":{"type":"open_symbols"},"long_press":{"type":"open_emoji"},"flick":{"center":{"type":"open_symbols"},"up":{"type":"open_emoji"},"left":null,"right":null,"down":null}},
                {"id":"ya","label":"や","rect":{"x":0.4,"y":0.5,"w":0.2,"h":0.25},"role":"character","tap":{"type":"text","value":"や"},"flick":{"center":{"type":"text","value":"や"},"left":null,"right":null}},
                {"id":"globe","label":"🌐","rect":{"x":0,"y":0.75,"w":0.2,"h":0.25},"role":"globe","tap":{"type":"custom_command","value":"ime_picker"}}
              ]
            }
        """.trimIndent()
        val migrated = ConversionStateParser.parseLayout(ConversionStateParser.migrate12KeyLayoutJson(legacyLayout))
        assertEquals("↑↓", migrated.findKey("left")?.subLabel)
        assertEquals("cursor_up", migrated.findKey("left")?.flick?.up?.type)
        assertEquals("cursor_down", migrated.findKey("right")?.flick?.down?.type)
        assertEquals(null, migrated.findKey("symbols")?.longPress)
        assertEquals(null, migrated.findKey("symbols")?.flick)
        assertEquals("（", migrated.findKey("ya")?.flick?.left?.value)
        assertEquals("）", migrated.findKey("ya")?.flick?.right?.value)
        assertEquals("あa", migrated.findKey("globe")?.label)
        assertEquals("globe_switch", migrated.findKey("globe")?.tap?.type)
        assertEquals("custom_command", migrated.findKey("globe")?.longPress?.type)
        assertEquals("switch_qwerty", migrated.findKey("globe")?.longPress?.value)

        val customSymLayout = """
            {
              "id": "default_12key",
              "name": "12Key",
              "kind": "twelve_key",
              "keys": [
                {"id":"symbols","label":"☆123","rect":{"x":0,"y":0.5,"w":0.2,"h":0.25},"role":"symbols","tap":{"type":"open_symbols"},"long_press":{"type":"open_emoji"},"flick":{"center":{"type":"open_symbols"},"left":{"type":"text","value":"★"},"up":{"type":"open_emoji"},"right":null,"down":null}}
              ]
            }
        """.trimIndent()
        val migratedCustom = ConversionStateParser.parseLayout(ConversionStateParser.migrate12KeyLayoutJson(customSymLayout))
        assertEquals(null, migratedCustom.findKey("symbols")?.longPress)
        assertEquals("★", migratedCustom.findKey("symbols")?.flick?.left?.value)

        val legacyDist = """
            {
              "layout_id": "default_12key",
              "adaptive_enabled": true,
              "learning_rate": 0.08,
              "per_key": {
                "ka": {"center_offset":[0.02,0.01],"scale":[1.0,1.0],"rotation_rad":0.15,"voronoi_weight":0.0,"flick_boundaries":[0.78,2.35,-2.35,-0.78],"deadzone_radius":0.045}
              }
            }
        """.trimIndent()
        val backfilled = org.json.JSONObject(ConversionStateParser.backfillAllKeyDistortionJson(legacyDist))
        val pk = backfilled.getJSONObject("per_key")
        assertTrue("modifier should be backfilled", pk.has("modifier"))
        assertTrue("left should be backfilled", pk.has("left"))
        assertTrue("enter should be backfilled", pk.has("enter"))
        assertTrue("globe must stay anchored", !pk.has("globe"))
    }

    @Test
    fun parsesCursorUpDownAndSurvivesMalformedJson() {
        assertEquals("cursor_up", ConversionStateParser.parseKeyAction("""{"type":"cursor_up"}""")?.type)
        assertEquals("cursor_down", ConversionStateParser.parseKeyAction("""{"type":"cursor_down"}""")?.type)
        assertEquals("", ConversionStateParser.parseLiveState("{broken").displayText)
        assertEquals(0, ConversionStateParser.parseCandidates("not-json").size)
        assertEquals(null, ConversionStateParser.parseKeyAction("{bad"))
        assertEquals(0, ConversionStateParser.parsePolygons("[bad").size)
    }
}
