package icu.ejapon.torahime.model

import org.json.JSONArray
import org.json.JSONObject

/**
 * Pure Kotlin JSON parser/serializer matching Rust serde outputs (JVM-testable without JNI).
 */
object ConversionStateParser {

    fun parseLiveState(jsonStr: String): LiveConversionState {
        if (jsonStr.isBlank() || jsonStr == "{}") return LiveConversionState()
        val obj = JSONObject(jsonStr)
        val segsArr = obj.optJSONArray("segments") ?: JSONArray()
        val segs = ArrayList<LiveSegment>(segsArr.length())
        for (i in 0 until segsArr.length()) {
            val s = segsArr.getJSONObject(i)
            segs.add(
                LiveSegment(
                    readingStart = s.optInt("reading_start"),
                    readingEnd = s.optInt("reading_end"),
                    reading = s.optString("reading"),
                    surface = s.optString("surface"),
                    displayStart = s.optInt("display_start"),
                    displayEnd = s.optInt("display_end"),
                    locked = s.optBoolean("locked", false)
                )
            )
        }
        val reading = obj.optString("reading")
        val displayText = obj.optString("display_text")
        val en = if (obj.isNull("english_suggestion")) null else obj.optString("english_suggestion").takeIf { it.isNotEmpty() }
        val cursorR = if (obj.has("cursor_reading_pos")) obj.optInt("cursor_reading_pos", reading.length) else reading.length
        val cursorD = if (obj.has("cursor_display_pos")) obj.optInt("cursor_display_pos", displayText.length) else displayText.length
        val frozenLen = obj.optInt("frozen_reading_len", 0)
        return LiveConversionState(
            mode = obj.optString("mode", "hybrid"),
            reading = reading,
            rawRomaji = obj.optString("raw_romaji"),
            displayText = displayText,
            segmentedText = obj.optString("segmented_text"),
            segments = segs,
            usedMitsumeNeural = obj.optBoolean("used_mitsume_neural"),
            usedNagamochi = obj.optBoolean("used_nagamochi"),
            usedCorrectionRag = obj.optBoolean("used_correction_rag"),
            latencyUs = obj.optLong("latency_us"),
            englishSuggestion = en,
            cursorReadingPos = cursorR.coerceIn(0, reading.length),
            cursorDisplayPos = cursorD.coerceIn(0, displayText.length),
            frozenReadingLen = frozenLen.coerceAtLeast(0)
        )
    }

    fun parseCandidates(jsonStr: String): List<CandidateItem> {
        if (jsonStr.isBlank()) return emptyList()
        val arr = JSONArray(jsonStr)
        val out = ArrayList<CandidateItem>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            out.add(
                CandidateItem(
                    text = o.optString("text"),
                    score = o.optDouble("score", 0.0).toFloat(),
                    source = o.optString("source", "mitsume")
                )
            )
        }
        return out
    }

    fun parseKeyAction(jsonStr: String): KeyAction? {
        if (jsonStr.isBlank() || jsonStr == "null") return null
        val o = JSONObject(jsonStr)
        return parseKeyActionObj(o)
    }

    private fun parseKeyActionObj(o: JSONObject?): KeyAction? {
        if (o == null) return null
        val t = o.optString("type").takeIf { it.isNotEmpty() } ?: return null
        val v = if (o.has("value") && !o.isNull("value")) o.optString("value") else null
        return KeyAction(t, v)
    }

    fun parseLayout(jsonStr: String): KeyboardLayoutSpec {
        val o = JSONObject(jsonStr)
        val arr = o.getJSONArray("keys")
        val keys = ArrayList<KeySpec>(arr.length())
        for (i in 0 until arr.length()) {
            val ko = arr.getJSONObject(i)
            val ro = ko.getJSONObject("rect")
            val rect = KeyRect(
                x = ro.getDouble("x").toFloat(),
                y = ro.getDouble("y").toFloat(),
                w = ro.getDouble("w").toFloat(),
                h = ro.getDouble("h").toFloat()
            )
            val flick = if (ko.has("flick") && !ko.isNull("flick")) {
                val fo = ko.getJSONObject("flick")
                FlickMap(
                    center = parseKeyActionObj(fo.optJSONObject("center")),
                    left = parseKeyActionObj(fo.optJSONObject("left")),
                    up = parseKeyActionObj(fo.optJSONObject("up")),
                    right = parseKeyActionObj(fo.optJSONObject("right")),
                    down = parseKeyActionObj(fo.optJSONObject("down"))
                )
            } else null

            keys.add(
                KeySpec(
                    id = ko.getString("id"),
                    label = ko.getString("label"),
                    subLabel = if (ko.has("sub_label") && !ko.isNull("sub_label")) ko.optString("sub_label") else null,
                    rect = rect,
                    role = KeyRole.fromWire(ko.getString("role")),
                    tap = parseKeyActionObj(ko.getJSONObject("tap")) ?: KeyAction("none"),
                    longPress = if (ko.has("long_press") && !ko.isNull("long_press")) parseKeyActionObj(ko.optJSONObject("long_press")) else null,
                    flick = flick
                )
            )
        }
        return KeyboardLayoutSpec(
            id = o.getString("id"),
            name = o.getString("name"),
            kind = o.getString("kind"),
            keys = keys
        )
    }

    fun assignFlickSlotInJson(layoutJson: String, keyId: String, dir: FlickDirection, customText: String?): String {
        val root = JSONObject(layoutJson)
        val keys = root.getJSONArray("keys")
        for (i in 0 until keys.length()) {
            val k = keys.getJSONObject(i)
            if (k.getString("id") == keyId) {
                val flick = if (k.has("flick") && !k.isNull("flick")) {
                    k.getJSONObject("flick")
                } else {
                    JSONObject().apply {
                        put("center", k.getJSONObject("tap"))
                    }.also { k.put("flick", it) }
                }
                if (customText.isNullOrEmpty()) {
                    flick.put(dir.jsonKey, JSONObject.NULL)
                } else {
                    flick.put(
                        dir.jsonKey,
                        JSONObject().apply {
                            put("type", "text")
                            put("value", customText)
                        }
                    )
                }
                break
            }
        }
        return root.toString(2)
    }

    fun parsePolygons(jsonStr: String): List<KeyPolygon> {
        if (jsonStr.isBlank()) return emptyList()
        val arr = JSONArray(jsonStr)
        val out = ArrayList<KeyPolygon>(arr.length())
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val vertsArr = o.optJSONArray("vertices") ?: o.optJSONArray("points") ?: JSONArray()
            val verts = ArrayList<Pair<Float, Float>>(vertsArr.length())
            for (j in 0 until vertsArr.length()) {
                val p = vertsArr.getJSONArray(j)
                verts.add(p.getDouble(0).toFloat() to p.getDouble(1).toFloat())
            }
            val cArr = o.optJSONArray("centroid")
            val centroid = if (cArr != null && cArr.length() >= 2) {
                cArr.getDouble(0).toFloat() to cArr.getDouble(1).toFloat()
            } else if (verts.isNotEmpty()) {
                val sx = verts.sumOf { it.first.toDouble() }.toFloat() / verts.size
                val sy = verts.sumOf { it.second.toDouble() }.toFloat() / verts.size
                sx to sy
            } else {
                0f to 0f
            }
            val fbArr = o.optJSONArray("flick_boundaries")
            val fb = if (fbArr != null && fbArr.length() == 4) {
                FloatArray(4) { idx -> fbArr.optDouble(idx, 0.0).toFloat() }
            } else {
                floatArrayOf(0.785398f, 2.356194f, -2.356194f, -0.785398f)
            }
            out.add(
                KeyPolygon(
                    keyId = o.optString("key_id"),
                    centroid = centroid,
                    vertices = verts,
                    flickBoundaries = fb,
                    rotationRad = o.optDouble("rotation_rad", 0.0).toFloat()
                )
            )
        }
        return out
    }
}
