package icu.ejapon.torahime.model

import org.json.JSONArray
import org.json.JSONObject

/**
 * Pure Kotlin JSON parser/serializer matching Rust serde outputs (JVM-testable without JNI).
 */
object ConversionStateParser {

    fun parseLiveState(jsonStr: String): LiveConversionState {
        if (jsonStr.isBlank() || jsonStr == "{}") return LiveConversionState()
        return runCatching {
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
            LiveConversionState(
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
        }.getOrElse { LiveConversionState() }
    }

    fun parseCandidates(jsonStr: String): List<CandidateItem> {
        if (jsonStr.isBlank()) return emptyList()
        return runCatching {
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
            out
        }.getOrElse { emptyList() }
    }

    fun parseKeyAction(jsonStr: String): KeyAction? {
        if (jsonStr.isBlank() || jsonStr == "null") return null
        return runCatching {
            parseKeyActionObj(JSONObject(jsonStr))
        }.getOrNull()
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

    /**
     * Migrates saved custom 12-key JSON without overwriting user-configured slots:
     * - Adds 5-way cursor flicks and `↑↓` sub_label on `left`/`right` if `flick` is absent.
     * - Fills empty `ya` `left`/`right` slots with `（` and `）`.
     */
    fun migrate12KeyLayoutJson(layoutJson: String): String {
        return runCatching {
            val root = JSONObject(layoutJson)
            val keys = root.optJSONArray("keys") ?: return layoutJson
            for (i in 0 until keys.length()) {
                val k = keys.optJSONObject(i) ?: continue
                when (k.optString("id")) {
                    "left", "right" -> {
                        val isLeft = k.optString("id") == "left"
                        if (!k.has("flick") || k.isNull("flick")) {
                            k.put(
                                "flick",
                                JSONObject().apply {
                                    put("center", JSONObject().put("type", if (isLeft) "cursor_left" else "cursor_right"))
                                    put("left", JSONObject().put("type", "cursor_left"))
                                    put("up", JSONObject().put("type", "cursor_up"))
                                    put("right", JSONObject().put("type", "cursor_right"))
                                    put("down", JSONObject().put("type", "cursor_down"))
                                }
                            )
                        }
                        if (!k.has("sub_label") || k.isNull("sub_label")) {
                            k.put("sub_label", "↑↓")
                        }
                    }
                    "ya" -> {
                        val flick = k.optJSONObject("flick") ?: continue
                        if (!flick.has("left") || flick.isNull("left")) {
                            flick.put("left", JSONObject().put("type", "text").put("value", "（"))
                        }
                        if (!flick.has("right") || flick.isNull("right")) {
                            flick.put("right", JSONObject().put("type", "text").put("value", "）"))
                        }
                    }
                    "globe" -> {
                        k.put("label", "あa")
                        k.put("tap", JSONObject().put("type", "globe_switch"))
                        k.put(
                            "long_press",
                            JSONObject().put("type", "custom_command").put("value", "switch_qwerty")
                        )
                    }
                    "symbols" -> {
                        if (k.optJSONObject("long_press")?.optString("type") == "open_emoji") {
                            k.put("long_press", JSONObject.NULL)
                        }
                        val flick = k.optJSONObject("flick")
                        if (flick != null) {
                            val leftNull = flick.isNull("left") || flick.optJSONObject("left") == null
                            val rightNull = flick.isNull("right") || flick.optJSONObject("right") == null
                            val downNull = flick.isNull("down") || flick.optJSONObject("down") == null
                            val upType = flick.optJSONObject("up")?.optString("type")
                            val centerType = flick.optJSONObject("center")?.optString("type")
                            if (leftNull && rightNull && downNull &&
                                (upType == null || upType == "open_emoji") &&
                                (centerType == null || centerType == "open_symbols")
                            ) {
                                k.put("flick", JSONObject.NULL)
                            }
                        }
                    }
                }
            }
            root.toString(2)
        }.getOrElse { layoutJson }
    }

    /**
     * IDW-backfills missing distortion entries for `modifier` (1.0x) and side-rail keys
     * (`undo`, `left`, `symbols`, `backspace`, `right`, `space`, `enter` at 0.55x offset / 0.65x rot)
     * whenever a non-empty distortion profile already exists. Keeps `globe` anchored.
     */
    fun backfillAllKeyDistortionJson(distortionJson: String): String {
        return runCatching {
            val root = JSONObject(distortionJson)
            val pk = root.optJSONObject("per_key") ?: return distortionJson
            if (pk.length() == 0) return distortionJson

            // Nominal centers on the 5x4 12-key grid.
            val centers = mapOf(
                "undo" to (0.10 to 0.125), "a" to (0.30 to 0.125), "ka" to (0.50 to 0.125), "sa" to (0.70 to 0.125), "backspace" to (0.90 to 0.125),
                "left" to (0.10 to 0.375), "ta" to (0.30 to 0.375), "na" to (0.50 to 0.375), "ha" to (0.70 to 0.375), "right" to (0.90 to 0.375),
                "symbols" to (0.10 to 0.625), "ma" to (0.30 to 0.625), "ya" to (0.50 to 0.625), "ra" to (0.70 to 0.625), "space" to (0.90 to 0.625),
                "modifier" to (0.30 to 0.875), "wa" to (0.50 to 0.875), "punct" to (0.70 to 0.875), "enter" to (0.90 to 0.875)
            )
            data class Anchor(val x: Double, val y: Double, val ox: Double, val oy: Double, val rot: Double)
            val anchors = ArrayList<Anchor>()
            val existingKeys = pk.keys()
            while (existingKeys.hasNext()) {
                val id = existingKeys.next()
                val pos = centers[id] ?: continue
                val ko = pk.optJSONObject(id) ?: continue
                val co = ko.optJSONArray("center_offset")
                anchors.add(
                    Anchor(
                        x = pos.first,
                        y = pos.second,
                        ox = co?.optDouble(0, 0.0) ?: 0.0,
                        oy = co?.optDouble(1, 0.0) ?: 0.0,
                        rot = ko.optDouble("rotation_rad", 0.0)
                    )
                )
            }
            if (anchors.isEmpty()) return distortionJson

            val defaultBounds = JSONArray()
                .put(0.7853981633974483)
                .put(2.356194490192345)
                .put(-2.356194490192345)
                .put(-0.7853981633974483)

            for ((id, pos) in centers) {
                if (pk.has(id)) continue
                val isCore = id == "modifier"
                val offDamp = if (isCore) 1.0 else 0.55
                val rotDamp = if (isCore) 1.0 else 0.65
                val offLim = if (isCore) 0.075 else 0.045
                val rotLim = if (isCore) 0.55 else 0.35

                var wSum = 0.0
                var oxSum = 0.0
                var oySum = 0.0
                var rsSum = 0.0
                var rcSum = 0.0
                for (a in anchors) {
                    val dx = pos.first - a.x
                    val dy = pos.second - a.y
                    val w = 1.0 / (dx * dx + dy * dy + 0.01)
                    wSum += w
                    oxSum += w * a.ox
                    oySum += w * a.oy
                    rsSum += w * kotlin.math.sin(a.rot)
                    rcSum += w * kotlin.math.cos(a.rot)
                }
                if (wSum <= 0.0) continue
                val ox = ((oxSum / wSum) * offDamp).coerceIn(-offLim, offLim)
                val oy = ((oySum / wSum) * offDamp).coerceIn(-offLim, offLim)
                val rot = (kotlin.math.atan2(rsSum / wSum, rcSum / wSum) * rotDamp).coerceIn(-rotLim, rotLim)
                pk.put(
                    id,
                    JSONObject().apply {
                        put("center_offset", JSONArray().put(ox).put(oy))
                        put("scale", JSONArray().put(1.0).put(1.0))
                        put("rotation_rad", rot)
                        put("voronoi_weight", 0.0)
                        put("flick_boundaries", JSONArray(defaultBounds.toString()))
                        put("deadzone_radius", 0.045)
                    }
                )
            }
            root.toString(2)
        }.getOrElse { distortionJson }
    }

    fun parsePolygons(jsonStr: String): List<KeyPolygon> {
        if (jsonStr.isBlank()) return emptyList()
        return runCatching {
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
            out
        }.getOrElse { emptyList() }
    }
}
