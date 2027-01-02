package icu.ejapon.torahime.model

enum class EngineMode(val wireName: String, val displayLabel: String) {
    TORAHIME_ENGINE_ONLY("torahime_engine_only", "torahime-engine のみ（推奨・デフォルト）"),
    HYBRID("hybrid", "Hybrid（Mitsume＋Nagamochi）"),
    MITSUME_ONLY("mitsume_only", "Mitsume のみ（超高速）"),
    NAGAMOCHI_ONLY("nagamochi_only", "Nagamochi のみ（RWKV-7 文脈重視）"),
    LEXICON_ONLY("lexicon_only", "辞書のみ（軽量フォールバック）");

    fun isRwkvDirect(): Boolean =
        this == TORAHIME_ENGINE_ONLY || this == NAGAMOCHI_ONLY

    companion object {
        fun fromWire(value: String): EngineMode =
            entries.firstOrNull { it.wireName == value } ?: TORAHIME_ENGINE_ONLY
    }
}

enum class ComposingSpaceAction(val wireName: String, val displayLabel: String) {
    INSERT_SPACE("insert_space", "未変換のままスペースを入れる（デフォルト）"),
    CYCLE_LAST_SEGMENT("cycle_last_segment", "最後の文節（文字）を変換・候補切替"),
    OPEN_LAST_CANDIDATES("open_last_candidates", "最後の文節の変換候補一覧を開く"),
    COMMIT("commit", "確定する（スペースなし）"),
    COMMIT_AND_SPACE("commit_and_space", "確定してスペースを入れる"),
    NONE("none", "何もしない");

    companion object {
        fun fromWire(value: String?): ComposingSpaceAction =
            entries.firstOrNull { it.wireName == value } ?: INSERT_SPACE
    }
}

enum class FlickDirection(val code: Int, val jsonKey: String, val jaLabel: String) {
    CENTER(0, "center", "中央"),
    LEFT(1, "left", "左"),
    UP(2, "up", "上"),
    RIGHT(3, "right", "右"),
    DOWN(4, "down", "下");

    companion object {
        fun fromCode(code: Int): FlickDirection =
            entries.firstOrNull { it.code == code } ?: CENTER
    }
}

enum class KeyRole(val wireName: String) {
    CHARACTER("character"),
    FUNCTION("function"),
    PRIMARY_ACTION("primary_action"),
    GLOBE("globe"),
    SPACE("space"),
    SYMBOLS("symbols");

    companion object {
        fun fromWire(s: String): KeyRole =
            entries.firstOrNull { it.wireName == s } ?: CHARACTER
    }
}

data class KeyAction(
    val type: String,
    val value: String? = null
)

data class FlickMap(
    val center: KeyAction? = null,
    val left: KeyAction? = null,
    val up: KeyAction? = null,
    val right: KeyAction? = null,
    val down: KeyAction? = null
) {
    fun get(dir: FlickDirection): KeyAction? = when (dir) {
        FlickDirection.CENTER -> center
        FlickDirection.LEFT -> left
        FlickDirection.UP -> up
        FlickDirection.RIGHT -> right
        FlickDirection.DOWN -> down
    }

    fun labelFor(dir: FlickDirection): String? {
        val act = get(dir) ?: return null
        return when (act.type) {
            "text", "romaji" -> act.value
            "space" -> "空白"
            "backspace" -> "⌫"
            "enter" -> "⏎"
            "undo" -> "戻"
            "cursor_left" -> "←"
            "cursor_right" -> "→"
            "cursor_up" -> "↑"
            "cursor_down" -> "↓"
            "open_emoji" -> "☺"
            "open_symbols" -> "☆123"
            "modifier_cycle" -> "゛゜"
            "custom_command" -> act.value
            else -> null
        }
    }
}

data class KeyRect(
    val x: Float,
    val y: Float,
    val w: Float,
    val h: Float
) {
    val cx: Float get() = x + w * 0.5f
    val cy: Float get() = y + h * 0.5f
    fun contains(px: Float, py: Float): Boolean =
        px >= x && px < x + w && py >= y && py < y + h
}

data class KeySpec(
    val id: String,
    val label: String,
    val subLabel: String?,
    val rect: KeyRect,
    val role: KeyRole,
    val tap: KeyAction,
    val longPress: KeyAction?,
    val flick: FlickMap?
)

data class KeyboardLayoutSpec(
    val id: String,
    val name: String,
    val kind: String,
    val keys: List<KeySpec>
) {
    fun findKey(id: String): KeySpec? = keys.firstOrNull { it.id == id }
    fun globeRect(): KeyRect? = keys.firstOrNull { it.role == KeyRole.GLOBE }?.rect
}

data class LiveSegment(
    val readingStart: Int,
    val readingEnd: Int,
    val reading: String,
    val surface: String,
    val displayStart: Int,
    val displayEnd: Int,
    val locked: Boolean = false
)

data class CandidateItem(
    val text: String,
    val score: Float,
    val source: String
)

data class LiveConversionState(
    val mode: String = "hybrid",
    val reading: String = "",
    val rawRomaji: String = "",
    val displayText: String = "",
    val segmentedText: String = "",
    val segments: List<LiveSegment> = emptyList(),
    val usedMitsumeNeural: Boolean = false,
    val usedNagamochi: Boolean = false,
    val usedCorrectionRag: Boolean = false,
    val latencyUs: Long = 0,
    val englishSuggestion: String? = null,
    val cursorReadingPos: Int = 0,
    val cursorDisplayPos: Int = 0,
    val frozenReadingLen: Int = 0
)

data class KeyPolygon(
    val keyId: String,
    val centroid: Pair<Float, Float>,
    val vertices: List<Pair<Float, Float>>,
    val flickBoundaries: FloatArray = floatArrayOf(0.785398f, 2.356194f, -2.356194f, -0.785398f),
    val rotationRad: Float = 0f
) {
    /** Backwards-compatible alias for vertex list. */
    val points: List<Pair<Float, Float>> get() = vertices
}
