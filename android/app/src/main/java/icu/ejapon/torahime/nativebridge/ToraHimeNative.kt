package icu.ejapon.torahime.nativebridge

/**
 * Direct JNI bridge to `libtorahime_ffi.so` (100% Pure Rust SIMD engine).
 * Method names and signatures must match `crates/torahime-ffi/src/jni_api.rs` 1-to-1.
 */
object ToraHimeNative {
    @Volatile
    private var loaded: Boolean = false

    fun isLoaded(): Boolean = loaded

    fun ensureLoaded(): Boolean {
        if (loaded) return true
        return synchronized(this) {
            if (!loaded) {
                try {
                    System.loadLibrary("torahime_ffi")
                    init()
                    loaded = true
                } catch (t: Throwable) {
                    t.printStackTrace()
                    loaded = false
                }
            }
            loaded
        }
    }

    external fun init(): Boolean
    external fun setMode(mode: String): Boolean
    external fun loadMitsume(dir: String): Boolean
    external fun loadLexicon(path: String): Boolean
    external fun loadNagamochiGguf(path: String, repackQ8: Boolean): Boolean
    external fun loadTorahimeEngineGguf(path: String, repackQ8: Boolean): Boolean
    external fun loadNagamochiSafetensors(dir: String): Boolean
    external fun getStatusJson(): String

    external fun updateContext(left: String, right: String)
    external fun setInputGen(gen: Long)
    external fun appendKana(text: String): String
    external fun appendKanaFast(text: String): String
    external fun appendKanaOnly(text: String)
    external fun appendRomaji(ch: String): String
    external fun appendRomajiFast(ch: String): String
    external fun appendRomajiOnly(ch: String)
    external fun backspace(): String
    external fun backspaceFast(): String
    external fun backspaceOnly()
    external fun cycleModifier(): String
    external fun cycleModifierFast(): String
    external fun cycleModifierOnly()
    external fun convertLiveFast(): String
    external fun refineLive(): String
    external fun refineLiveForGen(gen: Long): String
    external fun undoComposing(): String
    external fun reconvertLastCommit(): String
    external fun dropLastCommitSnapshot(): Boolean
    external fun clearCommitHistory()
    external fun toggleBoundary(displayIdx: Int): String
    external fun toggleBoundaryReading(readingIdx: Int): String
    external fun moveCursor(delta: Int): String
    external fun setCursorByDisplay(displayPos: Int): String
    external fun segmentCandidates(segIdx: Int): String
    external fun selectCandidate(segIdx: Int, surface: String): String
    external fun commit(): String
    external fun commitDirect(text: String): String
    external fun clearComposing()
    external fun undoLastCommit(): Boolean
    external fun clearHistory()
    external fun setIncognito(incognito: Boolean)

    external fun getLayoutJson(kind: String): String
    external fun setLayoutJson(kind: String, json: String): Boolean
    external fun resolve12KeyTouch(x: Float, y: Float): String
    external fun resolve12KeyFlickDir(keyId: String, dx: Float, dy: Float): Int
    external fun handle12KeyAction(keyId: String, tx: Float, ty: Float, dx: Float, dy: Float): String
    external fun getDistortionJson(): String
    external fun setDistortionJson(json: String): Boolean
    external fun resetDistortion(): String
    external fun resetDistortionAdaptation(): String
    external fun getDistortionPolygonsJson(gridW: Int, gridH: Int): String
    external fun fitDistortionFromStrokesJson(strokesJson: String): String
    external fun decodeGlideJson(pointsJson: String): String
    external fun decodeGlideWithOptionsJson(pointsJson: String, preferEnglish: Boolean, forceCapitalize: Boolean): String
    external fun setGlideConfigJson(json: String): Boolean
    external fun getGlideConfigJson(): String

    external fun setUserDictTsv(tsv: String): Int
    external fun getUserDictTsv(): String
    external fun setAddonDictFiles(pathsNewline: String): Int
    external fun setSymbolWidthConfigJson(json: String): Boolean
    external fun getSymbolWidthConfigJson(): String
    external fun applySymbolWidth(text: String, state: String): String
    external fun setTypoProfileJson(json: String): Boolean
    external fun getTypoProfileJson(): String
    external fun setAutoCursorInsideBrackets(enabled: Boolean)
    external fun prewarmContextForGen(gen: Long): Boolean
}
