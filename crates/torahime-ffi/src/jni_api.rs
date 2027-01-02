use std::panic::catch_unwind;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use jni::objects::{JClass, JString};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use torahime_core::{EngineMode, ToraHimeEngine};
use torahime_layout::{
    CalibrationStroke, DistortionProfile, FlickDirection, KeyboardLayoutSpec, LayoutManager,
    TouchPoint,
};

static ENGINE: OnceLock<Mutex<ToraHimeEngine>> = OnceLock::new();
static LAYOUT_STATE: OnceLock<RwLock<LayoutManager>> = OnceLock::new();
static LATEST_INPUT_GEN: AtomicI64 = AtomicI64::new(0);
static REFINE_CANCEL: AtomicBool = AtomicBool::new(false);

fn with_engine<R>(default: R, f: impl FnOnce(&mut ToraHimeEngine) -> R) -> R {
    let lock = ENGINE.get_or_init(|| Mutex::new(ToraHimeEngine::new_fallback()));
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }))
    .unwrap_or(default)
}

fn with_layout_read<R>(default: R, f: impl FnOnce(&LayoutManager) -> R) -> R {
    let lock = LAYOUT_STATE.get_or_init(|| RwLock::new(LayoutManager::default()));
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let guard = lock.read().unwrap_or_else(|e| e.into_inner());
        f(&guard)
    }))
    .unwrap_or(default)
}

fn with_layout_write<R>(default: R, f: impl FnOnce(&mut LayoutManager) -> R) -> R {
    let lock = LAYOUT_STATE.get_or_init(|| RwLock::new(LayoutManager::default()));
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }))
    .unwrap_or(default)
}

fn jstr_in(env: &mut JNIEnv, s: &JString) -> String {
    env.get_string(s).map(|j| j.into()).unwrap_or_default()
}

fn jstr_out(env: &mut JNIEnv, s: String) -> jstring {
    env.new_string(s)
        .map(|j| j.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_init(
    _env: JNIEnv,
    _class: JClass,
) -> jboolean {
    let _ = ENGINE.get_or_init(|| Mutex::new(ToraHimeEngine::new_fallback()));
    let _ = LAYOUT_STATE.get_or_init(|| RwLock::new(LayoutManager::default()));
    JNI_TRUE
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setMode(
    mut env: JNIEnv,
    _class: JClass,
    mode: JString,
) -> jboolean {
    let m_str = jstr_in(&mut env, &mode);
    with_engine(JNI_FALSE, |eng| {
        if let Some(m) = EngineMode::from_str_name(&m_str) {
            eng.set_mode(m);
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_loadMitsume(
    mut env: JNIEnv,
    _class: JClass,
    dir: JString,
) -> jboolean {
    let d = jstr_in(&mut env, &dir);
    with_engine(JNI_FALSE, |eng| {
        if eng.load_mitsume_bundle(Path::new(&d), Some(4)).is_ok() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_loadLexicon(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jboolean {
    let p = jstr_in(&mut env, &path);
    with_engine(JNI_FALSE, |eng| {
        if eng.load_lexicon_file(Path::new(&p)).is_ok() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_loadNagamochiGguf(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
    repack_q8: jboolean,
) -> jboolean {
    let p = jstr_in(&mut env, &path);
    with_engine(JNI_FALSE, |eng| {
        if eng.load_nagamochi_gguf(Path::new(&p), repack_q8 != JNI_FALSE, 64, Some(4)).is_ok() {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getStatusJson(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let adaptive = with_layout_read(true, |lay| lay.distortion_12key.adaptive_enabled);
    let out = with_engine("{}".to_string(), |eng| {
        serde_json::json!({
            "mode": eng.mode,
            "mitsume_loaded": eng.is_mitsume_loaded(),
            "mitsume_dict_loaded": eng.is_mitsume_dict_loaded(),
            "mitsume_dict_readings": eng.mitsume.dict.reading_count,
            "nagamochi_loaded": eng.is_nagamochi_loaded(),
            "torahime_engine_loaded": eng.is_torahime_engine_loaded(),
            "addon_dict_entries": eng.mitsume.addon_lexicon.entry_count(),
            "adaptive_12key": adaptive,
        })
        .to_string()
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_updateContext(
    mut env: JNIEnv,
    _class: JClass,
    left: JString,
    right: JString,
) {
    let l = jstr_in(&mut env, &left);
    let r = jstr_in(&mut env, &right);
    with_engine((), |eng| eng.update_surrounding_text(&l, &r));
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_appendKana(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
) -> jstring {
    let t = jstr_in(&mut env, &text);
    let out = with_engine("{}".to_string(), |eng| {
        eng.append_kana(&t);
        serde_json::to_string(&eng.convert_live()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_appendKanaFast(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
) -> jstring {
    let t = jstr_in(&mut env, &text);
    let out = with_engine("{}".to_string(), |eng| {
        eng.append_kana(&t);
        serde_json::to_string(&eng.convert_live_fast()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_appendRomaji(
    mut env: JNIEnv,
    _class: JClass,
    ch: JString,
) -> jstring {
    let c = jstr_in(&mut env, &ch);
    let out = with_engine("{}".to_string(), |eng| {
        eng.append_romaji(&c);
        serde_json::to_string(&eng.convert_live()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_appendRomajiFast(
    mut env: JNIEnv,
    _class: JClass,
    ch: JString,
) -> jstring {
    let c = jstr_in(&mut env, &ch);
    let out = with_engine("{}".to_string(), |eng| {
        eng.append_romaji(&c);
        serde_json::to_string(&eng.convert_live_fast()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_backspace(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        eng.backspace();
        serde_json::to_string(&eng.convert_live()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_backspaceFast(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        eng.backspace();
        serde_json::to_string(&eng.convert_live_fast()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_cycleModifier(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        eng.apply_modifier_cycle();
        serde_json::to_string(&eng.convert_live()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_cycleModifierFast(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        eng.apply_modifier_cycle();
        serde_json::to_string(&eng.convert_live_fast()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setInputGen(
    _env: JNIEnv,
    _class: JClass,
    gen: jlong,
) {
    LATEST_INPUT_GEN.store(gen, Ordering::Release);
    REFINE_CANCEL.store(true, Ordering::Release);
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_appendKanaOnly(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
) {
    let t = jstr_in(&mut env, &text);
    with_engine((), |eng| eng.append_kana(&t));
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_appendRomajiOnly(
    mut env: JNIEnv,
    _class: JClass,
    ch: JString,
) {
    let c = jstr_in(&mut env, &ch);
    with_engine((), |eng| eng.append_romaji(&c));
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_backspaceOnly(
    _env: JNIEnv,
    _class: JClass,
) {
    with_engine((), |eng| {
        eng.backspace();
    });
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_cycleModifierOnly(
    _env: JNIEnv,
    _class: JClass,
) {
    with_engine((), |eng| {
        eng.apply_modifier_cycle();
    });
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_convertLiveFast(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        serde_json::to_string(&eng.convert_live_fast()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_refineLive(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        serde_json::to_string(&eng.refine_live_nagamochi()).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_refineLiveForGen(
    mut env: JNIEnv,
    _class: JClass,
    gen: jlong,
) -> jstring {
    if LATEST_INPUT_GEN.load(Ordering::Acquire) != gen {
        return jstr_out(&mut env, String::new());
    }
    let out = with_engine(String::new(), |eng| {
        if LATEST_INPUT_GEN.load(Ordering::Acquire) != gen {
            return String::new();
        }
        REFINE_CANCEL.store(false, Ordering::Release);
        if LATEST_INPUT_GEN.load(Ordering::Acquire) != gen {
            REFINE_CANCEL.store(true, Ordering::Release);
            return String::new();
        }
        match eng.refine_live_cancellable(Some(&REFINE_CANCEL)) {
            Some(st) => serde_json::to_string(&st).unwrap_or_default(),
            None => String::new(),
        }
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_undoComposing(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine(String::new(), |eng| match eng.undo_composing() {
        Some(st) => serde_json::to_string(&st).unwrap_or_default(),
        None => String::new(),
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_reconvertLastCommit(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine(String::new(), |eng| match eng.reconvert_last_commit() {
        Some(st) => serde_json::to_string(&st).unwrap_or_default(),
        None => String::new(),
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_dropLastCommitSnapshot(
    _env: JNIEnv,
    _class: JClass,
) -> jboolean {
    let ok = with_engine(false, |eng| eng.drop_last_commit_snapshot());
    if ok { JNI_TRUE } else { JNI_FALSE }
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_clearCommitHistory(
    _env: JNIEnv,
    _class: JClass,
) {
    with_engine((), |eng| eng.clear_commit_history());
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_toggleBoundary(
    mut env: JNIEnv,
    _class: JClass,
    display_idx: jint,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        let st = eng.toggle_boundary_at_display_char(display_idx.max(0) as usize);
        serde_json::to_string(&st).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_toggleBoundaryReading(
    mut env: JNIEnv,
    _class: JClass,
    reading_idx: jint,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        let st = eng.toggle_boundary_at_reading_pos(reading_idx.max(0) as usize);
        serde_json::to_string(&st).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_moveCursor(
    mut env: JNIEnv,
    _class: JClass,
    delta: jint,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        let st = eng.move_cursor(delta as isize);
        serde_json::to_string(&st).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setCursorByDisplay(
    mut env: JNIEnv,
    _class: JClass,
    display_pos: jint,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        let st = eng.set_cursor_by_display(display_pos.max(0) as usize);
        serde_json::to_string(&st).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_segmentCandidates(
    mut env: JNIEnv,
    _class: JClass,
    seg_idx: jint,
) -> jstring {
    let out = with_engine("[]".to_string(), |eng| {
        let c = eng.segment_candidates(seg_idx.max(0) as usize);
        serde_json::to_string(&c).unwrap_or_else(|_| "[]".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_selectCandidate(
    mut env: JNIEnv,
    _class: JClass,
    seg_idx: jint,
    surface: JString,
) -> jstring {
    let s = jstr_in(&mut env, &surface);
    let out = with_engine("{}".to_string(), |eng| {
        let st = eng.select_segment_candidate(seg_idx.max(0) as usize, &s);
        serde_json::to_string(&st).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_commit(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine(String::new(), |eng| eng.commit());
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_clearComposing(
    _env: JNIEnv,
    _class: JClass,
) {
    with_engine((), |eng| eng.clear_composing());
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_undoLastCommit(
    _env: JNIEnv,
    _class: JClass,
) -> jboolean {
    with_engine(JNI_FALSE, |eng| if eng.undo_last_commit() { JNI_TRUE } else { JNI_FALSE })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_clearHistory(
    _env: JNIEnv,
    _class: JClass,
) {
    with_engine((), |eng| eng.clear_history());
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setIncognito(
    _env: JNIEnv,
    _class: JClass,
    incognito: jboolean,
) {
    with_engine((), |eng| eng.set_incognito(incognito != JNI_FALSE));
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getLayoutJson(
    mut env: JNIEnv,
    _class: JClass,
    kind: JString,
) -> jstring {
    let k = jstr_in(&mut env, &kind);
    let out = with_layout_read("{}".to_string(), |lay| {
        let spec = if k == "qwerty" {
            &lay.qwerty
        } else {
            &lay.twelve_key
        };
        spec.to_json_pretty().unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setLayoutJson(
    mut env: JNIEnv,
    _class: JClass,
    kind: JString,
    json: JString,
) -> jboolean {
    let k = jstr_in(&mut env, &kind);
    let j = jstr_in(&mut env, &json);
    with_layout_write(JNI_FALSE, |lay| {
        let Ok(spec) = KeyboardLayoutSpec::from_json(&j) else {
            return JNI_FALSE;
        };
        if k == "qwerty" {
            lay.set_qwerty_layout(spec);
        } else {
            lay.set_12key_layout(spec);
        }
        JNI_TRUE
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_resolve12KeyTouch(
    mut env: JNIEnv,
    _class: JClass,
    x: jfloat,
    y: jfloat,
) -> jstring {
    let out = with_layout_read(String::new(), |lay| {
        lay.distortion_12key
            .resolve_touch_key(&lay.twelve_key, x, y)
            .unwrap_or("")
            .to_string()
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_handle12KeyAction(
    mut env: JNIEnv,
    _class: JClass,
    key_id: JString,
    tx: jfloat,
    ty: jfloat,
    dx: jfloat,
    dy: jfloat,
) -> jstring {
    let kid = jstr_in(&mut env, &key_id);
    let out = with_layout_write("null".to_string(), |lay| {
        let dir = lay.distortion_12key.resolve_flick_direction(&kid, dx, dy);
        let Some(key) = lay.twelve_key.find_key(&kid) else {
            return "null".to_string();
        };
        let act = if let Some(ref fm) = key.flick {
            fm.get(dir)
                .cloned()
                .or_else(|| if dir == FlickDirection::Center { Some(key.tap.clone()) } else { None })
        } else if dir == FlickDirection::Center {
            Some(key.tap.clone())
        } else {
            None
        };
        if act.is_some() {
            lay.distortion_12key.record_confirmed_stroke(
                &lay.twelve_key,
                &kid,
                tx,
                ty,
                dir,
                dx,
                dy,
            );
        }
        serde_json::to_string(&act).unwrap_or_else(|_| "null".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getDistortionJson(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_layout_read("{}".to_string(), |lay| {
        lay.distortion_12key.to_json_pretty().unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setDistortionJson(
    mut env: JNIEnv,
    _class: JClass,
    json: JString,
) -> jboolean {
    let j = jstr_in(&mut env, &json);
    with_layout_write(JNI_FALSE, |lay| {
        let Ok(prof) = DistortionProfile::from_json(&j) else {
            return JNI_FALSE;
        };
        lay.distortion_12key = prof;
        JNI_TRUE
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getDistortionPolygonsJson(
    mut env: JNIEnv,
    _class: JClass,
    grid_w: jint,
    grid_h: jint,
) -> jstring {
    let out = with_layout_read("[]".to_string(), |lay| {
        let p = lay.distortion_12key.compute_key_polygons(
            &lay.twelve_key,
            grid_w.max(10) as usize,
            grid_h.max(8) as usize,
        );
        serde_json::to_string(&p).unwrap_or_else(|_| "[]".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_fitDistortionFromStrokesJson(
    mut env: JNIEnv,
    _class: JClass,
    strokes_json: JString,
) -> jstring {
    let sj = jstr_in(&mut env, &strokes_json);
    let out = with_layout_write("{}".to_string(), |lay| {
        let Ok(strokes) = serde_json::from_str::<Vec<CalibrationStroke>>(&sj) else {
            return "{}".to_string();
        };
        let mut prof = DistortionProfile::fit_from_strokes(&lay.twelve_key, &strokes);
        prof.adaptive_enabled = lay.distortion_12key.adaptive_enabled;
        let json = prof.to_json_pretty().unwrap_or_else(|_| "{}".into());
        lay.distortion_12key = prof;
        json
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_decodeGlideJson(
    mut env: JNIEnv,
    _class: JClass,
    points_json: JString,
) -> jstring {
    let pj = jstr_in(&mut env, &points_json);
    let Ok(pts) = serde_json::from_str::<Vec<TouchPoint>>(&pj) else {
        return jstr_out(&mut env, "{}".to_string());
    };
    let glide = with_layout_read(Vec::new(), |lay| lay.glide.decode(&pts, 6));
    let out = with_engine("{}".to_string(), |eng| {
        eng.apply_glide_candidates(&glide);
        let state = eng.convert_live_fast();
        serde_json::json!({
            "glide_candidates": glide,
            "state": state,
        })
        .to_string()
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_resolve12KeyFlickDir(
    mut env: JNIEnv,
    _class: JClass,
    key_id: JString,
    dx: jfloat,
    dy: jfloat,
) -> jint {
    let kid = jstr_in(&mut env, &key_id);
    with_layout_read(0, |lay| match lay.distortion_12key.resolve_flick_direction(&kid, dx, dy) {
        FlickDirection::Center => 0,
        FlickDirection::Left => 1,
        FlickDirection::Up => 2,
        FlickDirection::Right => 3,
        FlickDirection::Down => 4,
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_commitDirect(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
) -> jstring {
    let t = jstr_in(&mut env, &text);
    let out = with_engine(String::new(), |eng| eng.commit_direct(&t));
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_resetDistortion(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_layout_write("{}".to_string(), |lay| {
        lay.distortion_12key = DistortionProfile::new(&lay.twelve_key.id);
        lay.distortion_12key
            .to_json_pretty()
            .unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_loadNagamochiSafetensors(
    mut env: JNIEnv,
    _class: JClass,
    dir: JString,
) -> jboolean {
    let d = jstr_in(&mut env, &dir);
    with_engine(JNI_FALSE, |eng| {
        if eng
            .load_nagamochi_safetensors_dir(Path::new(&d), 64, Some(4))
            .is_ok()
        {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_resetDistortionAdaptation(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_layout_write("{}".to_string(), |lay| {
        lay.distortion_12key.reset_adaptation();
        lay.distortion_12key
            .to_json_pretty()
            .unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setUserDictTsv(
    mut env: JNIEnv,
    _class: JClass,
    tsv: JString,
) -> jint {
    let t = jstr_in(&mut env, &tsv);
    with_engine(0, |eng| eng.mitsume.user_lexicon.import_mozc_tsv(&t) as jint)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getUserDictTsv(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine(String::new(), |eng| eng.mitsume.user_lexicon.export_mozc_tsv());
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setSymbolWidthConfigJson(
    mut env: JNIEnv,
    _class: JClass,
    json: JString,
) -> jboolean {
    let j = jstr_in(&mut env, &json);
    with_engine(JNI_FALSE, |eng| {
        if let Ok(cfg) = torahime_core::SymbolWidthConfig::from_json(&j) {
            eng.symbol_width = cfg;
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getSymbolWidthConfigJson(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        eng.symbol_width
            .to_json_pretty()
            .unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_applySymbolWidth(
    mut env: JNIEnv,
    _class: JClass,
    text: JString,
    state: JString,
) -> jstring {
    let txt = jstr_in(&mut env, &text);
    let st_s = jstr_in(&mut env, &state);
    let st = torahime_core::InputState::from_str_name(&st_s);
    let out = with_engine(txt.clone(), |eng| eng.symbol_width.apply(&txt, st));
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setTypoProfileJson(
    mut env: JNIEnv,
    _class: JClass,
    json: JString,
) -> jboolean {
    let j = jstr_in(&mut env, &json);
    with_engine(JNI_FALSE, |eng| {
        if let Ok(learner) = torahime_core::TypoLearner::from_json(&j) {
            eng.typo_learner = learner;
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getTypoProfileJson(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| eng.typo_learner.to_json());
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_loadTorahimeEngineGguf(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
    repack_q8: jboolean,
) -> jboolean {
    let p = jstr_in(&mut env, &path);
    with_engine(JNI_FALSE, |eng| {
        if eng
            .load_torahime_engine_gguf(Path::new(&p), repack_q8 != JNI_FALSE, 64, Some(4))
            .is_ok()
        {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_decodeGlideWithOptionsJson(
    mut env: JNIEnv,
    _class: JClass,
    points_json: JString,
    prefer_english: jboolean,
    force_capitalize: jboolean,
) -> jstring {
    let pj = jstr_in(&mut env, &points_json);
    let Ok(pts) = serde_json::from_str::<Vec<TouchPoint>>(&pj) else {
        return jstr_out(&mut env, "{}".to_string());
    };
    let glide = with_layout_read(Vec::new(), |lay| lay.glide.decode(&pts, 6));
    let out = with_engine("{}".to_string(), |eng| {
        eng.apply_glide_candidates_with_options(
            &glide,
            prefer_english != JNI_FALSE,
            force_capitalize != JNI_FALSE,
        );
        let state = eng.convert_live_fast();
        serde_json::json!({
            "glide_candidates": glide,
            "state": state,
        })
        .to_string()
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setGlideConfigJson(
    mut env: JNIEnv,
    _class: JClass,
    json: JString,
) -> jboolean {
    let j = jstr_in(&mut env, &json);
    with_engine(JNI_FALSE, |eng| {
        if let Ok(cfg) = serde_json::from_str::<torahime_core::GlideConfig>(&j) {
            eng.glide_cfg = cfg;
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getGlideConfigJson(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        serde_json::to_string(&eng.glide_cfg).unwrap_or_else(|_| "{}".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setAddonDictFiles(
    mut env: JNIEnv,
    _class: JClass,
    paths_newline: JString,
) -> jint {
    let s = jstr_in(&mut env, &paths_newline);
    let paths: Vec<String> = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.to_string())
        .collect();
    let refs: Vec<&Path> = paths.iter().map(|p| Path::new(p.as_str())).collect();
    with_engine(0, |eng| eng.set_addon_dict_files(&refs) as jint)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_setAutoCursorInsideBrackets(
    _env: JNIEnv,
    _class: JClass,
    enabled: jboolean,
) {
    with_engine((), |eng| {
        eng.set_auto_cursor_inside_brackets(enabled != JNI_FALSE);
    });
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_prewarmContextForGen(
    _env: JNIEnv,
    _class: JClass,
    gen: jlong,
) -> jboolean {
    if LATEST_INPUT_GEN.load(Ordering::Acquire) != gen {
        return JNI_FALSE;
    }
    let ok = with_engine(false, |eng| {
        REFINE_CANCEL.store(false, Ordering::Release);
        if LATEST_INPUT_GEN.load(Ordering::Acquire) != gen {
            REFINE_CANCEL.store(true, Ordering::Release);
            return false;
        }
        eng.prewarm_context_cancellable(Some(&REFINE_CANCEL))
    });
    if ok { JNI_TRUE } else { JNI_FALSE }
}



