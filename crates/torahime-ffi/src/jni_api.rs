use std::panic::catch_unwind;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use jni::objects::{JClass, JString};
use jni::sys::{jboolean, jfloat, jint, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;
use torahime_core::{EngineMode, ToraHimeEngine};
use torahime_layout::{DistortionProfile, KeyboardLayoutSpec, TouchPoint};

static ENGINE: OnceLock<Mutex<ToraHimeEngine>> = OnceLock::new();

fn with_engine<R>(default: R, f: impl FnOnce(&mut ToraHimeEngine) -> R) -> R {
    let lock = ENGINE.get_or_init(|| Mutex::new(ToraHimeEngine::new_fallback()));
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        lock.lock().ok().map(|mut guard| f(&mut guard))
    }))
    .ok()
    .flatten()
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
    let out = with_engine("{}".to_string(), |eng| {
        serde_json::json!({
            "mode": eng.mode,
            "mitsume_loaded": eng.is_mitsume_loaded(),
            "nagamochi_loaded": eng.is_nagamochi_loaded(),
            "adaptive_12key": eng.layouts.distortion_12key.adaptive_enabled,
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
    let out = with_engine("{}".to_string(), |eng| {
        let lay = if k == "qwerty" {
            &eng.layouts.qwerty
        } else {
            &eng.layouts.twelve_key
        };
        lay.to_json_pretty().unwrap_or_else(|_| "{}".into())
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
    with_engine(JNI_FALSE, |eng| {
        let Ok(spec) = KeyboardLayoutSpec::from_json(&j) else {
            return JNI_FALSE;
        };
        if k == "qwerty" {
            eng.layouts.set_qwerty_layout(spec);
        } else {
            eng.layouts.set_12key_layout(spec);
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
    let out = with_engine(String::new(), |eng| {
        eng.layouts
            .distortion_12key
            .resolve_touch_key(&eng.layouts.twelve_key, x, y)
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
    let out = with_engine("null".to_string(), |eng| {
        let act = eng.handle_12key_touch(&kid, tx, ty, dx, dy);
        serde_json::to_string(&act).unwrap_or_else(|_| "null".into())
    });
    jstr_out(&mut env, out)
}

#[no_mangle]
pub extern "system" fn Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_getDistortionJson(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    let out = with_engine("{}".to_string(), |eng| {
        eng.layouts.distortion_12key.to_json_pretty().unwrap_or_else(|_| "{}".into())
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
    with_engine(JNI_FALSE, |eng| {
        let Ok(prof) = DistortionProfile::from_json(&j) else {
            return JNI_FALSE;
        };
        eng.layouts.distortion_12key = prof;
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
    let out = with_engine("[]".to_string(), |eng| {
        let p = eng.layouts.distortion_12key.compute_key_polygons(
            &eng.layouts.twelve_key,
            grid_w.max(10) as usize,
            grid_h.max(8) as usize,
        );
        serde_json::to_string(&p).unwrap_or_else(|_| "[]".into())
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
    let out = with_engine("{}".to_string(), |eng| {
        let Ok(pts) = serde_json::from_str::<Vec<TouchPoint>>(&pj) else {
            return "{}".to_string();
        };
        let glide = eng.handle_glide(&pts);
        let state = eng.convert_live();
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
    with_engine(0, |eng| match eng.resolve_12key_flick_dir(&kid, dx, dy) {
        torahime_layout::FlickDirection::Center => 0,
        torahime_layout::FlickDirection::Left => 1,
        torahime_layout::FlickDirection::Up => 2,
        torahime_layout::FlickDirection::Right => 3,
        torahime_layout::FlickDirection::Down => 4,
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
    let out = with_engine("{}".to_string(), |eng| {
        eng.layouts.distortion_12key = DistortionProfile::new(&eng.layouts.twelve_key.id);
        eng.layouts
            .distortion_12key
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

