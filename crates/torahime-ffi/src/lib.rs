use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::catch_unwind;
use std::path::Path;

use torahime_core::{EngineMode, ToraHimeEngine};
use torahime_layout::{DistortionProfile, KeyboardLayoutSpec, TouchPoint};

#[cfg(feature = "android")]
mod jni_api;

pub struct ToraHimeHandle {
    pub engine: ToraHimeEngine,
}

unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> &'a str {
    if ptr.is_null() {
        ""
    } else {
        CStr::from_ptr(ptr).to_str().unwrap_or("")
    }
}

fn to_c_string(s: String) -> *mut c_char {
    CString::new(s).unwrap_or_else(|_| CString::new("{}").unwrap()).into_raw()
}

fn state_json(engine: &mut ToraHimeEngine) -> String {
    serde_json::to_string(&engine.convert_live()).unwrap_or_else(|_| "{}".into())
}

#[no_mangle]
pub extern "C" fn torahime_create() -> *mut ToraHimeHandle {
    Box::into_raw(Box::new(ToraHimeHandle {
        engine: ToraHimeEngine::new_fallback(),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_destroy(handle: *mut ToraHimeHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(CString::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_load_mitsume(handle: *mut ToraHimeHandle, bundle_dir_utf8: *const c_char) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let dir = cstr_to_str(bundle_dir_utf8);
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let h = &mut *handle;
        if h.engine.load_mitsume_bundle(Path::new(dir), None).is_ok() { 0 } else { -2 }
    }))
    .unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn torahime_load_nagamochi_gguf(
    handle: *mut ToraHimeHandle,
    gguf_path_utf8: *const c_char,
    repack_q8: i32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let path = cstr_to_str(gguf_path_utf8);
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let h = &mut *handle;
        if h.engine.load_nagamochi_gguf(Path::new(path), repack_q8 != 0, 64, None).is_ok() { 0 } else { -2 }
    }))
    .unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn torahime_set_mode(handle: *mut ToraHimeHandle, mode_utf8: *const c_char) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let mode_s = cstr_to_str(mode_utf8);
    if let Some(m) = EngineMode::from_str_name(mode_s) {
        (*handle).engine.set_mode(m);
        0
    } else {
        -2
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_update_context(
    handle: *mut ToraHimeHandle,
    left_utf8: *const c_char,
    right_utf8: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    h.engine.update_surrounding_text(cstr_to_str(left_utf8), cstr_to_str(right_utf8));
    to_c_string(serde_json::to_string(&h.engine.last_state).unwrap_or_else(|_| "{}".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_append_kana(handle: *mut ToraHimeHandle, text_utf8: *const c_char) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    h.engine.append_kana(cstr_to_str(text_utf8));
    to_c_string(state_json(&mut h.engine))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_append_romaji(handle: *mut ToraHimeHandle, ch_utf8: *const c_char) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    h.engine.append_romaji(cstr_to_str(ch_utf8));
    to_c_string(state_json(&mut h.engine))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_backspace(handle: *mut ToraHimeHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    h.engine.backspace();
    to_c_string(state_json(&mut h.engine))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_cycle_modifier(handle: *mut ToraHimeHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    h.engine.apply_modifier_cycle();
    to_c_string(state_json(&mut h.engine))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_toggle_boundary_display(
    handle: *mut ToraHimeHandle,
    display_char_idx: i32,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    let st = h.engine.toggle_boundary_at_display_char(display_char_idx.max(0) as usize);
    to_c_string(serde_json::to_string(&st).unwrap_or_else(|_| "{}".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_toggle_boundary_reading(
    handle: *mut ToraHimeHandle,
    reading_char_idx: i32,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    let st = h.engine.toggle_boundary_at_reading_pos(reading_char_idx.max(0) as usize);
    to_c_string(serde_json::to_string(&st).unwrap_or_else(|_| "{}".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_segment_candidates_json(
    handle: *mut ToraHimeHandle,
    seg_idx: i32,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("[]".into());
    }
    let h = &mut *handle;
    let cands = h.engine.segment_candidates(seg_idx.max(0) as usize);
    to_c_string(serde_json::to_string(&cands).unwrap_or_else(|_| "[]".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_select_candidate(
    handle: *mut ToraHimeHandle,
    seg_idx: i32,
    surface_utf8: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    let st = h.engine.select_segment_candidate(seg_idx.max(0) as usize, cstr_to_str(surface_utf8));
    to_c_string(serde_json::to_string(&st).unwrap_or_else(|_| "{}".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_commit(handle: *mut ToraHimeHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string(String::new());
    }
    to_c_string((*handle).engine.commit())
}

#[no_mangle]
pub unsafe extern "C" fn torahime_clear_composing(handle: *mut ToraHimeHandle) {
    if !handle.is_null() {
        (*handle).engine.clear_composing();
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_undo_last_commit(handle: *mut ToraHimeHandle) -> i32 {
    if handle.is_null() {
        return 0;
    }
    if (*handle).engine.undo_last_commit() { 1 } else { 0 }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_clear_history(handle: *mut ToraHimeHandle) {
    if !handle.is_null() {
        (*handle).engine.clear_history();
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_set_incognito(handle: *mut ToraHimeHandle, incognito: i32) {
    if !handle.is_null() {
        (*handle).engine.set_incognito(incognito != 0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_get_layout_json(
    handle: *mut ToraHimeHandle,
    kind_utf8: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &*handle;
    let layout = if cstr_to_str(kind_utf8) == "qwerty" {
        &h.engine.layouts.qwerty
    } else {
        &h.engine.layouts.twelve_key
    };
    to_c_string(layout.to_json_pretty().unwrap_or_else(|_| "{}".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_set_layout_json(
    handle: *mut ToraHimeHandle,
    kind_utf8: *const c_char,
    layout_json: *const c_char,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let Ok(spec) = KeyboardLayoutSpec::from_json(cstr_to_str(layout_json)) else {
        return -2;
    };
    let h = &mut *handle;
    if cstr_to_str(kind_utf8) == "qwerty" {
        h.engine.layouts.set_qwerty_layout(spec);
    } else {
        h.engine.layouts.set_12key_layout(spec);
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn torahime_get_distortion_json(handle: *mut ToraHimeHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    to_c_string((*handle).engine.layouts.distortion_12key.to_json_pretty().unwrap_or_else(|_| "{}".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_set_distortion_json(
    handle: *mut ToraHimeHandle,
    dist_json: *const c_char,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let Ok(prof) = DistortionProfile::from_json(cstr_to_str(dist_json)) else {
        return -2;
    };
    (*handle).engine.layouts.distortion_12key = prof;
    0
}

#[no_mangle]
pub unsafe extern "C" fn torahime_get_distortion_polygons_json(
    handle: *mut ToraHimeHandle,
    grid_w: i32,
    grid_h: i32,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("[]".into());
    }
    let h = &*handle;
    let polys = h
        .engine
        .layouts
        .distortion_12key
        .compute_key_polygons(&h.engine.layouts.twelve_key, grid_w.max(10) as usize, grid_h.max(8) as usize);
    to_c_string(serde_json::to_string(&polys).unwrap_or_else(|_| "[]".into()))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_decode_glide_json(
    handle: *mut ToraHimeHandle,
    points_json: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("[]".into());
    }
    let Ok(pts) = serde_json::from_str::<Vec<TouchPoint>>(cstr_to_str(points_json)) else {
        return to_c_string("[]".into());
    };
    let h = &mut *handle;
    let cands = h.engine.handle_glide(&pts);
    let state = h.engine.convert_live();
    let payload = serde_json::json!({
        "glide_candidates": cands,
        "state": state,
    });
    to_c_string(payload.to_string())
}

#[no_mangle]
pub unsafe extern "C" fn torahime_load_nagamochi_safetensors(
    handle: *mut ToraHimeHandle,
    dir_utf8: *const c_char,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let dir = cstr_to_str(dir_utf8);
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let h = &mut *handle;
        if h.engine
            .load_nagamochi_safetensors_dir(Path::new(dir), 64, None)
            .is_ok()
        {
            0
        } else {
            -2
        }
    }))
    .unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn torahime_commit_direct(
    handle: *mut ToraHimeHandle,
    text_utf8: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string(String::new());
    }
    to_c_string((*handle).engine.commit_direct(cstr_to_str(text_utf8)))
}

#[no_mangle]
pub unsafe extern "C" fn torahime_reset_distortion(handle: *mut ToraHimeHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let h = &mut *handle;
    h.engine.layouts.distortion_12key = DistortionProfile::new(&h.engine.layouts.twelve_key.id);
    to_c_string(
        h.engine
            .layouts
            .distortion_12key
            .to_json_pretty()
            .unwrap_or_else(|_| "{}".into()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn torahime_resolve_12key_flick_dir(
    handle: *mut ToraHimeHandle,
    key_id_utf8: *const c_char,
    dx: f32,
    dy: f32,
) -> i32 {
    if handle.is_null() {
        return 0;
    }
    match (*handle)
        .engine
        .resolve_12key_flick_dir(cstr_to_str(key_id_utf8), dx, dy)
    {
        torahime_layout::FlickDirection::Center => 0,
        torahime_layout::FlickDirection::Left => 1,
        torahime_layout::FlickDirection::Up => 2,
        torahime_layout::FlickDirection::Right => 3,
        torahime_layout::FlickDirection::Down => 4,
    }
}

#[no_mangle]
pub unsafe extern "C" fn torahime_fit_distortion_from_strokes_json(
    handle: *mut ToraHimeHandle,
    strokes_json: *const c_char,
) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    let Ok(strokes) = serde_json::from_str::<Vec<torahime_layout::CalibrationStroke>>(cstr_to_str(strokes_json)) else {
        return to_c_string("{}".into());
    };
    let h = &mut *handle;
    let prof = DistortionProfile::fit_from_strokes(&h.engine.layouts.twelve_key, &strokes);
    let json = prof.to_json_pretty().unwrap_or_else(|_| "{}".into());
    h.engine.layouts.distortion_12key = prof;
    to_c_string(json)
}

#[no_mangle]
pub unsafe extern "C" fn torahime_load_torahime_engine_gguf(
    handle: *mut ToraHimeHandle,
    gguf_path_utf8: *const c_char,
    repack_q8: i32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let path = cstr_to_str(gguf_path_utf8);
    catch_unwind(std::panic::AssertUnwindSafe(|| {
        let h = &mut *handle;
        if h.engine
            .load_torahime_engine_gguf(Path::new(path), repack_q8 != 0, 64, None)
            .is_ok()
        {
            0
        } else {
            -2
        }
    }))
    .unwrap_or(-3)
}

#[no_mangle]
pub unsafe extern "C" fn torahime_set_addon_dict_files(
    handle: *mut ToraHimeHandle,
    paths_newline_utf8: *const c_char,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let s = cstr_to_str(paths_newline_utf8);
    let paths: Vec<&Path> = s
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(Path::new)
        .collect();
    (*handle).engine.set_addon_dict_files(&paths) as i32
}

#[no_mangle]
pub unsafe extern "C" fn torahime_set_glide_config_json(
    handle: *mut ToraHimeHandle,
    config_json: *const c_char,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let Ok(cfg) = serde_json::from_str::<torahime_core::GlideConfig>(cstr_to_str(config_json)) else {
        return -2;
    };
    (*handle).engine.glide_cfg = cfg;
    0
}

#[no_mangle]
pub unsafe extern "C" fn torahime_get_glide_config_json(handle: *mut ToraHimeHandle) -> *mut c_char {
    if handle.is_null() {
        return to_c_string("{}".into());
    }
    to_c_string(serde_json::to_string(&(*handle).engine.glide_cfg).unwrap_or_else(|_| "{}".into()))
}

