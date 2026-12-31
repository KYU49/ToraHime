#ifndef TORAHIME_H
#define TORAHIME_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ToraHimeHandle ToraHimeHandle;

ToraHimeHandle* torahime_create(void);
void torahime_destroy(ToraHimeHandle* handle);

/* Returns 0 on success, non-zero on error. */
int32_t torahime_load_mitsume(ToraHimeHandle* handle, const char* bundle_dir_utf8);
int32_t torahime_load_nagamochi_gguf(ToraHimeHandle* handle, const char* gguf_path_utf8, int32_t repack_q8);
int32_t torahime_load_nagamochi_safetensors(ToraHimeHandle* handle, const char* dir_utf8);
int32_t torahime_set_mode(ToraHimeHandle* handle, const char* mode_utf8);

/* All returned char* strings must be freed via torahime_string_free(). */
char* torahime_update_context(ToraHimeHandle* handle, const char* left_utf8, const char* right_utf8);
char* torahime_append_kana(ToraHimeHandle* handle, const char* text_utf8);
char* torahime_append_romaji(ToraHimeHandle* handle, const char* ch_utf8);
char* torahime_backspace(ToraHimeHandle* handle);
char* torahime_cycle_modifier(ToraHimeHandle* handle);
char* torahime_toggle_boundary_display(ToraHimeHandle* handle, int32_t display_char_idx);
char* torahime_toggle_boundary_reading(ToraHimeHandle* handle, int32_t reading_char_idx);
char* torahime_segment_candidates_json(ToraHimeHandle* handle, int32_t seg_idx);
char* torahime_select_candidate(ToraHimeHandle* handle, int32_t seg_idx, const char* surface_utf8);
char* torahime_commit(ToraHimeHandle* handle);
char* torahime_commit_direct(ToraHimeHandle* handle, const char* text_utf8);
void torahime_clear_composing(ToraHimeHandle* handle);
int32_t torahime_undo_last_commit(ToraHimeHandle* handle);
void torahime_clear_history(ToraHimeHandle* handle);
void torahime_set_incognito(ToraHimeHandle* handle, int32_t incognito);

char* torahime_get_layout_json(ToraHimeHandle* handle, const char* kind_utf8);
int32_t torahime_set_layout_json(ToraHimeHandle* handle, const char* kind_utf8, const char* layout_json);
char* torahime_get_distortion_json(ToraHimeHandle* handle);
int32_t torahime_set_distortion_json(ToraHimeHandle* handle, const char* dist_json);
char* torahime_reset_distortion(ToraHimeHandle* handle);
char* torahime_fit_distortion_from_strokes_json(ToraHimeHandle* handle, const char* strokes_json);
int32_t torahime_resolve_12key_flick_dir(ToraHimeHandle* handle, const char* key_id_utf8, float dx, float dy);
char* torahime_get_distortion_polygons_json(ToraHimeHandle* handle, int32_t grid_w, int32_t grid_h);
char* torahime_decode_glide_json(ToraHimeHandle* handle, const char* points_json);

void torahime_string_free(char* ptr);

#ifdef __cplusplus
}
#endif

#endif /* TORAHIME_H */
