# 寅姫 (ToraHime) — Windows TSF (Phase 2)

Phase 2 では、Rust コア (`torahime-core` + `torahime-ffi`) が公開する安定した C ABI (`crates/torahime-ffi/include/torahime.h`) を利用して、Windows Text Services Framework (TSF) ベースの日本語 IME を構築します。

## 構成予定

- `ToraHimeTsf.dll`: `ITfTextInputProcessorEx` / `ITfCompositionSink` / `ITfKeyEventSink` 実装
- `torahime_ffi.dll` (or 静的リンク `torahime_ffi.lib`): Pure Rust SIMD (AVX-512 VNNI / AVX2+FMA+F16C) 変換コア
- 周辺コンテキスト取得: `ITfContextView` / `ITfRange::ShiftStart`・`ShiftEnd` でカーソル前後のテキストを取得し `torahime_update_context(left, right)` へ渡す
- 候補ウィンドウ / ライブ変換バー: `torahime_toggle_boundary_display` と `torahime_segment_candidates_json` を共有し、Android 版と同じ `|` 文節編集体験を提供

## ビルド方法（予定）

```powershell
cargo build -p torahime-ffi --release --target x86_64-pc-windows-msvc
```

`crates/torahime-ffi/include/torahime.h` を C++ / WinRT プロジェクトへ取り込み、`torahime_create()`〜`torahime_destroy()` のハンドル経由で呼び出してください。
