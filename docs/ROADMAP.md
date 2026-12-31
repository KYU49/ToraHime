# 寅姫 (ToraHime) Roadmap

## Phase 1 (Current)
- Pure Rust SIMD engine (`torahime-tensor`, `torahime-mitsume`, `torahime-nagamochi`, `torahime-layout`, `torahime-core`, `torahime-ffi`)
- Real `mitsume-v1-nano` (Safetensors) and `nagamochi-v1-stage2` (GGUF `Q5_K_M`) inference verified
- Android IME (`icu.ejapon.torahime`, `arm64-v8a`, 16KB page aligned)
  - 12-key Flick + customizable empty flick slots + Power-Voronoi/angle distortion calibrator & optional online EMA
  - Seamless Japanese/English QWERTY Glide input
  - Identical locked bottom-left `🌐` position & shape across both modes
  - Full 1-cell `☆123` (tap: symbols, long-press: emoji)
  - Real-time conversion bar with tappable `|` segment dividers and segment candidate popup
  - In-app Hugging Face model downloader & runtime engine mode switcher

## Phase 2 (Planned)
- Full `MTSMDICT` dictionary builder pipeline (Mozc/Sudachi lexicon import tools outside git)
- Android QWERTY layout visual drag-and-drop editor & richer glide language model
- Real-device latency profiling & ARMv9 `i8mm` / `fp16` dot-product kernels
- Windows TSF IME (`windows/`) built on top of `crates/torahime-ffi/include/torahime.h`
- User dictionary editor, cloud-free encrypted backup/restore of distortion & lexicon profiles
