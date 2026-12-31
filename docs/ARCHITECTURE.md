# 寅姫 (ToraHime) Architecture

## Design Goals

1. **100% Pure Rust + SIMD Core** — Zero C++, `ggml`, or `llama.cpp` runtime dependencies. All tensor loading, quantization, GEMV/GEMM, WKV-7 recurrence, lattice/CRF decoding, and adaptive layout math live in pure Rust crates.
2. **Cross-Platform Shared Engine** — Android (`arm64-v8a` JNI) and Windows (x86-64 TSF C ABI via `torahime.h`) share identical conversion semantics, context handling, and layout schemas.
3. **Zero Bundled Weights** — Models are fetched at runtime on-device (`ModelManager.kt`) or via `scripts/download_models.py`.

## Crate Graph

```text
torahime-tensor     Zero-copy Safetensors/GGUF mmap, Q8_0 packing, lock-free ThreadPool,
                    AVX-512 VNNI / AVX2+FMA+F16C / AArch64 NEON+DotProd kernels
        │
        ├── torahime-mitsume    Dictionary lattice, self-conditioning CRF pruner + EdgeStack,
        │                       GQA/MHA CharLM with prefix KV cache & prefix-trie reranking
        │
        └── torahime-nagamochi  GPT-2 byte-level BPE tokenizer, zero-alloc RWKV-7 12-layer model,
                                L1-resident WKV-7 kernel, prompt prefix cache, prefix-trie scoring,
                                persistent history, Undo rollback & LRU post-correction state RAG

torahime-layout     Declarative JSON layouts, locked 🌐/☆123 invariants, Power-Voronoi 12-key
                    distortion & flick sector skew (+ online EMA), JP/EN QWERTY glide decoder

torahime-core       ToraHimeEngine orchestrating Hybrid/MitsumeOnly/NagamochiOnly/LexiconOnly,
                    smart confidence gating, `|` boundary editing, bidirectional context

torahime-ffi        Stable C ABI (`include/torahime.h`) + optional Android JNI (`--features android`)
```

## Runtime Conversion Modes

| Mode | Fast First Pass | Rescoring / History | Use Case |
| --- | --- | --- | --- |
| `Hybrid` (default) | Mitsume neural + CRF | Nagamochi RWKV-7 (prefix-trie) when history/right-context exists or top margin is close | Best speed × accuracy × personalization |
| `MitsumeOnly` | Mitsume neural + CRF | Mitsume CharLM (trie) | Ultra-low-latency typing |
| `NagamochiOnly` | Nagamochi RWKV-7 greedy | Correction state RAG + persistent history | Maximum contextual continuity |
| `LexiconOnly` | Built-in/user dictionary | None | Zero-model instant fallback |

## SIMD & Memory Optimizations

- **x86-64**: Runtime dispatch to **AVX-512 VNNI** (`_mm512_dpbusd_epi32` processing two 32-element Q8 blocks per instruction with exact unsigned-shift bias correction) or **AVX2+FMA+F16C** (4-row unrolled GEMV & 4-token batched GEMM).
- **AArch64 (Android)**: Runtime dispatch to **ARMv8.2 DotProd** (`vdotq_s32`) or baseline NEON.
- **Lock-free ThreadPool**: Atomic epoch + `next_chunk.fetch_add(1)` with brief spinning eliminates per-chunk mutex contention during GEMV bursts.
- **Zero-alloc RWKV-7**: `Rwkv7Scratch` holds all per-token activations and Q8 quantization buffers across calls; tiny LoRA chains execute inline without pool synchronization.
- **Incremental Prefix Caching & Tries**: Both Mitsume CharLM and Nagamochi RWKV-7 cache prefix states across live keystrokes and traverse candidate sets via a token/character prefix Trie.
