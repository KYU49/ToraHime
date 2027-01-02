# Third-Party Notices

寅姫 (ToraHime) のソースコードは **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)** の下で公開されています（[LICENSE](LICENSE)）。

実行時にダウンロードして利用するモデル重み・追加辞書データ、および内蔵軽量辞書・OSS ライブラリには、以下の各プロジェクトのライセンスが適用されます。

## 1. torahime-engine (`KYU49/torahime-engine`)
- **Source**: https://github.com/KYU49/torahime-engine
- **Model weights (`torahime_engine_*.gguf`)**: Apache License, Version 2.0
- **Tokenizer**: CC BY-SA 4.0（出典: 京都大学 NLP グループ Japanese character-level GPT-2 Small）

## 2. Mitsume (`sizumita/mitsume-v1-*`)
- **Source**: https://huggingface.co/collections/sizumita/mitsume-v1
- **Reference spec**: https://github.com/sizumita/mitsume-engine
- **License**: Apache License, Version 2.0

## 3. Nagamochi (`Miwa-Keita/nagamochi-v1-stage2` / `nagamochi-v1-stage2-gguf`)
- **Model weights (`model.safetensors` / `model-Q5_K_M.gguf`)**: Apache License, Version 2.0
- **RWKV-7 reference architecture**: Apache License, Version 2.0
- **Tokenizer**: CC BY-SA 4.0（出典: 京都大学 NLP グループ Japanese character-level GPT-2 Small）
- **Source**: https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2

## 4. Bundled Dictionary Data (`lexicon_lite.dict` / Mitsume `lexicon.dict` / `english.dat`)
- **Mozc Dictionary Data**: BSD 3-Clause License (Copyright Google Inc.)
- **SudachiDict**: Apache License, Version 2.0 (Works Applications Co., Ltd.)
- **Unicode CLDR Japanese Annotations / Emoji Data**: Unicode License v3

## 5. Optional Add-on Dictionaries (downloaded at runtime)
- **`tokuhirom/jawiki-kana-kanji-dict`** (`SKK-JISYO.jawiki`): CC BY-SA 4.0 / MIT（Wikipedia 日本語版由来）
- **`ncaq/dic-nico-intersection-pixiv`**: ニコニコ・ピクシブ辞書データ
- **`skk-dev/dict`** (`SKK-JISYO.L` / `jinmei` / `station`): GPL-2.0
- **`ymrl/SKK-JISYO.emoji-ja`**: 絵文字 SKK 辞書
- **`shirry0129/anime_abbreviation_IME_dict`**: アニメ略称辞書

## 6. Bundled Open-Source Libraries
### Android / Kotlin
- `androidx.core:core-ktx`: Apache License, Version 2.0
- `androidx.appcompat:appcompat`: Apache License, Version 2.0
- `com.google.android.material:material`: Apache License, Version 2.0
- `org.jetbrains.kotlinx:kotlinx-coroutines-android`: Apache License, Version 2.0

### Rust Crates
- `serde`, `serde_json`, `memmap2`, `half`, `rustc-hash`, `thiserror`, `jni`: MIT OR Apache-2.0

## 7. Note on Model Weights and Copyleft
本リポジトリの Pure Rust 推論エンジン・IME フレームワークは独自実装であり、各モデルの重み・追加辞書データは外部から取得して実行時に読み込む構成です。
配布物（APK やインストーラー）にサードパーティ辞書やトークナイザーを同梱する場合は、本通知文書および `LICENSE` を必ず同梱してください。
