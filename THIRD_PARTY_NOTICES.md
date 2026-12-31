# Third-Party Notices

寅姫 (ToraHime) のソースコードは **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)** の下で公開されています（[LICENSE](LICENSE)）。

実行時にダウンロードして利用するモデル重み・辞書データ・トークナイザーには、以下の各プロジェクトのライセンスが適用されます。これらのバイナリファイルは本リポジトリには同梱されません。

## 1. Mitsume (`sizumita/mitsume-v1-*`)
- **Source**: https://huggingface.co/collections/sizumita/mitsume-v1
- **Reference spec**: https://github.com/sizumita/mitsume-engine
- **License**: Apache License, Version 2.0

## 2. Nagamochi (`Miwa-Keita/nagamochi-v1-stage2` / `nagamochi-v1-stage2-gguf`)
- **Model weights (`model.safetensors` / `model-Q5_K_M.gguf`)**: Apache License, Version 2.0
- **RWKV-7 reference architecture**: Apache License, Version 2.0
- **Tokenizer**: CC BY-SA 4.0（出典: 京都大学 NLP グループ Japanese character-level GPT-2 Small）
- **Source**: https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2

## 3. Dictionary Data (bundled inside Mitsume `lexicon.dict` / `english.dat`)
- **Mozc Dictionary Data**: BSD 3-Clause License (Copyright Google Inc.)
- **SudachiDict**: Apache License, Version 2.0 (Works Applications Co., Ltd.)
- **Unicode CLDR Japanese Annotations / Emoji Data**: Unicode License v3

## 4. Note on Model Weights and Copyleft
本リポジトリの Pure Rust 推論エンジン・IME フレームワークは独自実装であり、各モデルの重み・辞書データは外部から取得して実行時に読み込む構成です。
配布物（APK やインストーラー）にサードパーティ辞書やトークナイザーを同梱する場合は、上記ライセンス表記・通知文書を必ず同梱してください。
