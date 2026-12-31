# 寅姫 (ToraHime)

> [!WARNING]
> **開発中（Experimental / Alpha）— まだ実用段階ではありません**
>
> 現在、初期プロトタイプ・動作検証の段階であり、日常利用には適していません。仕様や設定形式は予告なく破壊的に変更される可能性があります。
>
> 未完了の主な項目：Android 実機での全面検証・調整、大規模辞書（`MTSMDICT`）ビルドパイプライン、Windows TSF 実装（Phase 2）。

**寅姫 (ToraHime)** は、**Pure Rust + SIMD** による独自最適化推論エンジンをコアに持ち、**Mitsume** と **Nagamochi (RWKV-7)** のハイブリッド変換（および各単体モード）に対応した、Android / Windows 向けオープンソース日本語 IME です。

ライセンス: **GNU AGPL-3.0-or-later**（外部モデル・辞書ライセンスは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照）

## 主な特徴

- **完全オリジナルの Pure Rust + SIMD 推論コア（C++ / llama.cpp 依存なし）**
  - `x86-64`: AVX2 + FMA + F16C（および AVX-512 VNNI 実行時ディスパッチ）
  - `aarch64` (Android): NEON + DotProd (`vdotq_s32`) 実行時ディスパッチ
  - ゼロアロケーションのスクラッチアリーナ＆事前パック済み重み (`F16` / `Q8_0` / `Q5_K`)
- **Mitsume × Nagamochi ハイブリッド変換（モード切替対応）**
  - `Hybrid`（既定）: Mitsume による超高速な前後文脈ライブ変換＆文節分割 + Nagamochi (RWKV-7) による確定履歴・訂正履歴を活かしたリランク／補正
  - `MitsumeOnly`: Mitsume-v1 単体動作（超低遅延）
  - `NagamochiOnly`: Nagamochi (RWKV-7) 単体動作（長文脈・履歴学習重視）
  - `LexiconOnly`: モデル未導入時でも即座に動作する軽量内蔵辞書フォールバック
- **前後文脈・確定履歴の活用**
  - カーソル前後の文字列（`left_context` / `right_context`）と確定・訂正履歴を参照して文脈に合った変換を行います
  - Nagamochi の訂正後 RWKV-7 状態を LRU キャッシュし、再入力時に即座に思い出せます
- **Android 向けリアルタイム変換バー**
  - 候補欄にリアルタイム変換済み文字列を表示し、文節区切りを縦線 `|` で描画
  - `|` タップで削除（結合）、文字間タップで追加（分割）、文節タップで別候補ポップアップ表示、右端の確定ボタン／Enter で確定
- **Gboard 準拠の洗練されたレイアウト & 独自カスタマイズ**
  - 12 キー（フリック入力）と日本語/英語シームレス QWERTY（グライド入力）を `🌐` ワンタップで切替
  - `🌐` キーは両配列で左下の同一座標・サイズ（幅 20%）に固定
  - 12 キーの記号ボタン (`☆123`) は 1 マス幅を確保し、長押しで絵文字パネルを表示
  - 空きフリック方向への自由割り当て対応＆JSON 定義によるレイアウト差し替え可能
  - **12 キー適応歪みキャリブレーション**: ユーザーの癖に合わせて各キーのヒット領域（Power-Voronoi 歪み）とフリック方向角を個別調整／オンライン自動適応可能

## ワークスペース構成

| クレート / ディレクトリ | 役割 |
| --- | --- |
| `crates/torahime-tensor` | Pure Rust + SIMD テンソル演算・Safetensors / GGUF ローダー・`Q8_0`/`Q5_K` 量子化・アリーナ |
| `crates/torahime-mitsume` | Mitsume-v1 推論エンジン（統一ラティス、Self-Conditioned Semi-Markov CRF Pruner、3-Tier CharLM） |
| `crates/torahime-nagamochi` | Nagamochi (RWKV-7) 推論エンジン（L1 常駐 WKV-7 SIMD カーネル、確定/訂正履歴・LRU スナップショット RAG） |
| `crates/torahime-layout` | 宣言的 JSON レイアウト、Power-Voronoi 12 キー歪みエンジン、日英シームレス QWERTY グライドデコーダー |
| `crates/torahime-core` | 統合 IME エンジン（Hybrid / MitsumeOnly / NagamochiOnly / LexiconOnly）、CLI & ベンチマーク |
| `crates/torahime-ffi` | C ABI (`torahime.h`) および Android JNI ブリッジ |
| `android/` | Android IME アプリ（Kotlin、`icu.ejapon.torahime`） |
| `windows/` | Windows TSF 実装用スカフォールド（Phase 2 予定） |
| `scripts/` | モデル取得スクリプト・Android ビルドスクリプト |

## クイックスタート（Rust コア）

```bash
# テスト実行
cargo test --workspace --release

# CLI / ベンチマーク実行（モデル未取得でも LexiconOnly で動作確認可能）
cargo run --release -p torahime-core --bin torahime-cli
```

モデルの取得（リポジトリには同梱されません）:

```bash
python3 scripts/download_models.py --mitsume nano --nagamochi q5_k_m
```

## Android IME ビルド（`arm64-v8a`）

```bash
./scripts/build_android.sh
```

`android/app/build/outputs/apk/debug/app-debug.apk` が生成されます。モデル重みはアプリ設定画面から直接 Hugging Face よりダウンロードできます。

## ライセンス

Copyright (C) 2026 KYU49 and ToraHime Contributors.
This program is free software under the **GNU AGPL-3.0-or-later**. See [LICENSE](LICENSE).
