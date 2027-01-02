#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-/opt/android-sdk}}"

if [[ -n "${ANDROID_NDK_HOME:-}" && -d "$ANDROID_NDK_HOME" ]]; then
  NDK="$ANDROID_NDK_HOME"
elif [[ -d "$SDK_DIR/ndk/27.3.13750724" ]]; then
  NDK="$SDK_DIR/ndk/27.3.13750724"
else
  NDK="$(find "$SDK_DIR/ndk" -maxdepth 1 -mindepth 1 -type d | sort -V | tail -n 1)"
fi

if [[ -z "${NDK:-}" || ! -d "$NDK" ]]; then
  echo "Error: Android NDK not found under $SDK_DIR/ndk" >&2
  exit 1
fi

HOST_OS="linux-x86_64"
TOOLCHAIN="$NDK/toolchains/llvm/prebuilt/$HOST_OS/bin"
LINKER="$TOOLCHAIN/aarch64-linux-android26-clang"
AR="$TOOLCHAIN/llvm-ar"
READELF="$TOOLCHAIN/llvm-readelf"
NM="$TOOLCHAIN/llvm-nm"

if [[ ! -x "$LINKER" ]]; then
  echo "Error: NDK linker not found at $LINKER" >&2
  exit 1
fi

echo "==> Using Android SDK: $SDK_DIR"
echo "==> Using Android NDK: $NDK"

export ANDROID_HOME="$SDK_DIR"
export ANDROID_SDK_ROOT="$SDK_DIR"
export ANDROID_NDK_HOME="$NDK"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$LINKER"
export CC_aarch64_linux_android="$LINKER"
export AR_aarch64_linux_android="$AR"
export RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384 ${RUSTFLAGS:-}"

echo "==> Cross-compiling torahime-ffi for aarch64-linux-android (release)..."
cargo build \
  --manifest-path "$ROOT/Cargo.toml" \
  -p torahime-ffi \
  --features android \
  --target aarch64-linux-android \
  --release

SO_SRC="$ROOT/target/aarch64-linux-android/release/libtorahime_ffi.so"
SO_DST_DIR="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$SO_DST_DIR"
cp "$SO_SRC" "$SO_DST_DIR/libtorahime_ffi.so"
echo "==> Copied $SO_DST_DIR/libtorahime_ffi.so ($(du -h "$SO_DST_DIR/libtorahime_ffi.so" | cut -f1))"

echo "==> Verifying JNI symbol exports..."
"$NM" -D "$SO_DST_DIR/libtorahime_ffi.so" | grep "Java_icu_ejapon_torahime_nativebridge_ToraHimeNative_init"

echo "==> Verifying 16KB ELF LOAD segment alignment..."
"$READELF" -l "$SO_DST_DIR/libtorahime_ffi.so" | grep -A 1 "LOAD" | head -n 12

ASSETS_DIR="$ROOT/android/app/src/main/assets"
mkdir -p "$ASSETS_DIR"
cp "$ROOT/THIRD_PARTY_NOTICES.md" "$ASSETS_DIR/THIRD_PARTY_NOTICES.md"
cp "$ROOT/LICENSE" "$ASSETS_DIR/LICENSE"
if [[ ! -f "$ASSETS_DIR/lexicon_lite.dict" && -n "${TORAHIME_FULL_LEXICON:-}" && -f "$TORAHIME_FULL_LEXICON" ]]; then
  echo "==> Building bundled lexicon_lite.dict from $TORAHIME_FULL_LEXICON..."
  python3 "$ROOT/scripts/build_lite_dict.py" --input "$TORAHIME_FULL_LEXICON" --output "$ASSETS_DIR/lexicon_lite.dict"
fi
if [[ -f "$ASSETS_DIR/lexicon_lite.dict" ]]; then
  echo "==> Bundled asset: $ASSETS_DIR/lexicon_lite.dict ($(du -h "$ASSETS_DIR/lexicon_lite.dict" | cut -f1))"
fi

echo "==> Running Android Gradle unit tests & assembleDebug..."
(
  export ANDROID_HOME="$SDK_DIR"
  gradle -p "$ROOT/android" --no-daemon testDebugUnitTest assembleDebug
)

APK="$ROOT/android/app/build/outputs/apk/debug/app-debug.apk"
echo "==> Built APK: $APK ($(du -h "$APK" | cut -f1))"
