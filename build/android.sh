#!/usr/bin/env bash
# Android: quickai-voice for phones (arm64-v8a) and the emulator (x86_64), Android 9 (API 28) and later, with the Android
# NDK, beside sherpa-onnx's own Android libraries (libsherpa-onnx-c-api.so, libonnxruntime.so; found there: RUNPATH
# $ORIGIN), into build/out/android/<abi>/ and dist/quickai-voice-<version>-android.tar.gz. QuickAI for Android packs it as
# a native library of the app (lib<name>.so in jniLibs/<abi>/, the two libraries beside it), which Android unpacks into a
# folder it may run programs from, and starts it as the desktop does.
#
# The C++ runtime is linked into the program (c++_static), as sherpa-onnx links it into each of its libraries: nothing
# else is needed beside them (no libc++_shared.so). They talk only through sherpa-onnx's C API, so each may keep its
# own. Sound is played through AAudio (OpenSL ES where that fails), which miniaudio opens when it starts.
#
# ANDROID_NDK_HOME (or the newest NDK under $ANDROID_HOME/ndk, ~/Android/Sdk by default) gives the compilers; cmake and
# ninja are the SDK's (sdkmanager "cmake;3.22.1") or this computer's. ABIS="arm64-v8a x86_64" and ANDROID_API=28 by
# default. The program is aligned for 16 KB memory pages, which newer phones use, as sherpa-onnx's libraries are.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SDK="${ANDROID_HOME:-$HOME/Android/Sdk}"
NDK="${ANDROID_NDK_HOME:-$({ ls -d "$SDK"/ndk/* 2>/dev/null || true; } | sort -V | tail -1)}"
if [ ! -f "$NDK/build/cmake/android.toolchain.cmake" ]; then
    echo "error: no Android NDK (set ANDROID_NDK_HOME)" >&2
    exit 1
fi
CMAKE_DIR="$({ ls -d "$SDK"/cmake/* 2>/dev/null || true; } | sort -V | tail -1)"
if [ -x "$CMAKE_DIR/bin/cmake" ]; then
    CMAKE="$CMAKE_DIR/bin/cmake" NINJA="$CMAKE_DIR/bin/ninja"
else
    CMAKE="$(command -v cmake)" NINJA="$(command -v ninja)"
fi
STRIP="$NDK/toolchains/llvm/prebuilt/$(uname -s | tr 'A-Z' 'a-z')-x86_64/bin/llvm-strip"
ABIS="${ABIS:-arm64-v8a x86_64}"
API="${ANDROID_API:-28}"
SHERPA="$(fetch_sherpa android)"
OUT="$ROOT_DIR/build/out/android"
rm -rf "$OUT" && mkdir -p "$OUT"
for abi in $ABIS; do
    case "$abi" in
        arm64-v8a | x86_64) ;;
        *) echo "error: build/android.sh builds arm64-v8a and x86_64, not $abi" >&2; exit 1 ;;
    esac
    echo "==> Android, $abi"
    "$CMAKE" -S "$ROOT_DIR" -B "$ROOT_DIR/build/out/android-$abi" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" \
        -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$abi" \
        -DANDROID_PLATFORM="android-$API" -DANDROID_STL=c++_static -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON \
        -DCMAKE_BUILD_TYPE=Release -DSHERPA_ONNX_DIR="$SHERPA" -DQUICKAI_VOICE_MITHI=OFF >/dev/null
    "$CMAKE" --build "$ROOT_DIR/build/out/android-$abi" -j "$(nproc)" --target quickai-voice
    mkdir -p "$OUT/$abi"
    "$STRIP" -o "$OUT/$abi/quickai-voice" "$ROOT_DIR/build/out/android-$abi/quickai-voice"
    cp "$SHERPA/jniLibs/$abi/libsherpa-onnx-c-api.so" "$SHERPA/jniLibs/$abi/libonnxruntime.so" "$OUT/$abi/"
done
MITHI=no stage_notices "$OUT"
PKG="quickai-voice-$VERSION-android"
rm -rf "$ROOT_DIR/build/out/$PKG" && cp -r "$OUT" "$ROOT_DIR/build/out/$PKG"
tar -C "$ROOT_DIR/build/out" -czf "$DIST_DIR/$PKG.tar.gz" "$PKG"
echo "==> $DIST_DIR/$PKG.tar.gz"
