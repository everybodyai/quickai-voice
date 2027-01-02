#!/usr/bin/env bash
# macOS: one quickai-voice for Apple silicon and Intel, beside sherpa-onnx's universal libraries (found there:
# @loader_path), for macOS 13.3 and later as QuickAI, into dist/quickai-voice-<version>-macos-universal.tar.gz. Runs on a
# Mac with the Xcode Command Line Tools and cmake.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
if [ "$(uname -s)" != Darwin ]; then
    echo "error: build/macos.sh runs on macOS" >&2
    exit 1
fi
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.3}"
SHERPA="$(fetch_sherpa macos)"
echo "==> macOS, Apple silicon and Intel"
cmake -S "$ROOT_DIR" -B "$ROOT_DIR/build/out/macos-build" -DSHERPA_ONNX_DIR="$SHERPA" $(mithi_options) \
    -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" >/dev/null
cmake --build "$ROOT_DIR/build/out/macos-build" -j "$(sysctl -n hw.ncpu)" --target quickai-voice
PKG="quickai-voice-$VERSION-macos-universal"
OUT="$ROOT_DIR/build/out/$PKG"
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$ROOT_DIR/build/out/macos-build/quickai-voice" "$OUT/"
strip "$OUT/quickai-voice"
# the libraries under the names they are asked for by (a link and its file both become files)
for lib in "$SHERPA"/lib/libsherpa-onnx-c-api.dylib "$SHERPA"/lib/libonnxruntime*.dylib; do
    cp -L "$lib" "$OUT/"
done
otool -L "$OUT/quickai-voice" "$OUT/libsherpa-onnx-c-api.dylib" | sed 's/^/    /'
for file in "$OUT"/*.dylib "$OUT/quickai-voice"; do
    if [ -n "${MACOS_SIGN_IDENTITY:-}" ]; then
        codesign --force --sign "$MACOS_SIGN_IDENTITY" --timestamp --options runtime "$file"
    else
        codesign --force --sign - "$file"
    fi
done
stage_notices "$OUT"
tar -C "$ROOT_DIR/build/out" -czf "$DIST_DIR/$PKG.tar.gz" "$PKG"
echo "==> $DIST_DIR/$PKG.tar.gz"
