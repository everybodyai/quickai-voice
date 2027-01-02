#!/usr/bin/env bash
# Windows x86_64: quickai-voice built with MSVC (the C++ runtime linked in, /MT, as sherpa-onnx's MT build has it), beside
# sherpa-onnx's DLLs, into dist/quickai-voice-<version>-windows-x86_64.zip. Runs in Git Bash on Windows with Visual
# Studio's C++ tools and cmake on the path (the Release workflow, on windows-latest), and 7-Zip.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SHERPA="$(fetch_sherpa windows)"
# cmake and MSVC take Windows paths
win() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }
echo "==> Windows"
cmake -S "$(win "$ROOT_DIR")" -B "$(win "$ROOT_DIR/build/out/windows-build")" -A x64 \
    -DSHERPA_ONNX_DIR="$(win "$SHERPA")" $(mithi_options) >/dev/null
cmake --build "$(win "$ROOT_DIR/build/out/windows-build")" --config Release --target quickai-voice
PKG="quickai-voice-$VERSION-windows-x86_64"
OUT="$ROOT_DIR/build/out/$PKG"
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$ROOT_DIR/build/out/windows-build/Release/quickai-voice.exe" "$OUT/"
cp "$SHERPA/lib/sherpa-onnx-c-api.dll" "$SHERPA/lib/onnxruntime.dll" "$SHERPA/lib/onnxruntime_providers_shared.dll" "$OUT/"
stage_notices "$OUT"
rm -f "$DIST_DIR/$PKG.zip"
(cd "$ROOT_DIR/build/out" && 7z a -tzip -bso0 "$(win "$DIST_DIR/$PKG.zip")" "$PKG")
echo "==> $DIST_DIR/$PKG.zip"
