#!/usr/bin/env bash
# This computer's own build, for development: build/out/local/quickai-voice with the host's cmake and compiler, and
# sherpa-onnx's libraries beside it (Linux or macOS; Windows builds with build/windows.sh).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
case "$(uname -s)" in
    Linux) SYSTEM=linux ;;
    Darwin) SYSTEM=macos ;;
    *) echo "error: build/local.sh builds on Linux or macOS" >&2; exit 1 ;;
esac
SHERPA="$(fetch_sherpa "$SYSTEM")"
OUT="$ROOT_DIR/build/out/local"
cmake -S "$ROOT_DIR" -B "$OUT" -DSHERPA_ONNX_DIR="$SHERPA" $(mithi_options) >/dev/null
cmake --build "$OUT" -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu)" --target quickai-voice mithi-explain
if [ "$SYSTEM" = linux ]; then
    cp "$SHERPA"/lib/libsherpa-onnx-c-api.so "$SHERPA"/lib/libonnxruntime.so "$OUT/"
else
    cp "$SHERPA"/lib/libsherpa-onnx-c-api.dylib "$SHERPA"/lib/libonnxruntime*.dylib "$OUT/"
fi
mkdir -p "$OUT/mithi" && cp "$ROOT_DIR"/mithi/*.onnx "$OUT/mithi/"
echo "==> $OUT/quickai-voice"
