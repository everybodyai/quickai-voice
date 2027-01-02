#!/usr/bin/env bash
# Linux x86_64: quickai-voice built in Ubuntu 20.04 (build/docker/linux.Dockerfile), beside sherpa-onnx's libraries
# (found there: RPATH $ORIGIN), into dist/quickai-voice-<version>-linux-x86_64.tar.gz. Needs Docker.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
SHERPA="$(fetch_sherpa linux)"
IMAGE=quickai-voice/linux:focal
docker build -q -t "$IMAGE" -f "$BUILD_DIR/docker/linux.Dockerfile" "$BUILD_DIR/docker" >/dev/null
echo "==> Linux"
docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT_DIR:/src" -w /src "$IMAGE" sh -c "
    cmake -S . -B build/out/linux-build -DSHERPA_ONNX_DIR=/src/build/.cache/$(basename "$SHERPA") $(mithi_options /src) >/dev/null &&
    cmake --build build/out/linux-build -j \$(nproc) --target quickai-voice"
PKG="quickai-voice-$VERSION-linux-x86_64"
OUT="$ROOT_DIR/build/out/$PKG"
rm -rf "$OUT" && mkdir -p "$OUT"
cp "$ROOT_DIR/build/out/linux-build/quickai-voice" "$OUT/"
strip "$OUT/quickai-voice"
cp "$SHERPA/lib/libsherpa-onnx-c-api.so" "$SHERPA/lib/libonnxruntime.so" "$OUT/"
stage_notices "$OUT"
tar -C "$ROOT_DIR/build/out" -czf "$DIST_DIR/$PKG.tar.gz" "$PKG"
echo "==> $DIST_DIR/$PKG.tar.gz"
