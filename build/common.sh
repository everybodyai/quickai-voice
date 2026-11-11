# What the build scripts share: the version, the sherpa-onnx each system builds with (pinned), where packages go, and how
# a package is made.
set -euo pipefail
BUILD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$BUILD_DIR")"
VERSION="$(head -n 1 "$ROOT_DIR/VERSION")"
DIST_DIR="$ROOT_DIR/dist"
CACHE_DIR="$ROOT_DIR/build/.cache"
mkdir -p "$DIST_DIR" "$CACHE_DIR"

# sherpa-onnx's own builds of its C library and onnxruntime, from its release: shared, with text-to-speech, and on
# Windows the MT build (the C++ runtime linked in, so that nothing is installed beside it). 1.13.8 is the last release
# with espeak-ng: 2.0 dropped it, and Kokoro then skips every word its lexicon lacks (numbers among them), where 1.13.8
# lets espeak-ng say them.
SHERPA_ONNX_VERSION=1.13.8
SHERPA_ONNX_RELEASE="https://github.com/k2-fsa/sherpa-onnx/releases/download/v$SHERPA_ONNX_VERSION"
SHERPA_ONNX_LINUX=sherpa-onnx-v$SHERPA_ONNX_VERSION-linux-x64-shared
SHERPA_ONNX_LINUX_SHA256=c0bdb7907d3a74bba1d55d22bf4d9fa75586cf1530614ebe88a27b9118e015c4
SHERPA_ONNX_WINDOWS=sherpa-onnx-v$SHERPA_ONNX_VERSION-win-x64-shared-MT-Release
SHERPA_ONNX_WINDOWS_SHA256=6dffdc715a4465b989446a6105265d2cb345e7101591a17d35534b6758f6e8df
SHERPA_ONNX_MACOS=sherpa-onnx-v$SHERPA_ONNX_VERSION-osx-universal2-shared
SHERPA_ONNX_MACOS_SHA256=2249f97f10df7d828af1b0d10e3d1eeaa2198b60b9a999a7ed853c150181ccfd

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch_sherpa linux|windows|macos: sherpa-onnx's build for that system, downloaded once into build/.cache, checked
# against its pin and unpacked; prints the folder it is in.
fetch_sherpa() {
    local name sum
    case "$1" in
        linux) name=$SHERPA_ONNX_LINUX sum=$SHERPA_ONNX_LINUX_SHA256 ;;
        windows) name=$SHERPA_ONNX_WINDOWS sum=$SHERPA_ONNX_WINDOWS_SHA256 ;;
        macos) name=$SHERPA_ONNX_MACOS sum=$SHERPA_ONNX_MACOS_SHA256 ;;
        *) echo "fetch_sherpa: no system $1" >&2; return 1 ;;
    esac
    local archive="$CACHE_DIR/$name.tar.bz2"
    if [ ! -f "$CACHE_DIR/$name/include/sherpa-onnx/c-api/c-api.h" ]; then
        if [ ! -f "$archive" ] || [ "$(sha256_of "$archive")" != "$sum" ]; then
            echo "==> downloading $name.tar.bz2" >&2
            curl -fL --retry 3 -s -o "$archive.part" "$SHERPA_ONNX_RELEASE/$name.tar.bz2"
            mv "$archive.part" "$archive"
        fi
        local got
        got="$(sha256_of "$archive")"
        if [ "$got" != "$sum" ]; then
            echo "error: $name.tar.bz2 is not the pinned build (sha256 $got)" >&2
            return 1
        fi
        rm -rf "${CACHE_DIR:?}/$name"
        tar -C "$CACHE_DIR" -xjf "$archive"
    fi
    echo "$CACHE_DIR/$name"
}

# The files every package has beside the program: the licences, and what the package is.
stage_notices() {
    local out="$1"
    cp "$ROOT_DIR/LICENSE" "$out/LICENSE"
    cp "$ROOT_DIR/licenses/sherpa-onnx.txt" "$out/LICENSE-sherpa-onnx"
    cp "$ROOT_DIR/licenses/onnxruntime.txt" "$out/LICENSE-onnxruntime"
    cp "$ROOT_DIR/licenses/onnxruntime-third-party-notices.txt" "$out/ThirdPartyNotices-onnxruntime.txt"
    cp "$ROOT_DIR/licenses/miniaudio.txt" "$out/LICENSE-miniaudio"
    cp "$ROOT_DIR/licenses/espeak-ng.txt" "$out/NOTICE-espeak-ng.txt"
    cat >"$out/README.txt" <<NOTE
quickai-voice $VERSION (sherpa-onnx $SHERPA_ONNX_VERSION, onnxruntime 1.28.2, miniaudio 0.11.25)

The program QuickAI runs to read its answers aloud, and to write down what you say with the Omnilingual speech model:
https://github.com/everybodyai/quickai-voice
It is started by QuickAI, which downloads it when you first choose a voice or that speech model; README.md of the
repository says how it is talked to. No voice or speech model comes with it: QuickAI downloads the one you choose, which
keeps its own licence.

LICENSE is its own (GPL-3.0). It is built with sherpa-onnx (LICENSE-sherpa-onnx, Apache-2.0), whose libraries are beside
it and contain espeak-ng (GPL-3.0 or later; NOTICE-espeak-ng.txt says where its source is), with onnxruntime
(LICENSE-onnxruntime, MIT, and ThirdPartyNotices-onnxruntime.txt), and with miniaudio (LICENSE-miniaudio, public domain
or MIT-0). Its source: https://github.com/everybodyai/quickai-voice
NOTE
}

# The SHA-256 of every package of this version, in dist/SHA256SUMS.
write_sums() {
    (cd "$DIST_DIR" && shasum -a 256 quickai-voice-"$VERSION"-* 2>/dev/null || sha256sum quickai-voice-"$VERSION"-*) |
        grep -v SHA256SUMS >"$DIST_DIR/SHA256SUMS"
    echo "==> $DIST_DIR/SHA256SUMS"
    cat "$DIST_DIR/SHA256SUMS"
}
