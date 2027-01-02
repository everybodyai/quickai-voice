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
# Android: its libraries for each ABI (jniLibs/<abi>/libsherpa-onnx-c-api.so and libonnxruntime.so, the C++ runtime
# linked into each), and no headers: the C API's header is taken from the release's source, pinned too.
SHERPA_ONNX_ANDROID=sherpa-onnx-v$SHERPA_ONNX_VERSION-android
SHERPA_ONNX_ANDROID_SHA256=2ff63469a71cb6009aa2e3ed5f4a670f8abdcbe4bb9ffd23776afc792a6b4f44
SHERPA_ONNX_C_API_H="https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v$SHERPA_ONNX_VERSION/sherpa-onnx/c-api/c-api.h"
SHERPA_ONNX_C_API_H_SHA256=2a1b95084be8fd1deb3228fcad2fd3f7f0258b64582f7402281ec174c7b7f4ce

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# fetch_pinned <url> <file> <sha256>: the file downloaded once into build/.cache and checked against its pin.
fetch_pinned() {
    local file="$CACHE_DIR/$2" got
    if [ ! -f "$file" ] || [ "$(sha256_of "$file")" != "$3" ]; then
        echo "==> downloading $2" >&2
        curl -fL --retry 3 -s -o "$file.part" "$1"
        mv "$file.part" "$file"
    fi
    got="$(sha256_of "$file")"
    if [ "$got" != "$3" ]; then
        echo "error: $2 is not the pinned file (sha256 $got)" >&2
        return 1
    fi
}

# fetch_sherpa linux|windows|macos|android: sherpa-onnx's build for that system, downloaded once into build/.cache,
# checked against its pin and unpacked; prints the folder it is in (for android: jniLibs/<abi>/ and include/).
fetch_sherpa() {
    local name sum
    case "$1" in
        linux) name=$SHERPA_ONNX_LINUX sum=$SHERPA_ONNX_LINUX_SHA256 ;;
        windows) name=$SHERPA_ONNX_WINDOWS sum=$SHERPA_ONNX_WINDOWS_SHA256 ;;
        macos) name=$SHERPA_ONNX_MACOS sum=$SHERPA_ONNX_MACOS_SHA256 ;;
        android) name=$SHERPA_ONNX_ANDROID sum=$SHERPA_ONNX_ANDROID_SHA256 ;;
        *) echo "fetch_sherpa: no system $1" >&2; return 1 ;;
    esac
    if [ ! -f "$CACHE_DIR/$name/include/sherpa-onnx/c-api/c-api.h" ]; then
        fetch_pinned "$SHERPA_ONNX_RELEASE/$name.tar.bz2" "$name.tar.bz2" "$sum"
        rm -rf "${CACHE_DIR:?}/$name"
        if [ "$1" = android ]; then
            # its archive has no folder of its own, and no header
            fetch_pinned "$SHERPA_ONNX_C_API_H" "c-api-v$SHERPA_ONNX_VERSION.h" "$SHERPA_ONNX_C_API_H_SHA256"
            mkdir -p "$CACHE_DIR/$name/include/sherpa-onnx/c-api"
            tar -C "$CACHE_DIR/$name" -xjf "$CACHE_DIR/$name.tar.bz2"
            cp "$CACHE_DIR/c-api-v$SHERPA_ONNX_VERSION.h" "$CACHE_DIR/$name/include/sherpa-onnx/c-api/c-api.h"
        else
            tar -C "$CACHE_DIR" -xjf "$CACHE_DIR/$name.tar.bz2"
        fi
    fi
    echo "$CACHE_DIR/$name"
}

# What Mithi is built with besides: the espeak-ng that sherpa-onnx 1.13.8 is built with (the same source reads the same
# data), and the headers of the onnxruntime that comes with sherpa-onnx.
ESPEAK_NG=ed530aa113046142eb5115cf2fc9157854d0ffe1
ESPEAK_NG_SHA256=e4e262cbe34f7fe21f91f1ba3397f2728e1f30eafbae7853f2b753a9ed13f0dd
ONNXRUNTIME_VERSION=1.28.2
ONNXRUNTIME_HEADERS="
b69a133143c0da61782b2b02cc8a620d21ac139231fd211719776d10385135c1 onnxruntime_c_api.h
c6bf005e4063b7db911d0a6b030452bcb9d4fc5e87530a39d94c4a5fcd311b61 onnxruntime_cxx_api.h
97f960b1bc4a372918893ef4c77102dee725ccfce0d76607f4570b03e7e28325 onnxruntime_cxx_inline.h
db86df0f846b8d3bdbf429a5c76c5805293196575ca3c475878612591cd18e51 onnxruntime_ep_c_api.h
5ce3b054e798eced8d14f5b86e98692fd33470463f96194ce0700a2d53dd8721 onnxruntime_error_code.h
88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0 onnxruntime_float16.h"

# fetch_espeak: espeak-ng's source, downloaded once into build/.cache; prints the folder it is in.
fetch_espeak() {
    if [ ! -f "$CACHE_DIR/espeak-ng-$ESPEAK_NG/CMakeLists.txt" ]; then
        fetch_pinned "https://github.com/csukuangfj/espeak-ng/archive/$ESPEAK_NG.zip" "espeak-ng-$ESPEAK_NG.zip" \
            "$ESPEAK_NG_SHA256"
        cmake -E chdir "$CACHE_DIR" cmake -E tar xf "espeak-ng-$ESPEAK_NG.zip"
    fi
    echo "$CACHE_DIR/espeak-ng-$ESPEAK_NG"
}

# fetch_onnxruntime_headers: prints the folder they are in.
fetch_onnxruntime_headers() {
    local folder="onnxruntime-$ONNXRUNTIME_VERSION-headers" sum name
    mkdir -p "$CACHE_DIR/$folder"
    while read -r sum name; do
        [ -n "$name" ] || continue
        fetch_pinned "https://raw.githubusercontent.com/microsoft/onnxruntime/v$ONNXRUNTIME_VERSION/include/onnxruntime/core/session/$name" \
            "$folder/$name" "$sum"
    done <<<"$ONNXRUNTIME_HEADERS"
    echo "$CACHE_DIR/$folder"
}

# The folders cmake is given for Mithi, as its options; on Windows as Windows writes them.
mithi_options() {
    local espeak headers
    espeak="$(fetch_espeak)"
    headers="$(fetch_onnxruntime_headers)"
    if command -v cygpath >/dev/null 2>&1; then
        espeak="$(cygpath -m "$espeak")" headers="$(cygpath -m "$headers")"
    fi
    echo "-DESPEAK_NG_DIR=${1:+$1/}${espeak#"${1:+$ROOT_DIR/}"} -DONNXRUNTIME_INCLUDE_DIR=${1:+$1/}${headers#"${1:+$ROOT_DIR/}"}"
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
    # how Mithi is computed; its weights are downloaded
    if [ "${MITHI:-yes}" = yes ]; then
        mkdir -p "$out/mithi"
        cp "$ROOT_DIR"/mithi/*.onnx "$out/mithi/"
        cp "$ROOT_DIR/licenses/mithi.txt" "$out/LICENSE-mithi.txt"
    fi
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
or MIT-0). The folder mithi holds how the voice model Mithi is computed, without its weights (LICENSE-mithi.txt, Apache-2.0). Its source: https://github.com/everybodyai/quickai-voice
NOTE
}

# The SHA-256 of every package of this version, in dist/SHA256SUMS.
write_sums() {
    (cd "$DIST_DIR" && shasum -a 256 quickai-voice-"$VERSION"-* 2>/dev/null || sha256sum quickai-voice-"$VERSION"-*) |
        grep -v SHA256SUMS >"$DIST_DIR/SHA256SUMS"
    echo "==> $DIST_DIR/SHA256SUMS"
    cat "$DIST_DIR/SHA256SUMS"
}
