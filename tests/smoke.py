#!/usr/bin/env python3
"""Smoke test of a built quickai-voice, with no sound (--no-sound plays at real speed into nothing): it starts, loads a
Kokoro voice, says two sentences in order, the second made while the first is heard, plays a sound file, ends what it
says at a stop, answers a request it does not know, a speaker the voice lacks and a file that is not there with an error
and goes on, says what it plays while asked to (`monitor on`), and ends at the end of its input. With copies of the voice whose espeak-ng
data is damaged, missing, or deleted while it is loaded, it answers or ends, and never hangs. It says Malayalam with Mithi, and is stopped while it
does. Then, with --hear, it writes down a recording with the Omnilingual ASR
model, answers a click of the button with no words, says a model that is not there, and ends at a line that is not a
request; and the same with the Parakeet model, which also writes nothing for silence. Then, with --wake, it refuses keywords the model cannot spot, wakes on a keyword in a recording given in
stretches (and says where it ended), stays quiet on silence, scores a recording, and spells one (what the model hears).

    tests/smoke.py <program> [<voice folder>]

The voice is QUICKAI_VOICE_MODEL or the second argument (a Kokoro folder of sherpa-onnx), else Kokoro v1.0 in 8 bits
(132 MB), downloaded once into models/ (pinned by sha256); the speech model is QUICKAI_HEAR_MODEL (a folder with
model.int8.onnx, tokens.txt and test_wavs/en.wav), else Omnilingual ASR 300M in 8 bits (365 MB), downloaded once into
models/ the same way; the other is QUICKAI_PARAKEET_MODEL (a folder with encoder.int8.onnx, decoder.int8.onnx,
joiner.int8.onnx and tokens.txt), else Parakeet Ultra in 8 bits (672 MB), downloaded once into models/ the same way; the
Mithi is QUICKAI_MITHI_MODEL (its makers' folder), else Mithi v2 Flash (208 MB), downloaded the same way; the wake word's
model is QUICKAI_WAKE_MODEL (a folder of sherpa-onnx's
kws-zipformer-gigaspeech-3.3M), else that model (18 MB), downloaded once into models/ the same way."""

import base64
import hashlib
import io
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = "kokoro-int8-multi-lang-v1_0"
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{MODEL_NAME}.tar.bz2"
MODEL_SHA256 = "986f8279096a8feeba7debbb229c9d878cb52caed46ad53279b2a0557bf121d7"
HEAR_NAME = "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12"
HEAR_URL = f"https://huggingface.co/csukuangfj/{HEAR_NAME}/resolve/6abf1ece20cd2308bdb7d13cd78ec1c44fa4c094/"
HEAR_FILES = {
    "model.int8.onnx": "e7c4e54ee4c4c47829cc6667d5d00ed8ea7bef1dcfeef0fce766f77752a2726c",
    "tokens.txt": "a7a044c52cb29cbe8b0dc1953e92cefd4ca16b0ed968177b6beab21f9a7d0b31",
    "test_wavs/en.wav": "148b936b43ce7c546a866e64da059f0458aee2d65e617f16e9d94f06e8d99ed6",
}
PARAKEET_NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8"
PARAKEET_URL = f"https://huggingface.co/csukuangfj/{PARAKEET_NAME}/resolve/4b0343cafa24552cee726dedd0c36d7aaf97d87d/"
PARAKEET_FILES = {
    "encoder.int8.onnx": "11c856ea0e80397aeff33bdb14ff80e7adf67d331da1797626a9c57b16aa1250",
    "decoder.int8.onnx": "1fab98fe6c12aded87d2da66272cc9e148d0a0044ce3850a12fe56302ec4a922",
    "joiner.int8.onnx": "8a71aaccfdba3d451775507a889afd2257d2e754463fd81095a8c8f290f924c2",
    "tokens.txt": "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
}
MITHI_URL = "https://huggingface.co/Oomni/mithi-v2-flash/resolve/1fc0dd68496a2483508ec764d310146c41ff90be/"
MITHI_FILES = {
    "decoder.safetensors": "ac23543e42b771a985dd835faff45549e798cdce6893675681f9f0a872478cf8",
    "writer.safetensors": "b64ad7c92e8bfe66797f519ad508532a6a314edb51e2c1cc08003d84ea486562",
    "voices.safetensors": "8d0fac38a44762260e2177c188328659fc06c549bd3ff1064ea978d050c6c37f",
    "indic_encoder/model.safetensors": "839472b327c09e1d68d235c654e20e1ebe9d0101f41b9bc22f31fe9032f6ff9c",
    "indic_encoder/old2new.npy": "5aafbba764e27ff63fad04dbb5a297cc00fb01cb63b29a0efcd4a532a8d3aa54",
    "indic_encoder/spiece.model": "3a1173c2b6e144a02c001e289a05b5dbefddf247c50d4dcf42633158b2968fcb",
}

WAKE_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
WAKE_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/{WAKE_NAME}.tar.bz2"
WAKE_SHA256 = "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"
WAKE_FILES = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"



def model_dir(given):
    path = given or os.environ.get("QUICKAI_VOICE_MODEL")
    if path:
        return path
    path = os.path.join(ROOT, "models", MODEL_NAME)
    if not os.path.isdir(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        archive = path + ".tar.bz2"
        if not os.path.exists(archive):
            print(f"downloading {MODEL_URL}", file=sys.stderr)
            urllib.request.urlretrieve(MODEL_URL, archive + ".part")
            os.replace(archive + ".part", archive)
        digest = hashlib.sha256(open(archive, "rb").read()).hexdigest()
        if digest != MODEL_SHA256:
            sys.exit(f"{archive} is not the pinned voice (sha256 {digest})")
        with tarfile.open(archive) as t:
            t.extractall(os.path.dirname(path), filter="data")
    return path


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hear_dir():
    return files_dir("QUICKAI_HEAR_MODEL", HEAR_NAME, HEAR_URL, HEAR_FILES)


def parakeet_dir():
    return files_dir("QUICKAI_PARAKEET_MODEL", PARAKEET_NAME, PARAKEET_URL, PARAKEET_FILES)


def mithi_dir():
    return files_dir("QUICKAI_MITHI_MODEL", "mithi-v2-flash", MITHI_URL, MITHI_FILES)


def files_dir(variable, folder, url, files):
    """The folder `variable` names, else models/`folder` with `files`, each downloaded once and checked."""
    path = os.environ.get(variable)
    if path:
        return path
    path = os.path.join(ROOT, "models", folder)
    for name, sha256 in files.items():
        file = os.path.join(path, name)
        if os.path.exists(file) and sha256_of(file) == sha256:
            continue
        os.makedirs(os.path.dirname(file), exist_ok=True)
        print(f"downloading {url}{name}", file=sys.stderr)
        urllib.request.urlretrieve(url + name, file + ".part")
        digest = sha256_of(file + ".part")
        if digest != sha256:
            sys.exit(f"{file} is not the pinned file (sha256 {digest})")
        os.replace(file + ".part", file)
    return path


def samples_of(wav):
    """The samples of a mono 16-bit WAV file at 16 kHz (made so by a straight line between its own), as 32-bit floats,
    little-endian, and how many there are."""
    with wave.open(wav, "rb") as w:
        assert (w.getnchannels(), w.getsampwidth()) == (1, 2), wav
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    given = [v / 32768 for v in struct.unpack(f"<{len(frames) // 2}h", frames)]
    count = len(given) * 16000 // rate
    out = []
    for i in range(count):
        at = i * rate / 16000
        k = min(int(at), len(given) - 2)
        out.append(given[k] + (given[k + 1] - given[k]) * (at - k))
    return count, struct.pack(f"<{count}f", *out)


def not_ready_with_cut(command):
    """A model cut short, in place of the first of `command` (its fourth part), is said too, and it ends."""
    with tempfile.TemporaryDirectory(prefix="quickai-voice-", ignore_cleanup_errors=True) as scratch:
        cut = os.path.join(scratch, "cut.onnx")
        with open(command[3], "rb") as whole, open(cut, "wb") as f:
            f.write(whole.read(5000))
        tried = subprocess.run([*command[:3], cut, *command[4:]], stdin=subprocess.DEVNULL, capture_output=True,
                               timeout=60)
    lines = tried.stdout.decode().splitlines()
    assert tried.returncode == 1 and lines and json.loads(lines[0]).get("ready") is False, tried


def hearing(program):
    folder = hear_dir()
    recording = samples_of(os.path.join(folder, "test_wavs", "en.wav"))
    hearing_with(program, {"--model": os.path.join(folder, "model.int8.onnx"),
                           "--tokens": os.path.join(folder, "tokens.txt")}, recording, str)
    folder = parakeet_dir()
    parts = {f"--{part}": os.path.join(folder, f"{part}.int8.onnx") for part in ("encoder", "decoder", "joiner")}
    parts["--tokens"] = os.path.join(folder, "tokens.txt")
    # Parakeet writes capitals and punctuation
    hearing_with(program, parts, recording, lambda text: "".join(c for c in text.lower() if c not in ",.!?"))
    # one kind of model or the other, and all the files of it
    for wrong in ({**parts, "--model": parts["--encoder"]}, {k: v for k, v in parts.items() if k != "--joiner"}):
        refused = subprocess.run([program, "--hear", *(a for pair in wrong.items() for a in pair)],
                                 stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
        assert refused.returncode == 2 and b"--joiner" in refused.stderr, refused


def hearing_with(program, files, recording, plain):
    """--hear with the model of `files` (each option and its file) writes down `recording`, as `plain` makes it."""
    count, samples = recording
    command = [program, "--hear", *(a for pair in files.items() for a in pair)]

    # a model that is not there is said, and it ends
    first = command[3]
    missing = subprocess.run([*command[:3], "/nowhere/model.onnx", *command[4:]],
                             stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    said = json.loads(missing.stdout.decode().splitlines()[0])
    assert missing.returncode == 1 and said.get("ready") is False and "/nowhere/model.onnx" in said["error"], said
    not_ready_with_cut(command)

    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    started = time.time()
    hello = json.loads(proc.stdout.readline())
    assert hello.get("ready") is True and hello["version"] == open(os.path.join(ROOT, "VERSION")).read().strip(), hello
    print(f"hearing: {os.path.basename(first)} loaded in {time.time() - started:.2f} s")

    def ask(line, payload=b""):
        proc.stdin.write(line.encode() + b"\n" + payload)
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    said = ask(f"transcribe 1 {count} auto", samples)
    assert said["id"] == 1 and "ask not what your country can do for you" in plain(said["text"]), said
    assert said["language"] is None, said
    print(f"a {count / 16000:.1f} s recording written down in {said['ms']} ms: {said['text']}")
    said = ask(f"transcribe 2 {count} en", samples)
    assert said["id"] == 2 and said["language"] == "en" and "your country" in said["text"], said
    # a click of the button: no words
    said = ask("transcribe 3 100 auto", samples[:400])
    assert said == {"id": 3, "text": "", "language": None, "ms": said["ms"]}, said
    # silence: no words
    said = ask("transcribe 4 32000 auto", bytes(4 * 32000))
    assert said["id"] == 4 and not said["text"].strip(), said
    # a line that is not a request ends it: what follows cannot be told from samples
    said = ask("hello")
    assert said["id"] is None and "not a request" in said["error"], said
    assert proc.wait(timeout=30) == 0


def wake_dir():
    path = os.environ.get("QUICKAI_WAKE_MODEL")
    if path:
        return path
    path = os.path.join(ROOT, "models", WAKE_NAME)
    if not os.path.isdir(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        archive = path + ".tar.bz2"
        if not os.path.exists(archive):
            print(f"downloading {WAKE_URL}", file=sys.stderr)
            urllib.request.urlretrieve(WAKE_URL, archive + ".part")
            os.replace(archive + ".part", archive)
        digest = sha256_of(archive)
        if digest != WAKE_SHA256:
            sys.exit(f"{archive} is not the pinned wake-word model (sha256 {digest})")
        with tarfile.open(archive) as t:
            t.extractall(os.path.dirname(path), filter="data")
    return path


def waking(program):
    folder = wake_dir()
    files = [os.path.join(folder, f"{part}-{WAKE_FILES}") for part in ("encoder", "decoder", "joiner")]
    command = [program, "--wake", "--encoder", files[0], "--decoder", files[1], "--joiner", files[2],
               "--tokens", os.path.join(folder, "tokens.txt")]
    not_ready_with_cut(command)
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    hello = json.loads(proc.stdout.readline())
    assert hello.get("ready") is True and hello["version"] == open(os.path.join(ROOT, "VERSION")).read().strip(), hello

    def send(line, payload=b""):
        proc.stdin.write(line.encode() + b"\n" + payload)
        proc.stdin.flush()

    def ask(line, payload=b""):
        send(line, payload)
        return json.loads(proc.stdout.readline())

    def keywords(text):
        data = text.encode()
        return ask(f"keywords {len(data)}", data)

    # what the model cannot spot is refused, and it goes on (sherpa-onnx would end the program on an unknown token)
    said = keywords("▁NOT_A_TOKEN :1.5 @X\n")
    assert said.get("keywords") is False and said["error"], said
    said = keywords("▁LOVE LY ▁CHI L D :1.5 @LOVELY CHILD\n")
    assert said.get("keywords") is False, said
    said = keywords("▁LOVE LY ▁CHI L D :1.5 @LOVELY_CHILD\n")
    assert said == {"keywords": True}, said

    # a recording given in stretches of 100 ms wakes it, once, soon after the words end (about 6 s in): `at` is how much
    # it had been given then
    count, samples = samples_of(os.path.join(folder, "test_wavs", "1.wav"))
    send("begin 0.25")
    block = 1600
    for start in range(0, count, block):
        n = min(block, count - start)
        send(f"audio {n}", samples[start * 4:(start + n) * 4])
    send("end")
    heard = []
    while True:
        said = json.loads(proc.stdout.readline())
        if said.get("ended"):
            break
        heard.append(said)
    assert [h.get("woke") for h in heard] == ["LOVELY_CHILD"], heard
    assert 5.8 < heard[0]["at"] < 7.5, heard
    print(f"waking: heard “lovely child” ending at {heard[0]['at']:.2f} s")

    # silence wakes nothing
    quiet = struct.pack("<16000f", *([0.0] * 16000))
    send("begin 0.25")
    send("audio 16000", quiet)
    assert ask("end") == {"ended": True}
    said = ask(f"score {count}", samples)
    assert 0.0 < said["score"] <= 0.95, said
    assert ask("score 16000", quiet) == {"score": 0}, "silence scores nothing"
    print(f"waking: the recording scores {said['score']:.2f}")
    # spell: what the model hears, as text and its own tokens (the recording says "... a lovely child ...")
    said = ask(f"spell {count}", samples)
    assert "LOVELY CHILD" in said["spelt"], said
    assert said["tokens"] and all(t.strip() == t for t in said["tokens"]), said
    assert "▁LOVE" in said["tokens"], said
    # silence gives a short word at most (the model says "AND" for pure zeros): QuickAI keeps only spellings close to its word
    assert len(ask("spell 16000", quiet)["tokens"]) <= 1, "silence spells a short word at most"
    print(f"waking: spelt {len(said['tokens'])} tokens")
    send("quit")
    assert proc.wait(timeout=30) == 0


def kokoro(folder):
    model = next(f for f in ("model.onnx", "model.int8.onnx") if os.path.exists(os.path.join(folder, f)))
    lexicons = [os.path.join(folder, f) for f in ("lexicon-us-en.txt", "lexicon-zh.txt")
                if os.path.exists(os.path.join(folder, f))]
    voice = {
        "kind": "kokoro",
        "model": os.path.join(folder, model),
        "voices": os.path.join(folder, "voices.bin"),
        "tokens": os.path.join(folder, "tokens.txt"),
        "data_dir": os.path.join(folder, "espeak-ng-data"),
        "lexicon": ",".join(lexicons),
    }
    if os.path.isdir(os.path.join(folder, "dict")):
        voice["dict_dir"] = os.path.join(folder, "dict")
    return voice


def tone(seconds=1.0, rate=16000):
    """A WAV file of a 440 Hz tone, 16-bit mono."""
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
                               for i in range(frames)))
    return out.getvalue()


class Voice:
    def __init__(self, program, stderr=None):
        self.proc = subprocess.Popen([program, "--no-sound"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=stderr)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put((time.time(), json.loads(line)))
        self.lines.put((time.time(), None))

    def send(self, text, payload=b""):
        self.proc.stdin.write(text.encode() + b"\n" + payload)
        self.proc.stdin.flush()

    def next(self, timeout=60):
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            sys.exit("no answer in time")


# how long a load that cannot work may take to be answered, or to end the program
SOON = 10


def damaged(program, folder):
    """Copies of the voice in `folder` with espeak-ng's data damaged, missing, or deleted while it is loaded: the program
    answers or ends soon, and never hangs (espeak-ng calls exit() when it cannot read its data). `folder` itself is only
    read. Every case is tried, then those that failed are said."""
    wrong = []
    with tempfile.TemporaryDirectory(prefix="quickai-voice-", ignore_cleanup_errors=True) as scratch:
        copy = os.path.join(scratch, "voice")
        data = os.path.join(copy, "espeak-ng-data")

        def fresh():
            shutil.rmtree(copy, ignore_errors=True)
            shutil.copytree(folder, copy, dirs_exist_ok=True)

        def case(name, trial):
            with tempfile.TemporaryFile() as errors:
                voice = Voice(program, stderr=errors)
                try:
                    assert voice.next()[1].get("ready") is True
                    print(f"{name}: {trial(voice, errors)}")
                except (AssertionError, OSError, subprocess.TimeoutExpired) as e:
                    wrong.append(name)
                    print(f"{name}: FAILED: {e}")
                finally:
                    # only the one started here, and only if it is still there
                    if voice.proc.poll() is None:
                        voice.proc.kill()
                    voice.proc.wait()

        def load(voice):
            voice.send("load\t" + json.dumps(kokoro(copy)))
            return time.time()

        def answer(voice, seconds):
            """The next answer, or None once the program has ended."""
            try:
                return voice.lines.get(timeout=seconds)[1]
            except queue.Empty:
                raise AssertionError(f"neither an answer nor an end within {seconds:.0f} s") from None

        def ended_by_itself(voice, errors):
            code = voice.proc.wait(timeout=SOON)
            errors.seek(0)
            said = errors.read().decode(errors="replace")
            assert code != 0 and said.strip(), f"ended with {code}, saying {said!r}"
            return code, said

        loads = []

        def refused_then_good(path, damage, end):
            def trial(voice, _errors):
                with open(path, "rb") as f:
                    whole = f.read()
                damage(path)
                try:
                    started = load(voice)
                    said = answer(voice, SOON)
                    took = time.time() - started
                finally:
                    # whole again, for the load below and for the next case
                    with open(path, "wb") as f:
                        f.write(whole)
                assert said and said.get("loaded") is False and said["error"], said
                assert not path.startswith(data) or os.path.basename(path) in said["error"], said
                # it goes on: the same program loads the voice once it is whole again, and speaks
                started = load(voice)
                said = answer(voice, 60)
                assert said and said.get("loaded") is True, said
                loads.append(time.time() - started)
                voice.send("say\t1\t3\t1.0\tA xylophonist.")
                assert [answer(voice, 60) for _ in range(2)] == [{"id": 1, "began": True}, {"id": 1, "ended": True}]
                end(voice)
                assert voice.proc.wait(timeout=SOON) == 0
                return f"refused in {took:.2f} s, then loaded whole in {loads[-1]:.2f} s"
            return trial

        def empty(path):
            os.truncate(path, 0)

        def half(path):
            os.truncate(path, os.path.getsize(path) // 2)

        def blank(path):
            # as a loss of power can leave a file: as long as it was, and nothing but zeros
            size = os.path.getsize(path)
            with open(path, "wb") as f:
                f.write(bytes(size))

        def garbled(path):
            with open(path, "r+b") as f:
                f.write(b"\xa5" * 4)

        def say_quit(voice):
            voice.send("quit")

        def close(voice):
            voice.proc.stdin.close()

        fresh()
        for name, damage, end in (("phondata", empty, say_quit), ("phondata", os.remove, close),
                                  ("phondata", garbled, close), ("phontab", half, close), ("phontab", garbled, close),
                                  ("phonindex", half, close), ("phonindex", blank, close),
                                  ("intonations", empty, close)):
            case(f"{name}, {damage.__name__}", refused_then_good(os.path.join(data, name), damage, end))
        # and a model that is cut short, which onnxruntime throws an exception for
        case("the model, half", refused_then_good(kokoro(copy)["model"], half, close))

        # what is wrong cannot all be found before the load. espeak-ng takes a folder of this name in its data's place,
        # finds nothing in it and calls exit(), each time: the program ends at once, and says so
        def exit_called(voice, errors):
            started = load(voice)
            said = answer(voice, 60)
            assert said is None, said
            code, why = ended_by_itself(voice, errors)
            # on Windows the library's exit() is its own, and only the library says why
            assert os.name == "nt" or "a library ended the program" in why, why
            return f"ended with {code} in {time.time() - started:.2f} s"

        fresh()
        os.mkdir(os.path.join(data, "espeak-ng-data"))
        case("exit() called by espeak-ng", exit_called)

        # the voice's folder deleted while it is loaded, at several moments: espeak-ng reads its data towards the end
        def deleted(after):
            def trial(voice, errors):
                started = load(voice)
                time.sleep(after)
                shutil.rmtree(copy, ignore_errors=True)
                said = answer(voice, after + SOON)
                took = time.time() - started
                if said is None:
                    return f"ended with {ended_by_itself(voice, errors)[0]} in {took:.2f} s"
                assert "loaded" in said, said
                voice.proc.stdin.close()
                assert voice.proc.wait(timeout=SOON) == 0
                return f"answered in {took:.2f} s: {json.dumps(said)}"
            return trial

        usual = min(loads, default=1.2)
        for part in (0.3, 0.6, 0.7, 0.8, 0.9):
            fresh()
            case(f"folder deleted {usual * part:.2f} s into the load", deleted(usual * part))
    assert not wrong, f"a damaged voice: {', '.join(wrong)}"


def mithi(program, kokoro_folder):
    """Mithi, for the languages of India: loaded, heard, stopped while it makes a sentence, and what is wrong said."""
    folder = mithi_dir()
    given = {"kind": "mithi", "graphs": os.path.join(os.path.dirname(os.path.abspath(program)), "mithi"), "dir": folder,
             "data_dir": os.path.join(kokoro_folder, "espeak-ng-data"), "language": "ml"}
    voice = Voice(program)
    voice.next()
    for key, value, why in (("dir", "/nowhere", "no file"), ("language", "fr", "doesn't read"), ("graphs", "/nowhere", "no file"),
                            ("data_dir", "/nowhere", ""), ("dir", "", "needs dir")):
        voice.send("load\t" + json.dumps(dict(given, **{key: value})))
        _, said = voice.next()
        assert said.get("loaded") is False and why in said["error"], (key, said)
    started = time.time()
    voice.send("load\t" + json.dumps(given))
    _, loaded = voice.next()
    assert loaded == {"loaded": True, "speakers": 10, "rate": 24000}, loaded
    print(f"loaded Mithi in {time.time() - started:.2f} s")

    # Malayalam with a number and English in it; at another speed it is as much shorter
    heard = []
    text = "\u0d07\u0d28\u0d4d\u0d28\u0d4d 25 files \u0d15\u0d3f\u0d1f\u0d4d\u0d1f\u0d3f, \u0d28\u0d28\u0d4d\u0d26\u0d3f."
    for id, speed in ((1, "1.0"), (2, "1.5")):
        asked = time.time()
        voice.send(f"say\t{id}\t1\t{speed}\t{text}")
        (b, e), (x, f) = voice.next(), voice.next()
        assert e == {"id": id, "began": True} and f == {"id": id, "ended": True}, (e, f)
        heard.append(x - b)
        print(f"Mithi at speed {speed}: began {b - asked:.2f} s after it was asked for, heard {x - b:.2f} s")
    assert 1.5 < heard[0] < 7 and 1.2 < heard[0] / heard[1] < 1.9, heard

    # nothing to be said is nothing, and a long text without punctuation is said
    voice.send("say\t3\t1\t1.0\t...")
    assert voice.next()[1] == {"id": 3, "began": True} and voice.next()[1] == {"id": 3, "ended": True}
    voice.send("say\t4\t1\t3.0\t" + "\u0d28\u0d28\u0d4d\u0d26\u0d3f " * 200)
    # stopped while it is made
    time.sleep(0.5)
    voice.send("stop")
    stopped = time.time()
    ends = []
    while not ends or ends[-1] != {"stopped": True}:
        ends.append(voice.next()[1])
    assert {"id": 4, "ended": True, "stopped": True} in ends, ends
    voice.send("say\t5\t12\t1.0\t.")
    _, e = voice.next()
    assert e["id"] == 5 and "no speaker" in e["error"], e
    print(f"Mithi: stopped, and back after {time.time() - stopped:.2f} s")

    # another voice in its place, and it again
    for load in (kokoro(kokoro_folder), dict(given, language="ta")):
        voice.send("load\t" + json.dumps(load))
        assert voice.next()[1].get("loaded") is True
        voice.send("say\t6\t3\t1.0\tHello.")
        assert voice.next()[1] == {"id": 6, "began": True} and voice.next()[1] == {"id": 6, "ended": True}
    voice.proc.stdin.close()
    assert voice.proc.wait(timeout=30) == 0


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    program = sys.argv[1]
    folder = model_dir(sys.argv[2] if len(sys.argv) > 2 else None)
    voice = Voice(program)
    _, hello = voice.next()
    assert hello.get("ready") is True and hello.get("sound") is True, hello
    version = open(os.path.join(ROOT, "VERSION")).read().strip()
    assert hello["version"] == version, hello
    print(f"ready: quickai-voice {hello['version']}, sherpa-onnx {hello['sherpa_onnx']}")

    # a file that is not there is said, and nothing is replaced
    missing = dict(kokoro(folder), model="/nowhere/model.onnx")
    voice.send("load\t" + json.dumps(missing))
    _, said = voice.next()
    assert said.get("loaded") is False and "/nowhere/model.onnx" in said["error"], said

    started = time.time()
    voice.send("load\t" + json.dumps(kokoro(folder)))
    _, loaded = voice.next()
    assert loaded.get("loaded") is True and loaded["speakers"] > 0 and loaded["rate"] > 0, loaded
    print(f"loaded {os.path.basename(folder)} in {time.time() - started:.2f} s: "
          f"{loaded['speakers']} speakers at {loaded['rate']} Hz")

    # two sentences, heard in order; the second was made while the first was heard
    asked = time.time()
    voice.send("say\t1\t3\t1.0\tIn 2026 there were 3 cats, a xylophonist and a quick brown fox.")
    voice.send("say\t2\t3\t1.0\tAnd this is the second sentence.")
    events = [voice.next() for _ in range(4)]
    kinds = [(e["id"], "began" if e.get("began") else "ended") for _, e in events]
    assert kinds == [(1, "began"), (1, "ended"), (2, "began"), (2, "ended")], events
    (b1, _), (e1, _), (b2, _), (e2, _) = events
    first, heard1, gap, heard2 = b1 - asked, e1 - b1, b2 - e1, e2 - b2
    print(f"first sentence began {first:.2f} s after it was asked for; heard {heard1:.2f} s, then the second "
          f"{gap:.2f} s later, heard {heard2:.2f} s")
    # the numbers and the word the lexicon lacks are said: a sentence of that length is several seconds
    assert 3.5 < heard1 < 12, heard1
    assert gap < 0.3, f"the second sentence was not made while the first was heard ({gap:.2f} s)"
    assert 0.8 < heard2 < 6, heard2

    # a sound file, played as a sentence is
    voice.send(f"play\t3\t{len(tone())}", tone())
    (b3, e), (x3, f) = voice.next(), voice.next()
    assert e == {"id": 3, "began": True} and f == {"id": 3, "ended": True}, (e, f)
    assert 0.8 < x3 - b3 < 1.4, x3 - b3
    print(f"a 1 s sound file heard for {x3 - b3:.2f} s")

    # a stop ends what is heard and what waits to be
    long_one = "This is a long sentence that goes on and on, " * 6
    voice.send(f"say\t4\t0\t1.0\t{long_one}")
    voice.send("say\t5\t0\t1.0\tThis one is never heard.")
    _, e = voice.next()
    assert e == {"id": 4, "began": True}, e
    time.sleep(0.5)
    voice.send("stop")
    ends = [voice.next()[1] for _ in range(3)]
    assert {"id": 4, "ended": True, "stopped": True} in ends, ends
    assert {"id": 5, "ended": True, "stopped": True} in ends, ends
    assert ends[-1] == {"stopped": True}, ends

    # what it does not know is said, and it goes on
    voice.send("hello")
    _, e = voice.next()
    assert "not a request" in e.get("error", ""), e
    voice.send(f"say\t6\t{loaded['speakers']}\t1.0\tNo such speaker.")
    _, e = voice.next()
    assert e["id"] == 6 and "no speaker" in e["error"], e
    voice.send("say\t7\t3\t1.25\tStill here.")
    _, e = voice.next()
    _, f = voice.next()
    assert e == {"id": 7, "began": True} and f == {"id": 7, "ended": True}, (e, f)

    # what the device plays is said too (`monitor on`, for QuickAI's echo cancellation): 16 kHz 16-bit samples as base64
    # every 20 ms while there is sound, the sentence in them; nothing after `monitor off`
    voice.send("monitor\ton")
    _, e = voice.next()
    assert e == {"monitor": True}, e
    voice.send("say\t8\t3\t1.0\tWhat is played is said.")
    played, said = [], []
    while not any(x.get("ended") for x in said):
        at, x = voice.next()
        if "played" in x:
            played.append((at, base64.b64decode(x["played"])))
        else:
            said.append(x)
    assert said == [{"id": 8, "began": True}, {"id": 8, "ended": True}], said
    samples = [s for _, b in played for s in struct.unpack(f"<{len(b) // 2}h", b)]
    loud = [i for i, s in enumerate(samples) if abs(s) > 300]
    assert loud and (loud[-1] - loud[0]) / 16000 > 0.8, f"the sentence is not in what was played ({len(samples)})"
    gaps = [b[0] - a[0] for a, b in zip(played, played[1:])]
    assert gaps and max(gaps) < 0.2, max(gaps)
    voice.send("monitor\toff")
    while True:
        _, e = voice.next()
        if "played" not in e:
            break
    assert e == {"monitor": False}, e
    print(f"monitor: {len(played)} lines, {len(samples) / 16000:.2f} s of what was played, the sentence "
          f"{(loud[-1] - loud[0]) / 16000:.2f} s of it")

    voice.proc.stdin.close()
    assert voice.proc.wait(timeout=30) == 0

    mithi(program, folder)
    damaged(program, folder)
    hearing(program)
    waking(program)
    print("all well")


if __name__ == "__main__":
    main()
