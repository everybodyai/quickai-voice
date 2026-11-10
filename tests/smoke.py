#!/usr/bin/env python3
"""Smoke test of a built quickai-voice, with no sound (--no-sound plays at real speed into nothing): it starts, loads a
Kokoro voice, says two sentences in order, the second made while the first is heard, plays a sound file, ends what it
says at a stop, answers a request it does not know, a speaker the voice lacks and a file that is not there with an error
and goes on, and ends at the end of its input.

    tests/smoke.py <program> [<voice folder>]

The voice is QUICKAI_VOICE_MODEL or the second argument (a Kokoro folder of sherpa-onnx), else Kokoro v1.0 in 8 bits
(132 MB), downloaded once into models/ (pinned by sha256)."""

import hashlib
import io
import json
import math
import os
import queue
import struct
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = "kokoro-int8-multi-lang-v1_0"
MODEL_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{MODEL_NAME}.tar.bz2"
MODEL_SHA256 = "72c347230107ef8a31098ec4d468a605244beef5f1ed00db97efa13518800653"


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
    def __init__(self, program):
        self.proc = subprocess.Popen([program, "--no-sound"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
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

    voice.proc.stdin.close()
    assert voice.proc.wait(timeout=30) == 0
    print("all well")


if __name__ == "__main__":
    main()
