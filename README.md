# quickai-voice

The program [QuickAI](https://github.com/everybodyai/quickai) runs to read its answers aloud: a voice of
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (Kokoro, Kitten, Matcha or VITS), or Mithi for the languages of India, kept loaded, and this computer's
sound device through [miniaudio](https://miniaud.io). It makes each sentence into sound one ahead of what is heard, says
when a sentence begins to be heard and when it has been, and stops at once when told. It opens the voice's files and the
sound device, and connects to nothing.

With `--hear`, it writes down what a person said instead, with Meta's [Omnilingual
ASR](https://github.com/facebookresearch/omnilingual-asr) model run by sherpa-onnx: 1600 languages, Malayalam, Telugu
and Kannada among them, which whisper writes poorly; or (0.6.0 and later) with a Parakeet model, for 25 languages of
Europe, which it writes more accurately and quicker than whisper does. QuickAI uses
[quickai-whisper](https://github.com/everybodyai/quickai-whisper) for the others. It then opens the model's files and no
sound device.

With `--wake`, it listens for a wake word in the stretches of sound QuickAI gives it, with a small keyword-spotting model
of sherpa-onnx. It opens the model's files and no sound device: QuickAI keeps the microphone.

**No voice or speech model comes with it.** QuickAI downloads the voice or speech model the person chooses (each keeps
its own licence) and this program when it is first needed; the packages of QuickAI carry neither.

| What | Where |
|---|---|
| The program | [`src/main.cpp`](src/main.cpp) |
| Mithi | [`src/mithi.cpp`](src/mithi.cpp), and [`mithi/`](mithi): how it is computed, made by [`tools/mithi/`](tools/mithi) |
| espeak-ng, for Mithi | the source sherpa-onnx builds with, downloaded and pinned by [`build/common.sh`](build/common.sh) |
| sherpa-onnx | its own prebuilt shared libraries, release v1.13.8, downloaded and pinned by [`build/common.sh`](build/common.sh) |
| miniaudio | [`src/third_party/miniaudio.h`](src/third_party/miniaudio.h), v0.11.25 |
| The builds | [`build/`](build): `linux.sh` (in Docker), `windows.sh` (MSVC), `macos.sh` (on a Mac), `android.sh` (NDK), `local.sh` |
| The test | [`tests/smoke.py`](tests/smoke.py) |
| Releases | [`.github/workflows/release.yml`](.github/workflows/release.yml) |

## Using it

```
quickai-voice [--threads N] [--verbose] [--no-sound]
quickai-voice --hear --model <model.onnx> --tokens <tokens.txt> [--threads N] [--verbose]
quickai-voice --hear --encoder <e.onnx> --decoder <d.onnx> --joiner <j.onnx> --tokens <tokens.txt> [--threads N] [--verbose]
quickai-voice --wake --encoder <e.onnx> --decoder <d.onnx> --joiner <j.onnx> --tokens <tokens.txt> [--threads N] [--verbose]
quickai-voice --version
```

`--threads` is 8 at most by default. `--no-sound` plays into nothing at real speed (tests). Nothing is said on the error
output unless `--verbose` is given (sherpa-onnx itself still says what it cannot load there).

It talks on its input and output, a request a line (UTF-8; a line ends with LF, a CR before it is dropped), and each
answer a line of JSON:

1. Started, it opens the sound device and says `{"ready":true,"version":"0.2.0","sherpa_onnx":"1.13.8","sound":true}`;
   with no sound device, `"sound":false`, and every `say` and `play` is answered with an error.
2. `load<TAB><object>` loads a voice in place of the one there was, after ending what was said (as `stop` does, without
   its last line). The object is flat, of strings only:
   - Kokoro: `{"kind":"kokoro","model":…,"voices":…,"tokens":…,"data_dir":…,"lexicon":"a.txt,b.txt","dict_dir":…}`
   - Kitten: `{"kind":"kitten","model":…,"voices":…,"tokens":…,"data_dir":…}`
   - VITS (Piper's voices are VITS): `{"kind":"vits","model":…,"tokens":…,"data_dir":…,"lexicon":…}`
   - Matcha: `{"kind":"matcha","acoustic_model":…,"vocoder":…,"tokens":…,"data_dir":…,"lexicon":…}`

   - Mithi (0.7.0 and later): `{"kind":"mithi","graphs":…,"dir":…,"data_dir":…,"language":"ml"}` ([Mithi](#mithi))

   and, for any of them but Mithi, `"rule_fsts"` and `"rule_fars"` (sherpa-onnx's rules for numbers and dates, Chinese ones in
   Kokoro v1.0). `data_dir` is the voice's `espeak-ng-data` folder: espeak-ng says the words the lexicon lacks, numbers
   among them. Answer: `{"loaded":true,"speakers":54,"rate":24000}`, or `{"loaded":false,"error":"no file …"}`, and it
   goes on (with the voice there was, if any): a file that is not there, espeak-ng's data missing, damaged or of another
   version (its four files `phontab`, `phonindex`, `phondata` and `intonations` are checked first), a model that is none.
   What only shows while it loads, such as files deleted meanwhile, can end the program instead: at once, with a code
   that is not 0 and a line on the error output.
3. `say<TAB><id><TAB><speaker><TAB><speed><TAB><text>`: a sentence, `id` a whole number QuickAI chooses, `speaker` the
   voice's speaker (0 for one that has one), `speed` 1.0 as usual (0.25 to 3). Answers `{"id":7,"began":true}` when its
   sound begins to be heard and `{"id":7,"ended":true}` when it all has been, or `{"id":7,"error":"…"}` and nothing
   more for it. Sentences are heard in the order given; empty text begins and ends in its turn.
4. `play<TAB><id><TAB><bytes>` and then that many bytes of a sound file (WAV, MP3 or FLAC; any rate, mono or stereo)
   is heard in its turn as a sentence is, with the same answers (QuickAI plays what a speech server made with it).
5. `stop` drops what waits and stops what is heard: each id given and not yet ended is answered
   `{"id":7,"ended":true,"stopped":true}`, then `{"stopped":true}`.
6. `monitor<TAB>on` (0.4.0 and later): what the sound device plays is written out too, for QuickAI to take its own voice
   out of what its microphone hears (echo cancellation): every 20 ms while there is sound, and for a second after it,
   `{"played":"<base64>"}`, the sound as 16-bit little-endian samples at 16 kHz, mono (the mean of each three samples of
   the 48 kHz the device plays), silence included; nothing while it has been silent longer than that. Answer:
   `{"monitor":true}`, or `{"monitor":false}` without a sound device. `monitor<TAB>off` ends it (`{"monitor":false}`).
7. `quit`, or the end of its input, ends it. A line it does not know is answered `{"error":"not a request: …"}` and it
   goes on; a `play` it cannot read ends it, since what follows cannot be told from requests.

## Hearing

`quickai-voice --hear` talks as [quickai-whisper](https://github.com/everybodyai/quickai-whisper) does, so QuickAI runs
either the same way:

1. Started, it loads the model and says `{"ready":true,"version":"0.2.0","sherpa_onnx":"1.13.8"}`, or
   `{"ready":false,"error":"..."}` and ends.
2. A request is a line, `transcribe <id> <samples> <language>`, followed by `<samples>` samples of 16 kHz mono sound as
   32-bit floats from -1 to 1, little-endian. The model tells the language itself: `language` (a code, or `auto`) is
   only said back.
3. Its answer is a line: `{"id":1,"text":"അത്രക്ക് ദുരിതം ...","language":"ml","ms":142}` (`"language":null` for `auto`),
   or `{"id":1,"error":"..."}`. A recording shorter than a quarter of a second is `"text":""`.
4. `quit`, or the end of its input, ends it. A line that is not a request ends it too, since what follows it cannot be
   told from samples.

The model is one of two kinds:

- `--model`: Omnilingual ASR, one file. It is sherpa-onnx's 8-bit export of Omnilingual ASR 300M CTC
  ([`sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12`](https://huggingface.co/csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12),
  `model.int8.onnx` and `tokens.txt`, 365 MB, Apache-2.0). It writes in the language's own script, without capitals or
  punctuation; a 3-second sentence takes about 0.2 s on a desktop processor.
- `--encoder`, `--decoder` and `--joiner` (0.6.0 and later): a transducer of NVIDIA NeMo's. It is sherpa-onnx's 8-bit
  export of Moondream's Parakeet Ultra, trained further from NVIDIA's Parakeet TDT 0.6B v3
  ([`sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8`](https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-ultra-int8),
  `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx` and `tokens.txt`, 672 MB, CC-BY-4.0). It writes 25
  languages of Europe with capitals and punctuation, and nothing for silence; an 11-second recording takes about 0.3 s on
  a desktop processor, and the model about 1 GB of memory.

## The wake word

`quickai-voice --wake` hears only what QuickAI gives it: QuickAI keeps the microphone, and gives the stretches where
someone may be talking (its own loudness gate decides), from about half a second before each began. `--threads` is 1
unless given.

1. Started, it loads the model and says `{"ready":true,"version":"0.3.0","sherpa_onnx":"1.13.8"}`, or
   `{"ready":false,"error":"..."}` and ends.
2. `keywords <bytes>` and then that many bytes of keyword lines, a line a word: the model's tokens, then `:<boost>`,
   and `@<label>` (no spaces in the label), as `▁SE BA ST IAN :1.5 @SEBASTIAN`. Answer: `{"keywords":true}`, or
   `{"keywords":false,"error":"..."}` for a token the model does not have, a boost that is not above 0, a threshold
   (`#`) in the line, or anything after the label (sherpa-onnx ends the whole program on an unknown token: it is checked
   first).
3. `begin <threshold>`: a stretch begins, heard from its start at that threshold (0 to 1; higher wakes less often).
4. `audio <samples>` and then that many samples of 16 kHz mono sound as 32-bit floats from -1 to 1, little-endian.
   Each word heard is answered `{"woke":"SEBASTIAN","at":1.24}`, `at` the seconds of the stretch it had been given
   when it heard the word: the word ended a little before, by about the model's chunk (a few tenths of a second).
   sherpa-onnx's own times for the tokens are not used, since it starts their clock again after a pause.
5. `end`: the stretch ended; what is left is heard (with a quarter of a second of silence after it), and
   `{"ended":true}`.
6. `score <samples>` and then the samples: the highest threshold, in steps of 0.05, at which the recording wakes it,
   `{"score":0.45}`, or 0 when none does (QuickAI's Try it).
7. `spell <samples>` and then the samples: what the model hears in them, as text and as its own tokens,
   `{"spelt":"SABASTIAN","tokens":["▁SA","B","AS","T","IAN"]}` (since 0.5.0). The same model decodes the recording as
   speech recognition would; QuickAI learns from a person's recordings of the word how the model hears them say it,
   and listens for those spellings too.
8. `quit`, or the end of its input, ends it.

The model QuickAI uses is sherpa-onnx's
[`sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01`](https://github.com/k2-fsa/sherpa-onnx/releases/tag/kws-models)
(English, 3.3M parameters, 8-bit, Apache-2.0). It spots best the words it knows whole; a rare word it must spell from
letters wakes it seldom.

## Voices

Any voice sherpa-onnx's offline text to speech reads, from its
[tts-models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) or made by its scripts. QuickAI offers
Kokoro v1.0 (54 speakers, Apache-2.0): the full one (`kokoro-multi-lang-v1_0`, 350 MB) makes a sentence in a fifth of the
time it takes to hear on an 8-core desktop processor; the 8-bit one (132 MB) is smaller and slower on x86. Kokoro is
loaded as

```
load	{"kind":"kokoro","model":"…/model.onnx","voices":"…/voices.bin","tokens":"…/tokens.txt","data_dir":"…/espeak-ng-data","dict_dir":"…/dict","lexicon":"…/lexicon-us-en.txt,…/lexicon-zh.txt"}
```

sherpa-onnx is 1.13.8, not 2.x: 2.0 left espeak-ng out, and a voice then skips every word its lexicon lacks (numbers,
names, words of code); 1.13.8 lets espeak-ng say them.

### Mithi

[Mithi v2 Flash](https://huggingface.co/Oomni/mithi-v2-flash) (Apache-2.0) has ten voices that each read Hindi, Bengali,
Gujarati, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil and Telugu (`hi bn gu kn ml mr or pa ta te`), with English
words among them. sherpa-onnx doesn't run it; this program does, with the onnxruntime that comes with sherpa-onnx.

- `dir`: its makers' files, as they publish them (208 MB): `decoder.safetensors`, `writer.safetensors`,
  `voices.safetensors` and, in `indic_encoder/`, `model.safetensors`, `old2new.npy` and `spiece.model`, of commit
  `1fc0dd68496a2483508ec764d310146c41ff90be` and no other.
- `graphs`: the folder `mithi` beside this program. Its four files say how the model is computed and where in the makers'
  files each weight is; they hold no weights themselves.
- `data_dir`: espeak-ng's data, as for the others.
- The speakers, 0 to 9: Satvik, Charvi, Ahana, Vaidehi, Malini, Jahnavi, Anirban, Nakul, Vasant, Siddhant (0 and 6 to 9
  are men).

On a desktop processor with 4 threads it is loaded in about a second, makes a sentence in a quarter of the time it takes
to hear, and takes about 1 GB of memory. A change of the language is another `load`. Unlike its makers' program, this one
leaves numbers and English words to espeak-ng. `tools/mithi/compare.py` compares the two.

`tools/mithi/export.py <its makers' folder> mithi` makes the four files again (with torch 2.8, transformers 5 and onnx, and
what the makers' program needs), `tools/mithi/tables.py` its alphabet, `src/mithi_tables.h`.

## The builds

| Package | What is in it |
|---|---|
| `quickai-voice-<version>-linux-x86_64.tar.gz` | `quickai-voice` and sherpa-onnx's `libsherpa-onnx-c-api.so` and `libonnxruntime.so` beside it; glibc 2.29 or newer |
| `quickai-voice-<version>-windows-x86_64.zip` | `quickai-voice.exe` and `sherpa-onnx-c-api.dll`, `onnxruntime.dll`, `onnxruntime_providers_shared.dll`; all with the C++ runtime linked in (sherpa-onnx's MT build), so nothing is installed beside them |
| `quickai-voice-<version>-macos-universal.tar.gz` | `quickai-voice` for Apple silicon and Intel and sherpa-onnx's universal libraries, macOS 13.3 or newer |
| `quickai-voice-<version>-android.tar.gz` | `arm64-v8a/` and `x86_64/`: `quickai-voice` and sherpa-onnx's own Android `libsherpa-onnx-c-api.so` and `libonnxruntime.so` beside it (found there: RUNPATH `$ORIGIN`), Android 9 (API 28) or newer; the C++ runtime linked into each (no `libc++_shared.so`), sound through AAudio. Built by hand for QuickAI for Android, which packs them as native libraries of its app; not a release package |

Each also has `LICENSE`, `LICENSE-sherpa-onnx`, `LICENSE-mithi.txt` (and the folder `mithi/`; neither for Android, which is built without Mithi), `NOTICE-espeak-ng.txt`, `LICENSE-onnxruntime`,
`ThirdPartyNotices-onnxruntime.txt`, `LICENSE-miniaudio` and `README.txt`.

```sh
build/linux.sh                       # Docker: Ubuntu 20.04
build/windows.sh                     # Git Bash on Windows, with Visual Studio's C++ tools, cmake and 7-Zip
build/macos.sh                       # on a Mac with the Xcode Command Line Tools and cmake
build/local.sh                       # this computer's cmake and compiler, for development: build/out/local/
build/android.sh                     # the Android NDK (ANDROID_NDK_HOME or the newest in ~/Android/Sdk/ndk): build/out/android/<abi>/
tests/smoke.py <program> [<voice>]   # downloads Kokoro v1.0 and Omnilingual ASR in 8 bits into models/ once
```

The packages land in `dist/`, the builds in `build/out/`, sherpa-onnx in `build/.cache/` (all ignored by git).

## Releasing

1. Change `VERSION`, commit, and push a tag `vX.Y.Z` of the same version.
2. The Release workflow builds the three packages, runs the smoke test on Linux, Windows and macOS, and makes a **draft**
   release with the packages and `SHA256SUMS`.
3. Publish the draft; QuickAI pins the release and each package's sha256.

## License

The program and the build scripts are under the [GNU General Public License, version 3](LICENSE): sherpa-onnx's
text-to-speech contains espeak-ng, and so does this program itself, for Mithi; it is under GPL-3.0 or later ([`licenses/espeak-ng.txt`](licenses/espeak-ng.txt)
says where its source is). sherpa-onnx is under the Apache License 2.0, onnxruntime under the MIT License, miniaudio
public domain or MIT-0, what is here of Mithi under the Apache License 2.0 ([`licenses/`](licenses)). QuickAI, which runs this program as a program of its own, keeps its
own licence; so does each voice and speech model.
