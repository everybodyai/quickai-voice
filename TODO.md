# To do

## Find every change in `phontab` and `phonindex`

**Now:** before a load, the two files are checked for whether they hold together (`phoneme_tables_whole` in
[`src/main.cpp`](src/main.cpp)). A `phonindex` with 30 bytes changed is nearly always refused, one with 3 bytes changed
about half the time. What gets through can make espeak-ng say a word wrongly, and might crash it; none that was tried did.

**The idea:** compare them with what they should be, by a fingerprint (FNV-1a, 64 bits, is enough against damage).

- All the voices sherpa-onnx publishes with espeak-ng's data have the same two files: 215 of 215 in csukuangfj's
  repositories on Hugging Face, on 2026-12-30.

  | File | Bytes | FNV-1a, 64 bits | git's blob |
  |---|---|---|---|
  | `phontab` | 55796 | `0x0c899febc239265a` | `5c25ca1f9f` |
  | `phonindex` | 39074 | `0x52abc5cb9aa072a9` | `03ba8068e7` |

- They only go together, as `phontab` says where in `phonindex` each phoneme's program begins. So:
  - both known: good;
  - only one known: the other is damaged;
  - neither known, but both of just these lengths: damaged;
  - neither known otherwise: another espeak-ng's data, checked as now. Debian's and Ubuntu's (1.50 to 1.52) have other
    lengths.
- Not `phondata`: the published voices have two versions of it, of the same length. What follows its first 8 bytes is not
  used here anyway.

**To do then:** see that every voice QuickAI offers has these files; in `tests/smoke.py`, one bit changed in each of the
two; change each byte of both once, and see that all are refused.
