"""Compares what this program makes of a text with what Mithi's makers' program does, before any sound: how many of the
sounds differ, and whether the pieces of the words are the same. Without the makers' rewriting of numbers and the like.
    python compare.py <the makers' folder> <mithi-explain> <espeak-ng-data> <language> < lines.txt"""
import importlib.util, os, subprocess, sys
src, program, data, language = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("mithi_run", os.path.join(src, "run.py"))
run = importlib.util.module_from_spec(spec); sys.modules["mithi_run"] = run; spec.loader.exec_module(run)
from mithi_tts import frontend as fe
M = run.Mithi(model_dir=src, device="cpu"); fe.normalize_text = lambda text, lang: text


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(before[j] + 1, row[-1] + 1, before[j - 1] + (x != y)))
    return row[-1]


lines = [l for l in sys.stdin.read().splitlines() if l.strip()]
graphs = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "mithi")
ours = subprocess.run([program, graphs, src, data, language], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
wrong = sounds = same = both = 0
for text, got in zip(lines, ours.stdout.splitlines()):
    norm, ps = fe.phonemes(text, language)
    ids = [0, *[i for i in map(M.vocab.get, ps) if i is not None], 0]
    words = fe.words_of(text, norm)
    here, pieces = ([int(x) for x in part.split()] for part in got.split("\t"))
    d = distance(ids, here); wrong += d; sounds += len(ids)
    if pieces and fe.token_words(ids)[1] == len(words):
        both += 1; same += pieces == M.text_enc.pieces(words)[0].tolist()
    if d:
        print(text, "\n   theirs", ids, "\n   ours  ", here)
print(f"{len(lines)} lines: {100 * wrong / max(1, sounds):.2f}% of the sounds differ; the pieces are the same in {same} of {both}")
