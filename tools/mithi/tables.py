"""Writes src/mithi_tables.h: Mithi's alphabet, and how the word-piece model's text is made plain.
    python tables.py <the model's folder> > src/mithi_tables.h"""
import json, sys, unicodedata as u
from sentencepiece import SentencePieceProcessor
src = sys.argv[1]; vocab = json.load(open(src + "/config.json", encoding="utf-8"))["kokoro"]["vocab"]
def plain(t):
    t = u.normalize("NFKD", t); return u.normalize("NFKC", "".join(c for c in t if not u.combining(c)).lower())
# letters of Europe, punctuation and the scripts Mithi reads
places = [*range(0x80, 0x250), *range(0x900, 0xD80), *range(0x2000, 0x2070), *range(0x20A0, 0x20C0)]
changed = [(c, plain(chr(c))) for c in places if u.category(chr(c)) != "Cn" and plain(chr(c)) != chr(c)]
pairs = [(a, b, c) for c in range(0x900, 0xD80) for d in [u.decomposition(chr(c))] if d and "<" not in d and len(d.split()) == 2
         for a, b in [[int(x, 16) for x in d.split()]] if not u.combining(chr(b)) and u.normalize("NFC", chr(a) + chr(b)) == chr(c)]
print("// Made by tools/mithi/tables.py out of Mithi v2 Flash's config.json and Unicode's tables: not to be changed by hand.\n#pragma once\n")
print("namespace mithi_tables {\n\n// the sounds it knows, by their letter\nstruct Sound { char32_t letter; int id; };\nconst Sound SOUNDS[] = {")
it = [f"{{{ord(k):#x}, {v}}}," for k, v in vocab.items()]
for i in range(0, len(it), 9): print("    " + " ".join(it[i:i + 9]))
print("};\n\n// a character, and what is read for it (up to three, 0: none)\nstruct Plain { char32_t from; char32_t to[3]; };\nconst Plain PLAIN[] = {")
it = []
for c, t in changed:
    t = [x for x in t]; 
    if len(t) > 3: t = t[:3]
    it.append("{%#x, {%s}}," % (c, ", ".join(hex(ord(x)) for x in t + ["\0"] * (3 - len(t)))))
for i in range(0, len(it), 4): print("    " + " ".join(it[i:i + 4]))
print("};\n\n// two vowel signs that are one\nstruct Pair { char32_t first, second, one; };\nconst Pair PAIRS[] = {")
it = [f"{{{a:#x}, {b:#x}, {c:#x}}}," for a, b, c in pairs]
for i in range(0, len(it), 5): print("    " + " ".join(it[i:i + 5]))
print("};\n\n}  // namespace mithi_tables")
