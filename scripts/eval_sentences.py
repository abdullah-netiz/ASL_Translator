"""Sentence-mode check on synthetic sentences: 3-4 test clips of ONE unseen signer joined end to end.

Reports word recall, inserted (extra) words, duplicated words and exact-sequence rate for several settings.
usage: python scripts/eval_sentences.py [everyday|all] [--n 300]
"""
import argparse, collections, csv, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sign.recognizer import SignTranslator
from src.sign.data import lm_path, norm_gloss, with_velocity

ap = argparse.ArgumentParser(); ap.add_argument("vocab", nargs="?", default="everyday"); ap.add_argument("--n", type=int, default=300)
a = ap.parse_args()
tr = SignTranslator(composer_model=None, active_vocab="data/aslcitizen/vocab_demo.txt")
words = set(tr.words(a.vocab))
by = collections.defaultdict(list)
for r in csv.DictReader(open("data/aslcitizen/manifest.csv")):
    if r["split"] == "test" and norm_gloss(r["gloss"]) in words: by[r["signer"]].append(r)
rng = random.Random(0); signers = [s for s in by if len(by[s]) >= 4]; sents = []
for _ in range(a.n):
    rs = rng.sample(by[rng.choice(signers)], rng.choice([3, 4]))
    if len({norm_gloss(r["gloss"]) for r in rs}) < len(rs): continue
    st = np.concatenate([np.load(lm_path("c:" + r["video_id"])).astype(np.float32)[:, :600] for r in rs])
    sents.append(([norm_gloss(r["gloss"]) for r in rs], with_velocity(st)))

orig = tr._windows; cache = {}
def cached(seg, active=None):
    k = (id(seg), None if active is None else (False if active is False else active.tobytes()))
    if k not in cache: cache[k] = orig(seg, active)
    return cache[k]
tr._windows = cached
nodedupe = lambda w, window=3: w

print(f"list={a.vocab}  sentences={len(sents)}")
print(f"{'setting':34s} recall  extra/sent  dup/sent  exact")
for name, beta, sup, dd in [("old (no guard, support 1, no dedupe)", 0, 1, False), ("+ dedupe repeats", 0, 1, True),
                            ("+ attractor guard", 1.0, 1, True), ("+ support 2", 1.0, 2, True), ("+ support 3", 1.0, 3, True)]:
    tr.attractor_beta = beta; tr._floors = {}; tr.min_support = sup
    tr.drop_repeats = SignTranslator.drop_repeats if dd else nodedupe
    rec = ext = dup = ex = 0; tot = 0
    for ref, seg in sents:
        out = [w for w, _ in tr.recognize(seg, vocab=a.vocab)]
        rec += sum(w in out for w in ref); tot += len(ref)
        ext += sum(w not in ref for w in out); dup += len(out) - len(set(out)); ex += out == ref
    n = len(sents)
    print(f"{name:34s} {rec/tot:6.1%}  {ext/n:10.2f}  {dup/n:8.2f}  {ex/n:5.1%}")
