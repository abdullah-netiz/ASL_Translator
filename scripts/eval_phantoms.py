"""Phantom-word check for the live recognizer: recall on real signs vs. words invented on non-sign input.

usage: python scripts/eval_phantoms.py [everyday|all] [beta ...]
Non-sign input = synthetic rest/transition segments (the kind `_none_` is trained on). To imitate a live webcam, where the
model is less sure that nothing is being signed, the `_none_` probability is also scaled down (--none-scale, default 0.15).
"""
import argparse, collections, csv, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sign.recognizer import SignTranslator
from src.sign.data import lm_path, make_negative, norm_gloss, with_velocity

ap = argparse.ArgumentParser()
ap.add_argument("vocab", nargs="?", default="everyday"); ap.add_argument("betas", nargs="*", type=float, default=[0, 0.6, 1.0, 1.4])
ap.add_argument("--support", type=int, default=None); ap.add_argument("--clips", type=int, default=400); ap.add_argument("--neg", type=int, default=400); ap.add_argument("--none-scale", type=float, default=0.15)
a = ap.parse_args()

tr = SignTranslator(composer_model=None, active_vocab="data/aslcitizen/vocab_demo.txt")
if a.support is not None: tr.min_support = a.support
none = len(tr.glosses) - 1
words = set(tr.words(a.vocab))
rows = [r for r in csv.DictReader(open("data/aslcitizen/manifest.csv")) if r["split"] == "test" and norm_gloss(r["gloss"]) in words]
random.Random(0).shuffle(rows); rows = rows[:a.clips]
pool = [("c:" + r["video_id"], 0) for r in csv.DictReader(open("data/aslcitizen/manifest.csv")) if r["split"] == "test"]
rng = random.Random(7); negs = [with_velocity(make_negative(pool, rng)) for _ in range(a.neg)]
clips = [(norm_gloss(r["gloss"]), np.load(lm_path("c:" + r["video_id"])).astype(np.float32)) for r in rows]

# cache window probabilities once; the guard only changes the acceptance rule
orig = tr._windows; cache = {}
def cached(seg, active=None):
    key = (id(seg), None if active is None else (False if active is False else active.tobytes()))
    if key not in cache: cache[key] = orig(seg, active)
    return cache[key]
def shifted(seg, active=None):
    out = []
    for s, e, p in cached(seg, active):
        q = p.copy(); q[none] *= a.none_scale; out.append((s, e, q))
    return out

print(f"list={a.vocab} ({len(words)} words)  clips={len(clips)}  negatives={len(negs)}  none-scale={a.none_scale}")
print(f"{'beta':>5} | sentence recall  exact | word top-1 | phantom segs (normal) | phantom segs (live-like)  top phantoms")
for beta in a.betas:
    tr.attractor_beta = beta; tr._floors = {}
    tr._windows = cached
    rec = ex = wd = 0
    for g, seg in clips:
        w = [x for x, _ in tr.recognize(seg, vocab=a.vocab)]
        rec += g in w; ex += w == [g]
        ww = tr.recognize_word(seg, vocab=a.vocab)[0]
        wd += bool(ww) and ww[0][0] == g
    ph_n = sum(bool(tr.recognize(s, vocab=a.vocab)) for s in negs)
    tr._windows = shifted; ph = collections.Counter(); ph_l = 0
    for s in negs:
        w = [x for x, _ in tr.recognize(s, vocab=a.vocab)]
        ph_l += bool(w); ph.update(w)
    n = len(clips)
    print(f"{beta:5.1f} | {rec/n:14.1%} {ex/n:6.1%} | {wd/n:10.1%} | {ph_n/len(negs):21.1%} | {ph_l/len(negs):24.1%}  {ph.most_common(4)}")
