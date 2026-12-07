"""How does sentence recognition depend on the pause between signs?  (isolated-sign model, continuous use)
Joins 3-4 test clips of ONE unseen signer, keeping `m` frames of run-up/run-down around each sign's hand-visible
part (m=0: signs chained with no transition; 'full': the whole recorded clip, which includes a rest).
  python scripts/eval_chaining.py   -> prints a table and writes reports/eval/chaining.json"""
import collections, csv, json, random, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.sign.recognizer import SignTranslator
from src.sign.data import lm_path, norm_gloss, with_velocity
tr = SignTranslator(composer_model=None, active_vocab=str(ROOT / "data/aslcitizen/vocab_demo.txt"))
words = set(tr.words("everyday")); by = collections.defaultdict(list)
for r in csv.DictReader(open(ROOT / "data/aslcitizen/manifest.csv")):
    if r["split"] == "test" and norm_gloss(r["gloss"]) in words: by[r["signer"]].append(r)
rng = random.Random(0); sents = []
for _ in range(200):
    s = rng.choice(sorted(by)); rs = rng.sample(by[s], rng.choice([3, 4]))
    if len({norm_gloss(r["gloss"]) for r in rs}) == len(rs): sents.append(rs)
def part(r, m):
    a = np.load(lm_path("c:" + r["video_id"])).astype(np.float32)[:, :600]
    if m == "full": return a
    h = np.where((a[:, 598] > .5) | (a[:, 599] > .5))[0]
    return a[max(0, h[0] - m):h[-1] + 1 + m] if len(h) else a
res = {}
for m in [0, 3, 6, 10, "full"]:
    rec = ex = tot = 0; gap = []
    for rs in sents:
        ref = [norm_gloss(r["gloss"]) for r in rs]; parts = [part(r, m) for r in rs]
        out = [w for w, _ in tr.recognize(with_velocity(np.concatenate(parts)), vocab="everyday")]
        rec += sum(w in out for w in ref); tot += len(ref); ex += out == ref
    res[str(m)] = {"recall": rec / tot, "exact": ex / len(sents)}
    print(f"run-up kept per side: {str(m):>4} frames | words found {rec / tot:6.1%} | sentence exactly right {ex / len(sents):6.1%}")
json.dump({"sentences": len(sents), "results": res}, open(ROOT / "reports/eval/chaining.json", "w"), indent=1)
