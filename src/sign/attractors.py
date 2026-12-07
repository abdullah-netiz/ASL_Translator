"""Attractor words: the words the sign model falls back to when the input is NOT a sign.

On "no sign" input (hands rising/dropping, rest posture, sign-to-sign transitions) the model mostly answers `_none_`,
but the little probability left over lands on a few words again and again. With the 366-word list
that is PHONE (45% of no-sign windows), DOG (18%) and MOVIE (9%). On a live webcam the `_none_` confidence is lower than on
the training videos, so these words leak through as phantom first words ("Dog.").

attractor_rates() measures, for one word list, how often each word is the top real word on synthetic no-sign windows
(the same kind used to train `_none_`). The recognizer then asks attractor words for more confidence:
    floor[word] = min(cap, min_raw + beta * sqrt(rate[word]))
Words that are never attractors keep the normal floor (min_raw), so their recall is unchanged.
Results are cached in <checkpoint dir>/attractors.json, keyed by the word list.
"""
from __future__ import annotations
import csv, hashlib, json, random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data/aslcitizen/manifest.csv"


def _key(name: str, mask: np.ndarray | None, n_models: int) -> str:
    h = hashlib.sha1(np.packbits(mask).tobytes() if mask is not None else b"all").hexdigest()[:10]
    return f"{name}:{h}:{n_models}"


def attractor_rates(tr, name: str, mask: np.ndarray | None, n_neg: int = 1000, seed: int = 0) -> np.ndarray | None:
    """Per-class rate (0..1) of being the top listed word on no-sign windows. None if no test data to measure on."""
    cache = Path(tr.checkpoint_path) / "attractors.json" if Path(tr.checkpoint_path).is_dir() else Path(str(tr.checkpoint_path) + ".attractors.json")
    key = _key(name, mask, len(tr.models))
    try:
        data = json.loads(cache.read_text())
    except Exception:
        data = {}
    if key in data and len(data[key]) == len(tr.glosses):
        return np.array(data[key], dtype=np.float32)
    if not MANIFEST.exists():
        return None
    from src.sign.data import make_negative, with_velocity
    pool = [("c:" + r["video_id"], 0) for r in csv.DictReader(open(MANIFEST)) if r["split"] == "test"]
    if not pool:
        return None
    rng = random.Random(seed); none = len(tr.glosses) - 1
    counts = np.zeros(len(tr.glosses), dtype=np.float64); n = 0
    allowed = mask[:none] if mask is not None else np.ones(none, bool)
    for _ in range(n_neg):
        try:
            seg = with_velocity(make_negative(pool, rng))
        except FileNotFoundError:
            continue
        for _, _, p in tr._windows(seg, active=False):        # raw probabilities, no word-list masking
            q = np.where(allowed, p[:none], -1.0)
            counts[int(q.argmax())] += 1; n += 1
    if n == 0:
        return None
    rates = (counts / n).astype(np.float32)
    data[key] = [round(float(x), 5) for x in rates]
    try:
        cache.write_text(json.dumps(data))
    except OSError:
        pass
    return rates
