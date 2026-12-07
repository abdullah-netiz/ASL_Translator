"""Live sign -> English: windowed sign classifier + Qwen gloss composer.

Drop-in replacement for ASLInferencePipeline (same .translate() result keys)."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np, torch
from src.sign.model import SignClassifier

ROOT = Path(__file__).resolve().parents[2]


class SignTranslator:
    model_type = "sign"

    def __init__(self, checkpoint: str | Path | None = None, composer_model: str | None = "Qwen/Qwen2.5-3B-Instruct",
                 device: str | None = None, scales=(20, 30, 42), stride: int = 3, min_conf: float = 0.5, overlap: float = 0.2,
                 active_vocab: str | Path | None = None, renorm: bool = False, min_raw: float = 0.2,
                 attractor_beta: float = 1.0, attractor_cap: float = 0.75, min_support: int = 2):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        path = Path(checkpoint or ROOT / "checkpoints/sign/final")
        files = sorted(path.glob("*.pt")) if path.is_dir() else [path]   # a directory = ensemble
        self.models = []
        for f in files:
            ck = torch.load(f, map_location="cpu")
            self.glosses = ck["glosses"]
            m = SignClassifier(**ck["cfg"]); m.load_state_dict(ck["model"])
            self.models.append(m.to(self.device).eval())
        self.model = self.models[0]
        # Word lists the recognizer can be restricted to (only these words + _none_ can be output):
        # "all" = every trained word; "everyday" = the curated list given by active_vocab (higher accuracy).
        # Each call may pick a list (vocab="all" / "everyday"); without one, the default list is used.
        self.lists: dict[str, np.ndarray | None] = {"all": None}
        if active_vocab and Path(active_vocab).exists():
            from src.sign.data import norm_gloss
            want = {norm_gloss(w) for w in open(active_vocab) if w.strip()}
            mask = np.array([g in want or g == "_none_" for g in self.glosses])
            if mask.sum() > 1:
                self.lists["everyday"] = mask
        self.default_list = "everyday" if "everyday" in self.lists else "all"
        self.active = self.lists[self.default_list]
        self.active_words = self.words(self.default_list)
        # Attractor guard (src/sign/attractors.py): words the model falls back to on non-sign input need more confidence.
        self.attractor_beta, self.attractor_cap = attractor_beta, attractor_cap
        self._floors: dict[str, np.ndarray] = {}
        # Sentence mode: a word must be accepted by >= min_support overlapping windows. A real sign is seen by several
        # windows (3 sizes, every 3 frames); a fluke during a transition or while the hands come up is usually one.
        self.min_support = min_support
        # min_raw > 0 (default): a word needs >= min_conf share among listed words AND >= min_raw raw probability.
        # min_raw = 0 restores the old behaviour (renormalise over the listed words, min_conf only).
        renorm = renorm or min_raw == 0
        self.scales, self.stride, self.min_conf, self.overlap, self.renorm, self.min_raw = scales, stride, min_conf, overlap, renorm, min_raw
        self.beam_size = 1
        self.checkpoint_path = path
        self.composer = None
        if composer_model:
            from src.sign.composer import GlossComposer
            self.composer = GlossComposer(composer_model, str(self.device))
            self.composer_name = f"{self.composer.model_name} ({self.composer.device})"

    def _list(self, vocab: str | None) -> str:
        return vocab if vocab in self.lists else self.default_list

    def words(self, vocab: str | None = None) -> list[str]:
        """Words of a list ("all" / "everyday"; None = default list)."""
        m = self.lists[self._list(vocab)]
        return [g for i, g in enumerate(self.glosses) if g != "_none_" and (m is None or m[i])]

    def floors(self, vocab: str | None = None) -> np.ndarray:
        """Per-word raw-probability floor: min_raw, raised for attractor words of this list (computed once, cached)."""
        name = self._list(vocab)
        if name not in self._floors:
            f = np.full(len(self.glosses), self.min_raw, dtype=np.float32)
            if self.min_raw > 0 and self.attractor_beta > 0:
                from src.sign.attractors import attractor_rates
                rates = attractor_rates(self, name, self.lists[name])
                if rates is not None:
                    f = np.maximum(f, np.minimum(self.attractor_cap, self.min_raw + self.attractor_beta * np.sqrt(rates)))
            self._floors[name] = f
        return self._floors[name]

    @staticmethod
    def drop_repeats(words: list[tuple[str, float]], window: int = 3) -> list[tuple[str, float]]:
        """Remove words that were recognised twice for one sign.
        - The same word twice in a row is always merged: a long or repeated-motion sign (WANT, DOG, MORE...) spans
          several windows. The higher confidence is kept.
        - A content word that comes back within `window` positions (DOG WANT DOG) is a re-detection, dropped too.
        - Pronouns may repeat: ASL often repeats the subject at the end (ME GO SCHOOL ME), which the composer handles."""
        keep_repeats = {"me", "i", "you", "he", "she", "we", "they", "it", "my", "your", "our", "their"}
        out: list[tuple[str, float]] = []
        for w, c in words:
            if out and out[-1][0] == w:
                out[-1] = (w, max(c, out[-1][1])); continue
            recent = [i for i in range(max(0, len(out) - window), len(out)) if out[i][0] == w]
            if recent and w not in keep_repeats:
                i = recent[-1]; out[i] = (w, max(c, out[i][1])); continue
            out.append((w, c))
        return out

    @torch.no_grad()
    def _windows(self, seg: np.ndarray, active=None):
        """Multi-scale sliding windows -> (start, end, probs[K]) incl. the _none_ class.
        active: word mask (None = default list, False = no masking)."""
        T = len(seg); spans = []
        for w in self.scales:
            if T <= w:
                spans.append((0, T))
            else:
                spans += [(s, s + w) for s in range(0, T - w + 1, self.stride)]
                if (T - w) % self.stride: spans.append((T - w, T))
        spans = sorted(set(spans))
        L = max(e - s for s, e in spans)
        X = torch.zeros(len(spans), L, 1200); M = torch.zeros(len(spans), L, dtype=torch.bool)
        for i, (s, e) in enumerate(spans):
            X[i, :e - s] = torch.from_numpy(seg[s:e]); M[i, :e - s] = True
        Xd, Md = X.to(self.device), M.to(self.device)
        p = torch.stack([m(Xd, Md).softmax(-1) for m in self.models]).mean(0).cpu().numpy()
        active = self.active if active is None else (None if active is False else active)
        if active is not None:
            # Zero the inactive words but do NOT renormalise: a sign outside the list keeps its probability on the
            # (inactive) word it really is, so it is rejected instead of being forced onto the nearest listed word.
            p = p * active
            if self.renorm:
                p = p / p.sum(-1, keepdims=True).clip(1e-9)
        return [(s, e, p[i]) for i, (s, e) in enumerate(spans)]

    def recognize(self, seg: np.ndarray, vocab: str | None = None) -> list[tuple[str, float]]:
        """Pick confident, non-overlapping word spans (greedy NMS by confidence), return in time order."""
        none_idx = len(self.glosses) - 1
        name = self._list(vocab); floor = self.floors(name)
        cands = []
        for s, e, p in self._windows(seg, False if self.lists[name] is None else self.lists[name]):
            k = int(p[:none_idx].argmax()); raw = float(p[k])
            c = raw / max(float(p.sum()), 1e-9) if self.min_raw > 0 else raw   # hybrid: listed-word share + raw floor
            if p.argmax() != none_idx and c >= self.min_conf and raw >= floor[k] and e - s >= 8:
                cands.append((c, s, e, k))
        if self.min_support > 1 and len(seg) > max(self.scales):     # short segments have too few windows to vote
            def support(s, e, k):
                return sum(1 for _, s2, e2, k2 in cands if k2 == k and min(e, e2) - max(s, s2) > 0)
            cands = [x for x in cands if support(x[1], x[2], x[3]) >= self.min_support]
        cands.sort(reverse=True); chosen = []
        for c, s, e, k in cands:
            ok = True
            for c2, s2, e2, k2 in chosen:
                inter = max(0, min(e, e2) - max(s, s2))
                if inter / min(e - s, e2 - s2) > self.overlap: ok = False; break
            if ok: chosen.append((c, s, e, k))
        chosen.sort(key=lambda x: (x[1] + x[2]) / 2)
        return self.drop_repeats([(self.glosses[k], c) for c, s, e, k in chosen])

    def recognize_word(self, seg: np.ndarray, top: int = 3, vocab: str | None = None) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Word mode: the segment is ONE sign. Returns ([(best_word, conf)] or [], up to `top` alternatives).
        Same acceptance rule as recognize(); the best window over all scales wins, nothing is split."""
        none_idx = len(self.glosses) - 1
        name = self._list(vocab); floor = self.floors(name)
        best: dict[int, float] = {}; accepted = None
        for s, e, p in self._windows(seg, False if self.lists[name] is None else self.lists[name]):
            if e - s < 8 and len(seg) >= 8:
                continue
            k = int(p[:none_idx].argmax()); raw = float(p[k])
            c = raw / max(float(p.sum()), 1e-9) if self.min_raw > 0 else raw
            for j in np.argsort(p[:none_idx])[::-1][:top]:
                best[int(j)] = max(best.get(int(j), 0.0), float(p[j]))
            if p.argmax() != none_idx and c >= self.min_conf and raw >= floor[k]:
                if accepted is None or c > accepted[1]:
                    accepted = (k, c)
        alts = sorted(best.items(), key=lambda kv: -kv[1])[:top]
        alts = [(self.glosses[j], round(v, 3)) for j, v in alts if v > 0]
        return ([(self.glosses[accepted[0]], accepted[1])] if accepted else []), alts

    @staticmethod
    def word_text(word: str) -> str:
        return word.replace("_", " ").capitalize() + "." if word else ""

    def translate_word(self, landmarks, vocab: str | None = None) -> dict:
        """Word mode result: same keys as translate(), text = the single recognised word (no composer)."""
        seg = np.asarray(landmarks, dtype=np.float32)
        t0 = time.perf_counter()
        words, alts = self.recognize_word(seg, vocab=vocab)
        ms = (time.perf_counter() - t0) * 1000
        return {"text": self.word_text(words[0][0]) if words else "", "glosses": [{"gloss": w, "conf": round(c, 3)} for w, c in words],
                "alternatives": [{"gloss": w, "conf": c} for w, c in alts], "mode": "word",
                "tokens": [], "num_tokens": len(words), "num_frames": len(seg),
                "latency_ms": round(ms, 2), "fps_processed": round(len(seg) / (ms / 1000), 1) if ms else 0}

    def translate(self, landmarks, beam_size=None, max_length=None, vocab: str | None = None) -> dict:
        seg = np.asarray(landmarks, dtype=np.float32)
        t0 = time.perf_counter()
        words = self.recognize(seg, vocab=vocab)
        text = ""
        if words:
            if self.composer:
                text = self.composer.compose([w for w, _ in words])["text"]
            else:
                text = " ".join(w for w, _ in words)
        ms = (time.perf_counter() - t0) * 1000
        return {"text": text, "glosses": [{"gloss": w, "conf": round(c, 3)} for w, c in words],
                "tokens": [], "num_tokens": len(words), "num_frames": len(seg),
                "latency_ms": round(ms, 2), "fps_processed": round(len(seg) / (ms / 1000), 1) if ms else 0}
