"""Evaluation for the project report: deployed sign-classifier ensemble on the official TEST splits (signers never seen
in training), plus error analysis and figures.

  python scripts/eval_report.py            # writes reports/eval/summary.json and reports/figures/eval_*.png

Reuses saved predictions (reports/eval/test_probs_top10.npz) when present; delete it to re-run the model.
"""
import ast, collections, csv, glob, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sign.data import load_manifest, lm_path, norm_gloss

OUT = ROOT / "reports/eval"; FIG = ROOT / "reports/figures"; OUT.mkdir(parents=True, exist_ok=True)
CK = ROOT / "checkpoints/sign/final"
PRED = OUT / "test_probs_top10.npz"
INK, MUTED, RED, MUSTARD, SAGE, PAPER, RULE = "#1f1b16", "#6b6156", "#d9442b", "#e2a72e", "#5c7a5b", "#fbf6ea", "#d8cdb8"

# ---------------------------------------------------------------- predictions
glosses, split = load_manifest(10**6, sources=("wlasl", "citizen"), min_train=10)
import torch
cks = [torch.load(f, map_location="cpu") for f in sorted(CK.glob("m*.pt"))]
real = cks[0]["glosses"][:-1]; gi = {g: i for i, g in enumerate(real)}
items = [(v, gi[glosses[y]]) for v, y in split["test"] if glosses[y] in gi]
if not PRED.exists():
    from torch.utils.data import DataLoader
    from src.sign.data import SignDataset, collate
    from src.sign.model import SignClassifier
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ms = []
    for c in cks:
        m = SignClassifier(**c["cfg"]); m.load_state_dict(c["model"]); ms.append(m.to(dev).eval())
    everyday = np.array([g in {norm_gloss(w) for w in open(ROOT / "data/aslcitizen/vocab_demo.txt") if w.strip()} for g in real])
    TI, TP, EI, EP, Y = [], [], [], [], []
    with torch.no_grad():
        for X, M, y in DataLoader(SignDataset(items, False, none_frac=0.0, num_real=len(real)), 256, collate_fn=collate, num_workers=2):
            p = torch.stack([m(X.to(dev), M.to(dev)).softmax(-1) for m in ms]).mean(0)[:, :len(real)].cpu().numpy()
            t = np.argsort(-p, 1)[:, :10]; TI.append(t); TP.append(np.take_along_axis(p, t, 1))
            q = p * everyday; t = np.argsort(-q, 1)[:, :10]; EI.append(t); EP.append(np.take_along_axis(q, t, 1))
            Y.append(y.numpy())
    np.savez_compressed(PRED, top_idx=np.concatenate(TI), top_p=np.concatenate(TP), ev_idx=np.concatenate(EI),
                        ev_p=np.concatenate(EP), y=np.concatenate(Y))
d = np.load(PRED); Y = d["y"]; TI = d["top_idx"]; EI = d["ev_idx"]
vids = [v for v, _ in items]
is_cit = np.array([v.startswith("c:") for v in vids])
everyday_words = {norm_gloss(w) for w in open(ROOT / "data/aslcitizen/vocab_demo.txt") if w.strip()}
in_ev = np.array([real[y] in everyday_words for y in Y])

def acc(top, sel):
    return {"top1": float((top[sel, 0] == Y[sel]).mean()), "top5": float((top[sel, :5] == Y[sel, None]).any(1).mean()), "n": int(sel.sum())}

S = {"test_clips": len(Y), "classes": len(real), "models": len(cks)}
S["accuracy"] = {
    "all_2304_citizen": acc(TI, is_cit), "all_2304_wlasl": acc(TI, ~is_cit), "all_2304_both": acc(TI, np.ones_like(is_cit)),
    "everyday_366_citizen": acc(EI, in_ev & is_cit), "everyday_366_wlasl": acc(EI, in_ev & ~is_cit)}

# ---------------------------------------------------------------- per-clip metadata for error analysis
meta = {}
for src, path in (("wlasl", ROOT / "data/wlasl/manifest.csv"), ("citizen", ROOT / "data/aslcitizen/manifest.csv")):
    for r in csv.DictReader(open(path)):
        vid = r["video_id"] if src == "wlasl" else "c:" + r["video_id"]
        meta[vid] = (r["signer"], int(r.get("n_frames") or 0))
ntrain = collections.Counter(glosses[y] for _, y in split["train"])
hand_ratio, frames = np.zeros(len(vids)), np.zeros(len(vids))
for i, v in enumerate(vids):
    a = np.load(lm_path(v), mmap_mode="r")
    hand_ratio[i] = float(((a[:, 598] > 0.5) | (a[:, 599] > 0.5)).mean()); frames[i] = a.shape[0]
correct = TI[:, 0] == Y; correct_ev = EI[:, 0] == Y

# accuracy by hand visibility, clip length, training clips per word, signer (ASL Citizen, all words)
def binned(x, edges, sel, c):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = sel & (x >= lo) & (x < hi)
        if s.sum() >= 30: out.append({"bin": f"{lo:g}-{hi:g}", "acc": float(c[s].mean()), "n": int(s.sum())})
    return out
S["by_hand_ratio"] = binned(hand_ratio, [0, .25, .5, .75, .9, 1.01], is_cit, correct)
S["by_frames"] = binned(frames, [0, 20, 30, 40, 50, 70, 200], is_cit, correct)
nt = np.array([ntrain[real[y]] for y in Y])
S["by_train_clips"] = binned(nt, [10, 15, 20, 25, 30, 40, 1000], np.ones_like(is_cit), correct)
sig = collections.defaultdict(list)
for i in np.where(is_cit)[0]: sig[meta[vids[i]][0]].append(correct[i])
S["by_signer"] = sorted([{"signer": k, "acc": float(np.mean(v)), "n": len(v)} for k, v in sig.items()], key=lambda r: r["acc"])

# per-word accuracy and confusions on the everyday list (ASL Citizen signers)
sel = in_ev & is_cit
pw = collections.defaultdict(list)
for i in np.where(sel)[0]: pw[real[Y[i]]].append(correct_ev[i])
pwacc = {w: float(np.mean(v)) for w, v in pw.items() if len(v) >= 5}
S["per_word_everyday"] = {"n_words": len(pwacc), "median": float(np.median(list(pwacc.values()))),
                          "share_above_90": float(np.mean([a >= .9 for a in pwacc.values()])),
                          "share_below_50": float(np.mean([a < .5 for a in pwacc.values()])),
                          "worst": sorted(pwacc.items(), key=lambda kv: kv[1])[:12],
                          "best_count_100": int(sum(a == 1.0 for a in pwacc.values()))}
conf = collections.Counter((real[Y[i]], real[EI[i, 0]]) for i in np.where(sel & ~correct_ev)[0])
S["top_confusions_everyday"] = [{"true": a, "predicted": b, "count": c, "of": len(pw[a])} for (a, b), c in conf.most_common(15)]
# how often the right word is 2nd: "near misses"
S["everyday_citizen_right_word_rank2"] = float((EI[sel & ~correct_ev, 1] == Y[sel & ~correct_ev]).mean())

# ---------------------------------------------------------------- training history
def parse_log(p):
    ep, tr, va, t1 = [], [], [], []
    for l in open(p):
        m = re.match(r"ep(\d+) train ([\d.]+) val_loss ([\d.]+) top1 ([\d.]+)", l)
        if m: ep.append(int(m[1])); tr.append(float(m[2])); va.append(float(m[3])); t1.append(float(m[4]))
    return ep, tr, va, t1
S["sweep"] = []
for i, f in enumerate(sorted(glob.glob(str(ROOT / "data/aslcitizen/train_c*.log")))):
    line = [l for l in open(f) if l.startswith("FINAL")][-1]
    dd = ast.literal_eval(line[6:].replace("inf", "None")); a = dd["args"]
    S["sweep"].append({"config": f"C{i + 1}", "d_model": a["d_model"], "layers": a["layers"], "dropout": a["dropout"],
                       "weight_decay": a["wd"], "best_epoch": dd["best_epoch"], "val_loss": round(dd["best_val_loss"], 3),
                       "val_top1": round(dd["val_top1_at_best"], 3)})

S["dataset"] = {"train": len(split["train"]), "val": len(split["val"]), "test": len(split["test"])}
json.dump(S, open(OUT / "summary.json", "w"), indent=1)

# ---------------------------------------------------------------- figures
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": True, "grid.color": "#eee5d6",
                     "grid.linewidth": .8, "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})
def save(fig, name): fig.savefig(FIG / f"eval_{name}.png"); plt.close(fig)
def label_bars(ax, bars, fmt="{:.1%}"):
    for b in bars: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .01, fmt.format(b.get_height()), ha="center", va="bottom", fontsize=8.5, color=INK)

# 1 dataset
fig, ax = plt.subplots(figsize=(5.2, 2.6))
sp = ["train", "val", "test"]; b = ax.bar(sp, [S["dataset"][k] for k in sp], color=[INK, MUSTARD, RED], width=.55)
label_bars(ax, b, "{:,.0f}"); ax.set_ylabel("clips"); ax.set_title("Clips per split (2,304 words, signer-disjoint)", fontsize=10, loc="left")
ax.set_ylim(0, max(S["dataset"].values()) * 1.18); save(fig, "dataset")

# 2 learning curves (seed 1, train-only run, early stopping on validation loss)
ep, tr, va, t1 = parse_log(ROOT / "data/aslcitizen/final_1.log")
fig, ax = plt.subplots(figsize=(5.6, 3))
ax.plot(ep, tr, color=MUTED, lw=2, label="training loss (augmented)"); ax.plot(ep, va, color=RED, lw=2, label="validation loss (unseen signers)")
be = ep[int(np.argmin(va))]; ax.axvline(be, color=INK, ls="--", lw=1); ax.text(be - 1, 3.6, f"best epoch {be}", fontsize=8.5, ha="right")
ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy"); ax.set_ylim(0, 4); ax.legend(frameon=False, fontsize=8.5)
ax2 = ax.twinx(); ax2.plot(ep, t1, color=SAGE, lw=1.5, ls=":"); ax2.set_ylabel("validation top-1", color=SAGE); ax2.set_ylim(0, 1)
ax2.spines["right"].set_visible(True); ax2.grid(False); save(fig, "learning_curve")

# 3 accuracy overview
A = S["accuracy"]; labels = ["Everyday 366\nASL Citizen", "Everyday 366\nWLASL", "All 2,304\nASL Citizen", "All 2,304\nWLASL"]
keys = ["everyday_366_citizen", "everyday_366_wlasl", "all_2304_citizen", "all_2304_wlasl"]
x = np.arange(len(keys)); fig, ax = plt.subplots(figsize=(6.2, 3))
b1 = ax.bar(x - .18, [A[k]["top1"] for k in keys], .36, color=INK, label="top-1")
b5 = ax.bar(x + .18, [A[k]["top5"] for k in keys], .36, color=MUSTARD, label="top-5")
label_bars(ax, b1); label_bars(ax, b5); ax.set_xticks(x, labels, fontsize=8.5); ax.set_ylim(0, 1.12); ax.set_ylabel("accuracy")
ax.legend(frameon=False, ncol=2, loc="upper right"); save(fig, "accuracy")

# 4 error analysis: hand visibility & training clips
fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.8))
r = S["by_hand_ratio"]; b = axs[0].bar([q["bin"] for q in r], [q["acc"] for q in r], color=RED, width=.6); label_bars(axs[0], b, "{:.0%}")
axs[0].set_xlabel("fraction of frames with a hand detected"); axs[0].set_ylabel("top-1 (all 2,304 words)"); axs[0].set_ylim(0, 1)
r = S["by_train_clips"]; b = axs[1].bar([q["bin"].replace("-1000", "+") for q in r], [q["acc"] for q in r], color=SAGE, width=.6); label_bars(axs[1], b, "{:.0%}")
axs[1].set_xlabel("training clips of the word"); axs[1].set_ylim(0, 1); fig.tight_layout(); save(fig, "error_factors")

# 5 per signer
r = S["by_signer"]; fig, ax = plt.subplots(figsize=(6, 2.6))
b = ax.bar([q["signer"] for q in r], [q["acc"] for q in r], color=INK, width=.6); label_bars(ax, b, "{:.0%}")
ax.set_ylim(0, 1); ax.set_ylabel("top-1 (all words)"); ax.set_xlabel("ASL Citizen test signer (never seen in training)"); save(fig, "signers")

# 6 most-confused everyday signs: for each, share right / taken for its look-alike / other (ASL Citizen signers)
pairs = S["top_confusions_everyday"][:10]
fig, ax = plt.subplots(figsize=(6.4, 3.6)); yy = np.arange(len(pairs))[::-1]
right = [float(np.mean(pw[p["true"]])) for p in pairs]; alike = [p["count"] / p["of"] for p in pairs]
other = [1 - r - a for r, a in zip(right, alike)]
ax.barh(yy, right, color=INK, label="correct"); ax.barh(yy, alike, left=right, color=RED, label="taken for the look-alike")
ax.barh(yy, other, left=[r + a for r, a in zip(right, alike)], color=RULE, label="other word")
ax.set_yticks(yy, [f"{p['true'].replace('_', ' ')}  \u2192  {p['predicted'].replace('_', ' ')}" for p in pairs], fontsize=8.5)
ax.set_xlim(0, 1); ax.set_xlabel("share of test clips"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.45, 1.12)); save(fig, "confusion")

# 7 frame-rate robustness (scripts/fps_check.py, word mode, unseen signers)
fps = ["15 fps", "10 fps", "7.5 fps", "5 fps"]; asis = [.805, .755, .682, .225]; res = [.805, .772, .775, .748]
x = np.arange(4); fig, ax = plt.subplots(figsize=(5.6, 2.8))
b1 = ax.bar(x - .18, asis, .36, color=MUTED, label="frames sent as captured"); b2 = ax.bar(x + .18, res, .36, color=RED, label="resampled to 15 fps")
label_bars(ax, b1, "{:.0%}"); label_bars(ax, b2, "{:.0%}"); ax.set_xticks(x, fps); ax.set_ylim(0, 1); ax.set_ylabel("word accuracy")
ax.set_xlabel("camera frame rate of the viewing device"); ax.legend(frameon=False, fontsize=8.5); save(fig, "fps")

# 8 sentence composer comparison (115 held-out gloss/English pairs)
names = ["Qwen 1.5B\nfew-shot", "Qwen 3B\nfew-shot", "Qwen 1.5B\n+ LoRA (ours)"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
b = axs[0].bar(names, [74.2, 81.0, 87.7], color=[MUTED, MUSTARD, RED], width=.55); label_bars(axs[0], b, "{:.1f}")
axs[0].set_ylabel("chrF (higher is better)"); axs[0].set_ylim(0, 100)
b = axs[1].bar(names, [5.2, 4.3, 0.0], color=[MUTED, MUSTARD, RED], width=.55); label_bars(axs[1], b, "{:.1f}%")
axs[1].set_ylabel("sentences with invented content"); axs[1].set_ylim(0, 7); fig.tight_layout(); save(fig, "composer")

# 9 sentence decoding settings (scripts/eval_sentences.py, 298 joined test sentences, everyday list)
st = [("no de-dup", 80.0, .37, .25, 34.9), ("+ de-dup", 80.0, .36, 0, 45.0), ("+ attractor guard", 79.3, .35, 0, 44.3),
      ("+ 2-window vote\n(deployed)", 77.2, .30, 0, 43.3)]
fig, ax = plt.subplots(figsize=(6.4, 2.8)); x = np.arange(len(st))
ax.bar(x - .27, [s[1] / 100 for s in st], .27, color=INK, label="words found (recall)")
ax.bar(x, [s[4] / 100 for s in st], .27, color=RED, label="sentence exactly right")
ax.bar(x + .27, [s[2] for s in st], .27, color=MUSTARD, label="extra words per sentence")
ax.set_xticks(x, [s[0] for s in st], fontsize=8.5); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18))
save(fig, "sentence_settings")

print(json.dumps({k: S[k] for k in ("accuracy", "by_hand_ratio", "by_train_clips", "per_word_everyday")}, indent=1)[:3000])
print("top confusions:", [(c["true"], c["predicted"], c["count"], c["of"]) for c in S["top_confusions_everyday"][:10]])
print("signers:", [(r["signer"], round(r["acc"], 3)) for r in S["by_signer"]]); print("rank2:", S["everyday_citizen_right_word_rank2"])
