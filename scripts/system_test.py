"""System test against the RUNNING server (python -m src.serve.server --port 8000): real inputs, invalid/boundary
inputs and repeatability. Writes reports/testing/system_test.json and system_test.md (testing evidence).

  python scripts/system_test.py [--url ws://localhost:8000/ws/translate]

Inputs are landmark streams of ASL Citizen TEST clips (signers never seen in training), sent exactly like the
browser sends them: binary 1,200 x float32 frames at 15 fps, followed by idle frames so the server ends the segment.
"""
import argparse, asyncio, csv, json, random, sys, time, urllib.request
from pathlib import Path
import numpy as np, websockets
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.sign.data import lm_path, norm_gloss, with_velocity

ap = argparse.ArgumentParser(); ap.add_argument("--url", default="ws://localhost:8000/ws/translate"); a = ap.parse_args()
HTTP = a.url.replace("ws://", "http://").split("/ws/")[0]
everyday = {norm_gloss(w) for w in open(ROOT / "data/aslcitizen/vocab_demo.txt") if w.strip()}
rows = [r for r in csv.DictReader(open(ROOT / "data/aslcitizen/manifest.csv")) if r["split"] == "test"]
by = {}
for r in rows:
    if norm_gloss(r["gloss"]) in everyday: by.setdefault((r["signer"], norm_gloss(r["gloss"])), r)
IDLE = np.zeros((30, 1200), np.float32)
results = {"cases": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def clip(signer, word):
    """Static features of one test clip, trimmed to the frames where a hand is visible. Dataset clips start and end
    with the hands resting; without trimming, joined clips contain ~1.4 s rests between signs and the server
    (correctly) treats every sign as its own sentence. Signs here are separated by a ~0.5 s transition instead."""
    a = np.load(lm_path("c:" + by[(signer, word)]["video_id"])).astype(np.float32)[:, :600]
    h = np.where((a[:, 598] > 0.5) | (a[:, 599] > 0.5))[0]
    m = 8   # keep ~0.5 s of run-up/run-down per side: signs separated by a short transition (see eval_chaining.py)
    return a[max(0, h[0] - m):h[-1] + 1 + m] if len(h) else a


async def session(frames_or_msgs, mode="sentence", vocab="everyday", wait=20.0):
    """Open a connection, set mode/vocab, send items (np frames or dict/str/bytes), collect server messages."""
    got = []
    async with websockets.connect(a.url, max_size=None) as ws:
        got.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "set_mode", "mode": mode})); await ws.send(json.dumps({"type": "set_vocab", "vocab": vocab}))
        for it in frames_or_msgs:
            if isinstance(it, np.ndarray):
                for f in it: await ws.send(f.astype(np.float32).tobytes())
            elif isinstance(it, (dict,)):
                await ws.send(json.dumps(it))
            else:
                await ws.send(it)
        await ws.send(json.dumps({"type": "ping"}))
        end = time.time() + wait; seen_pong = False
        while time.time() < end:
            try:
                m = json.loads(await asyncio.wait_for(ws.recv(), 3))
            except asyncio.TimeoutError:
                if seen_pong: break
                continue
            got.append(m)
            if m["type"] == "pong": seen_pong = True
    return got


def translations(msgs): return [m for m in msgs if m["type"] == "translation"]


def case(group, name, inp, expected, out, passed):
    results["cases"].append({"group": group, "name": name, "input": inp, "expected": expected, "output": out, "pass": bool(passed)})
    print(f"[{'PASS' if passed else 'FAIL'}] {group:12s} {name:42s} -> {out}")


async def main():
    # ---------------- HTTP
    st = json.load(urllib.request.urlopen(HTTP + "/health"))
    case("http", "GET /health", "-", "status ok", st.get("status"), st.get("status") in ("ok", "healthy"))
    v = json.load(urllib.request.urlopen(HTTP + "/api/vocab?list=all"))
    case("http", "GET /api/vocab?list=all", "-", "2,304 words", v["count"], v["count"] == 2304)
    v = json.load(urllib.request.urlopen(HTTP + "/api/vocab?list=bogus"))
    case("boundary", "GET /api/vocab?list=bogus", "unknown list", "falls back to default list", f"{v['list']} ({v['count']})", v["list"] == v["default"])

    # ---------------- representative inputs: sentences (one unseen signer each) and single words
    signers = sorted({s for s, _ in by})
    sents = [["hello", "me", "deaf"], ["you", "name", "what"], ["tomorrow", "me", "go", "school"], ["me", "want", "drink", "water"],
             ["me", "not", "understand"], ["thank_you", "help", "me"], ["where", "bathroom"], ["my", "mother", "teacher"],
             ["friend", "happy"], ["me", "like", "book"]]
    rng = random.Random(0); sent_runs = []
    for words in sents:
        cands = [s for s in signers if all((s, w) in by for w in words)]
        if not cands: continue
        s = rng.choice(cands)
        seg = with_velocity(np.concatenate([clip(s, w) for w in words]))
        msgs = translations(await session([seg, IDLE]))
        out_words = [g["gloss"] for m in msgs for g in m["glosses"]]; text = " | ".join(m["text"] for m in msgs)
        hit = sum(w in out_words for w in words)
        sent_runs.append((words, s, seg))
        case("sentence", " ".join(w.upper() for w in words) + f" ({s})", f"{len(seg)} frames",
             " ".join(words), {"words": out_words, "english": text, "recall": f"{hit}/{len(words)}"}, hit >= len(words) - 1)
    word_runs = []
    for w in ["hello", "water", "school", "teacher", "friend", "book", "mother", "happy", "help", "understand"]:
        s = next((s for s in signers if (s, w) in by), None)
        if not s: continue
        seg = with_velocity(clip(s, w)); word_runs.append((w, s, seg))
        msgs = translations(await session([seg, IDLE[:15]], mode="word"))
        top = msgs[0]["glosses"][0]["gloss"] if msgs and msgs[0]["glosses"] else None
        alts = [x["gloss"] for x in msgs[0].get("alternatives", [])] if msgs else []
        case("word", f"{w.upper()} ({s})", f"{len(seg)} frames", w, {"word": top, "top3": alts}, top == w or w in alts)

    # ---------------- invalid / boundary inputs
    msgs = await session([b"\x00" * 100, "not json {", {"type": "frame", "landmarks": [1, 2, 3]}])
    case("invalid", "wrong-size binary, bad JSON, 3-number frame", "malformed messages", "ignored, connection stays open",
         [m["type"] for m in msgs][-1], msgs[-1]["type"] == "pong")
    msgs = await session([{"type": "set_mode", "mode": "bogus"}, {"type": "set_vocab", "vocab": "bogus"}])
    acks = {m["type"]: m.get("mode", m.get("vocab")) for m in msgs if m["type"] in ("mode_ack", "vocab_ack")}
    case("invalid", "unknown mode / word list", "set_mode bogus, set_vocab bogus", "keeps previous setting", acks,
         acks.get("mode_ack") == "sentence" and acks.get("vocab_ack") == "everyday")
    msgs = await session([np.zeros((120, 1200), np.float32)])
    case("boundary", "8 s of empty frames (no person)", "120 zero frames", "no translation", len(translations(msgs)), not translations(msgs))
    s, w = next(iter(by))
    short = with_velocity(np.load(lm_path("c:" + by[(s, w)]["video_id"])).astype(np.float32)[:, :600][-12:-8])
    msgs = await session([short, IDLE])
    case("boundary", "4-frame twitch (0.27 s)", "4 frames + idle", "discarded (below 10-frame minimum)", len(translations(msgs)), not translations(msgs))
    msgs = await session([with_velocity(clip(s, w)[:4]), {"type": "force_cut"}])
    tr = translations(msgs); nt = [m for m in msgs if m["type"] == "notice"]
    case("boundary", "'Translate now' with almost nothing buffered", "4 frames + force_cut", "translation or polite notice, no crash",
         ((tr[0]["text"] or "(no sign recognised)") if tr else nt[0]["message"][:40] if nt else "none"), bool(tr or nt))
    st0 = sent_runs[0][2][:, :600].copy(); st0[:, 68:236] = 0; st0[:, 472:600] = 0
    msgs = await session([with_velocity(st0), IDLE])
    case("boundary", "body visible, hands never detected", f"{len(st0)} frames", "no translation", len(translations(msgs)), not translations(msgs))
    long_seg = with_velocity(np.concatenate([clip(*k) for k in list(by)[:40]]))
    msgs = await session([long_seg, IDLE], wait=40)
    reasons = [m["reason"] for m in translations(msgs)]
    case("boundary", "continuous signing longer than 20 s", f"{len(long_seg)} frames", "split at the 300-frame limit", reasons,
         "max_duration_reached" in reasons)

    # ---------------- repeatability: same input 3 times -> identical output
    for words, s, seg in sent_runs[:3]:
        outs = []
        for _ in range(3):
            msgs = translations(await session([seg, IDLE]))
            outs.append(json.dumps([[(g["gloss"], g["conf"]) for g in m["glosses"]] + [m["text"]] for m in msgs]))
        case("consistency", "3x " + " ".join(w.upper() for w in words), "same frames", "identical output 3 times", f"{len(set(outs))} distinct", len(set(outs)) == 1)
    for w, s, seg in word_runs[:2]:
        outs = []
        for _ in range(3):
            msgs = translations(await session([seg, IDLE[:15]], mode="word"))
            outs.append(json.dumps([(g["gloss"], g["conf"]) for m in msgs for g in m["glosses"]]))
        case("consistency", f"3x word {w.upper()}", "same frames", "identical output 3 times", f"{len(set(outs))} distinct", len(set(outs)) == 1)

asyncio.run(main())
C = results["cases"]; results["passed"] = sum(c["pass"] for c in C); results["total"] = len(C)
out = ROOT / "reports/testing"; out.mkdir(parents=True, exist_ok=True)
json.dump(results, open(out / "system_test.json", "w"), indent=1)
lines = [f"# System test evidence\n\nRun {results['started']} against the live server. **{results['passed']} / {results['total']} passed.**\n",
         "| Group | Case | Input | Expected | Output | Result |", "|---|---|---|---|---|---|"]
for c in C:
    o = c["output"] if isinstance(c["output"], str) else json.dumps(c["output"], ensure_ascii=False)
    lines.append(f"| {c['group']} | {c['name']} | {c['input']} | {c['expected']} | {o.replace('|', '/')} | {'PASS' if c['pass'] else 'FAIL'} |")
(out / "system_test.md").write_text("\n".join(lines) + "\n")
print(f"\n{results['passed']}/{results['total']} passed -> reports/testing/system_test.md")
