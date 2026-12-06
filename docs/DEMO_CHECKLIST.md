# Demo checklist

A short runbook for the day of the presentation. It only repeats what is already in
[DEMO_GUIDE.md](DEMO_GUIDE.md) and [REQUIREMENTS.md](REQUIREMENTS.md), in the order it is needed.
Nothing here changes the code or the models.

## 1. The day before

- [ ] Check the git-ignored files are on the demo machine (they are **not** in a fresh clone):

  | Path | Size | Needed for |
  |---|---|---|
  | `checkpoints/sign/final/m0.pt … m2.pt` | 22 MB | any recognition |
  | `checkpoints/composer/lora_1.5b/` | 71 MB | the fine-tuned sentence model (otherwise stock Qwen) |
  | `data/aslcitizen/vocab_demo.txt` | < 1 MB | the 366-word default word list |
  | `data/wlasl/landmarks/`, `data/wlasl/manifest.csv` | ~1 GB | the dashboard's **Simulate** button |

- [ ] Qwen2.5-1.5B-Instruct is already in `~/.cache/huggingface/` (2.9 GB). Downloading it on stage does not work.
- [ ] `python -c "import torch; print(torch.cuda.is_available())"` prints `True` on the machine that will run the server.
- [ ] `~/.local/bin/cloudflared` exists if the demo will be opened on a phone.
- [ ] Decide who drives the mouse, who signs, and which two or three sentences will be signed.

## 2. Thirty minutes before

```bash
cd ~/Downloads/ASL/ASL_Translator
source .venv/bin/activate
nvidia-smi                                 # note free VRAM: the composer wants ~4 GB
python -m src.serve.server --port 8000     # ~30 s to load the sign models + the composer
```

- [ ] The log reaches `Uvicorn running on http://0.0.0.0:8000` with no `CUDA out of memory` warning.
- [ ] `http://localhost:8000/api/vocab` returns the word list (the number of words is the active vocabulary).
- [ ] The browser shows **Start Camera** and the skeleton overlay follows shoulders and hands.
- [ ] Sign one word in **Word** mode and one sentence in **Sentence** mode as a rehearsal.
- [ ] For another device: `~/.local/bin/cloudflared tunnel --edge-ip-version 4 --url http://localhost:8000`,
      then open the printed `https://…trycloudflare.com` link and allow the camera.

If the link will be shown to the audience, start the tunnel shortly before the demo: a new link changes on every restart.

## 3. During the demo

- **Word mode** first (one sign, ~0.6 s pause): shows the classifier plus "Other guesses".
- **Sentence mode** after that: sign continuously, then lower the hands (~1.4 s) to finish the sentence.
- Sign at a normal pace, head and both hands in frame, light on the face rather than behind the signer.
- Put the HUD on screen: hand detection and buffered frames explain a lot without narration.

Sentences that demo well are listed in [DEMO_GUIDE.md §4](DEMO_GUIDE.md#sentences-that-demo-well).
The same section explains the safety fallback: when the words do not form a sentence the app shows the
recognised words instead of inventing one, and that is the faithfulness check working.

## 4. If something fails

| Symptom | Fastest fix |
|---|---|
| Server will not start, GPU busy | Run it in CPU mode; sentences appear 1–2 s later, everything else works |
| Wrong or missing words for this signer | Restart with `--vocab data/aslcitizen/vocab_demo.txt` (default) or a shorter custom list; accuracy rises with fewer words |
| Sentence cut in the middle | Hands dropped too long: keep hands up between signs, or start with `--pause-frames 30` |
| Camera blocked on another device | The page needs the `https://` tunnel link, not `http://<ip>:8000` |
| No camera at all | Use **Simulate**, which plays recorded test clips through the same server pipeline |

Keep the numbers in [restart_report.md](../reports/restart_report.md) open in a tab: they are the measured
ones (89.4% top-1 on the 366-word demo list, 76.1% on all 2,304 words, 84% of words recovered through the
live WebSocket server for 3-sign streams, 0% invented content on the 115-sentence composer set).

## 5. Known limits to state out loud

- Accuracy was measured on recorded test clips with signers the model never saw; live webcam results depend on
  lighting, framing and signing speed.
- It recognises individual signs, not fingerspelling or full ASL grammar. Facial grammar is approximated:
  "YOU …" without a question word is read as a yes/no question.
- The composer test set and its training grammar were both written by the project team, so the sentence scores
  are likely optimistic for very free-form signing.

Saying this costs thirty seconds and answers most of the hard questions before they are asked.

## 6. Platform note

The project is documented and tested on Linux (Python 3.10, `mediapipe==0.10.14`, CUDA 12.1 torch).
Windows and macOS are untested. If the demo laptop is Windows, run the server on the lab PC or under WSL2
rather than rebuilding the environment a few minutes before the presentation.
