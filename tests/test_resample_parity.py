"""The browser's 15 fps resampler (app/static/js/resample.js) must produce exactly what the Python twin
(src/sign/resample.py) produces, because the model's accuracy at low camera FPS was measured with the Python one."""
from __future__ import annotations
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.sign.resample import resample15

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "app" / "static" / "js" / "resample.js"


def _frames(n: int, seed: int = 0) -> np.ndarray:
    """Synthetic static frames with realistic presence patterns (hands appearing/disappearing, pose present)."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.5, (n, 600)).astype(np.float32)
    lh = rng.random(n) > 0.3
    rh = rng.random(n) > 0.2
    for i in range(n):
        if not lh[i]:
            f[i, 68:152] = 0; f[i, 472:535] = 0
        if not rh[i]:
            f[i, 152:236] = 0; f[i, 535:598] = 0
        f[i, 598] = float(lh[i]); f[i, 599] = float(rh[i])
    f[n // 2, 236:472] = 0           # one frame without face
    return f


def _times(n: int, fps: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt = (1.0 / fps) * rng.uniform(0.7, 1.3, n)   # jittery device frame rate
    dt[0] = 0
    return np.cumsum(dt) + 12.345                 # arbitrary start time


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("fps", [7.0, 12.0, 30.0])
def test_js_resampler_matches_python(fps, tmp_path):
    frames, times = _frames(40), _times(40, fps)
    expected = resample15(frames, times)
    script = tmp_path / "run.mjs"
    script.write_text(
        f"import {{ Resampler15 }} from {json.dumps(JS.as_uri())};\n"
        "import fs from 'fs';\n"
        "const d = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const r = new Resampler15(); const out = [];\n"
        "d.frames.forEach((f, i) => r.push(Float32Array.from(f), d.times[i] * 1000).forEach(v => out.push(Array.from(v))));\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    res = subprocess.run(["node", str(script)], input=json.dumps({"frames": frames.tolist(), "times": times.tolist()}),
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    got = np.array(json.loads(res.stdout), dtype=np.float32)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, atol=1e-4)


def test_steady_15fps_input_is_unchanged():
    """At exactly 15 fps the resampler must pass frames through (plus velocity), as in training."""
    frames = _frames(20)
    times = np.arange(20) / 15.0
    out = resample15(frames, times)
    assert out.shape == (20, 1200)
    np.testing.assert_allclose(out[:, :600], frames, atol=1e-6)
    np.testing.assert_allclose(out[1:, 600:], frames[1:] - frames[:-1], atol=1e-5)
