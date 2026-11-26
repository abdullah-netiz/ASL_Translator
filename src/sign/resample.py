"""Time-based resampling of landmark frames captured at an irregular / low rate to a steady 15 fps.

Python twin of app/static/js/resample.js (the browser uses it live; tests check both give the same output).
The model was trained on 15 fps landmarks; a slow device would otherwise make signs look faster than they are.
"""
from __future__ import annotations
import numpy as np

STATIC_DIM = 600
TICK = 1.0 / 15
HAND_BLOCKS = [(np.r_[68:152, 472:535], 598), (np.r_[152:236, 535:598], 599)]
POSE = np.r_[0:68]
FACE = np.r_[236:472]


def blend_static(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Blend static vectors a -> b at fraction t; a part is blended only if present in both, else nearest frame."""
    out = (a if t < 0.5 else b).astype(np.float32).copy()
    lin = (a + (b - a) * t).astype(np.float32)
    for idx, flag in HAND_BLOCKS:
        if a[flag] > 0 and b[flag] > 0:
            out[idx] = lin[idx]
    if np.any(a[POSE] != 0) and np.any(b[POSE] != 0):
        out[POSE] = lin[POSE]
    if np.any(a[FACE] != 0) and np.any(b[FACE] != 0):
        out[FACE] = lin[FACE]
    return out


def resample15(static_frames: np.ndarray, times_s: np.ndarray) -> np.ndarray:
    """(N, 600) static frames at times (seconds, increasing, gaps < 0.5 s) -> (T, 1200) at 15 fps incl. velocity.
    Tick k is at times[0] + k/15, blended between the two surrounding captured frames."""
    frames = np.asarray(static_frames, dtype=np.float32)[:, :STATIC_DIM]
    times = np.asarray(times_s, dtype=np.float64)
    out = [frames[0]]
    tick = times[0] + TICK
    for j in range(1, len(frames)):
        while tick <= times[j] + 1e-12:
            span = times[j] - times[j - 1]
            frac = (tick - times[j - 1]) / span if span > 0 else 1.0
            out.append(blend_static(frames[j - 1], frames[j], frac))
            tick += TICK
    st = np.stack(out)
    vel = np.zeros_like(st)
    vel[1:] = st[1:] - st[:-1]
    return np.concatenate([st, vel], axis=1).astype(np.float32)
