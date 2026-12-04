/**
 * app/static/js/resample.js: steady 15 fps feature stream from an irregular MediaPipe rate.
 *
 * The sign model was trained on landmarks sampled at exactly 15 fps, and the server assumes every frame is 1/15 s.
 * A slow device (MediaPipe at e.g. 7 fps) would otherwise make signs look twice as fast. This resampler emits one
 * feature vector per 1/15 s tick: the static 600 features are blended between the two surrounding MediaPipe results,
 * a body part only when it is present in both (otherwise the nearest frame's values), and velocity is recomputed
 * between consecutive emitted ticks. Mirrors resample15() used in the offline evaluation (scripts/fps_check.py).
 */
export const STATIC_DIM = 600;
const TICK_MS = 1000 / 15;
const MAX_GAP_MS = 500;            // longer gaps (tab hidden, stall): restart instead of inventing frames
const HAND_BLOCKS = [
  { idx: [[68, 152], [472, 535]], flag: 598 },   // left hand xyzv + wrist-relative, presence flag
  { idx: [[152, 236], [535, 598]], flag: 599 },  // right hand
];
const POSE = [0, 68];
const FACE = [236, 472];

const anyNonZero = (v, [a, b]) => { for (let i = a; i < b; i++) if (v[i] !== 0) return true; return false; };

/** Blend static vectors a -> b at fraction t; a part is blended only if present in both, else nearest frame. */
export function blendStatic(a, b, t) {
  const out = new Float32Array(t < 0.5 ? a : b);
  const lerp = ([s, e]) => { for (let i = s; i < e; i++) out[i] = a[i] + (b[i] - a[i]) * t; };
  for (const h of HAND_BLOCKS) if (a[h.flag] > 0 && b[h.flag] > 0) h.idx.forEach(lerp);
  if (anyNonZero(a, POSE) && anyNonZero(b, POSE)) lerp(POSE);
  if (anyNonZero(a, FACE) && anyNonZero(b, FACE)) lerp(FACE);
  return out;
}

export class Resampler15 {
  constructor() { this.reset(); }

  reset() {
    this.prev = null;       // { t, s } last MediaPipe result (time ms, static features)
    this.nextTick = null;   // time of the next 15 fps tick to emit
    this.lastEmitted = null; // static vector of the last emitted tick (for velocity)
  }

  /**
   * Feed one MediaPipe result (static 600 features, timestamp ms). Returns 0..n full 1200-dim vectors to send.
   */
  push(staticVec, tMs) {
    const out = [];
    const s = staticVec.length === STATIC_DIM ? staticVec : staticVec.subarray(0, STATIC_DIM);
    if (!this.prev || tMs - this.prev.t > MAX_GAP_MS || tMs < this.prev.t) {
      this.lastEmitted = null;
      out.push(this._emit(s));
      this.prev = { t: tMs, s: new Float32Array(s) };
      this.nextTick = tMs + TICK_MS;
      return out;
    }
    while (this.nextTick <= tMs) {
      const span = tMs - this.prev.t;
      const frac = span > 0 ? (this.nextTick - this.prev.t) / span : 1;
      out.push(this._emit(blendStatic(this.prev.s, s, frac)));
      this.nextTick += TICK_MS;
    }
    this.prev = { t: tMs, s: new Float32Array(s) };
    return out;
  }

  _emit(st) {
    const v = new Float32Array(2 * STATIC_DIM);
    v.set(st, 0);
    if (this.lastEmitted) for (let i = 0; i < STATIC_DIM; i++) v[STATIC_DIM + i] = st[i] - this.lastEmitted[i];
    this.lastEmitted = new Float32Array(st);
    return v;
  }
}
