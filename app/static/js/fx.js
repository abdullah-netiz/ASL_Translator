/**
 * app/static/js/fx.js: presentation animations (anime.js v3).
 * Purely visual: listens to "asl:*" events dispatched by ui.js and never touches recognition logic.
 * Degrades gracefully: without anime.js or with prefers-reduced-motion everything still renders, just static.
 */
const A = window.anime || null;
const REDUCED = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const ANIM = !!A && !REDUCED;
const RN = window.RoughNotation || null;                 // hand-drawn annotations (rough-notation)
if (window.lucide) window.lucide.createIcons({ attrs: { "stroke-width": 1.8 } });   // <i data-lucide> -> inline SVG icons
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

// ---------------------------------------------------------------- entrance
function entrance() {
  const root = document.documentElement;
  if (!ANIM) { root.classList.remove("js-anim"); return; }
  A({
    targets: $$(".reveal"),
    opacity: [0, 1],
    translateY: [18, 0],
    delay: A.stagger(110, { start: 80 }),
    duration: 700,
    easing: "easeOutCubic",
    complete: () => { root.classList.remove("js-anim"); $$(".reveal").forEach((el) => { el.style.transform = ""; el.style.opacity = ""; }); },
  });
  A({ targets: ".stage", opacity: [0, 1], scale: [0.85, 1], delay: A.stagger(70, { start: 350 }), duration: 500, easing: "easeOutBack" });
}

// ---------------------------------------------------------------- hand-skeleton logo (morphs between ASL handshapes)
const W = [50, 90];
const T = { open: [[38, 82], [29, 73], [22, 64], [17, 56]], side: [[38, 82], [33, 72], [33, 63], [35, 56]],
  out: [[38, 82], [28, 79], [18, 76], [9, 73]], tuck: [[38, 82], [40, 74], [45, 69], [50, 68]] };
const UP = { i: [[41, 60], [38, 44], [36, 33], [35, 24]], m: [[50, 58], [50, 40], [50, 28], [50, 18]],
  r: [[59, 60], [62, 44], [64, 33], [65, 25]], p: [[67, 65], [73, 52], [77, 44], [80, 37]],
  iv: [[44, 60], [38, 44], [34, 34], [31, 25]], mv: [[53, 58], [56, 41], [58, 30], [60, 21]] };
const CURL = { i: [[41, 60], [41, 50], [42, 58], [42, 64]], m: [[50, 58], [50, 48], [51, 56], [51, 62]],
  r: [[59, 60], [59, 50], [59, 57], [59, 63]], p: [[67, 65], [67, 57], [66, 62], [65, 67]] };
const SHAPES = [
  { name: "5 · open hand", pts: [W, ...T.open, ...UP.i, ...UP.m, ...UP.r, ...UP.p] },
  { name: "A", pts: [W, ...T.side, ...CURL.i, ...CURL.m, ...CURL.r, ...CURL.p] },
  { name: "L", pts: [W, ...T.out, ...UP.i, ...CURL.m, ...CURL.r, ...CURL.p] },
  { name: "V", pts: [W, ...T.tuck, ...UP.iv, ...UP.mv, ...CURL.r, ...CURL.p] },
  { name: "I love you", pts: [W, ...T.out, ...UP.i, ...CURL.m, ...CURL.r, ...UP.p] },
];
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const TIPS = new Set([4, 8, 12, 16, 20]);

function handLogo() {
  const svg = $("#hand-logo"), label = $("#hand-shape-label");
  if (!svg) return;
  const NS = "http://www.w3.org/2000/svg";
  svg.innerHTML = "";
  const lines = BONES.map(() => svg.appendChild(document.createElementNS(NS, "line")));
  const dots = SHAPES[0].pts.map((_, i) => {
    const c = svg.appendChild(document.createElementNS(NS, "circle"));
    c.setAttribute("r", TIPS.has(i) ? 3.2 : 1.9); if (TIPS.has(i)) c.classList.add("tip"); return c;
  });
  const cur = SHAPES[0].pts.map((p) => [...p]);
  const draw = () => {
    dots.forEach((c, i) => { c.setAttribute("cx", cur[i][0]); c.setAttribute("cy", cur[i][1]); });
    lines.forEach((l, k) => { const [a, b] = BONES[k];
      l.setAttribute("x1", cur[a][0]); l.setAttribute("y1", cur[a][1]); l.setAttribute("x2", cur[b][0]); l.setAttribute("y2", cur[b][1]); });
  };
  draw();
  if (label) label.textContent = SHAPES[0].name;
  if (!ANIM) return;
  // sketch the hand in, bone by bone, like a pen drawing
  A({ targets: lines, strokeDashoffset: [A.setDashoffset, 0], duration: 500, delay: A.stagger(45, { start: 300 }), easing: "easeInOutSine" });
  A({ targets: dots, opacity: [0, 1], delay: A.stagger(30, { start: 900 }), duration: 300, easing: "linear" });
  let k = 0;
  const next = () => {
    const from = cur.map((p) => [...p]); k = (k + 1) % SHAPES.length; const to = SHAPES[k].pts; const prog = { t: 0 };
    A({ targets: prog, t: 1, duration: 900, easing: "easeInOutQuart",
      update: () => { for (let i = 0; i < cur.length; i++) { cur[i][0] = from[i][0] + (to[i][0] - from[i][0]) * prog.t; cur[i][1] = from[i][1] + (to[i][1] - from[i][1]) * prog.t; } draw(); },
      complete: () => setTimeout(next, 1900) });
    if (label) A({ targets: label, opacity: [{ value: 0, duration: 200 }, { value: 1, duration: 300 }], easing: "linear",
      update: (an) => { if (an.progress > 40) label.textContent = SHAPES[k].name; } });
  };
  setTimeout(next, 1800);
}

// ---------------------------------------------------------------- live pipeline
const ORDER = ["camera", "landmarks", "model", "words", "qwen", "english"];
const stages = Object.fromEntries(ORDER.map((n) => [n, $(`.stage[data-stage="${n}"]`)]));
const wires = $$(".pipeline .wire .pulse");
const offTimers = {};
const lastPulse = {};
const MARK = { qwen: "#f2b8a5", english: "#c9d8bf" };   // marker colours; default mustard highlighter
const marks = {};
function light(name, holdMs = 1400) {
  const el = stages[name]; if (!el) return;
  if (!el.classList.contains("on")) {
    el.classList.add("on");
    if (RN && !REDUCED) {
      if (!marks[name]) marks[name] = RN.annotate(el, { type: "highlight", color: MARK[name] || "#f4d35e", animationDuration: 450, iterations: 1, multiline: false });
      marks[name].show();
    }
    if (ANIM) A({ targets: el.querySelector("svg"), rotate: [0, -12, 0], duration: 450, easing: "easeOutQuad" });
  }
  clearTimeout(offTimers[name]);
  offTimers[name] = setTimeout(() => { el.classList.remove("on"); if (marks[name]) marks[name].hide(); }, holdMs);
}
function pulse(i, minGapMs = 500) {
  const dot = wires[i]; if (!dot || !ANIM) return;
  const now = performance.now(); if (lastPulse[i] && now - lastPulse[i] < minGapMs) return; lastPulse[i] = now;
  const w = dot.parentElement.clientWidth - 8;
  A.remove(dot);
  A({ targets: dot, translateX: [0, w], opacity: [{ value: 1, duration: 80 }, { value: 1, duration: 420 }, { value: 0, duration: 120 }],
    duration: 620, easing: "easeInOutSine" });
}
const isWordMode = () => !!$("#btn-mode-word.active");

window.addEventListener("asl:status", (e) => {
  const d = e.detail || {};
  light("camera"); pulse(0, 900);
  if (d.lh || d.rh) { light("landmarks"); pulse(1, 700); }
  if (d.is_signing) { light("model"); document.body.classList.add("signing"); }
  else document.body.classList.remove("signing");
});
window.addEventListener("asl:live", (e) => {
  const words = (e.detail && e.detail.words) || [];
  light("model"); pulse(2, 600);
  if (words.length) { light("words", 2000); renderChips(words, [], true); }
});
window.addEventListener("asl:translating", () => {
  light("words", 2200); pulse(2, 0);
  if (!isWordMode()) { light("qwen", 2600); pulse(3, 0); }
});
window.addEventListener("asl:translation", (e) => {
  const d = e.detail || {};
  if (d.mode !== "word") { light("qwen", 1800); }
  light("english", 3200); pulse(4, 0);
  document.body.classList.remove("signing");
  revealSentence(); flashBanner();
  renderChips(d.glosses || [], (d.alternatives || []).filter((a) => !(d.glosses || []).some((g) => g.gloss === a.gloss)), false);
  countTo($("#val-sentences")); countTo($("#val-latency"), " ms");
});
window.addEventListener("asl:camera", (e) => document.body.classList.toggle("camera-on", !!(e.detail && e.detail.on)));
window.addEventListener("asl:cleared", () => { const c = $("#sign-chips"); if (c) c.innerHTML = ""; if (underline) { underline.remove(); underline = null; } });

// ---------------------------------------------------------------- result animations
let lastChipSig = "";
function renderChips(main, alts, live) {
  const box = $("#sign-chips"); if (!box) return;
  const sig = (live ? "L" : "F") + main.map((w) => w.gloss).join("|") + "/" + alts.map((w) => w.gloss).join("|");
  if (sig === lastChipSig) return; lastChipSig = sig;
  box.innerHTML = "";
  const mk = (w, alt) => {
    const c = document.createElement("span"); c.className = "chip" + (alt ? " alt" : "");
    const pct = Math.round((w.conf || 0) * 100);
    c.innerHTML = `${String(w.gloss).replace(/_/g, " ").toUpperCase()} <span class="pct">${pct}%</span><span class="bar"></span>`;
    c.querySelector(".bar").style.width = "100%"; c.querySelector(".bar").style.transform = `scaleX(${Math.max(0.03, Math.min(1, w.conf || 0))})`;
    box.appendChild(c); return c;
  };
  const chips = [...main.map((w) => mk(w, false)), ...alts.map((w) => mk(w, true))];
  if (!ANIM || !chips.length) return;
  A({ targets: chips, opacity: [0, 1], scale: [0.6, 1], translateY: [8, 0], rotate: () => [A.random(-8, 8), A.random(-2, 2)],
      delay: A.stagger(70), duration: 520, easing: "easeOutBack" });
  A({ targets: chips.map((c) => c.querySelector(".bar")), scaleX: (el) => [0, parseFloat(el.style.transform.match(/scaleX\(([^)]+)\)/)[1])],
    delay: A.stagger(70, { start: 150 }), duration: 700, easing: "easeOutCubic" });
}

let underline = null;
function revealSentence() {
  const el = $("#banner-text");
  if (underline) { underline.remove(); underline = null; }
  if (!el || el.classList.contains("empty")) return;
  const words = el.textContent.trim().split(/(\s+)/);
  el.innerHTML = "";
  const sent = document.createElement("span"); sent.className = "sent"; el.appendChild(sent);   // underline hugs the text
  const spans = words.map((w) => { const s = document.createElement("span"); s.className = "w"; s.textContent = w; sent.appendChild(s); return s; });
  const mark = () => { if (RN && !REDUCED) { underline = RN.annotate(sent, { type: "underline", color: "#d9442b", strokeWidth: 2.5, padding: 2, animationDuration: 700, multiline: true }); underline.show(); } };
  if (!ANIM) { mark(); return; }
  A({ targets: spans, opacity: [0, 1], translateY: [16, 0], rotate: [-4, 0], delay: A.stagger(55), duration: 600, easing: "easeOutCubic",
      complete: mark });
}

function flashBanner() {
  const b = $(".live-banner-container"); if (!b || !ANIM) return;
  A({ targets: b, translateX: [-3, 0], translateY: [-3, 0], boxShadow: ["6px 6px 0 #1f1b16", "0px 0px 0 #1f1b16"], duration: 500, easing: "easeOutQuad" });
}

const prevNum = new WeakMap();
function countTo(el, suffix = "") {
  if (!el) return;
  const target = parseFloat(el.textContent); if (isNaN(target)) return;
  const from = prevNum.get(el) ?? 0; prevNum.set(el, target);
  if (!ANIM) return;
  const o = { v: from };
  A({ targets: o, v: target, round: 1, duration: 700, easing: "easeOutExpo", update: () => { el.textContent = `${o.v}${suffix}`; } });
}

// transcript entries slide in
const tl = $("#transcript-list");
if (tl && ANIM) new MutationObserver((muts) => {
  muts.forEach((m) => m.addedNodes.forEach((n) => { if (n.nodeType === 1) A({ targets: n, opacity: [0, 1], translateX: [-18, 0], duration: 500, easing: "easeOutCubic" }); }));
}).observe(tl, { childList: true });

// ---------------------------------------------------------------- vocabulary chips + search
function vocab() {
  const raw = $("#vocab-list"), box = $("#vocab-chips"), count = $("#vocab-count"), q = $("#vocab-search");
  if (!raw || !box) return;
  const build = () => {
    const m = raw.textContent.match(/^(\d+) supported signs:\s*(.*)$/s); if (!m) return;
    if (count) count.textContent = `${m[1]} supported signs · tap to browse`;
    box.innerHTML = "";
    m[2].split(",").map((w) => w.trim()).filter(Boolean).forEach((w) => {
      const s = document.createElement("span"); s.textContent = w.replace(/_/g, " "); s.dataset.w = w.toLowerCase(); box.appendChild(s);
    });
  };
  new MutationObserver(build).observe(raw, { childList: true, characterData: true, subtree: true });
  build();
  if (q) q.addEventListener("input", () => {
    const t = q.value.trim().toLowerCase().replace(/\s+/g, "_");
    $$("span", box).forEach((s) => { const hit = t && s.dataset.w.includes(t); s.classList.toggle("hit", !!hit); s.style.display = !t || hit ? "" : "none"; });
  });
}

// ---------------------------------------------------------------- mode switch: small bounce on change
$$(".mode-btn").forEach((b) => b.addEventListener("click", () => {
  if (ANIM) A({ targets: ".segmented", scale: [0.96, 1], duration: 380, easing: "easeOutBack" });
}));

entrance();
handLogo();
if (RN && !REDUCED) setTimeout(() => { const t = $(".brand-title em"); if (t) RN.annotate(t, { type: "circle", color: "#d9442b", padding: [0, 4], strokeWidth: 1.8, animationDuration: 900 }).show(); }, 1400);
vocab();
