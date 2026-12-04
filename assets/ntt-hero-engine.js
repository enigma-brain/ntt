// Built from src/hero-engine.js. Edited in place on 2026-11-23 (closing line, token caption, start of playback).
/* NTT hero animation: "spikes become tokens, and tokens become spikes again".
 *
 * Framework-free canvas engine. The whole scene is a pure function of time: render() reads only the
 * current time `t`, the layout `L` (recomputed per container size) and the palette `P` (re-read per
 * theme), so scrubbing is exact and frame-rate independent.
 *
 *   createHeroAnimation(container, options) ->
 *     { play(), pause(), toggle(), seek(t01), destroy(), onUpdate(cb), duration, chapters, still, stats, playing }
 *
 * The scene is a schematic built from synthetic spikes (seeded RNG, identical on every load), but it is
 * mechanically honest: every token is computed from the spikes of its window (spike count, a coarse
 * code for the mean spike time, a coarse code for the spread) and the reconstruction is generated from
 * the tokens alone. Every number drawn on stage is measured from that scene.
 * The closing line is general: it does not describe what this toy tokenizer keeps or loses.
 */

const N = 12; //            neurons (rows)
const T_MS = 1200; //       duration in 1 ms bins
const WIN = 100; //         window length (ms)
const NW = T_MS / WIN; //   windows per neuron
const NCELL = N * NW; //    tokens
const CMAX = 6; //          count levels 0..6
const PL = 8; //            levels of the mean-time code
const SL = 4; //            levels of the spread code
const TOL = 5; //           matching tolerance (ms)
const SEED = 2024;

export const HERO_DURATION = 22.5;
const D = HERO_DURATION;

/* Timeline (seconds). One place to tune pacing. */
const K = {
  sweep: [0.4, 2.2],
  rules: 2.45,
  pick: [3.35, 4.0],
  move: [4.25, 5.35],
  encDraw: [5.1, 5.9],
  demo: 5.85, demoDur: 1.5, demoTokFly: [7.5, 8.15],
  wave: 8.0, waveSpan: 1.0, stag: 0.02, fly: 0.55, tokDelay: 0.42, tokFly: 0.5,
  tokLabel: [8.9, 9.5],
  pulse: 9.9, pulseSpan: 1.0, pulseDur: 0.38,
  pan: [11.5, 12.6],
  decDraw: [11.9, 12.7],
  dlead: 12.55, dleadDur: 1.9,
  dwave: 13.15, dwaveSpan: 1.4, dIn: 0.45, dFade: 0.22, dStag: 0.02, dFly: 0.8,
  dim: [15.9, 16.6], cam: [15.9, 17.1], wake: [15.9, 16.4],
  slide: 16.4, slideStag: 0.008, slideDur: 1.25,
  scan: [17.85, 19.1],
  concl: [19.05, 19.75],
  outro: [21.6, 22.4],
  still: 20.9,
};
const CH = [
  { id: "spikes", label: "Spikes", time: 0, poster: 2.4 },
  { id: "windows", label: "Windows", time: 2.45, poster: 4.2 },
  { id: "encode", label: "Encode", time: 4.25, poster: 9.0 },
  { id: "tokens", label: "Tokens", time: 9.7, poster: 11.4 },
  { id: "decode", label: "Decode", time: 11.5, poster: 15.85 },
  { id: "compare", label: "Compare", time: 15.9, poster: K.still },
];
export const HERO_CHAPTERS = CH.map((c) => ({ id: c.id, label: c.label, time: c.time, start: c.time / D, poster: c.poster / D }));

/* ------------------------------------------------------------------ maths */
const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
const lerp = (a, b, u) => a + (b - a) * u;
const ramp = (t, a, b) => (t <= a ? 0 : t >= b ? 1 : (t - a) / (b - a));
const ss = (u) => u * u * (3 - 2 * u); //                 smoothstep
const sq = (u) => u * u * u * (u * (6 * u - 15) + 10); // smootherstep, for large moves
const E = (t, a, b) => ss(ramp(t, a, b));
const E5 = (t, a, b) => sq(ramp(t, a, b));
// cubic Hermite time-warp on [0,1] with end slopes m0, m1: joins two legs of a path without a jump in speed
const herm = (x, m0, m1) => {
  const x2 = x * x, x3 = x2 * x;
  return (x3 - 2 * x2 + x) * m0 + (3 * x2 - 2 * x3) + (x3 - x2) * m1;
};

function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ------------------------------------------------------------------ the scene (layout independent) */
let SCENE = null;
function buildScene() {
  const rnd = mulberry32(SEED);
  // base rate (Hz), strength of the two shared population events, burst-onset rate for the bursty units
  const units = [
    { r: 22 }, { r: 7 }, { r: 13, ev: 1.6 }, { r: 3, b: 3.2 }, { r: 17 }, { r: 5, ev: 2.4 },
    { r: 26, ev: 0.7 }, { r: 9 }, { r: 2, b: 2.6 }, { r: 15, ev: 1.2 }, { r: 6 }, { r: 11, ev: 2.0 },
  ];
  const bump = (t, c, w) => Math.exp(-0.5 * ((t - c) / w) ** 2);
  const sp = [];
  for (let n = 0; n < N; n++) {
    const u = units[n];
    let last = -10;
    const ph = rnd() * 6.28;
    const times = [];
    for (let ms = 0; ms < T_MS; ms++) {
      const mod = 1 + 0.35 * Math.sin(ph + ms / 190) + (u.ev || 0) * (bump(ms, 430, 55) + 0.8 * bump(ms, 905, 70));
      let p = (u.r * mod) / 1000;
      if (ms - last < 3) p = 0;
      if (rnd() < p) { times.push(ms); last = ms; }
      if (u.b && rnd() < u.b / 1000 && ms - last >= 3) {
        const k = 3 + Math.floor(rnd() * 3);
        let tt = ms;
        for (let j = 0; j < k && tt < T_MS; j++) { times.push(tt); last = tt; tt += 4 + Math.floor(rnd() * 3); }
        ms = last;
      }
    }
    times.sort((a, b) => a - b);
    for (let i = 0; i < times.length; i++) if (i === 0 || times[i] !== times[i - 1]) sp.push({ n, ms: times[i] });
  }
  const cells = [];
  for (let n = 0; n < N; n++) for (let w = 0; w < NW; w++) cells.push({ n, w, sp: [], rec: [], count: 0, level: 0, tEnc: 0, tDec: 0, tPulse: 0 });
  sp.forEach((s, i) => {
    s.w = Math.floor(s.ms / WIN);
    s.cell = s.n * NW + s.w;
    s.k = cells[s.cell].sp.length;
    s.fx = (s.ms + 0.5) / T_MS;
    s.m = -1;
    cells[s.cell].sp.push(i);
  });
  // tokenize: count, coarse mean time, coarse spread. Decode from those three codes alone.
  const rc = [];
  let countsExact = 0;
  for (const c of cells) {
    const ts = c.sp.map((i) => sp[i].ms - c.w * WIN);
    c.count = ts.length;
    c.level = Math.min(c.count, CMAX);
    if (c.level > 0) {
      const mean = ts.reduce((a, b) => a + b, 0) / ts.length;
      const pos = Math.min(PL - 1, Math.floor(mean / (WIN / PL)));
      const span = ts[ts.length - 1] - ts[0];
      const spread = c.level > 1 ? Math.min(SL - 1, Math.floor(span / (WIN / SL))) : 0;
      const ch = (pos + 0.5) * (WIN / PL);
      const sh = c.level > 1 ? (spread + 0.5) * (WIN / SL) : 0;
      let lo = ch - sh / 2, hi = ch + sh / 2;
      if (lo < 1) { hi += 1 - lo; lo = 1; }
      if (hi > WIN - 1) { lo -= hi - (WIN - 1); hi = WIN - 1; }
      if (lo < 1) lo = 1;
      let prev = -1;
      for (let k = 0; k < c.level; k++) {
        let tt = Math.round(c.level > 1 ? lo + ((hi - lo) * k) / (c.level - 1) : ch);
        if (tt <= prev) tt = prev + 1;
        prev = tt;
        const ms = c.w * WIN + tt;
        c.rec.push(rc.length);
        rc.push({ n: c.n, w: c.w, cell: c.n * NW + c.w, k, ms, fx: (ms + 0.5) / T_MS, m: -1 });
      }
    }
    if (c.level === c.count) countsExact++;
  }
  // one-to-one matching within the tolerance, neuron by neuron (both lists are sorted in time)
  let matched = 0;
  for (let n = 0; n < N; n++) {
    const a = [], b = [];
    sp.forEach((s, i) => s.n === n && a.push(i));
    rc.forEach((s, i) => s.n === n && b.push(i));
    b.sort((x, y) => rc[x].ms - rc[y].ms);
    let i = 0, j = 0;
    while (i < a.length && j < b.length) {
      const d = sp[a[i]].ms - rc[b[j]].ms;
      if (Math.abs(d) <= TOL) { sp[a[i]].m = b[j]; rc[b[j]].m = a[i]; matched++; i++; j++; } else if (d < 0) i++; else j++;
    }
  }
  // the window that is picked out: top row, mid-left, about four spikes
  let c0 = 4, best = 99;
  for (let w = 3; w <= 6; w++) { const d = Math.abs(cells[w].count - 4); if (d < best) { best = d; c0 = w; } }
  // schedule
  for (let i = 0; i < NCELL; i++) {
    const c = cells[i];
    const order = (c.w * N + c.n) / (NCELL - 1);
    c.tEnc = i === c0 ? K.demo : K.wave + order * K.waveSpan;
    c.tDec = K.dwave + order * K.dwaveSpan;
    c.tPulse = K.pulse + ((c.w + c.n) / (NW + N - 2)) * K.pulseSpan;
  }
  const pulseTimes = cells.map((c) => c.tPulse).sort((a, b) => a - b);
  const matchedFx = sp.filter((s) => s.m >= 0).map((s) => s.fx).sort((a, b) => a - b);
  return {
    sp, rc, cells, c0, pulseTimes, matchedFx,
    stats: {
      neurons: N, durationMs: T_MS, windowMs: WIN, bins: N * T_MS, tokens: NCELL, spikes: sp.length,
      reconstructed: rc.length, matched, matchedPct: Math.round((100 * matched) / sp.length), toleranceMs: TOL,
      countsExact,
    },
  };
}
function getScene() {
  return SCENE || (SCENE = buildScene());
}
export function heroStats() {
  return getScene().stats;
}
const fmtInt = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");

/* ------------------------------------------------------------------ colour */
let probe = null;
function parseColor(value, fallback) {
  if (!probe) probe = document.createElement("canvas").getContext("2d");
  probe.fillStyle = "#000000";
  probe.fillStyle = fallback;
  if (value) probe.fillStyle = value;
  const v = probe.fillStyle;
  if (v[0] === "#") return [parseInt(v.slice(1, 3), 16), parseInt(v.slice(3, 5), 16), parseInt(v.slice(5, 7), 16)];
  const m = v.match(/[\d.]+/g) || [0, 0, 0];
  return [+m[0], +m[1], +m[2]];
}
const mixRgb = (a, b, u) => [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
const css = (c) => `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`;

/* ------------------------------------------------------------------ layout (per container width) */
// The wide composition was drawn on a 1200 x 510.6 stage whose top and bottom margins stay empty at every
// moment of the animation. The canvas leaves them out: it is CROP_TOP + CROP_BOTTOM design units shorter and
// everything is drawn CROP_TOP units higher (see render()). Keep ntt-hero.css (.hero-stage) on the same ratio.
const CROP_TOP = 24, CROP_BOTTOM = 22;
export const HERO_ASPECT = 1200 / (1200 / 2.35 - CROP_TOP - CROP_BOTTOM); // about 2.583
function makeLayout(W) {
  const vertical = W < 640;
  const s = vertical ? W / 400 : W / 1200;
  const H = vertical ? W * 1.25 : W / HERO_ASPECT;
  const R = (x, y, w, h) => ({ x: x * s, y: y * s, w: w * s, h: h * s });
  const px = (v, min) => Math.max(min, v * s);
  const sc = (arr) => arr.map((v) => v * s);
  let L;
  if (!vertical) {
    // stage coordinates before the camera: the trio raster / encoder / tokens is centred by panX until the
    // decoder enters, so the opening raster (a0) only has to squeeze towards its left edge.
    const cy = 243, panX = 226;
    L = {
      a0: R(270 - panX, 108, 660, 270), a: R(48, 108, 304, 270), b: R(848, 108, 304, 270),
      enc: { entry: sc([390, cy - 100, 390, cy + 100]), exit: sc([478, cy - 46, 478, cy + 46]) },
      dec: { entry: sc([722, cy - 46, 722, cy + 46]), exit: sc([810, cy - 100, 810, cy + 100]) },
      pitch: 17 * s, tok: 13.2 * s, gx: 506.5 * s, gy: (cy - 93.5) * s,
      encLab: { x: 434 * s, y: (cy + 100 + 27) * s, align: "center", base: "alphabetic" },
      decLab: { x: 766 * s, y: (cy + 100 + 27) * s, align: "center", base: "alphabetic" },
      tokLab: { x: 600 * s, y: (cy - 100 - 15) * s, align: "center", base: "alphabetic" },
      counter: { x: 600 * s, y: (cy + 100 + 26) * s, two: false },
      concl: { x: 600 * s, y0: 400 * s, y1: 438 * s, y2: 464 * s },
      panX: panX * s, panY: 0, camShift: -40 * s, labGap: 16 * s, axGap: 9 * s, axLabels: true, legend: "axis",
      fName: px(27, 17), fPart: px(21, 15), fUnit: px(11.5, 10), fCount: px(13, 10.5), fC1: px(31, 19), fC2: px(12.5, 10.5), fDemo: px(19, 14),
      demoScale: 2, lift: 3 * s,
    };
  } else {
    const panY = 93;
    L = {
      a0: R(24, 134 - panY, 352, 210), a: R(24, 44, 352, 78), b: R(24, 361, 352, 78),
      enc: { entry: sc([114, 134, 286, 134]), exit: sc([160, 170, 240, 170]) },
      dec: { entry: sc([160, 290, 240, 290]), exit: sc([114, 326, 286, 326]) },
      pitch: 8.5 * s, tok: 6.5 * s, gx: 153.25 * s, gy: 183.25 * s,
      encLab: { x: 298 * s, y: 152 * s, align: "left", base: "middle" },
      decLab: { x: 298 * s, y: 308 * s, align: "left", base: "middle" },
      tokLab: { x: 138 * s, y: 230 * s, align: "right", base: "middle" },
      counter: { x: 264 * s, y: 225 * s, y2: 241 * s, two: true },
      concl: { x: 200 * s, y0: 0, y1: 468 * s, y2: 486 * s },
      panX: 0, panY: panY * s, camShift: 0, labGap: 9 * s, axGap: 5 * s, axLabels: false, legend: "label",
      fName: px(19, 16), fPart: px(16, 14), fUnit: px(10.5, 9.5), fCount: px(11, 10), fC1: px(18.5, 16), fC2: px(10.5, 9.5), fDemo: px(15, 13),
      demoScale: 2.4, lift: 2.5 * s,
    };
  }
  L.W = W; L.H = H; L.s = s; L.vertical = vertical;
  L.cropTop = vertical ? 0 : CROP_TOP * s;
  L.lw = Math.min(1.7, Math.max(1.1, 1.35 * (vertical ? 1 : s)));
  L.lw2 = L.lw * 1.3;
  L.hair = 1;
  L.trapR = Math.max(3, 5 * s);
  return L;
}

/* ------------------------------------------------------------------ engine */
export function createHeroAnimation(container, options = {}) {
  // holdAtStill: playback stops on the complete overview (K.still) instead of fading out and looping.
  const opt = Object.assign({ autoplay: true, loop: true, holdAtStill: true }, options);
  const scene = getScene();
  const { sp, rc, cells, c0 } = scene;
  const ST = scene.stats;
  const cell0 = cells[c0];

  const canvas = document.createElement("canvas");
  canvas.className = "hero-canvas";
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText = "display:block;width:100%;height:auto;";
  container.appendChild(canvas);
  const c = canvas.getContext("2d");

  let W = 0, H = 0, dpr = 1, L = null, P = null;
  /* autoplay with holdAtStill starts from the beginning and stops on the overview; otherwise the overview is the poster */
  let t = opt.start != null ? clamp01(opt.start) * D : opt.autoplay && opt.holdAtStill ? 0 : K.still;
  let want = !!opt.autoplay, visible = false, ready = false, destroyed = false, raf = 0, last = 0;
  const subs = new Set();
  const state = { t01: t / D, time: t, playing: want, chapter: 0, duration: D };

  /* ---- palette */
  const C = new Array(13); // 0 data blue (recorded spikes), 1..6 data->royal, 7..12 data->highlight
  const TOK = new Array(CMAX + 1);
  let fDisplay = "serif", fBody = "sans-serif";
  const fonts = {};
  function readTheme() {
    const cs = getComputedStyle(container);
    const v = (name, fb) => parseColor(cs.getPropertyValue(name).trim(), fb);
    const bg = v("--bg", "#ffffff"), ink = v("--ink", "#0c1230"), royal = v("--royal", "#3e9a85");
    const data = v("--data", "#2b4872"), royalDeep = v("--royal-deep", "#1f5e50"), gold = v("--gold", "#a45631");
    P = {
      bg: css(bg), ink: css(ink), ink2: css(v("--ink-2", "#39415f")), muted: css(v("--ink-muted", "#6a7190")),
      grid: css(v("--grid", "#e7e9f2")), line: css(v("--line", "#d0d4e3")), rule: css(mixRgb(v("--grid", "#e7e9f2"), v("--line", "#d0d4e3"), 0.45)), royal: css(royal), deep: css(royalDeep), data: css(data), gold: css(gold),
    };
    C[0] = P.data;
    for (let i = 1; i <= 6; i++) { C[i] = css(mixRgb(data, royal, i / 6)); C[6 + i] = css(mixRgb(data, gold, i / 6)); }
    // token ramp by count: light green tint -> green -> deep teal
    const stops = [0, 0.24, 0.44, 0.64, 0.83, 1];
    for (let l = 1; l <= CMAX; l++) TOK[l] = l < CMAX ? css(mixRgb(bg, royal, stops[l])) : css(mixRgb(royal, royalDeep, 0.72));
    fDisplay = cs.getPropertyValue("--font-display").trim() || '"Inter", system-ui, sans-serif';
    fBody = cs.getPropertyValue("--font-body").trim() || '"Lora", Georgia, serif';
    setFonts();
  }
  function setFonts() {
    if (!L) return;
    const r = (v) => Math.round(v * 10) / 10;
    fonts.name = `italic 500 ${r(L.fName)}px ${fDisplay}`;
    fonts.part = `italic 500 ${r(L.fPart)}px ${fDisplay}`;
    fonts.demo = `italic 500 ${r(L.fDemo)}px ${fDisplay}`;
    fonts.c1 = `italic 500 ${r(L.fC1)}px ${fDisplay}`;
    fonts.unit = `450 ${r(L.fUnit)}px ${fBody}`;
    fonts.count = `450 ${r(L.fCount)}px ${fBody}`;
    fonts.countB = `600 ${r(L.fCount)}px ${fBody}`;
    fonts.c2 = `450 ${r(L.fC2)}px ${fBody}`;
    fonts.c2B = `600 ${r(L.fC2)}px ${fBody}`;
    // at small scales the counter no longer fits between "encoder" and "decoder": set it one line lower
    L.counterDrop = 0;
    if (!L.counter.two) {
      c.font = fonts.part;
      const side = (c.measureText("encoder").width + c.measureText("decoder").width) / 2;
      c.font = fonts.countB;
      const cw = c.measureText(`${fmtInt(ST.bins)} bins   \u2192   ${NCELL} tokens`).width;
      if (cw + side + 28 > L.decLab.x - L.encLab.x) L.counterDrop = L.fCount * 1.9;
    }
  }

  /* ---- size */
  function resize() {
    const w = Math.round(container.clientWidth);
    if (!w) return;
    const d = Math.min(2, window.devicePixelRatio || 1);
    if (w === W && d === dpr && L) return;
    W = w; dpr = d;
    L = makeLayout(W);
    H = L.H;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    setFonts();
    render();
  }

  /* ---- drawing primitives (no allocations) */
  let bk = -1;
  function tick(x, y, h, ci, a, wide) {
    const aq = (a * 64 + 0.5) | 0;
    if (aq <= 0 || h <= 0.05) return;
    const key = (ci << 8) | (aq << 1) | wide;
    if (key !== bk) {
      if (bk >= 0) c.stroke();
      c.beginPath();
      c.strokeStyle = C[ci];
      c.globalAlpha = aq > 64 ? 1 : aq / 64;
      c.lineWidth = wide ? L.lw2 : L.lw;
      bk = key;
    }
    const hh = h * 0.5;
    c.moveTo(x, y - hh);
    c.lineTo(x, y + hh);
  }
  function flush() {
    if (bk >= 0) { c.stroke(); bk = -1; }
    c.globalAlpha = 1;
  }
  function rr(x, y, w, h, r) {
    c.beginPath();
    if (c.roundRect) c.roundRect(x, y, w, h, r);
    else { c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r); c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath(); }
  }
  function drawTok(x, y, sz, lvl, a) {
    if (a <= 0.004) return;
    const h = sz / 2, r = sz * 0.24;
    c.globalAlpha = a;
    if (lvl === 0) {
      rr(x - h + 0.5, y - h + 0.5, sz - 1, sz - 1, r);
      c.fillStyle = P.bg; c.fill();
      c.strokeStyle = P.line; c.lineWidth = 1; c.stroke();
    } else {
      rr(x - h, y - h, sz, sz, r);
      c.fillStyle = TOK[lvl]; c.fill();
    }
  }
  // a window as an object: a soft royal bracket holding its spikes. tokA cross-fades it into a token.
  function chip(cx, cy, w, h, r, inner, list, arr, base, tickH, tickA, strokeA, tokA, level, a) {
    if (a <= 0.004) return;
    rr(cx - w / 2, cy - h / 2, w, h, r);
    c.globalAlpha = a > 1 ? 1 : a;
    c.fillStyle = P.bg;
    c.fill();
    if (tokA < 1) { c.globalAlpha = 0.07 * (1 - tokA) * a; c.fillStyle = P.royal; c.fill(); }
    if (tokA > 0 && level > 0) { c.globalAlpha = tokA * a; c.fillStyle = TOK[level]; c.fill(); }
    if (strokeA > 0.004) { c.globalAlpha = strokeA * a; c.strokeStyle = P.royal; c.lineWidth = 1.25; c.stroke(); }
    if (tickA > 0.004) {
      for (let k = 0; k < list.length; k++) tick(cx + ((arr[list[k]].ms - base + 0.5) / WIN - 0.5) * w * inner, cy, tickH, 6, tickA * a, 1);
      flush();
    }
    c.globalAlpha = 1;
  }
  function text(str, x, y, font, color, a, align, base) {
    if (a <= 0.004) return;
    c.globalAlpha = a > 1 ? 1 : a;
    c.font = font;
    c.fillStyle = color;
    c.textAlign = align || "left";
    c.textBaseline = base || "alphabetic";
    c.fillText(str, x, y);
  }
  // a run of text parts with fixed-width slots, so changing digits never move their neighbours
  const runW = [0, 0, 0, 0, 0, 0, 0, 0];
  function run(parts, x, y, anchor, a) {
    // anchor: 0 left, 0.5 centre, 1 right; or { split: i } to put the start of part i at x
    if (a <= 0.004) return;
    let total = 0, before = 0;
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      c.font = p.f;
      runW[i] = c.measureText(p.slot || p.t).width;
      if (typeof anchor === "object" && i < anchor.split) before += runW[i];
      total += runW[i];
    }
    let cx = typeof anchor === "object" ? x - before - (anchor.mid ? runW[anchor.split] / 2 : 0) : x - total * anchor;
    c.textBaseline = "alphabetic";
    for (let i = 0; i < parts.length; i++) {
      const p = parts[i];
      const pa = a * (p.a == null ? 1 : p.a);
      if (pa > 0.004) {
        c.globalAlpha = pa > 1 ? 1 : pa;
        c.font = p.f;
        c.fillStyle = p.c;
        if (p.slot) { c.textAlign = "right"; c.fillText(p.t, cx + runW[i], y); } else { c.textAlign = "left"; c.fillText(p.t, cx, y); }
      }
      cx += runW[i];
    }
    return total;
  }
  let _x = 0, _y = 0;
  function edge(e, q) {
    const u = 0.1 + 0.8 * q;
    _x = e[0] + (e[2] - e[0]) * u;
    _y = e[1] + (e[3] - e[1]) * u;
  }
  // cubic Bezier whose end tangents follow the direction of flow (x on desktop, y on phone)
  function flowBez(x0, y0, x3, y3, u) {
    const m = 1 - u, a = m * m * m, b = 3 * m * m * u, cc = 3 * m * u * u, d = u * u * u;
    if (L.vertical) {
      const k = (y3 - y0) * 0.5;
      _x = a * x0 + b * x0 + cc * x3 + d * x3;
      _y = a * y0 + b * (y0 + k) + cc * (y3 - k) + d * y3;
    } else {
      const k = (x3 - x0) * 0.5;
      _x = a * x0 + b * (x0 + k) + cc * (x3 - k) + d * x3;
      _y = a * y0 + b * y0 + cc * y3 + d * y3;
    }
  }
  function drawTrap(tr, p, a) {
    if (p <= 0 || a <= 0.004) return;
    const e = tr.entry, x = tr.exit, r = L.trapR;
    const mx = (e[0] + e[2]) / 2, my = (e[1] + e[3]) / 2;
    c.beginPath();
    c.moveTo(mx, my);
    c.arcTo(e[0], e[1], x[0], x[1], r);
    c.arcTo(x[0], x[1], x[2], x[3], r);
    c.arcTo(x[2], x[3], e[2], e[3], r);
    c.arcTo(e[2], e[3], e[0], e[1], r);
    c.closePath();
    c.globalAlpha = a * 0.05 * clamp01((p - 0.6) / 0.4);
    c.fillStyle = P.deep;
    c.fill();
    c.globalAlpha = a;
    c.strokeStyle = P.deep;
    c.lineWidth = Math.max(1.25, 1.5 * Math.min(1, L.s + 0.2));
    if (p < 1) {
      const per = Math.hypot(e[2] - e[0], e[3] - e[1]) + Math.hypot(x[2] - x[0], x[3] - x[1]) + Math.hypot(x[0] - e[0], x[1] - e[1]) + Math.hypot(x[2] - e[2], x[3] - e[3]);
      c.setLineDash([per * p, per * 1.2]);
      c.stroke();
      c.setLineDash([]);
    } else c.stroke();
  }
  function hair(x0, y0, x1, y1, color, a) {
    if (a <= 0.004) return;
    c.globalAlpha = a;
    c.strokeStyle = color;
    c.lineWidth = L.hair;
    c.beginPath();
    c.moveTo(x0, y0);
    c.lineTo(x1, y1);
    c.stroke();
  }
  function axis(r, p, a, labelA) {
    if (p <= 0 || a <= 0.004) return;
    const y = Math.round(r.y + r.h + L.axGap) + 0.5;
    c.globalAlpha = a;
    c.strokeStyle = P.line;
    c.lineWidth = L.hair;
    c.beginPath();
    c.moveTo(r.x, y);
    c.lineTo(r.x + r.w * p, y);
    for (let i = 0; i <= 6; i++) {
      if (i / 6 > p) break;
      const x = Math.round(r.x + (r.w * i) / 6) + 0.5;
      c.moveTo(x, y);
      c.lineTo(x, y + 3.5);
    }
    c.stroke();
    if (L.axLabels && labelA > 0) {
      text("0", r.x, y + 5 + L.fUnit, fonts.unit, P.muted, a * labelA, "left");
      text("1.2 s", r.x + r.w, y + 5 + L.fUnit, fonts.unit, P.muted, a * labelA, "right");
    }
  }
  const scanT = (fx) => K.scan[0] + fx * (K.scan[1] - K.scan[0]);

  /* persistent text parts (mutated, never reallocated) */
  const pc = [{ t: "", f: "", c: "" }, { t: " bins", f: "", c: "" }, { t: "   →   ", f: "", c: "" }, { t: "", f: "", c: "", slot: "" }, { t: " tokens", f: "", c: "" }];
  const pcA = [pc[0], pc[1]], pcB = [{ t: "→  ", f: "", c: "" }, pc[3], pc[4]];
  const rA = { x: 0, y: 0, w: 0, h: 0 };
  const MID2 = { split: 2, mid: true };
  const S_UNIT1 = `${N} neurons \u00b7 1 ms bins`, S_UNIT2 = `${N} neurons \u00b7 ${WIN} ms windows`;
  const S_TOKCAP = `for one ${WIN} ms window`, S_BINS = fmtInt(ST.bins);
  const S_CONCL = "NTT evaluates both the reconstruction and the tokens";

  /* ---- the scene at time t */
  function render() {
    if (!L || !P || !ready) return; // nothing is painted before the fonts are in
    const tt = t;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.globalAlpha = 1;
    c.fillStyle = P.bg;
    c.fillRect(0, 0, W, H);
    c.translate(0, -L.cropTop);
    const gA = 1 - E(tt, K.outro[0], K.outro[1]);
    if (gA <= 0.004) return;
    c.lineCap = "round";
    c.lineJoin = "round";
    const V = L.vertical;
    // camera: the stage is panned so that what is on stage is centred, then lifted for the closing line
    const panU = 1 - E5(tt, K.pan[0], K.pan[1]);
    const camX = Math.round(L.panX * panU * dpr) / dpr;
    const camY = Math.round((L.panY * panU + L.camShift * E5(tt, K.cam[0], K.cam[1])) * dpr) / dpr;
    c.save();
    c.translate(camX, camY);

    // geometry of the original raster: centred while it is the only thing on stage, then in its slot
    const mv = E5(tt, K.move[0], K.move[1]);
    const Ax = (rA.x = lerp(L.a0.x, L.a.x, mv)), Ay = (rA.y = lerp(L.a0.y, L.a.y, mv));
    const Aw = (rA.w = lerp(L.a0.w, L.a.w, mv)), Ah = (rA.h = lerp(L.a0.h, L.a.h, mv));
    const rowH = Ah / N, th = rowH * 0.62;
    const B = L.b, rowB = B.h / N, thB = rowB * 0.62;
    const slideEnd = K.slide + K.slideDur;
    const pipeA = (1 - 0.28 * E(tt, K.dim[0], K.dim[1]) - 0.42 * E(tt, K.slide - 0.35, K.slide + 0.2) * (1 - E(tt, slideEnd - 0.35, slideEnd + 0.35))) * gA;
    const pickU = E(tt, K.pick[0], K.pick[1]);
    const labY = Ay - L.labGap;

    /* 1. original raster: axis, window rules, labels */
    const sweepU = ramp(tt, K.sweep[0], K.sweep[1]);
    axis(rA, E(tt, 0.1, 0.9), gA, E(tt, K.sweep[1] + 0.2, K.sweep[1] + 0.6));
    if (tt > K.rules) {
      c.globalAlpha = gA;
      c.strokeStyle = P.rule;
      c.lineWidth = L.hair;
      c.beginPath();
      for (let w = 0; w <= NW; w++) {
        const p = E(tt, K.rules + w * 0.035, K.rules + w * 0.035 + 0.42);
        if (p <= 0) break;
        const x = Math.round(Ax + (Aw * w) / NW) + 0.5;
        c.moveTo(x, Ay - 3);
        c.lineTo(x, Ay - 3 + (Ah + 6) * p);
      }
      c.stroke();
    }
    text("spikes", Ax, labY, fonts.name, P.ink, E(tt, 0.15, 0.8) * gA, "left");
    {
      // quiet unit, right-aligned on the label's baseline; it makes way for the "one window" label
      const x12 = E(tt, K.rules + 0.25, K.rules + 0.8);
      const u1 = E(tt, 0.6, 1.2) * (1 - x12) * gA, u2 = x12 * (1 - E(tt, K.move[0], K.move[0] + 0.5) + E(tt, K.wave - 0.3, K.wave + 0.2)) * gA;
      if (u1 > 0.004 || u2 > 0.004) {
        c.font = fonts.name;
        const lw = c.measureText("spikes").width;
        c.font = fonts.unit;
        if (lw + c.measureText(S_UNIT2).width + 14 < Aw) {
          text(S_UNIT1, Ax + Aw, labY, fonts.unit, P.muted, u1, "right");
          text(S_UNIT2, Ax + Aw, labY, fonts.unit, P.muted, u2, "right");
        }
      }
    }
    // the time cursor that writes the raster
    const curA = E(tt, K.sweep[0] - 0.3, K.sweep[0]) * (1 - E(tt, K.sweep[1], K.sweep[1] + 0.25)) * gA;
    if (curA > 0.004) {
      const x = Ax + Aw * sweepU;
      hair(x, Ay - 6, x, Ay + Ah + L.axGap, P.royal, 0.85 * curA);
      if (L.axLabels) text(((sweepU * T_MS) / 1000).toFixed(2) + " s", x, Math.round(Ay + Ah + L.axGap) + 5.5 + L.fUnit, fonts.unit, P.ink2, curA, "center");
    }

    /* 2. original spikes, at rest in the raster */
    {
      const sweepLen = K.sweep[1] - K.sweep[0];
      const others = 1 - 0.5 * (pickU - E(tt, K.wave - 0.5, K.wave - 0.1));
      const afterWave = tt > K.wave + K.waveSpan + 1.2, wakeU = E(tt, K.wake[0], K.wake[1]);
      for (let i = 0; i < sp.length; i++) {
        const s = sp[i];
        const tr = K.sweep[0] + s.fx * sweepLen;
        if (tt < tr) continue;
        let h = th, ci = 0, a;
        if (tt < tr + 0.5) {
          h = th * E(tt, tr, tr + 0.14);
          ci = Math.round((1 - ramp(tt, tr + 0.06, tr + 0.5)) * 6);
        }
        if (afterWave) a = 0.4 + 0.6 * wakeU;
        else if (s.cell === c0) a = 1 - 0.6 * pickU;
        else {
          const td = cells[s.cell].tEnc + s.k * K.stag;
          a = others * (1 - 0.6 * E(tt, td, td + 0.4));
        }
        tick(Ax + s.fx * Aw, Ay + (s.n + 0.5) * rowH, h, ci, a * gA, 0);
      }
      flush();
    }

    /* 4. encoder */
    drawTrap(L.enc, E(tt, K.encDraw[0], K.encDraw[1]), pipeA);
    text("encoder", L.encLab.x, L.encLab.y, fonts.part, P.ink, E(tt, K.encDraw[1] - 0.35, K.encDraw[1] + 0.25) * pipeA, L.encLab.align, L.encLab.base);

    /* 5. the picked window: it lifts, travels to the encoder and is squeezed into one token */
    const exitT = K.demo + K.demoDur;
    const pad = Math.max(2, 3 * L.s);
    if (tt >= K.pick[0] && tt < exitT) {
      const cw = Aw / NW, w0 = cw + 2 * pad, h0 = rowH + 2 * pad;
      const sx = Ax + (cell0.w + 0.5) * cw, sy = Ay + (cell0.n + 0.5) * rowH - L.lift * pickU;
      const v = E5(tt, K.demo, exitT);
      let cx = sx, cy = sy, w = w0, h = h0, r = 4, tokA = 0, tickA = 1;
      if (v > 0) {
        edge(L.enc.entry, 0.5);
        const Mx = _x, My = _y;
        edge(L.enc.exit, 0.5);
        const Xx = _x, Xy = _y;
        if (v < 0.6) {
          const w1 = v / 0.6, sc = 1 + 0.45 * ss(w1);
          flowBez(sx, sy, Mx, My, w1);
          cx = _x; cy = _y; w = w0 * sc; h = h0 * sc;
        } else {
          const len2 = Math.hypot(Xx - Mx, Xy - My), d1 = V ? My - sy : Mx - sx;
          const w2 = herm((v - 0.6) / 0.4, Math.min(3.6, (1.5 * d1 * 0.4) / (0.6 * len2)), 0.8);
          const T2 = L.tok * L.demoScale, m = ss(w2);
          cx = lerp(Mx, Xx, w2); cy = lerp(My, Xy, w2);
          w = lerp(w0 * 1.45, T2, m); h = lerp(h0 * 1.45, T2, m); r = lerp(4, T2 * 0.24, m);
          tokA = ss(clamp01((w2 - 0.3) / 0.7)); tickA = 1 - clamp01(w2 / 0.65);
        }
      }
      chip(cx, cy, w, h, r, cw / w0, cell0.sp, sp, cell0.w * WIN, th * (1 + 0.15 * pickU) * (h / h0), tickA, 1 - tokA, tokA, cell0.level, pickU * gA);
      const la = E(tt, K.pick[0] + 0.2, K.pick[1] + 0.2) * (1 - E(tt, K.demo + 0.05, K.demo + 0.4)) * gA;
      text("one window", cx, cy - h / 2 - 7 * Math.max(0.8, L.s), fonts.demo, P.royal, la, "center");
    }
    /* then every other window, as a wave: spikes stream into the encoder */
    if (tt >= K.wave && tt < K.wave + K.waveSpan + 1.2) {
      const SPLIT = 0.7;
      for (let ci = 0; ci < NCELL; ci++) {
        const cell = cells[ci];
        if (!cell.count || ci === c0) continue;
        const t0 = cell.tEnc;
        if (tt < t0 || tt > t0 + cell.count * K.stag + K.fly) continue;
        edge(L.enc.exit, V ? (cell.w + 0.5) / NW : (cell.n + 0.5) / N);
        const Xx = _x, Xy = _y;
        for (let k = 0; k < cell.count; k++) {
          const s = sp[cell.sp[k]];
          const ts = t0 + k * K.stag;
          const u = ramp(tt, ts, ts + K.fly);
          if (u <= 0 || u >= 1) continue;
          const v = ss(u);
          edge(L.enc.entry, V ? s.fx : (s.n + 0.5) / N);
          if (v < SPLIT) {
            const w1 = v / SPLIT;
            flowBez(Ax + s.fx * Aw, Ay + (s.n + 0.5) * rowH, _x, _y, w1);
            tick(_x, _y, th, Math.round(w1 * 6), gA, 0);
          } else {
            const w2 = (v - SPLIT) / (1 - SPLIT);
            tick(lerp(_x, Xx, w2), lerp(_y, Xy, w2), th * lerp(1, 0.3, w2), 6, (1 - clamp01((w2 - 0.5) / 0.5)) * gA, 0);
          }
        }
      }
      flush();
    }

    /* 6. tokens: emerging from the encoder, flying to the grid, at rest, pulsing */
    if (tt >= exitT) {
      const allLanded = tt > K.wave + K.waveSpan + 1.2;
      const pulsing = tt >= K.pulse && tt < K.pulse + K.pulseSpan + K.pulseDur;
      for (let ci = 0; ci < NCELL; ci++) {
        const cell = cells[ci];
        const Gx = L.gx + cell.w * L.pitch, Gy = L.gy + cell.n * L.pitch;
        let x = Gx, y = Gy, scale = 1, a = 1, ring = 0;
        if (!allLanded) {
          if (ci === c0) {
            edge(L.enc.exit, 0.5);
            const f = E5(tt, K.demoTokFly[0], K.demoTokFly[1]);
            flowBez(_x, _y, Gx, Gy, f);
            x = _x; y = _y;
            scale = lerp(L.demoScale, 1, f);
          } else {
            const ta = cell.tEnc + K.tokDelay + (cell.count > 1 ? (cell.count - 1) * K.stag : 0);
            if (tt <= ta) continue;
            const g = E(tt, ta, ta + 0.2), f = E(tt, ta, ta + K.tokFly);
            edge(L.enc.exit, V ? (cell.w + 0.5) / NW : (cell.n + 0.5) / N);
            flowBez(_x, _y, Gx, Gy, f);
            x = _x; y = _y; a = g;
            scale = (0.5 + 0.5 * g) * lerp(0.55, 1, f);
          }
        } else if (pulsing) {
          const pu = ramp(tt, cell.tPulse, cell.tPulse + K.pulseDur);
          if (pu > 0 && pu < 1) { const sn = Math.sin(Math.PI * pu); ring = sn * sn; scale = 1 + 0.3 * ring; }
        }
        drawTok(x, y, L.tok * scale, cell.level, a * pipeA);
        if (ring > 0.01) {
          const sz = L.tok * scale + 3.5;
          rr(x - sz / 2, y - sz / 2, sz, sz, sz * 0.26);
          c.globalAlpha = ring * pipeA;
          c.strokeStyle = P.gold;
          c.lineWidth = 1.25;
          c.stroke();
        }
        if (ci === c0 && !allLanded) {
          const f0 = K.demoTokFly[0], f1 = K.demoTokFly[1];
          const la = (V ? E(tt, lerp(f0, f1, 0.35), lerp(f0, f1, 0.75)) : E(tt, exitT - 0.1, exitT + 0.3)) * (1 - E(tt, f1 + 0.25, f1 + 0.7)) * gA;
          const lx = x + (L.tok * scale) / 2 + 8 * Math.max(0.8, L.s);
          text("one token", lx, y - L.fDemo * 0.38, fonts.demo, P.royal, la, "left", "middle");
          // what the token stands for
          text(S_TOKCAP, lx, y + L.fUnit * 0.78, fonts.unit, P.muted, la, "left", "middle");
        }
      }
      c.globalAlpha = 1;
      text("tokens", L.tokLab.x, L.tokLab.y, fonts.name, P.ink, E(tt, K.tokLabel[0], K.tokLabel[1]) * pipeA, L.tokLab.align, L.tokLab.base);
      // the compression, counted as the tokens pulse
      const ca = E(tt, K.pulse - 0.35, K.pulse + 0.1) * pipeA;
      if (ca > 0.004) {
        let n = 0;
        const pts = scene.pulseTimes;
        if (tt >= pts[NCELL - 1]) n = NCELL;
        else while (n < NCELL && pts[n] <= tt) n++;
        pc[0].t = S_BINS; pc[0].f = fonts.countB; pc[0].c = P.ink;
        pc[1].f = fonts.count; pc[1].c = P.muted;
        pc[2].f = fonts.count; pc[2].c = P.muted; pcB[0].f = fonts.count; pcB[0].c = P.muted;
        pc[3].t = String(n); pc[3].slot = String(NCELL); pc[3].f = fonts.countB; pc[3].c = P.ink;
        pc[4].f = fonts.count; pc[4].c = P.muted;
        if (L.counter.two) { run(pcA, L.counter.x, L.counter.y, 0, ca); run(pcB, L.counter.x, L.counter.y2, 0, ca); }
        else run(pc, L.counter.x, L.counter.y + L.counterDrop, MID2, ca);
      }
    }

    /* 7. decoder and the reconstruction's frame */
    if (tt >= K.decDraw[0]) {
      drawTrap(L.dec, E(tt, K.decDraw[0], K.decDraw[1]), pipeA);
      text("decoder", L.decLab.x, L.decLab.y, fonts.part, P.ink, E(tt, K.decDraw[1] - 0.35, K.decDraw[1] + 0.25) * pipeA, L.decLab.align, L.decLab.base);
      axis(B, E(tt, K.decDraw[0] + 0.3, K.decDraw[1] + 0.3), gA, E(tt, K.decDraw[1], K.decDraw[1] + 0.4) * (L.legend === "axis" ? 1 - E(tt, K.scan[0] - 0.5, K.scan[0] - 0.1) : 1));
      const lbY = B.y - L.labGap;
      const sw1 = E(tt, K.slide + 0.5, K.slide + 0.9), sw2 = E(tt, K.slide + 0.9, K.slide + 1.3);
      text("reconstruction", B.x, lbY, fonts.name, P.ink, E(tt, K.decDraw[0] + 0.5, K.decDraw[1] + 0.2) * (1 - sw1) * gA, "left");
      text("comparison", B.x, lbY, fonts.name, P.ink, sw2 * gA, "left");
      const ua = E(tt, K.decDraw[1], K.decDraw[1] + 0.5) * (1 - sw1) * gA;
      if (ua > 0.004) {
        c.font = fonts.name;
        const lw = c.measureText("reconstruction").width;
        c.font = fonts.unit;
        if (lw + c.measureText("from tokens alone").width + 14 < B.w) text("from tokens alone", B.x + B.w, lbY, fonts.unit, P.muted, ua, "right");
      }
    }

    /* 8. tokens travelling into the decoder, spikes coming out, the reconstruction at rest */
    const leadEnd = K.dlead + K.dleadDur;
    if (tt >= K.dlead && tt < leadEnd + 0.6) {
      // the first token is decoded alone, as an object: it is stretched back into a window of spikes
      const cw = B.w / NW, w0 = cw + 2 * pad, h0 = rowB + 2 * pad, T2 = L.tok * L.demoScale;
      const Gx = L.gx + cell0.w * L.pitch, Gy = L.gy + cell0.n * L.pitch;
      const ex = B.x + (cell0.w + 0.5) * cw, ey = B.y + (cell0.n + 0.5) * rowB;
      edge(L.dec.entry, 0.5);
      const Xx = _x, Xy = _y;
      edge(L.dec.exit, 0.5);
      const Mx = _x, My = _y;
      const v = E5(tt, K.dlead, leadEnd), S1 = 0.3, S2 = 0.58;
      let cx, cy, w, h, r = 4, tokA = 0, tickA = 1, strokeA = 1;
      if (v < S1) {
        const w1 = v / S1;
        flowBez(Gx, Gy, Xx, Xy, w1);
        cx = _x; cy = _y; w = h = L.tok * lerp(1, L.demoScale, ss(w1)); r = w * 0.24; tokA = 1; tickA = 0; strokeA = 0;
      } else if (v < S2) {
        const len2 = Math.hypot(Mx - Xx, My - Xy), d1 = V ? Xy - Gy : Xx - Gx, d3 = V ? ey - My : ex - Mx;
        let m0 = (1.5 * d1 * (S2 - S1)) / (S1 * len2), m1 = (1.5 * d3 * (S2 - S1)) / ((1 - S2) * len2);
        const k = Math.min(1, 5 / (m0 + m1));
        const w2 = herm((v - S1) / (S2 - S1), m0 * k, m1 * k), m = ss(clamp01(w2));
        cx = lerp(Xx, Mx, w2); cy = lerp(Xy, My, w2);
        w = lerp(T2, w0 * 1.45, m); h = lerp(T2, h0 * 1.45, m); r = lerp(T2 * 0.24, 4, m);
        tokA = 1 - ss(clamp01(w2 / 0.7)); tickA = clamp01((w2 - 0.35) / 0.65); strokeA = 1 - tokA;
      } else {
        const w3 = (v - S2) / (1 - S2), sc = lerp(1.45, 1, ss(w3));
        flowBez(Mx, My, ex, ey, w3);
        cx = _x; cy = _y; w = w0 * sc; h = h0 * sc;
        if (tt >= leadEnd) { tickA = 0; strokeA = 1 - E(tt, leadEnd, leadEnd + 0.55); }
      }
      chip(cx, cy, w, h, r, cw / w0, cell0.rec, rc, cell0.w * WIN, thB * (h / h0), tickA, strokeA, tokA, cell0.level, (tt >= leadEnd ? strokeA : 1) * gA);
    }
    if (tt >= K.dwave) {
      const DSPLIT = 0.36;
      const scanning = tt >= K.scan[0];
      // token copies first (under the spikes)
      if (tt < K.dwave + K.dwaveSpan + K.dIn + K.dFade) {
        for (let ci = 0; ci < NCELL; ci++) {
          const cell = cells[ci], t0 = cell.tDec;
          if (tt < t0 || tt > t0 + K.dIn + K.dFade || ci === c0 || !cell.level) continue;
          edge(L.dec.entry, V ? (cell.w + 0.5) / NW : (cell.n + 0.5) / N);
          const Xx = _x, Xy = _y;
          flowBez(L.gx + cell.w * L.pitch, L.gy + cell.n * L.pitch, Xx, Xy, ss(ramp(tt, t0, t0 + K.dIn)));
          const z = ramp(tt, t0 + K.dIn * 0.75, t0 + K.dIn + K.dFade);
          drawTok(_x + (V ? 0 : z * L.pitch * 0.8), _y + (V ? z * L.pitch * 0.8 : 0), L.tok * (1 - 0.5 * z), cell.level, (1 - z) * pipeA);
        }
        c.globalAlpha = 1;
      }
      for (let j = 0; j < rc.length; j++) {
        const r = rc[j], cell = cells[r.cell];
        const ts = r.cell === c0 ? leadEnd - K.dFly : cell.tDec + K.dIn + r.k * K.dStag;
        if (tt <= ts || (r.cell === c0 && tt < leadEnd)) continue;
        const Rx = B.x + r.fx * B.w, Ry = B.y + (r.n + 0.5) * rowB;
        const u = ramp(tt, ts, ts + K.dFly);
        if (u >= 1) {
          let a = 1, h = thB;
          if (scanning) {
            if (r.m >= 0) { const tau = scanT(sp[r.m].fx); a = 1 - E(tt, tau, tau + 0.18); }
            else { const tau = scanT(r.fx), z = E(tt, tau, tau + 0.45); a = 1 - 0.5 * z; h = thB * (1 - 0.4 * z); }
          }
          tick(Rx, Ry, h, 6, a * gA, 0);
          continue;
        }
        const v = ss(u);
        edge(L.dec.entry, V ? (cell.w + 0.5) / NW : (cell.n + 0.5) / N);
        const Xx = _x, Xy = _y;
        edge(L.dec.exit, V ? r.fx : (r.n + 0.5) / N);
        if (v < DSPLIT) {
          const w1 = v / DSPLIT;
          tick(lerp(Xx, _x, w1), lerp(Xy, _y, w1), thB * lerp(0.3, 1, w1), 6, clamp01(w1 / 0.5) * gA, 0);
        } else {
          flowBez(_x, _y, Rx, Ry, (v - DSPLIT) / (1 - DSPLIT));
          tick(_x, _y, thB, 6, gA, 0);
        }
      }
      flush();
    }

    /* 9. comparison: the original slides over the reconstruction and is checked spike by spike */
    if (tt >= K.wake[0]) {
      const wk = E(tt, K.wake[0], K.wake[1]) * gA;
      const scanning = tt >= K.scan[0];
      for (let i = 0; i < sp.length; i++) {
        const s = sp[i];
        const s0 = K.slide + s.n * K.slideStag;
        const us = E5(tt, s0, s0 + K.slideDur);
        const x = lerp(Ax + s.fx * Aw, B.x + s.fx * B.w, us), y = lerp(Ay + (s.n + 0.5) * rowH, B.y + (s.n + 0.5) * rowB, us);
        let a = wk, h = lerp(th, thB, us), ci = 0, wide = 0;
        if (scanning) {
          const tau = scanT(s.fx);
          if (s.m >= 0) {
            const gb = E(tt, tau, tau + 0.12) * (1 - E(tt, tau + 0.5, tau + 1.15));
            if (gb > 0.02) { ci = 6 + Math.max(1, Math.round(gb * 6)); h *= 1 + 0.4 * gb; wide = gb > 0.4 ? 1 : 0; }
          } else a *= 1 - 0.78 * E(tt, tau, tau + 0.5);
        }
        tick(x, y, h, ci, a, wide);
      }
      flush();
      const scA = E(tt, K.scan[0] - 0.2, K.scan[0]) * (1 - E(tt, K.scan[1], K.scan[1] + 0.3)) * gA;
      if (scA > 0.004) {
        const x = B.x + B.w * ramp(tt, K.scan[0], K.scan[1]);
        c.lineWidth = 1.25;
        hair(x, B.y - 7, x, B.y + B.h + L.axGap, P.gold, scA);
      }
      // legend of the three kinds of mark
      const lg = E(tt, K.scan[0] - 0.1, K.scan[0] + 0.5) * gA;
      if (lg > 0.004) {
        c.font = fonts.unit;
        const w1 = c.measureText("matched").width, w2 = c.measureText("original only").width, w3 = c.measureText("decoded only").width;
        const gap = 16 * Math.max(0.75, Math.min(1, L.s)), mk = 8;
        const total = w1 + w2 + w3 + 3 * mk + 2 * gap;
        let ok, x, y;
        if (L.legend === "axis") { ok = total < B.w - 8; x = B.x + (B.w - total) / 2; y = Math.round(B.y + B.h + L.axGap) + 5.5 + L.fUnit; }
        else { c.font = fonts.name; ok = total + c.measureText("comparison").width + 12 < B.w; x = B.x + B.w - total; y = B.y - L.labGap; }
        if (ok) {
          const hh = L.fUnit * 0.82, yc = y - L.fUnit * 0.36;
          tick(x + 2, yc, hh, 0, lg, 0); flush();
          text("matched", x + mk, y, fonts.unit, P.muted, lg, "left");
          x += mk + w1 + gap;
          tick(x + 2, yc, hh, 0, 0.22 * lg, 0); flush();
          text("original only", x + mk, y, fonts.unit, P.muted, lg, "left");
          x += mk + w2 + gap;
          tick(x + 2, yc, hh * 0.6, 6, 0.5 * lg, 0); flush();
          text("decoded only", x + mk, y, fonts.unit, P.muted, lg, "left");
        }
      }
    }
    c.restore();

    /* 10. the closing line: what happens next with the two outputs of a tokenizer */
    if (tt >= K.concl[0]) {
      const c1 = E(tt, K.concl[0], K.concl[1]) * gA;
      const X = L.concl;
      if (X.y0 && c1 > 0.004) {
        const hw = 22 * L.s * c1;
        c.globalAlpha = c1;
        c.strokeStyle = P.gold;
        c.lineWidth = 1.5;
        c.beginPath();
        c.moveTo(X.x - hw, X.y0);
        c.lineTo(X.x + hw, X.y0);
        c.stroke();
      }
      const rise = (1 - ramp(tt, K.concl[0], K.concl[1] + 0.25)) * 5;
      text(S_CONCL, X.x, X.y1 + rise * (c1 < gA ? 1 : 0), fonts.c1, P.ink, c1, "center");
    }
    c.globalAlpha = 1;
  }

  /* ---- clock */
  function chapterAt(time) {
    let i = 0;
    while (i + 1 < CH.length && CH[i + 1].time <= time) i++;
    return i;
  }
  function emit() {
    state.time = t;
    state.t01 = t / D;
    state.playing = want;
    state.chapter = chapterAt(t);
    subs.forEach((cb) => cb(state));
  }
  const running = () => want && visible && ready && !destroyed && !document.hidden;
  function frame(now) {
    raf = 0;
    if (!running()) return;
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
    last = now;
    const prev = t;
    t += dt;
    if (opt.holdAtStill && prev < K.still && t >= K.still) { t = K.still; want = false; }
    if (t >= D) {
      if (opt.loop) t %= D;
      else { t = D - 0.001; want = false; }
    }
    render();
    emit();
    if (running()) raf = requestAnimationFrame(frame);
  }
  function sync() {
    if (running()) {
      if (!raf) { last = 0; raf = requestAnimationFrame(frame); }
    } else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }

  /* ---- observers and listeners (all removed in destroy) */
  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => resize()) : null;
  if (ro) ro.observe(container);
  let io = null;
  if (typeof IntersectionObserver !== "undefined") {
    io = new IntersectionObserver((entries) => {
      const e = entries[entries.length - 1];
      const rootH = e.rootBounds ? e.rootBounds.height : window.innerHeight;
      visible = e.isIntersecting && (e.intersectionRatio >= 0.2 || e.intersectionRect.height >= rootH * 0.2);
      sync();
    }, { threshold: [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1] });
    io.observe(container);
  } else visible = true;
  const onVis = () => sync();
  document.addEventListener("visibilitychange", onVis);
  const onTheme = () => { if (!destroyed) { readTheme(); render(); } };
  const mo = typeof MutationObserver !== "undefined" ? new MutationObserver(onTheme) : null;
  if (mo) mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class", "style"] });
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  if (mq) mq.addEventListener ? mq.addEventListener("change", onTheme) : mq.addListener(onTheme);
  const onWinResize = () => resize(); // devicePixelRatio changes (zoom, moving between screens)
  window.addEventListener("resize", onWinResize);

  /* ---- first paint: wait for the fonts so canvas text is set in the real faces */
  let fontTimer = 0;
  function start() {
    if (destroyed || ready) return;
    ready = true;
    readTheme();
    resize();
    render();
    emit();
    sync();
  }
  readTheme();
  resize();
  const fs = document.fonts;
  if (fs && fs.load) {
    const wanted = [`italic 500 24px ${fDisplay}`, `450 12px ${fBody}`, `600 12px ${fBody}`];
    const timeout = new Promise((res) => { fontTimer = setTimeout(res, 1500); });
    Promise.race([Promise.all(wanted.map((f) => fs.load(f).catch(() => null))).then(() => fs.ready), timeout]).then(start, start);
    // if the timeout won, repaint once the faces do arrive
    fs.ready.then(() => { if (!destroyed) render(); });
  } else start();

  return {
    duration: D,
    chapters: HERO_CHAPTERS,
    still: K.still / D,
    stats: ST,
    get playing() { return want; },
    get time() { return t; },
    play() { if (destroyed) return; want = true; emit(); sync(); },
    pause() { if (destroyed) return; want = false; emit(); sync(); },
    toggle() { want ? this.pause() : this.play(); },
    seek(t01) {
      if (destroyed) return;
      t = Math.min(D - 0.001, Math.max(0, t01 * D));
      last = 0;
      render();
      emit();
    },
    onUpdate(cb) { subs.add(cb); cb(state); return () => subs.delete(cb); },
    resize,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      clearTimeout(fontTimer);
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      if (ro) ro.disconnect();
      if (io) io.disconnect();
      if (mo) mo.disconnect();
      if (mq) mq.removeEventListener ? mq.removeEventListener("change", onTheme) : mq.removeListener(onTheme);
      document.removeEventListener("visibilitychange", onVis);
      window.removeEventListener("resize", onWinResize);
      subs.clear();
      if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
    },
  };
}
