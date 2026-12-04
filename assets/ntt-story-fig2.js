// Built from src/story-fig2.js. Edited in place on 2026-11-23 (caption and description), 2026-12-01 (wavelet split by latent type) and 2026-12-03 (Conv-MMD-VAE runs are part of Conv-VAE).
// Story scene for Figure 2, "Tokenizer design space". Built to site/assets/ntt-story-fig2.js.
// One synthetic raster window is morphed four times, once per design choice of the paper's Figure 2
// (resolution, neuron vs population, latent type, window length), then every run of the result export
// appears as a dot in a grid of latent type x scope.
// Schematic: the spikes and token values are synthetic (seeded). Numbers on stage:
//   12 neurons, 1 s, 1 ms and 10 ms bins, 100 ms and 1 s windows, 5 codes: properties of the drawn scene.
//   run counts: data/results_runs.json (rows grouped by regime_short scope, latent_type and family_slug).
import { E, E5, win, lerp, mulberry32, rr, text, hair, dot, parseColor } from "./ntt-story-engine.js";

const N = 12; //        neurons (rows)
const T = 1000; //      window shown (ms)
const NW = 10; //       100 ms windows
const BIN = 10; //      ms per bin in the "binned spikes" state
const NB = T / BIN;
const P = 4; //         population tokens per window (illustrative)
const KL = 5; //        codebook size of the discrete example
const W0 = 6; //        the window picked out for "whole population"
const SEED = 7102;
const D = 30;

// Fallback used only when data/results_runs.json cannot be loaded. Copied 2026-12-03 from
// data/results_runs.json: rows counted by (scope from regime_short, latent_type, family_slug). 47 runs.
const RUNS_FALLBACK = [
  ["per-neuron", "continuous", "conv-vae", 21],
  ["per-neuron", "continuous", "pca", 2], ["per-neuron", "continuous", "compressed-sensing", 4],
  ["per-neuron", "discrete", "conv-discrete", 8], ["per-neuron", "discrete", "transformer-vq", 2],
  ["population", "continuous", "wavelet-ae", 4], ["population", "continuous", "ldns", 1], ["population", "continuous", "perceiver-ldns", 1],
  ["population", "discrete", "wavelet-fsq", 4],
];
// order and names of the families (the React wrapper passes the site's own labels in data.familyLabels)
const FAMILY_ORDER = ["conv-vae", "conv-discrete", "transformer-vq", "perceiver-ldns", "wavelet-fsq", "wavelet-ae", "ldns", "pca", "compressed-sensing", "poisson-baseline"];
const FAMILY_NAMES = { "conv-vae": "Conv-VAE", "conv-discrete": "Conv-discrete", "transformer-vq": "Transformer-VQ", "perceiver-ldns": "LDNS-Perceiver", "wavelet-fsq": "Wavelet-FSQ", ldns: "LDNS", pca: "PCA", "compressed-sensing": "Compressed Sensing", "poisson-baseline": "Poisson baseline" };
// names in this figure, over the site's family labels: the wavelet family is split by latent type, as in Table 2:
// discrete runs are FSQ/RFSQ, continuous runs AE/VAE ("wavelet-ae" is drawn in the family colour)
const FIG_NAMES = { "wavelet-fsq": "Wavelet-FSQ/RFSQ", "wavelet-ae": "Wavelet-AE/VAE" };
const famColor = (th, slug) => th.pal.families[slug === "wavelet-ae" ? "wavelet-fsq" : slug] || th.muted;

const CHOICES = [
  { name: "resolution", a: "single spikes", b: "binned spikes", ea: "every spike, in 1 ms bins", eb: "spike counts in 10 ms bins", on: [1.8, 2.5, 5.2, 5.7], slide: [3.0, 3.9] },
  { name: "scope", a: "one neuron at a time", b: "whole population", ea: "one row of tokens for each neuron", eb: "one column of tokens for all neurons", on: [5.7, 6.3, 13.6, 14.1], slide: [10.2, 11.0] },
  { name: "latent type", a: "continuous", b: "discrete", ea: "a token can take any value", eb: `a token takes one of ${KL} codes`, on: [14.1, 14.7, 20.3, 20.8], slide: [16.6, 17.3] },
  { name: "window length", a: "100 ms", b: "1 s", ea: "one token covers 100 ms", eb: "one token covers 1 s", on: [20.8, 21.4, 24.3, 24.9], slide: [22.3, 23.2] },
];

/* ------------------------------------------------------------------ the scene (layout independent) */
function prepare(data) {
  const rnd = mulberry32(SEED);
  const rates = [19, 9, 26, 6, 14, 31, 8, 21, 11, 27, 5, 16];
  const sp = []; // { n, ms, w, b, k } k = index of the spike inside its 10 ms bin
  const cnt = Array.from({ length: N }, () => new Array(NW).fill(0));
  for (let n = 0; n < N; n++) {
    const f = 0.6 + rnd() * 1.6, ph = rnd() * 6.283;
    const binFill = new Array(NB).fill(0);
    let lastMs = -10;
    for (let ms = 2; ms < T - 2; ms++) {
      let r = rates[n] * (1 + 0.55 * Math.sin(6.283 * ((ms / T) * f) + ph));
      if (Math.abs(ms - 318) < 22 || Math.abs(ms - 712) < 26) r *= 2.6; // two shared population events
      if (ms - lastMs < 3) continue; // refractory
      if (rnd() < r / 1000) {
        const b = Math.floor(ms / BIN), w = Math.floor(ms / (T / NW));
        sp.push({ n, ms, w, b, k: binFill[b]++ });
        cnt[n][w]++;
        lastMs = ms;
      }
    }
  }
  // population tokens: P values per window, a fixed random projection of the window's spike counts
  const pv = [];
  let lo = Infinity, hi = -Infinity;
  const wts = Array.from({ length: P }, () => Array.from({ length: N }, () => rnd() * 2 - 1));
  for (let w = 0; w < NW; w++)
    for (let j = 0; j < P; j++) {
      let v = 0;
      for (let n = 0; n < N; n++) v += wts[j][n] * cnt[n][w];
      v += (rnd() - 0.5) * 1.5;
      pv.push({ w, j, v });
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  for (const p of pv) {
    p.v = (p.v - lo) / (hi - lo || 1);
    p.k = Math.round(p.v * (KL - 1)); //  code index 0..KL-1 (shown as 1..KL)
    p.vq = p.k / (KL - 1);
  }

  // the runs of the result export, grouped for the closing grid
  const file = data && data.files ? data.files["results_runs.json"] : null;
  const names = Object.assign({}, FAMILY_NAMES, (data && data.familyLabels) || {}, FIG_NAMES);
  let groups;
  if (file && Array.isArray(file.rows) && file.rows.length) {
    const map = new Map();
    for (const r of file.rows) {
      const scope = String(r.regime_short || "").trim().toLowerCase().startsWith("population") ? "population" : "per-neuron";
      const lt = r.latent_type === "discrete" ? "discrete" : "continuous";
      const slug = r.family_slug === "wavelet-fsq" && lt === "continuous" ? "wavelet-ae" : r.family_slug;
      const key = scope + "|" + lt + "|" + slug;
      map.set(key, (map.get(key) || 0) + 1);
    }
    groups = Array.from(map, ([key, n]) => [...key.split("|"), n]);
  } else groups = RUNS_FALLBACK;
  const rank = (slug) => { const i = FAMILY_ORDER.indexOf(slug); return i < 0 ? 99 : i; };
  const cells = [];
  for (const scope of ["per-neuron", "population"])
    for (const lt of ["continuous", "discrete"]) {
      const fams = groups.filter((g) => g[0] === scope && g[1] === lt).map((g) => ({ slug: g[2], n: g[3] })).sort((a, b) => b.n - a.n || rank(a.slug) - rank(b.slug));
      cells.push({ scope, lt, fams, n: fams.reduce((s, f) => s + f.n, 0) });
    }
  const famTotals = new Map();
  for (const g of groups) famTotals.set(g[2], (famTotals.get(g[2]) || 0) + g[3]);
  const families = Array.from(famTotals, ([slug, n]) => ({ slug, n, label: names[slug] || slug })).sort((a, b) => rank(a.slug) - rank(b.slug));
  const nRuns = families.reduce((s, f) => s + f.n, 0);
  return { sp, cnt, pv, cells, families, nRuns, live: groups !== RUNS_FALLBACK };
}

/* ------------------------------------------------------------------ layout (per size) */
function layout(W, H, M, th) {
  const tall = W < 640;
  const s = tall ? 1 : Math.min(1, W / 1200);
  const fs = (px, min) => Math.max(min, px * (tall ? 0.92 : Math.max(0.8, s)));
  const g = { W, H, tall, s };
  if (tall) { g.x0 = 36; g.fw = W - 72; g.y0 = Math.round(H * 0.135); g.rp = Math.floor((H * 0.43) / N); }
  else { g.fw = Math.round(W * 0.44); g.x0 = Math.round((W - g.fw) / 2); g.y0 = Math.round(H * 0.165); g.rp = Math.floor((H * 0.54) / N); }
  g.fh = g.rp * N;
  g.cp = g.fw / NW;
  g.xc = g.x0 + g.fw / 2;
  g.yc = g.y0 + g.fh / 2;
  g.tw = Math.max(1.2, 1.6 * Math.max(0.8, s)); // tick width
  g.th = g.rp * 0.62;
  g.axisY = g.y0 + g.fh + Math.max(7, g.rp * 0.45);
  g.labY = g.y0 - Math.max(9, g.rp * 0.55);
  g.gap = Math.max(1, Math.min(2, g.rp * 0.09)); // gap around a token inside its cell
  g.ph = g.rp; // vertical pitch of population tokens
  g.popTop = g.yc - (P * g.ph) / 2;
  g.dotS = Math.max(5, Math.min(9, g.cp * 0.17)); // token size while it sits on the value axis
  // fonts
  g.fName = th.display(fs(25, 18));
  g.fBr = th.display(fs(17.5, 14));
  g.fUnit = th.body(fs(11.5, 10));
  g.fOptName = th.display(fs(22.5, 17));
  g.fOpt = th.body(fs(14, 11.5));
  g.fOptB = th.body(fs(14, 11.5), 550);
  g.fExp = th.body(fs(13, 11));
  g.fCode = th.body(Math.max(9, Math.min(12, g.ph * 0.52)), 550);
  g.fDim = th.body(fs(12, 10.5), 550);
  // the option line under the object
  const optY = tall ? g.axisY + H * 0.2 : Math.round(H * 0.855);
  g.expY = optY + (tall ? 23 : Math.max(22, 24 * s));
  g.opt = CHOICES.map((ch) => {
    const wn = th.measure(ch.name, g.fOptName), wa = th.measure(ch.a, g.fOptB), wb = th.measure(ch.b, g.fOptB);
    const gs = 13, gn = tall ? 0 : 22;
    const total = (tall ? 0 : wn + gn) + wa + gs * 2 + wb;
    const left = W / 2 - total / 2;
    const xA = left + (tall ? 0 : wn + gn);
    return { xN: tall ? W / 2 : left, yN: tall ? optY - 25 : optY, alignN: tall ? "center" : "left", xA, wA: wa, xSep: xA + wa + gs, xB: xA + wa + gs * 2, wB: wb, y: optY };
  });
  // discrete levels on the value axis, with a fill and a readable digit colour per level
  g.lvY = [];
  g.lvFill = [];
  g.lvInk = [];
  const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  const li = lum(th.rgb.ink), lb = lum(th.rgb.bg);
  for (let k = 0; k < KL; k++) {
    g.lvY.push(valueY(g, k / (KL - 1)));
    const fill = th.shade(k / (KL - 1));
    g.lvFill.push(fill);
    const lf = lum(parseColor(fill, "#888"));
    g.lvInk.push(Math.abs(lf - li) > Math.abs(lf - lb) ? th.ink : th.bg);
  }

  /* ---- the closing grid: latent type (columns) x scope (rows), one dot per run */
  const z = (g.z = {});
  const compact = tall || W < 900;
  z.fHead = th.display(fs(19.5, 15.5));
  z.fLab = th.body(fs(12.5, 10.5));
  z.fNum = th.body(fs(11, 10));
  z.fTotal = th.body(fs(15, 12.5), 600);
  z.rowLab = compact ? [["one neuron", "at a time"], ["whole", "population"]] : [["one neuron at a time"], ["whole population"]];
  const rowW = Math.max(...z.rowLab.flat().map((t) => th.measure(t, z.fLab)));
  const legW = Math.max(...M.families.map((f) => th.measure(f.label, z.fLab))) + 22 + 34;
  if (tall) {
    z.gx = Math.round(rowW + 30);
    z.gw = W - z.gx - 14;
    z.gy = Math.round(H * 0.19);
    z.gh = Math.round(H * 0.42);
    z.lx = 30;
    z.ly = z.gy + z.gh + Math.round(H * 0.085);
    z.legCols = 2;
    z.legColW = (W - 60) / 2;
    z.legW = legW;
  } else {
    z.gw = Math.round(W * 0.42);
    z.gh = Math.round(H * 0.5);
    const gapL = Math.round(Math.max(28, 58 * s));
    const total = rowW + 18 + z.gw + gapL + legW;
    z.gx = Math.round((W - total) / 2 + rowW + 18);
    z.gy = Math.round(H * 0.29);
    z.lx = z.gx + z.gw + gapL;
    z.ly = z.gy + Math.round(8 * s);
    z.legCols = 1;
    z.legColW = legW;
    z.legW = legW;
  }
  z.cw = z.gw / 2;
  z.chh = z.gh / 2;
  // dots: each family is a block of columns of four
  const R = 4;
  let need = 1;
  for (const c of M.cells) {
    const cols = c.fams.reduce((sum, f) => sum + Math.ceil(f.n / R), 0);
    need = Math.max(need, cols + Math.max(0, c.fams.length - 1) * 0.6);
  }
  z.pitch = Math.max(8, Math.min(tall ? 13 : 20, (z.cw - 22) / need, (z.chh - 26) / R));
  z.r = z.pitch * 0.36;
  z.dots = [];
  M.cells.forEach((c, ci) => {
    const cx = z.gx + (ci % 2) * z.cw + z.cw / 2, cy = z.gy + Math.floor(ci / 2) * z.chh + z.chh / 2;
    const cols = c.fams.reduce((sum, f) => sum + Math.ceil(f.n / R), 0);
    const width = (cols + Math.max(0, c.fams.length - 1) * 0.6) * z.pitch;
    let x = cx - width / 2 + z.pitch / 2;
    for (const f of c.fams) {
      for (let i = 0; i < f.n; i++) z.dots.push({ x: x + Math.floor(i / R) * z.pitch, y: cy - ((R - 1) / 2) * z.pitch + (i % R) * z.pitch, slug: f.slug, cell: ci });
      x += (Math.ceil(f.n / R) + 0.6) * z.pitch;
    }
  });
  z.dots.forEach((d, i) => { d.o = z.dots.length > 1 ? i / (z.dots.length - 1) : 0; });
  // the example tokenizer on stage is population + discrete: its dot lands in that cell
  z.seed = z.dots.findIndex((d) => d.cell === 3);
  if (z.seed < 0) z.seed = z.dots.length - 1;
  return g;
}
// y of a value in 0..1 on the value axis (inside the raster's footprint)
function valueY(g, v) {
  const pad = Math.max(8, g.rp * 0.6);
  return g.y0 + g.fh - pad - v * (g.fh - 2 * pad);
}

/* ------------------------------------------------------------------ one frame */
function draw(c, t, g, th, M) {
  const { x0, y0, fw, fh, cp, rp, gap } = g;
  const outro = 1 - E(t, 24.3, 25.1); // the raster's furniture leaves before the grid of runs
  const intro = E(t, 0.15, 0.9);

  /* ---- time axis and window rules */
  const ax = E(t, 0.2, 1.1) * outro;
  if (ax > 0.004) {
    hair(c, x0, g.axisY, x0 + fw * E5(t, 0.2, 1.3), g.axisY, th.line, ax);
    hair(c, x0, g.axisY - 3, x0, g.axisY + 3, th.line, ax);
    hair(c, x0 + fw, g.axisY - 3, x0 + fw, g.axisY + 3, th.line, ax * E(t, 1.0, 1.4));
    text(c, "0", x0, g.axisY + 15, g.fUnit, th.muted, ax, "left");
    text(c, "1 s", x0 + fw, g.axisY + 15, g.fUnit, th.muted, ax * E(t, 1.0, 1.5), "right");
  }
  const rules = E(t, 5.6, 6.4) * outro;
  if (rules > 0.004) for (let w = 1; w < NW; w++) hair(c, x0 + w * cp, y0 - 3, x0 + w * cp, y0 + fh + 3, th.rule, rules * E(t, 5.6 + w * 0.05, 6.1 + w * 0.05));

  /* ---- spikes (ticks), with their three morphs: binned, per-neuron tokens, population tokens */
  if (t < 13.8) {
    c.fillStyle = th.data;
    const unit = rp * 0.27, binW = fw / NB;
    const shrink = (P * g.ph) / fh;
    for (let i = 0; i < M.sp.length; i++) {
      const s = M.sp[i];
      const xs = x0 + ((s.ms + 0.5) / T) * fw, yr = y0 + (s.n + 0.5) * rp;
      let x = xs, y = yr, w = g.tw, h = g.th;
      let a = E(t, 0.15 + 1.05 * (s.ms / T), 0.5 + 1.05 * (s.ms / T));
      if (a <= 0) continue;
      h *= 0.35 + 0.65 * a;
      if (t < 6.3) {
        const fb = s.b / NB;
        const ub = E(t, 2.9 + 0.75 * fb, 3.35 + 0.75 * fb) * (1 - E(t, 4.9 + 0.5 * fb, 5.3 + 0.5 * fb));
        if (ub > 0) {
          x = lerp(xs, x0 + (s.b + 0.5) * binW, ub);
          w = lerp(g.tw, Math.max(2, binW - 1.2), ub);
          h = lerp(h, unit - 0.9, ub);
          y = lerp(yr, y0 + (s.n + 1) * rp - rp * 0.14 - (s.k + 0.5) * unit, ub);
        }
      } else if (t < 11.1) {
        const un = unTok(t, s.n, s.w);
        if (un > 0) {
          x = lerp(xs, x0 + (s.w + 0.5) * cp, 0.82 * un);
          h *= 1 - 0.45 * un;
          a *= 1 - E(un, 0.15, 0.85);
        }
      } else {
        const up = upPop(t, s.w);
        if (up > 0) {
          y = lerp(yr, g.yc + (yr - g.yc) * shrink, up);
          h *= 1 - 0.5 * up;
          a *= 1 - E(up, 0.25, 0.9);
        }
      }
      if (a <= 0.004) continue;
      c.globalAlpha = a;
      c.fillRect(x - w / 2, y - h / 2, w, h);
    }
  }

  /* ---- per-neuron tokens: one per neuron and window, in place over the raster */
  if (t > 6.8 && t < 10.9) {
    for (let n = 0; n < N; n++)
      for (let w = 0; w < NW; w++) {
        const un = unTok(t, n, w);
        const a = E(un, 0.35, 1);
        if (a <= 0.004) continue;
        const k = 0.72 + 0.28 * E(un, 0.2, 1);
        const cw = (cp - 2 * gap) * k, chh = (rp - 2 * gap) * k;
        const lvl = Math.min(6, M.cnt[n][w]);
        rr(c, x0 + (w + 0.5) * cp - cw / 2, y0 + (n + 0.5) * rp - chh / 2, cw, chh, 3);
        c.globalAlpha = a;
        if (lvl > 0) { c.fillStyle = th.tok[lvl]; c.fill(); }
        else { c.strokeStyle = th.line; c.lineWidth = 1; c.stroke(); }
      }
  }

  /* ---- population tokens: P per window. They later sort themselves on a value axis, snap to the
          codebook, return with their code, stretch to 1 s and collapse into one dot. */
  const ust = E5(t, 21.9, 23.6); // stretch 100 ms -> 1 s
  const uc = E5(t, 24.3, 25.3); //  collapse into one dot
  if (t > 11.3 && uc < 1) {
    const front = x0 + gap + lerp(cp - 2 * gap, fw - 2 * gap, ust);
    for (let i = 0; i < M.pv.length; i++) {
      const p = M.pv[i];
      const up = upPop(t, p.w);
      let a = E(up, 0.35, 1);
      if (a <= 0.004) continue;
      const fo = p.w / (NW - 1);
      const us = E5(t, 14.6 + 0.6 * fo, 15.45 + 0.6 * fo); //   to the value axis
      const uq = E(t, 17.3 + 0.7 * fo, 17.8 + 0.7 * fo); //     snap to the nearest code
      const ub = E5(t, 19.0 + 0.5 * fo, 19.8 + 0.5 * fo); //    back to the grid
      const onAxis = us * (1 - ub);
      // grid cell
      const k = 0.72 + 0.28 * E(up, 0.2, 1);
      let w = (cp - 2 * gap) * k, h = (g.ph - 2 * gap) * k;
      let cx = x0 + (p.w + 0.5) * cp, cy = g.popTop + (p.j + 0.5) * g.ph;
      if (p.w === 0 && ust > 0) { w = lerp(cp - 2 * gap, fw - 2 * gap, ust); cx = x0 + gap + w / 2; }
      else if (ust > 0) a *= 1 - E(front, x0 + p.w * cp - 2, x0 + (p.w + 0.55) * cp);
      if (uc > 0) { // the bars pull into one dot at the centre
        const d = g.z.r * 2;
        w = lerp(w, d, uc); h = lerp(h, d, uc);
        cx = lerp(cx, g.xc, uc); cy = lerp(cy, g.yc, uc);
        if (p.j !== 1) a *= 1 - E(uc, 0.55, 1);
      }
      if (onAxis > 0) {
        const sx = x0 + (p.w + 0.5) * cp + (p.j - (P - 1) / 2) * cp * 0.17;
        const sy = lerp(valueY(g, p.v), g.lvY[p.k], uq);
        cx = lerp(cx, sx, onAxis); cy = lerp(cy, sy, onAxis);
        w = lerp(w, g.dotS, onAxis); h = lerp(h, g.dotS, onAxis);
      }
      if (a <= 0.004) continue;
      rr(c, cx - w / 2, cy - h / 2, w, h, uc > 0 ? lerp(3, h / 2, uc) : 3);
      c.globalAlpha = a;
      c.fillStyle = uq <= 0 ? th.shade(p.v) : uq >= 1 ? g.lvFill[p.k] : th.shade(lerp(p.v, p.vq, uq));
      c.fill();
      const da = E(ub, 0.55, 1) * (1 - E(uc, 0, 0.4)) * a;
      if (da > 0.004) text(c, String(p.k + 1), cx, cy + 0.5, g.fCode, g.lvInk[p.k], da, "center", "middle");
    }
  }

  /* ---- value axis and codebook levels */
  const va = win(t, 14.5, 15.2, 19.3, 20.0);
  if (va > 0.004) {
    const xa = x0 - Math.max(8, cp * 0.28);
    hair(c, xa, y0 + fh, xa, y0 + 2, th.muted, va * 0.6);
    c.globalAlpha = va * 0.6; c.strokeStyle = th.muted; c.lineWidth = 1;
    c.beginPath(); c.moveTo(xa - 3.5, y0 + 8); c.lineTo(xa + 0.5, y0 + 1.5); c.lineTo(xa + 4.5, y0 + 8); c.stroke();
  }
  const lv = win(t, 16.5, 17.2, 19.2, 19.9);
  if (lv > 0.004) {
    for (let k = 0; k < KL; k++) {
      const grow = E5(t, 16.5 + 0.07 * k, 17.3 + 0.07 * k);
      hair(c, x0, g.lvY[k], x0 + fw * grow, g.lvY[k], th.line, lv);
      text(c, String(k + 1), x0 + fw + 9, g.lvY[k] + 0.5, g.fUnit, th.ink2, lv * E(grow, 0.8, 1), "left", "middle");
    }
    text(c, "codebook", x0 + fw + 16, g.labY, g.fBr, th.royal, lv, "right");
  }

  /* ---- window length: a dimension line under the tokens */
  const dm = win(t, 21.1, 21.7, 24.2, 24.8);
  if (dm > 0.004) {
    const y = g.popTop + P * g.ph + Math.max(9, rp * 0.6);
    const xa = x0 + gap, xb = xa + lerp(cp - 2 * gap, fw - 2 * gap, ust) * E5(t, 21.1, 21.8);
    hair(c, xa, y, xb, y, th.royal, dm, 1.25);
    hair(c, xa, y - 4, xa, y + 4, th.royal, dm, 1.25);
    hair(c, xb, y - 4, xb, y + 4, th.royal, dm, 1.25);
    text(c, "100 ms", (xa + xb) / 2 < xa + 24 ? xa : (xa + xb) / 2, y + 17, g.fDim, th.ink, dm * (1 - E(ust, 0.04, 0.22)), (xa + xb) / 2 < xa + 24 ? "left" : "center");
    text(c, "1 s", (xa + xb) / 2, y + 17, g.fDim, th.ink, dm * E(ust, 0.82, 0.98), "center");
  }

  /* ---- brackets */
  const rb = win(t, 6.0, 6.6, 7.9, 8.5);
  if (rb > 0.004) {
    rr(c, x0 - 5, y0 - 1.5, fw + 10, rp + 3, 5);
    c.globalAlpha = rb; c.strokeStyle = th.royal; c.lineWidth = 1.25; c.stroke();
    text(c, "one neuron", x0 + fw + 5, g.labY, g.fBr, th.royal, rb, "right");
  }
  const cb = win(t, 10.5, 11.1, 12.3, 12.9);
  if (cb > 0.004) {
    rr(c, x0 + W0 * cp - 1.5, y0 - 5, cp + 3, fh + 10, 5);
    c.globalAlpha = cb; c.strokeStyle = th.royal; c.lineWidth = 1.25; c.stroke();
    text(c, "all neurons", Math.min(x0 + (W0 + 0.5) * cp, x0 + fw - 2), g.labY, g.fBr, th.royal, cb, x0 + (W0 + 0.5) * cp > x0 + fw - 40 ? "right" : "center");
  }

  /* ---- names */
  const nameTok = E(t, 8.3, 9.0) * (1 - E(t, 9.9, 10.5)) + E(t, 12.5, 13.2);
  const nameVal = win(t, 14.8, 15.5, 19.2, 19.9);
  // one name at a time: the old one leaves before the new one arrives
  text(c, "spikes", x0, g.labY, g.fName, th.ink, intro * (1 - E(nameTok, 0, 0.45)) * outro, "left");
  text(c, "tokens", x0, g.labY, g.fName, th.ink, E(nameTok, 0.55, 1) * (1 - E(nameVal, 0, 0.45)) * outro, "left");
  text(c, "token values", x0, g.labY, g.fName, th.ink, E(nameVal, 0.55, 1), "left");
  text(c, `${N} neurons · 1 s`, x0 + fw, g.labY, g.fUnit, th.muted, win(t, 0.7, 1.4, 5.3, 5.9), "right");

  /* ---- the option line: the choice, its two options, a rule under the one on stage */
  for (let i = 0; i < CHOICES.length; i++) {
    const ch = CHOICES[i], o = g.opt[i];
    const a = win(t, ch.on[0], ch.on[1], ch.on[2], ch.on[3]);
    if (a <= 0.004) continue;
    const u = E5(t, ch.slide[0], ch.slide[1]);
    text(c, ch.name, o.xN, o.yN, g.fOptName, th.ink, a, o.alignN);
    text(c, ch.a, o.xA, o.y, g.fOpt, th.muted, a * u, "left");
    text(c, ch.a, o.xA, o.y, g.fOptB, th.ink, a * (1 - u), "left");
    text(c, ch.b, o.xB, o.y, g.fOpt, th.muted, a * (1 - u), "left");
    text(c, ch.b, o.xB, o.y, g.fOptB, th.ink, a * u, "left");
    hair(c, o.xSep, o.y - 10, o.xSep, o.y + 2, th.line, a);
    const ux = lerp(o.xA, o.xB, u), uw = lerp(o.wA, o.wB, u);
    hair(c, ux, o.y + 7, ux + uw * E(t, ch.on[0] + 0.2, ch.on[1] + 0.3), o.y + 7, th.royal, a, 1.5);
    text(c, ch.ea, g.W / 2, g.expY, g.fExp, th.muted, a * (1 - E(u, 0.3, 0.6)), "center");
    text(c, ch.eb, g.W / 2, g.expY, g.fExp, th.muted, a * E(u, 0.45, 0.8), "center");
  }

  /* ---- the runs: latent type x scope */
  if (t > 24.3) drawRuns(c, t, g, th, M, uc);
}

// morph parameter of the per-neuron token at (neuron, window): 0 = spikes, 1 = token
function unTok(t, n, w) {
  const a = n === 0 ? 6.8 + 0.07 * w : 7.8 + 0.9 * ((n - 1) / (N - 2)) + 0.025 * w;
  const b = 9.9 + 0.42 * (n / (N - 1)) + 0.02 * w;
  return E(t, a, a + 0.45) * (1 - E(t, b, b + 0.4));
}
// morph parameter of the population tokens of a window: the picked window first, then a wave
function upPop(t, w) {
  if (w === W0) return E(t, 11.3, 12.1);
  const o = (w < W0 ? w : w - 1) / (NW - 2);
  return E(t, 12.2 + 1.0 * o, 12.7 + 1.0 * o);
}

function drawRuns(c, t, g, th, M, uc) {
  const z = g.z;
  const gi = E(t, 25.0, 26.0);
  // the one dot the tokens became, and its way to its cell
  const seed = z.dots[z.seed];
  const ut = E5(t, 25.9, 26.9);
  if (seed && uc >= 1) {
    const mx = (g.xc + seed.x) / 2, my = Math.min(g.yc, seed.y) - Math.abs(seed.x - g.xc) * 0.12 - 10;
    const v = 1 - ut;
    const x = v * v * g.xc + 2 * v * ut * mx + ut * ut * seed.x, y = v * v * g.yc + 2 * v * ut * my + ut * ut * seed.y;
    const fam = famColor(th, seed.slug);
    if (ut < 1) dot(c, x, y, z.r, th.royal, 1);
    dot(c, x, y, z.r, fam, E(ut, 0.35, 0.9));
    text(c, "one tokenizer", g.xc + z.r + 9, g.yc, g.fBr, th.royal, win(t, 25.1, 25.6, 25.9, 26.3), "left", "middle");
  }
  if (gi <= 0.004) return;
  // cross of hairlines, heads
  const gx = z.gx, gy = z.gy, gw = z.gw, gh = z.gh;
  const grow = E5(t, 25.0, 26.1);
  hair(c, gx + gw / 2, gy + gh / 2 - (gh / 2) * grow, gx + gw / 2, gy + gh / 2 + (gh / 2) * grow, th.line, gi);
  hair(c, gx + gw / 2 - (gw / 2) * grow, gy + gh / 2, gx + gw / 2 + (gw / 2) * grow, gy + gh / 2, th.line, gi);
  const ha = E(t, 25.4, 26.2);
  const headY = gy - Math.max(10, 14 * g.s);
  text(c, "latent type", gx + gw / 2, headY - Math.max(19, 25 * g.s), z.fHead, th.ink, ha, "center");
  text(c, "continuous", gx + z.cw / 2, headY, z.fLab, th.ink2, ha, "center");
  text(c, "discrete", gx + z.cw * 1.5, headY, z.fLab, th.ink2, ha, "center");
  text(c, "scope", gx - 18, headY, z.fHead, th.ink, ha, "right");
  for (let r = 0; r < 2; r++) {
    const lines = z.rowLab[r], cy = gy + (r + 0.5) * z.chh;
    for (let i = 0; i < lines.length; i++) text(c, lines[i], gx - 18, cy + (i - (lines.length - 1) / 2) * 15, z.fLab, th.ink2, ha, "right", "middle");
  }
  // dots, in a wave across the cells
  for (let i = 0; i < z.dots.length; i++) {
    if (i === z.seed) continue;
    const d = z.dots[i];
    const a = E(t, 26.6 + 1.5 * d.o, 27.0 + 1.5 * d.o);
    if (a > 0.004) dot(c, d.x, d.y, z.r * (0.4 + 0.6 * a), famColor(th, d.slug), a);
  }
  // count of each cell
  const ca = E(t, 28.3, 28.9);
  if (ca > 0.004) M.cells.forEach((cell, ci) => {
    text(c, String(cell.n), gx + ((ci % 2) + 1) * z.cw - 9, gy + (Math.floor(ci / 2) + 1) * z.chh - 9, z.fNum, th.muted, ca, "right");
  });
  // key: total and families
  const la = E(t, 27.3, 28.0);
  if (g.tall) {
    text(c, `${M.nRuns} tokenizers`, z.lx, z.ly, z.fTotal, th.ink, la, "left");
    text(c, "one dot per tokenizer, colored by family", z.lx + th.measure(`${M.nRuns} tokenizers`, z.fTotal) + 10, z.ly, z.fNum, th.muted, la, "left");
  } else {
    text(c, `${M.nRuns} tokenizers`, z.lx, z.ly, z.fTotal, th.ink, la, "left");
    text(c, "one dot per tokenizer", z.lx, z.ly + 17, z.fNum, th.muted, la, "left");
  }
  const rows = Math.ceil(M.families.length / z.legCols);
  const top = z.ly + (g.tall ? 24 : 42), pitch = g.tall ? 19 : Math.max(17, 21 * g.s);
  M.families.forEach((f, i) => {
    const col = Math.floor(i / rows), row = i % rows;
    const x = z.lx + col * z.legColW, y = top + row * pitch;
    const a = E(t, 27.5 + 0.09 * i, 28.0 + 0.09 * i);
    dot(c, x + 4.5, y, 4.5, famColor(th, f.slug), a);
    text(c, f.label, x + 16, y + 0.5, z.fLab, th.ink2, a, "left", "middle");
    text(c, String(f.n), x + (g.tall ? z.legColW - 14 : z.legW), y + 0.5, z.fNum, th.muted, a, "right", "middle");
  });
}

/* ------------------------------------------------------------------ the scene object */
const scene = {
  id: "fig2",
  duration: D,
  // rows that stay empty for the whole animation (px, wide composition), measured 2026-11-23: see the engine
  margins: { w: [640, 656, 682, 712, 752, 802, 852, 912, 972, 1052, 1132, 1216], top: [21, 22, 24, 26, 29, 32, 36, 40, 43, 47, 51, 53], bottom: [15, 16, 18, 20, 22, 25, 29, 32, 36, 41, 45, 49] },
  chapters: [
    { id: "resolution", label: "Resolution", t: 0, poster: 4.6 },
    { id: "scope", label: "Scope", t: 5.7, poster: 13.7 },
    { id: "latent", label: "Latent type", t: 14.1, poster: 20.4 },
    { id: "window", label: "Window", t: 20.8, poster: 24.1 },
    { id: "runs", label: "Tokenizers", t: 24.5 },
  ],
  files: ["results_runs.json"],
  caption: "Schematic; tokenizer counts from the benchmark",
  label: "Animation: one spike raster shows the four design choices of a tokenizer. Then the benchmarked tokenizers appear in a grid of latent type by scope.",
  describe(M) {
    const cell = (i) => M.cells[i].n;
    return (
      `A schematic built from synthetic spikes. A raster shows ${N} neurons over 1 second. Resolution: spike counts in 10 millisecond bins replace the single spikes, and then the single spikes return. ` +
      `Scope: first, the row of each neuron becomes a row of tokens, with one token per 100 millisecond window. Then each window of the whole population becomes one column of tokens. ` +
      `Latent type: the tokens spread along a value axis, because a continuous token can take any value. They then move to the nearest of ${KL} codebook levels, and this makes them discrete. ` +
      `Window length: one column of tokens stretches from 100 milliseconds to 1 second. ` +
      `The last picture shows the ${M.nRuns} benchmarked tokenizers as dots. Each dot has the color of its tokenizer family and sits in a grid of latent type by scope. ` +
      `The grid has ${cell(0)} tokenizers that are per-neuron and continuous, ${cell(1)} that are per-neuron and discrete, ${cell(2)} that are population and continuous, and ${cell(3)} that are population and discrete.`
    );
  },
  prepare,
  layout,
  draw,
};
export default scene;
