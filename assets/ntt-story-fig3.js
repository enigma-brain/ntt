// Built from src/story-fig3.js. Edited in place on 2026-11-23 (label and description) and on 2026-11-24
// (panel letters of the camera-ready Figure 3, panels A-E) and 2026-12-01 (panel D curves from the camera-ready plot).
// Story scene for Figure 3, "Reconstruction results". Built to site/assets/ntt-story-fig3.js.
// A raster and its reconstruction side by side, then overlaid; then the two findings of the figure:
// the score rises with the size of the training corpus (panel D; held-out datasets close most of the gap
// already with the medium corpus), and across the zoo (panel E) reconstruction holds on held-out sessions and subjects
// but loses quality on datasets unseen in training (paper: generalization averages 0.84, s.d. 0.05, over
// 47 tokenizers, tex L587). The bars show one tokenizer, the best Conv-VAE, which barely drops.
// Truth:
//   rasters and the corpus-size curves are schematic (synthetic spikes; curve shapes after Figure 3D, no numbers);
//   the four bars are paper values: data/table_s6_recon_regimes.json (appendix table "Reconstruction quality
//   across generalization regimes"), rows with
//   metric_id "spike_count_correlation" (label "Pearson"), tiers xT, xS, xSub, xSrc, first column of the table.
import { E, E5, win, lerp, ramp, mulberry32, rr, text, hair, dot } from "./ntt-story-engine.js";

const NN = 20; //     neurons (rows), sorted by firing rate as in the paper's panel C
const T = 2000; //    ms shown
const TOL = 5; //     ms: a reconstructed spike this close to an original one counts as the same spike
const SEED = 3301;
const D = 24;

const TIERS = ["xT", "xS", "xSub", "xSrc"];
const TIER_WORD = { xT: "time", xS: "session", xSub: "subject", xSrc: "dataset" };
// Fallback used only when the table cannot be loaded. Copied 2026-11-24 from data/table_s6_recon_regimes.json:
// rows[metric_id = "spike_count_correlation"].values.conv_vae_100 for tiers xT, xS, xSub, xSrc (column label "Conv-VAE", HR).
const S6_FALLBACK = { label: "Conv-VAE", hr: true, values: { xT: 0.99, xS: 0.99, xSub: 0.99, xSrc: 0.98 } };
// The two curves over the four corpus sizes of Figure 3D, as positions in the plot: 0.05 + 0.9 * (score - 0.6) / 0.4,
// i.e. the paper's 0.6-1.0 axis. Scores read off the camera-ready Figure 3D (no table gives them):
//   session 0.82 / 0.965 / 0.962 / 0.98, subject 0.89 / 0.98 / 0.983 / 0.99 (drawn as their mean),
//   dataset 0.71 / 0.95 / 0.945 / 0.972. A steep rise from small to medium, flat to full, a small rise with proprietary data.
const CURVE_IN = [0.62, 0.89, 0.89, 0.92]; //   held-out session, subject
const CURVE_SRC = [0.3, 0.84, 0.83, 0.89]; //   held-out dataset: starts lower, closes most of the gap already with the medium corpus
const SIZES = [["small"], ["medium"], ["full"], ["full +", "proprietary"]];

/* ------------------------------------------------------------------ the scene (layout independent) */
function prepare(data) {
  const rnd = mulberry32(SEED);
  const gauss = () => (rnd() + rnd() + rnd() + rnd() - 2) * 1.7;
  const orig = []; // { n, ms, hit }
  const rec = []; //  { n, ms, hit, to } to = ms of the original spike it matches
  for (let n = 0; n < NN; n++) {
    const rate = 3 * Math.pow(34 / 3, n / (NN - 1)); // 3 Hz (top) to 34 Hz (bottom)
    const f = 0.5 + rnd() * 1.5, ph = rnd() * 6.283;
    let lastMs = -10;
    const row = [];
    for (let ms = 4; ms < T - 4; ms++) {
      let r = rate * (1 + 0.5 * Math.sin(6.283 * (ms / T) * f + ph));
      if (Math.abs(ms - 520) < 30 || Math.abs(ms - 1390) < 36) r *= 2.3;
      if (ms - lastMs < 3) continue;
      if (rnd() < r / 1000) { row.push(ms); lastMs = ms; }
    }
    const out = [];
    for (const ms of row) if (rnd() < 0.9) out.push(Math.max(1, Math.min(T - 2, Math.round(ms + gauss() * (rnd() < 0.86 ? 1 : 6)))));
    const extra = Math.round(row.length * 0.07 + rnd());
    for (let i = 0; i < extra; i++) out.push(4 + Math.floor(rnd() * (T - 8)));
    out.sort((a, b) => a - b);
    // one-to-one matching within the tolerance, in time order
    const used = new Array(out.length).fill(false);
    const o = row.map((ms) => ({ n, ms, hit: false }));
    const r2 = out.map((ms) => ({ n, ms, hit: false, to: ms }));
    for (const s of o) {
      let best = -1, bd = TOL + 1;
      for (let j = 0; j < out.length; j++) {
        if (used[j]) continue;
        const d = Math.abs(out[j] - s.ms);
        if (d < bd) { bd = d; best = j; }
      }
      if (best >= 0) { used[best] = true; s.hit = true; r2[best].hit = true; r2[best].to = s.ms; }
    }
    orig.push(...o);
    rec.push(...r2);
  }
  const matched = orig.filter((s) => s.hit).length;

  // appendix reconstruction table: spike-count correlation of the table's first column on the four held-out tiers
  let s6 = S6_FALLBACK, live = false;
  const tab = data && data.files ? data.files["table_s6_recon_regimes.json"] : null;
  try {
    if (tab && tab.columns && tab.rows) {
      const col = tab.columns[0];
      const vals = {};
      for (const tier of TIERS) {
        const row = tab.rows.find((r) => r.metric_id === "spike_count_correlation" && r.tier === tier);
        const v = row && row.values ? row.values[col.tokenizer_id] : null;
        if (typeof v === "number" && isFinite(v)) vals[tier] = v;
      }
      if (TIERS.every((k) => k in vals)) { s6 = { label: col.label || "VAE", hr: col.resolution === "HR", values: vals }; live = true; }
    }
  } catch (err) { /* keep the fallback */ }
  return { orig, rec, matched, s6, live };
}

/* ------------------------------------------------------------------ layout (per size) */
function layout(W, H, M, th) {
  const tall = W < 640;
  const s = tall ? 1 : Math.min(1, W / 1200);
  const fs = (px, min) => Math.max(min, px * (tall ? 0.92 : Math.max(0.8, s)));
  const g = { W, H, tall, s };
  const R = (x, y, w, rp) => ({ x, y, w, rp, h: rp * NN });
  if (tall) {
    const w = W - 60, rp = Math.max(5, Math.floor((H * 0.3) / NN));
    g.A = R(30, Math.round(H * 0.075), w, rp);
    g.B = R(30, Math.round(H * 0.56), w, rp);
    g.M = R(30, Math.round((H - rp * NN) / 2 - 8), w, rp);
    const rs = Math.max(4, Math.floor((H * 0.175) / NN));
    g.S = R(30, Math.round(H * 0.068), w, rs);
    g.P = { x: 62, y: Math.round(H * 0.385), w: W - 62 - 34, h: Math.round(H * 0.185) };
    g.Q = { x: 62, y: Math.round(H * 0.725), w: W - 62 - 34, h: Math.round(H * 0.175) };
  } else {
    const rp = Math.max(6, Math.floor((H * 0.52) / NN)), w = Math.round(W * 0.34), gapAB = Math.round(W * 0.12);
    const y = Math.round((H - rp * NN) / 2 - 8 * s);
    g.A = R(Math.round(W / 2 - gapAB / 2 - w), y, w, rp);
    g.B = R(Math.round(W / 2 + gapAB / 2), y, w, rp);
    g.M = R(Math.round(W / 2 - w / 2), y, w, rp);
    const rs = Math.max(4, Math.floor(rp * 0.85)), ws = Math.round(W * 0.245);
    const top = Math.round(H * 0.255), ph = Math.round(H * 0.47);
    g.S = R(Math.round(W * 0.075), Math.round(top + (ph - rs * NN) / 2), ws, rs);
    g.P = { x: Math.round(W * 0.4), y: top, w: Math.round(W * 0.225), h: ph };
    g.Q = { x: Math.round(W * 0.712), y: top, w: Math.round(W * 0.215), h: ph };
  }
  g.headY = (tall ? Math.min(g.P.y, g.Q.y) : g.P.y) - 0; // per panel: rect.y - headGap
  g.headGap = Math.max(15, 20 * s);
  g.fHead = th.display(fs(22, 16.5));
  g.fLab = th.body(fs(11.5, 10));
  g.fLabB = th.body(fs(12, 10.5), 550);
  g.fVal = th.body(fs(12.5, 10.5), 550);
  g.fNote = th.body(fs(10.5, 9.5));
  g.fTok = th.display(fs(16, 13));
  // corpus-size plot: x of the four sizes, y of a schematic level
  g.px = SIZES.map((_, i) => g.P.x + g.P.w * (0.1 + (0.8 * i) / (SIZES.length - 1)));
  g.py = (v) => g.P.y + g.P.h * (1 - v);
  // bars: centres, width, y of a value in 0..1
  const bw = Math.min(46, g.Q.w * 0.16);
  g.bw = bw;
  g.bx = TIERS.map((_, i) => g.Q.x + g.Q.w * (0.15 + 0.235 * i));
  const qPad = Math.max(14, 18 * s); // room above the line at 1 for the value labels
  g.qy = (v) => g.Q.y + qPad + (g.Q.h - qPad) * (1 - v);
  g.note = M.s6.label; // kept short: it sits under the narrow bars panel
  // the key under the small raster shares a line with the axis labels "0" and "2 s": they leave if it does not fit
  g.legW = ["matched", "missed", "added"].reduce((sum, w) => sum + th.measure(w, g.fLab) + 9, 0) + 32;
  g.legFits = g.legW + 2 * (th.measure("2 s", g.fLab) + 12) < g.S.w;
  // key of the two curves: in the empty corner under them, kept inside the panel
  const keyW = 19 + th.measure("session, subject", g.fLab);
  g.keyX = Math.min(g.P.x + g.P.w * 0.47, g.P.x + g.P.w + 8 - keyW);
  return g;
}

/* ------------------------------------------------------------------ one frame */
const RC = { x: 0, y: 0, w: 0, rp: 0, h: 0 };
function mixRect(out, a, b, u) {
  out.x = lerp(a.x, b.x, u); out.y = lerp(a.y, b.y, u); out.w = lerp(a.w, b.w, u); out.rp = lerp(a.rp, b.rp, u); out.h = out.rp * NN;
  return out;
}
function vtext(c, str, x, y, font, color, a) {
  if (a <= 0.004) return;
  c.save();
  c.translate(x, y);
  c.rotate(-Math.PI / 2);
  text(c, str, 0, 0, font, color, a, "center", "alphabetic");
  c.restore();
}

function draw(c, t, g, th, M) {
  const uo = E5(t, 4.2, 5.8); //  the two rasters move onto each other
  const us = E5(t, 8.0, 9.2); //  the overlay moves to its place on the left
  const back = E(t, 20.6, 21.6); // everything returns to full strength for the closing picture
  const dimS = 1 - 0.5 * E(t, 10.4, 11.2) * (1 - back);
  const dimP = 1 - 0.5 * E(t, 16.6, 17.4) * (1 - back);

  /* ---- the two rasters */
  const ra = mixRect(RC, g.A, g.M, uo);
  if (us > 0) mixRect(ra, g.M, g.S, us);
  const ax = ra.x, ay = ra.y, aw = ra.w, arp = ra.rp, ah = ra.h;
  const rb = mixRect(RC, g.B, g.M, uo);
  if (us > 0) mixRect(rb, g.M, g.S, us);
  const bx = rb.x, by = rb.y, bw = rb.w;
  const tk = Math.max(1.1, lerp(1.6, 1.25, us) * Math.max(0.8, g.s)), thh = arp * 0.64;

  // time axes
  const axA = E(t, 0.2, 1.0) * dimS;
  const axL = (g.legFits ? axA : axA * (1 - E(t, 6.6, 7.1))) * (g.tall ? 1 - win(t, 4.2, 4.6, 5.5, 5.9) : 1);
  hair(c, ax, ay + ah + 6, ax + aw * E5(t, 0.2, 1.2), ay + ah + 6, th.line, axA);
  text(c, "0", ax, ay + ah + 21, g.fLab, th.muted, axL, "left");
  text(c, "2 s", ax + aw, ay + ah + 21, g.fLab, th.muted, axL * E(t, 0.9, 1.4), "right");
  const axB = E(t, 1.2, 1.9) * (1 - E(uo, 0.7, 1));
  if (axB > 0.004) {
    hair(c, bx, by + ah + 6, bx + bw, by + ah + 6, th.line, axB);
    text(c, "0", bx, by + ah + 21, g.fLab, th.muted, axB, "left");
    text(c, "2 s", bx + bw, by + ah + 21, g.fLab, th.muted, axB, "right");
  }

  // original spikes (ink): after the comparison, matched ones stay, missed ones fade to a ghost
  for (let i = 0; i < M.orig.length; i++) {
    const s = M.orig[i], f = s.ms / T;
    let a = E(t, 0.1 + 0.9 * f, 0.45 + 0.9 * f);
    if (a <= 0) continue;
    const sc = E(t, 5.9 + 1.4 * f, 6.25 + 1.4 * f); // the comparison line has passed this spike
    if (!s.hit) a *= 1 - 0.76 * sc;
    const x = ax + f * aw, y = ay + (s.n + 0.5) * arp;
    c.globalAlpha = a * dimS;
    c.fillStyle = th.data;
    c.fillRect(x - tk / 2, y - thh / 2, tk, thh);
    if (s.hit && sc > 0 && sc < 1) { // matched: a brief flash in the highlight color
      const fl = Math.sin(sc * Math.PI);
      c.globalAlpha = fl * dimS;
      c.fillStyle = th.gold;
      c.fillRect(x - tk / 2 - 0.4, y - thh * 0.62, tk + 0.8, thh * 1.24);
    }
  }
  // reconstructed spikes (royal): written behind a cursor, then laid over the original
  c.fillStyle = th.royal;
  for (let i = 0; i < M.rec.length; i++) {
    const s = M.rec[i], f = s.ms / T;
    let a = E(t, 1.5 + 1.9 * f, 1.8 + 1.9 * f);
    if (a <= 0) continue;
    const sc = E(t, 5.9 + 1.4 * f, 6.25 + 1.4 * f);
    let h = thh, x = bx + f * bw;
    if (s.hit) { a *= 1 - sc; x = bx + lerp(f, s.to / T, sc) * bw; } //   lands on its original and merges with it
    else { a *= 1 - 0.42 * sc; h *= 1 - 0.42 * sc; } //                   an added spike stays as a short royal mark
    if (a <= 0.004) continue;
    c.globalAlpha = a * dimS;
    c.fillRect(x - tk / 2, by + (s.n + 0.5) * arp - h / 2, tk, h);
  }
  // reading and writing cursors, the comparison line
  const cur = win(t, 1.35, 1.6, 3.35, 3.65);
  if (cur > 0.004) {
    const f = ramp(t, 1.5, 3.4);
    hair(c, ax + f * aw, ay - 3, ax + f * aw, ay + ah + 3, th.muted, cur * 0.7);
    hair(c, bx + f * bw, by - 3, bx + f * bw, by + ah + 3, th.royal, cur);
  }
  const scan = win(t, 5.75, 5.95, 7.3, 7.55);
  if (scan > 0.004) {
    const f = ramp(t, 5.9, 7.3);
    hair(c, ax + f * aw, ay - 4, ax + f * aw, ay + ah + 4, th.gold, scan, 1.25);
  }

  // tokens between the two rasters (panel A of the figure): raster -> tokens -> raster
  const tg = win(t, 0.9, 1.5, 4.0, 4.6);
  if (tg > 0.004) {
    const cx = (g.A.x + g.A.w + g.B.x) / 2, cy = g.tall ? (g.A.y + g.A.h + g.B.y) / 2 + 6 : g.A.y + g.A.h / 2;
    const q = Math.max(8, 11 * g.s), gp = 3, lv = [2, 5, 4, 3];
    if (!g.tall) {
      for (let i = 0; i < 4; i++) {
        rr(c, cx - q - gp / 2 + (i % 2) * (q + gp), cy - q - gp / 2 + Math.floor(i / 2) * (q + gp), q, q, 2.5);
        c.globalAlpha = tg; c.fillStyle = th.tok[lv[i]]; c.fill();
      }
      const l = (g.B.x - g.A.x - g.A.w) / 2 - q - 14;
      arrow(c, cx - q - 9 - l, cy, cx - q - 9, cy, th.muted, tg * E(t, 1.0, 1.6));
      arrow(c, cx + q + 9, cy, cx + q + 9 + l, cy, th.muted, tg * E(t, 1.3, 1.9));
      text(c, "tokens", cx, cy + q + 24, g.fTok, th.ink2, tg, "center");
    } else {
      const lx = g.A.x + g.A.w * 0.5;
      for (let i = 0; i < 4; i++) {
        rr(c, lx - 2 * q - gp * 1.5 + i * (q + gp), cy - q / 2, q, q, 2.5);
        c.globalAlpha = tg; c.fillStyle = th.tok[lv[i]]; c.fill();
      }
      text(c, "tokens", lx + 2 * q + 14, cy + 1, g.fTok, th.ink2, tg, "left", "middle");
    }
  }

  // names, each keyed by a tick in its colour
  // stacked layout: the name of the reconstruction steps aside while its raster crosses the original
  const nA = E(t, 0.3, 1.0) * dimS, nB = E(t, 1.3, 2.0) * dimS * (g.tall ? 1 - win(t, 4.2, 4.6, 5.5, 5.9) : 1);
  const ny = ay - Math.max(8, g.headGap * 0.6), nyB = by - Math.max(8, g.headGap * 0.6);
  keyed(c, "original", ax, ny, g.fHead, th.ink, th.data, nA, "left");
  keyed(c, "reconstruction", bx + bw, nyB, g.fHead, th.ink, th.royal, nB, "right");
  // what the marks mean once the two are compared
  const lg = E(t, 7.0, 7.6) * dimS;
  if (lg > 0.004) {
    const y = ay + ah + 21, items = [["matched", th.data, 1, 1], ["missed", th.data, 0.24, 1], ["added", th.royal, 0.58, 0.58]];
    let x = ax + aw / 2 - g.legW / 2;
    for (const it of items) {
      c.globalAlpha = lg * it[2]; c.fillStyle = it[1];
      c.fillRect(x, y - 4 - 5 * it[3], 1.6, 10 * it[3]);
      text(c, it[0], x + 9, y, g.fLab, th.muted, lg, "left");
      x += th.measure(it[0], g.fLab) + 9 + 16;
    }
  }

  /* ---- corpus size: schematic curves after panel D */
  const P = g.P, pa = E(t, 8.8, 9.6) * dimP;
  if (pa > 0.004) {
    const x0 = P.x, yb = P.y + P.h;
    hair(c, x0, yb, x0 + P.w * E5(t, 8.8, 9.8), yb, th.line, pa);
    hair(c, x0, yb, x0, yb - P.h * E5(t, 8.8, 9.8), th.line, pa);
    if (t > 9.6) { c.globalAlpha = pa * E(t, 9.6, 9.9); c.strokeStyle = th.line; c.lineWidth = 1; c.beginPath(); c.moveTo(x0 - 3.5, P.y + 6.5); c.lineTo(x0 + 0.5, P.y); c.lineTo(x0 + 4.5, P.y + 6.5); c.stroke(); }
    text(c, "corpus size", x0, P.y - g.headGap, g.fHead, th.ink, pa, "left");
    vtext(c, "reconstruction score", x0 - 9, P.y + P.h / 2, g.fLab, th.ink2, pa * E(t, 9.2, 9.9));
    for (let i = 0; i < SIZES.length; i++) {
      const la = pa * E(t, 9.2 + 0.1 * i, 9.8 + 0.1 * i);
      hair(c, g.px[i], yb, g.px[i], yb + 3, th.line, la);
      for (let k = 0; k < SIZES[i].length; k++) text(c, SIZES[i][k], g.px[i], yb + 16 + k * 12, g.fLab, th.muted, la, "center");
    }
    const cIn = th.pal.tiers.xS, cSrc = th.pal.tiers.xSrc;
    curve(c, g, CURVE_IN, E(t, 10.3, 12.0) * 3, cIn, pa);
    curve(c, g, CURVE_SRC, E(t, 12.0, 13.8) * 3, cSrc, pa);
    // key in the empty corner under the curves
    const kx = g.keyX, ky = g.py(0.4), k1 = pa * E(t, 11.6, 12.3), k2 = pa * E(t, 13.2, 13.9);
    text(c, "held-out", kx, ky, g.fNote, th.muted, k1, "left");
    hair(c, kx, ky + 12, kx + 13, ky + 12, cIn, k1, 2);
    text(c, "session, subject", kx + 19, ky + 16, g.fLab, th.ink2, k1, "left");
    hair(c, kx, ky + 28, kx + 13, ky + 28, cSrc, k2, 2);
    text(c, "dataset", kx + 19, ky + 32, g.fLab, th.ink2, k2, "left");
    // the gap at the small corpus
    const ga = pa * E(t, 13.6, 14.2);
    if (ga > 0.004) {
      const gx = g.px[0] - 9, y1 = g.py(CURVE_IN[0]) + 5, y2 = g.py(CURVE_SRC[0]) - 5;
      hair(c, gx, y1, gx, y1 + (y2 - y1) * E5(t, 13.6, 14.3), th.gold, ga, 1.25);
      hair(c, gx - 3, y1, gx + 3, y1, th.gold, ga, 1.25);
      hair(c, gx - 3, y2, gx + 3, y2, th.gold, ga * E(t, 14.1, 14.4), 1.25);
    }
    text(c, "after Figure 3D", P.x + P.w, P.y - g.headGap, g.fNote, th.muted, pa * E(t, 9.6, 10.2), "right");
  }
  // the score leaves the overlay and becomes the first point of the curve
  const tr = t > 9.2 && t < 10.5 ? E5(t, 9.45, 10.35) : -1;
  if (tr >= 0) {
    const sx = g.S.x + g.S.w / 2, sy = g.S.y + g.S.h / 2, ex = g.px[0], ey = g.py(CURVE_IN[0]);
    const mx = (sx + ex) / 2, my = Math.min(sy, ey) - P.h * 0.35, v = 1 - tr;
    const cxm = g.tall ? Math.min(sx, ex) - 40 : mx, cym = g.tall ? (sy + ey) / 2 : my;
    dot(c, v * v * sx + 2 * v * tr * cxm + tr * tr * ex, v * v * sy + 2 * v * tr * cym + tr * tr * ey, 4.5 * E(t, 9.2, 9.5), th.pal.tiers.xS, 1 - E(t, 10.35, 10.5));
  }

  /* ---- held-out tiers: four bars with the paper's values */
  const Q = g.Q, qa = E(t, 14.6, 15.4);
  if (qa > 0.004) {
    const yb = Q.y + Q.h, xl = Q.x;
    const grow = E5(t, 14.6, 15.6);
    for (const v of [0, 0.5, 1]) {
      hair(c, xl, g.qy(v), xl + Q.w * grow, g.qy(v), v === 0 ? th.line : th.grid, qa);
      text(c, v === 0.5 ? "0.5" : String(v), xl - 6, g.qy(v) + 0.5, g.fLab, th.muted, qa, "right", "middle");
    }
    text(c, "held-out tiers", xl, Q.y - g.headGap, g.fHead, th.ink, qa, "left");
    vtext(c, "spike-count correlation", xl - (g.tall ? 30 : Math.max(26, 32 * g.s)), Q.y + Q.h / 2, g.fLab, th.ink2, qa * E(t, 15.0, 15.7));
    text(c, g.note, xl, yb + 46, g.fNote, th.muted, qa * E(t, 15.4, 16.1), "left");
    for (let i = 0; i < TIERS.length; i++) {
      const id = TIERS[i], v = M.s6.values[id], x = g.bx[i], col = th.pal.tiers[id];
      const la = qa * E(t, 15.2 + 0.1 * i, 15.8 + 0.1 * i);
      text(c, id, x, yb + 16, g.fLabB, th.ink2, la, "center");
      text(c, TIER_WORD[id], x, yb + 29, g.fNote, th.muted, la, "center");
      // a point of the curves travels here and becomes the top of the bar
      const ut = E5(t, 15.3 + 0.16 * i, 16.4 + 0.16 * i), ub = E5(t, 16.5 + 0.15 * i, 17.6 + 0.15 * i);
      const top = g.qy(v);
      if (ub > 0) {
        const hgt = (yb - top) * ub;
        rr2(c, x - g.bw / 2, yb - hgt, g.bw, hgt, 3);
        c.globalAlpha = qa; c.fillStyle = col; c.fill();
      }
      if (ut > 0 && ub < 1) {
        const sx = g.px[3], sy = g.py(i < 3 ? CURVE_IN[3] : CURVE_SRC[3]);
        const mx = g.tall ? Math.max(sx, x) + 26 : (sx + x) / 2, my = g.tall ? (sy + top) / 2 : Math.max(sy, top) + Q.h * 0.16, w = 1 - ut;
        dot(c, w * w * sx + 2 * w * ut * mx + ut * ut * x, w * w * sy + 2 * w * ut * my + ut * ut * top, 4.5, col, (1 - E(ub, 0.75, 1)) * E(ut, 0, 0.1));
      }
      text(c, v.toFixed(2), x, top - 7, g.fVal, th.ink, qa * E(t, 17.6 + 0.12 * i, 18.2 + 0.12 * i), "center");
    }
    // the within-session reference carried across, and the drop on held-out datasets
    const ref = E5(t, 18.6, 19.6), yT = g.qy(M.s6.values.xT), ySrc = g.qy(M.s6.values.xSrc);
    if (ref > 0) {
      c.save();
      c.setLineDash([3, 3]);
      const xs = g.bx[0] + g.bw / 2 + 3, xe = g.bx[3] + g.bw / 2 + 12, xr = xs + (xe - xs) * ref;
      // the line steps around the value label of the last bar when the two are close
      const half = ySrc - yT < 28 ? th.measure(M.s6.values.xSrc.toFixed(2), g.fVal) / 2 + 4 : 0;
      if (half > 0) {
        hair(c, xs, yT, Math.min(xr, g.bx[3] - half), yT, th.muted, qa);
        if (xr > g.bx[3] + half) hair(c, g.bx[3] + half, yT, xr, yT, th.muted, qa);
      } else hair(c, xs, yT, xr, yT, th.muted, qa);
      c.restore();
    }
    const dr = E(t, 19.4, 20.1);
    if (dr > 0.004 && ySrc - yT > 5) {
      const x = g.bx[3] + g.bw / 2 + 12;
      hair(c, x, yT + 2, x, yT + 2 + (ySrc - yT - 2) * E5(t, 19.4, 20.2), th.gold, dr, 1.5);
      hair(c, x - 4, ySrc, x + 0.5, ySrc, th.gold, dr * E(t, 20.0, 20.3), 1.5);
    }
  }
}

// bar with rounded data end (top), square at the baseline
function rr2(c, x, y, w, h, r) {
  const q = Math.max(0, Math.min(r, w / 2, h));
  c.beginPath();
  c.moveTo(x, y + h);
  c.lineTo(x, y + q);
  c.arcTo(x, y, x + q, y, q);
  c.lineTo(x + w - q, y);
  c.arcTo(x + w, y, x + w, y + q, q);
  c.lineTo(x + w, y + h);
  c.closePath();
}
function arrow(c, x0, y0, x1, y1, color, a) {
  if (a <= 0.004) return;
  hair(c, x0, y0, x1, y1, color, a);
  c.beginPath(); c.moveTo(x1 - 5, y1 - 3.5); c.lineTo(x1 + 0.5, y1 + 0.5); c.lineTo(x1 - 5, y1 + 4.5); c.stroke();
}
// a name with a small tick in the colour of its marks
function keyed(c, str, x, y, font, color, mark, a, align) {
  if (a <= 0.004) return;
  c.font = font;
  const w = c.measureText(str).width, left = align === "right" ? x - w : x + 9;
  c.globalAlpha = a; c.fillStyle = mark;
  c.fillRect(left - 9, y - 12, 1.8, 13);
  text(c, str, left, y, font, color, a, "left");
}
// polyline through the four sizes, drawn up to `prog` segments, with a point at each size it has reached
function curve(c, g, vals, prog, color, a) {
  if (a <= 0.004 || prog <= 0) return;
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = 2;
  c.beginPath();
  c.moveTo(g.px[0], g.py(vals[0]));
  for (let i = 1; i < vals.length; i++) {
    const u = Math.min(1, prog - (i - 1));
    if (u <= 0) break;
    c.lineTo(lerp(g.px[i - 1], g.px[i], u), lerp(g.py(vals[i - 1]), g.py(vals[i]), u));
  }
  c.stroke();
  for (let i = 0; i < vals.length; i++) {
    const u = i === 0 ? 1 : Math.min(1, Math.max(0, (prog - (i - 1) - 0.85) / 0.15));
    if (u > 0) { dot(c, g.px[i], g.py(vals[i]), 5.5 * u, g.bgc || "#fff", a); dot(c, g.px[i], g.py(vals[i]), 4 * u, color, a); }
  }
}

/* ------------------------------------------------------------------ the scene object */
const scene = {
  id: "fig3",
  duration: D,
  aspect: { wide: 2.35, tall: 0.68 },
  // rows that stay empty for the whole animation (px, wide composition), measured 2026-11-23: see the engine
  margins: { w: [640, 656, 682, 712, 752, 802, 852, 912, 972, 1052, 1132, 1216], top: [40, 43, 46, 49, 53, 59, 64, 66, 77, 82, 87, 93], bottom: [27, 30, 32, 37, 41, 47, 51, 60, 65, 76, 84, 94] },
  chapters: [
    { id: "compare", label: "Compare", t: 0, poster: 4.0 },
    { id: "overlay", label: "Overlay", t: 4.2, poster: 7.9 },
    { id: "corpus", label: "Corpus size", t: 8.0, poster: 14.5 },
    { id: "tiers", label: "Held-out tiers", t: 14.6 },
  ],
  files: ["table_s6_recon_regimes.json"],
  caption: "Schematic; bar values from the appendix generalization table",
  label: "Animation: a spike raster moves over its reconstruction. Then two plots show the reconstruction score against the size of the training corpus, and for the four held-out tiers.",
  describe(M) {
    const v = M.s6.values;
    return (
      `A schematic built from synthetic spikes. A raster of ${NN} neurons over 2 seconds appears next to its reconstruction from tokens. Then the reconstruction moves over the original. ` +
      `Spikes that match land together, missed spikes fade, and added spikes stay as short marks. ` +
      `Next, a schematic plot after Figure 3D shows that the reconstruction score rises steeply from the small to the medium corpus and then levels off. The curve for held-out datasets starts lower and closes most of the gap already with the medium corpus. The largest condition adds 5.5 billion spikes from proprietary, unreleased datasets. ` +
      `The last picture adds four bars with values from the paper's appendix table "Reconstruction quality across generalization regimes". The bars show the spike-count correlation of the ${M.s6.label} tokenizer on the four held-out tiers: ` +
      `${v.xT.toFixed(2)} on held-out time, ${v.xS.toFixed(2)} on held-out sessions, ${v.xSub.toFixed(2)} on held-out subjects and ${v.xSrc.toFixed(2)} on held-out datasets. ` +
      `This tokenizer barely drops; across the whole zoo, the paper's generalization score, the retention on datasets unseen in training, averages 0.84 (s.d. 0.05) over 47 tokenizers.`
    );
  },
  prepare,
  layout(W, H, M, th) { const g = layout(W, H, M, th); g.bgc = th.bg; return g; },
  draw,
};
export default scene;
