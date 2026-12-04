// Built from src/story-fig4.js. Edited in place on 2026-11-23 (labels and description).
// Story scene for Figure 4, "Decoding from tokens". Built to site/assets/ntt-story-fig4.js.
// One behaviour decoder, three inputs. Spike times go in and cursor velocity comes out; a reach (true and
// decoded) draws itself. Then the input is swapped: the spikes become the tokens of a frozen single-unit
// tokenizer, then of a frozen population tokenizer, and the same reach is decoded again. Each input leaves
// one bar: the held-out test R2 of Figure 4A.
// Truth:
//   the raster, the tokens and the reach trajectories are schematic (synthetic; the three decoded
//   trajectories carry the same amount of error, they are not the decoder's output);
//   the three bars are paper values: data/poyo_means.json (status paper_table),
//   panels[id = "a"].conditions[x = "full"].values.{baseline, single_unit, pop_level}
//   ("Single-session scratch decoding", full-data test R2, mean over n_sessions = 8 sessions and 2 seeds);
//   colours follow methods[].color_key of the same file (family colours of the palette).
import { E, E5, lerp, mulberry32, rr, text, hair, dot, bez } from "./ntt-story-engine.js";

const NN = 10; //   neurons (rows)
const T = 1000; //  ms shown
const NW = 10; //   windows of 100 ms
const KP = 4; //    population tokens per window (drawn)
const NS = 40; //   samples per reach
const SEED = 4407;
const D = 23;

const IDS = ["baseline", "single_unit", "pop_level"];
const NAME = { baseline: "spike times", single_unit: "single-unit tokens", pop_level: "population tokens" };
// Fallback used only when the file cannot be loaded. Copied 2026-11-10 from data/poyo_means.json:
// panels[0] (id "a").conditions[1] (x "full").values, panels[0].n_sessions, panels[0].seeds.length, methods[].color_key.
const POYO_FALLBACK = {
  values: { baseline: 0.8476, single_unit: 0.8365, pop_level: 0.8261 },
  colors: { baseline: "poisson-baseline", single_unit: "conv-vae", pop_level: "perceiver-ldns" },
  sessions: 8,
  seeds: 2,
};
// timeline (seconds), one entry per input
const IN = [0.1, 8.0, 13.7]; //    the input appears
const WIRE = [1.3, 9.5, 15.2]; //  its wire reaches the decoder
const DEC = [3.6, 10.3, 16.0]; //  the decoded reach draws
const MARK = [6.3, 12.8, 18.5]; // the score leaves the reach and becomes a bar
const CLOSE = 20.4;

/* ------------------------------------------------------------------ the scene (layout independent) */
function prepare(data) {
  const rnd = mulberry32(SEED);
  // spikes
  const spikes = []; // { n, ms }
  const count = [];
  for (let n = 0; n < NN; n++) {
    const rate = 9 + rnd() * 22, f = 0.6 + rnd() * 1.4, ph = rnd() * 6.283;
    const row = new Array(NW).fill(0);
    let last = -10;
    for (let ms = 6; ms < T - 6; ms++) {
      let r = rate * (1 + 0.7 * Math.sin(6.283 * (ms / T) * f + ph));
      if (Math.abs(ms - 430) < 45) r *= 2.1;
      if (ms - last < 4) continue;
      if (rnd() < r / 1000) { spikes.push({ n, ms }); last = ms; row[Math.floor(ms / (T / NW))]++; }
    }
    count.push(row);
  }
  // single-unit tokens: one level per neuron and window, from the spike count of that window
  const unit = count.map((row) => row.map((k) => (k === 0 ? 0 : Math.min(6, k + (k > 3 ? 1 : 0)))));
  // population tokens: KP levels per window, seeded around the population count of that window
  const pop = [];
  for (let k = 0; k < KP; k++) {
    const row = [];
    for (let w = 0; w < NW; w++) {
      let tot = 0;
      for (let n = 0; n < NN; n++) tot += count[n][w];
      row.push(Math.max(1, Math.min(6, Math.round(0.4 + tot / 9 + (rnd() - 0.5) * 4.4))));
    }
    pop.push(row);
  }
  // three centre-out reaches (unit circle coordinates): true path and one decoded path per input
  const angles = [-0.72, 1.62, 3.3];
  const reaches = angles.map((a, j) => {
    const ex = Math.cos(a), ey = Math.sin(a), bend = (j % 2 ? -1 : 1) * 0.13;
    const tx = [], ty = [];
    for (let i = 0; i <= NS; i++) {
      const u = i / NS, v = 1 - u;
      // quadratic curve with a sideways control point
      const cxp = ex * 0.5 - ey * bend, cyp = ey * 0.5 + ex * bend;
      tx.push(2 * v * u * cxp + u * u * ex);
      ty.push(2 * v * u * cyp + u * u * ey);
    }
    const dec = IDS.map(() => {
      const f1 = 1.1 + rnd() * 0.8, f2 = 2.6 + rnd() * 1.2, p1 = rnd() * 6.283, p2 = rnd() * 6.283;
      const a1 = 0.05 + rnd() * 0.02, a2 = 0.022 + rnd() * 0.012, end = (rnd() - 0.5) * 0.09, along = (rnd() - 0.5) * 0.07;
      const dx = [], dy = [];
      for (let i = 0; i <= NS; i++) {
        const u = i / NS, env = Math.sin(Math.PI * Math.min(1, u * 1.04)) * 0.9 + u * 0.1;
        const off = (a1 * Math.sin(6.283 * f1 * u + p1) + a2 * Math.sin(6.283 * f2 * u + p2)) * env + end * u * u;
        dx.push(tx[i] - ey * off + ex * along * u * u);
        dy.push(ty[i] + ex * off + ey * along * u * u);
      }
      return { x: dx, y: dy };
    });
    return { ex, ey, tx, ty, dec };
  });

  // Figure 4A, full data: one value per input
  let poyo = POYO_FALLBACK, live = false;
  const file = data && data.files ? data.files["poyo_means.json"] : null;
  try {
    if (file && file.panels) {
      const panel = file.panels.find((p) => p.id === "a");
      const cond = panel && panel.conditions.find((q) => q.x === "full");
      const vals = {}, cols = {};
      for (const id of IDS) {
        const v = cond && cond.values ? cond.values[id] : null;
        if (typeof v === "number" && isFinite(v)) vals[id] = v;
        const m = (file.methods || []).find((q) => q.id === id);
        cols[id] = (m && m.color_key) || POYO_FALLBACK.colors[id];
      }
      if (IDS.every((k) => k in vals)) {
        poyo = { values: vals, colors: cols, sessions: panel.n_sessions || POYO_FALLBACK.sessions, seeds: (panel.seeds && panel.seeds.length) || POYO_FALLBACK.seeds };
        live = true;
      }
    }
  } catch (err) { /* keep the fallback */ }
  return { spikes, unit, pop, reaches, poyo, live };
}

/* ------------------------------------------------------------------ layout (per size) */
function layout(W, H, M, th) {
  const tall = W < 640;
  const s = tall ? 1 : Math.min(1, W / 1200);
  const fs = (px, min) => Math.max(min, px * (tall ? 0.92 : Math.max(0.8, s)));
  const g = { W, H, tall, s };
  g.fHead = th.display(fs(22, 16.5));
  g.fName = th.display(fs(20, 15.5));
  g.fLab = th.body(fs(11.5, 10));
  g.fLabB = th.body(fs(12, 10.5), 500);
  g.fVal = th.body(fs(12.5, 10.5), 550);
  g.fNote = th.body(fs(10.5, 9.5));
  let ys, w, x, rp;
  if (tall) {
    rp = Math.max(4, Math.floor((H * 0.082) / NN)); w = Math.round(W * 0.335); x = 22;
    ys = [0.118, 0.272, 0.426].map((f) => Math.round(H * f));
    g.dec = { x: Math.round(W * 0.475), w: Math.round(W * 0.095), cy: ys[1], hl: Math.round(H * 0.26), hr: Math.round(H * 0.12), dy: Math.round(H * 0.07) };
    g.reach = { cx: Math.round(W * 0.795), cy: ys[1], r: Math.round(W * 0.15) };
    g.Q = { x: 24, w: W - 24 - 62, ys: [0.652, 0.742, 0.832].map((f) => Math.round(H * f)), head: Math.round(H * 0.585), axis: Math.round(H * 0.885) };
  } else {
    rp = Math.max(5, Math.floor((H * 0.18) / NN)); w = Math.round(W * 0.2); x = Math.round(W * 0.05);
    ys = [0.232, 0.497, 0.762].map((f) => Math.round(H * f));
    g.dec = { x: Math.round(W * 0.322), w: Math.round(W * 0.06), cy: ys[1], hl: Math.round(H * 0.46), hr: Math.round(H * 0.2), dy: Math.round(H * 0.115) };
    g.reach = { cx: Math.round(W * 0.575), cy: ys[1], r: Math.round(H * 0.215) };
    g.Q = { x: Math.round(W * 0.735), w: Math.round(W * 0.185), ys, head: Math.round(H * 0.1), axis: Math.round(Math.min(H * 0.868, H - 52)) };
  }
  g.rp = rp;
  g.In = ys.map((cy) => ({ x, y: Math.round(cy - (rp * NN) / 2), w, h: rp * NN, cy }));
  g.bh = Math.max(10, Math.round(16 * (tall ? 0.8 : Math.max(0.8, s))));
  g.qx = (v) => g.Q.x + g.Q.w * v;
  g.note1 = "Single-session decoding, full data";
  g.note2 = `Mean of ${M.poyo.sessions} sessions, ${M.poyo.seeds} seeds`;
  g.bgc = th.bg;
  // "cursor velocity" is set over the arrow, or over the reach where the arrow is shorter than the words
  g.outAbove = tall || th.measure("cursor velocity", g.fLab) > g.reach.cx - g.reach.r - 14 - (g.dec.x + g.dec.w + 10) - 6;
  // "frozen tokenizer" shares a line with the name of the input: it is dropped where the two do not fit
  g.noteFits = 9 + th.measure(NAME.pop_level, g.fName) + 12 + th.measure("frozen tokenizer", g.fNote) < w;
  // color of each input: spike times are recorded data (the data blue), then the family colors named in the data file
  g.col = IDS.map((id) => (id === "baseline" ? th.data : th.pal.families[M.poyo.colors[id]] || th.royal));
  return g;
}

/* ------------------------------------------------------------------ one frame */
const P = [0, 0];
function rectMix(out, a, b, u) {
  out.x = lerp(a.x, b.x, u); out.y = lerp(a.y, b.y, u); out.w = a.w; out.h = a.h;
  return out;
}
const RC = { x: 0, y: 0, w: 0, h: 0 };
function raster(c, M, g, R, color, alpha, t0, t) {
  if (alpha <= 0.004) return;
  const tk = g.tall ? 1.1 : Math.max(1.15, 1.5 * g.s), hh = g.rp * 0.64;
  c.fillStyle = color;
  for (let i = 0; i < M.spikes.length; i++) {
    const sp = M.spikes[i], f = sp.ms / T;
    const a = t0 == null ? 1 : E(t, t0 + 1.2 * f, t0 + 0.35 + 1.2 * f);
    if (a <= 0.004) continue;
    c.globalAlpha = a * alpha;
    c.fillRect(R.x + f * R.w - tk / 2, R.y + (sp.n + 0.5) * g.rp - hh / 2, tk, hh);
  }
}
// ticks of the copied raster, leaving column by column while the tokens take their place
function rasterLeaving(c, M, g, R, color, alpha, t, t0) {
  if (alpha <= 0.004) return;
  const tk = g.tall ? 1.1 : Math.max(1.15, 1.5 * g.s), hh = g.rp * 0.64;
  c.fillStyle = color;
  for (let i = 0; i < M.spikes.length; i++) {
    const sp = M.spikes[i], f = sp.ms / T, w = Math.floor(f * NW);
    const a = 1 - E(t, t0 + 0.06 * w, t0 + 0.45 + 0.06 * w);
    if (a <= 0.004) continue;
    c.globalAlpha = a * alpha;
    c.fillRect(R.x + f * R.w - tk / 2, R.y + (sp.n + 0.5) * g.rp - hh / 2, tk, hh);
  }
}
function tokens(c, th, g, R, lv, rows, alpha, t, t0) {
  if (alpha <= 0.004) return;
  const gp = g.tall ? 1.5 : 2.5, cw = (R.w - (NW - 1) * gp) / NW;
  const rgap = rows === NN ? (g.rp >= 7 ? 2 : 1) : gp, ch = (R.h - (rows - 1) * rgap) / rows;
  for (let w = 0; w < NW; w++) {
    const a = E(t, t0 + 0.06 * w, t0 + 0.5 + 0.06 * w);
    if (a <= 0.004) continue;
    for (let r = 0; r < rows; r++) {
      const l = lv[r][w];
      rr(c, R.x + w * (cw + gp), R.y + r * (ch + rgap), cw, ch, Math.min(2.5, ch / 2.5));
      c.globalAlpha = a * alpha;
      if (l === 0) { c.strokeStyle = th.line; c.lineWidth = 1; c.stroke(); }
      else { c.fillStyle = th.tok[l]; c.fill(); }
    }
  }
}
function keyed(c, str, x, y, font, color, mark, a) {
  if (a <= 0.004) return;
  c.globalAlpha = a; c.fillStyle = mark;
  c.fillRect(x, y - 12, 1.8, 13);
  text(c, str, x + 9, y, font, color, a, "left");
}
// polyline through the first `prog` of a sampled path (unit coordinates -> panel)
function path(c, xs, ys, cx, cy, r, prog, color, a, lw) {
  if (a <= 0.004 || prog <= 0) return;
  const n = prog * NS, k = Math.floor(n), fr = n - k;
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = lw;
  c.beginPath();
  c.moveTo(cx + xs[0] * r, cy + ys[0] * r);
  for (let i = 1; i <= k && i <= NS; i++) c.lineTo(cx + xs[i] * r, cy + ys[i] * r);
  if (k < NS && fr > 0) c.lineTo(cx + lerp(xs[k], xs[k + 1], fr) * r, cy + lerp(ys[k], ys[k + 1], fr) * r);
  c.stroke();
  P[0] = k < NS ? cx + lerp(xs[k], xs[k + 1], fr) * r : cx + xs[NS] * r;
  P[1] = k < NS ? cy + lerp(ys[k], ys[k + 1], fr) * r : cy + ys[NS] * r;
}
function trapezoid(c, x, cy, w, hl, hr, r) {
  c.beginPath();
  c.moveTo(x + w / 2, cy - (hl + hr) / 4);
  c.arcTo(x + w, cy - hr / 2, x + w, cy + hr / 2, r);
  c.arcTo(x + w, cy + hr / 2, x, cy + hl / 2, r);
  c.arcTo(x, cy + hl / 2, x, cy - hl / 2, r);
  c.arcTo(x, cy - hl / 2, x + w, cy - hr / 2, r);
  c.closePath();
}

function draw(c, t, g, th, M) {
  const back = E(t, CLOSE, CLOSE + 0.9); // everything returns to full strength for the closing picture
  // how present each input is: full while it is the one being decoded, quiet afterwards
  const act = IDS.map((_, m) => (m < 2 ? 1 - 0.62 * E(t, IN[m + 1] - 0.2, IN[m + 1] + 0.8) * (1 - back) : 1));
  const D0 = g.dec, RE = g.reach, Q = g.Q;

  /* ---- the three inputs */
  // spike times, written from left to right
  const R0 = g.In[0];
  raster(c, M, g, R0, th.data, act[0], IN[0], t);
  keyed(c, NAME.baseline, R0.x, R0.y - 9, g.fName, th.ink, g.col[0], E(t, 0.3, 1.0) * act[0]);
  for (let m = 1; m < 3; m++) {
    const R = g.In[m], t0 = IN[m];
    const slide = E5(t, t0, t0 + 1.0);
    if (t < t0) continue;
    // the same spikes again: a copy of the raster slides out from under the input above, takes its place
    // and becomes tokens (it is clipped to the space below that input, so the two never overprint)
    const from = g.In[m - 1], yc = from.y + from.h + 3;
    rectMix(RC, from, R, slide);
    c.save();
    c.beginPath();
    c.rect(0, yc, g.W, g.H - yc);
    c.clip();
    rasterLeaving(c, M, g, RC, th.data, 0.8 * act[m], t, t0 + 1.0);
    c.restore();
    tokens(c, th, g, R, m === 1 ? M.unit : M.pop, m === 1 ? NN : KP, act[m], t, t0 + 1.05);
    const na = E(t, t0 + 0.9, t0 + 1.6) * act[m];
    keyed(c, NAME[IDS[m]], R.x, R.y - 9, g.fName, th.ink, g.col[m], na);
    if (g.noteFits) text(c, "frozen tokenizer", R.x + R.w, R.y - 9, g.fNote, th.muted, na * E(t, t0 + 1.3, t0 + 2.0), "right");
  }

  /* ---- wires into the decoder */
  for (let m = 0; m < 3; m++) {
    const u = E5(t, WIRE[m], WIRE[m] + 0.8);
    if (u <= 0) continue;
    const R = g.In[m], x0 = R.x + R.w + (g.tall ? 6 : 10), y0 = R.cy, x1 = D0.x - 1, y1 = D0.cy + (m - 1) * D0.dy, mx = (x0 + x1) / 2;
    c.globalAlpha = act[m]; c.strokeStyle = th.muted; c.lineWidth = 1;
    c.beginPath();
    c.moveTo(x0, y0);
    const n = Math.max(1, Math.round(20 * u));
    for (let i = 1; i <= n; i++) { bez(P, x0, y0, mx, y0, mx, y1, x1, y1, (i / n) * u); c.lineTo(P[0], P[1]); }
    c.stroke();
  }

  /* ---- the decoder */
  const da = E(t, 1.7, 2.5);
  if (da > 0.004) {
    trapezoid(c, D0.x, D0.cy, D0.w, D0.hl, D0.hr, 5);
    c.globalAlpha = da; c.fillStyle = th.mix(th.rgb.bg, th.rgb.royalDeep, th.dark ? 0.14 : 0.05); c.fill();
    c.strokeStyle = th.royalDeep; c.lineWidth = 1.25; c.stroke();
    text(c, "decoder", D0.x + D0.w / 2, D0.cy + D0.hl / 2 + Math.max(18, 24 * g.s), g.fName, th.ink2, da, "center");
  }
  // out: cursor velocity
  const oa = E(t, 2.3, 3.0);
  if (oa > 0.004) {
    const x0 = D0.x + D0.w + (g.tall ? 5 : 10), x1 = RE.cx - RE.r - (g.tall ? 6 : 14), y = D0.cy;
    const xe = lerp(x0, x1, E5(t, 2.3, 3.1));
    hair(c, x0, y, xe, y, th.muted, oa);
    c.beginPath(); c.moveTo(xe - 5, y - 3.5); c.lineTo(xe + 0.5, y + 0.5); c.lineTo(xe - 5, y + 4.5); c.stroke();
    if (g.outAbove) text(c, "cursor velocity", RE.cx, RE.cy - RE.r - 16, g.fLab, th.muted, oa, "center");
    else text(c, "cursor velocity", (x0 + x1) / 2, y - 10, g.fLab, th.muted, oa, "center");
  }

  /* ---- the reach: start, targets, the true path and one decoded path per input */
  const pa = E(t, 2.7, 3.4);
  if (pa > 0.004) {
    const cx = RE.cx, cy = RE.cy, r = RE.r, sq = g.tall ? 6 : 8;
    for (let k = 0; k < 8; k++) {
      const a = (k * Math.PI) / 4 + 0.063; // eight targets on a ring, as in a centre-out task
      rr(c, cx + Math.cos(a) * r - sq / 2, cy + Math.sin(a) * r - sq / 2, sq, sq, 2);
      c.globalAlpha = pa * E(t, 2.7 + 0.05 * k, 3.2 + 0.05 * k); c.strokeStyle = th.line; c.lineWidth = 1; c.stroke();
    }
    const tStart = DEC[0] - 0.25;
    for (let j = 0; j < M.reaches.length; j++) {
      const rc = M.reaches[j];
      // the target of this reach
      const ta = E(t, tStart + 0.75 * j - 0.3, tStart + 0.75 * j + 0.1);
      if (ta > 0.004) {
        rr(c, cx + rc.ex * r - sq / 2, cy + rc.ey * r - sq / 2, sq, sq, 2);
        c.globalAlpha = pa * ta; c.fillStyle = g.bgc; c.fill(); c.strokeStyle = th.ink2; c.lineWidth = 1.25; c.stroke();
      }
      for (let m = 0; m < 3; m++) {
        const u = E5(t, DEC[m] + 0.75 * j, DEC[m] + 0.75 * j + 0.95);
        if (u <= 0) continue;
        // earlier inputs step back while the next one is decoded
        const quiet = m < 2 ? 1 - 0.7 * E(t, DEC[m + 1] - 0.5, DEC[m + 1] + 0.2) * (1 - back) : 1;
        path(c, rc.dec[m].x, rc.dec[m].y, cx, cy, r, u, g.col[m], pa * quiet * 0.95, g.tall ? 1.5 : 1.9);
        if (u < 1) dot(c, P[0], P[1], 2.6, g.col[m], pa);
      }
      path(c, rc.tx, rc.ty, cx, cy, r, E5(t, tStart + 0.75 * j, tStart + 0.75 * j + 0.95), th.ink, pa, 1.15);
    }
    dot(c, cx, cy, 3.4, g.bgc, pa); dot(c, cx, cy, 2.4, th.ink, pa);
    // key
    const ky = cy + r + (g.tall ? 24 : 34), ka = pa * E(t, DEC[0] - 0.2, DEC[0] + 0.5);
    const w1 = th.measure("true", g.fLab), w2 = th.measure("decoded", g.fLab), kw = 16 + w1 + 16 + 16 + w2, kx = cx - kw / 2;
    hair(c, kx, ky - 4, kx + 11, ky - 4, th.ink, ka, 1.15);
    text(c, "true", kx + 16, ky, g.fLab, th.muted, ka, "left");
    // the decoded swatch takes the colour of the input being decoded
    for (let m = 0; m < 3; m++) hair(c, kx + 32 + w1, ky - 4 + (m - 1) * 3.5 * E(t, DEC[1] - 0.3, DEC[1] + 0.3), kx + 43 + w1, ky - 4 + (m - 1) * 3.5 * E(t, DEC[1] - 0.3, DEC[1] + 0.3), g.col[m], ka * (m === 0 ? 1 : E(t, DEC[m] - 0.3, DEC[m] + 0.3)), 1.9);
    text(c, "decoded", kx + 48 + w1, ky, g.fLab, th.muted, ka, "left");
  }

  /* ---- the result: one bar per input, values of Figure 4A */
  const qa = E(t, MARK[0] - 0.5, MARK[0] + 0.3);
  if (qa > 0.004) {
    const top = Q.ys[0] - g.bh / 2 - (g.tall ? 20 : 26), grow = E5(t, MARK[0] - 0.5, MARK[0] + 0.6);
    for (const v of [0, 0.5, 1]) {
      hair(c, g.qx(v), Q.axis, g.qx(v), Q.axis - (Q.axis - top) * grow, v === 0 ? th.line : th.grid, qa);
      text(c, v === 0.5 ? "0.5" : String(v), g.qx(v), Q.axis + 15, g.fLab, th.muted, qa, "center");
    }
    hair(c, Q.x, Q.axis, Q.x + Q.w * grow, Q.axis, th.line, qa);
    text(c, "R² on held-out test data", Q.x, g.tall ? Q.head : top - Math.max(12, 16 * g.s), g.fHead, th.ink, qa, "left");
    const na = qa * E(t, MARK[0] + 0.2, MARK[0] + 0.9);
    text(c, g.note1, Q.x, Q.axis + 34, g.fNote, th.muted, na, "left");
    text(c, g.note2, Q.x, Q.axis + 47, g.fNote, th.muted, na, "left");
    for (let m = 0; m < 3; m++) {
      const v = M.poyo.values[IDS[m]], y = Q.ys[m], xe = g.qx(v), col = g.col[m];
      const ut = E5(t, MARK[m], MARK[m] + 1.0), ub = E5(t, MARK[m] + 0.9, MARK[m] + 1.8);
      text(c, NAME[IDS[m]], Q.x + 5, y - g.bh / 2 - 6, g.fLabB, th.ink2, qa * E(t, MARK[m] - 0.1, MARK[m] + 0.6), "left");
      if (ub > 0) {
        const wv = (xe - Q.x) * ub;
        barH(c, Q.x, y - g.bh / 2, wv, g.bh, 3);
        c.globalAlpha = qa; c.fillStyle = col; c.fill();
      }
      if (ut > 0 && ub < 1) {
        // the score leaves the reach and lands where the bar will end
        const sx = RE.cx, sy = RE.cy, w = 1 - ut;
        const mx = g.tall ? sx : (sx + xe) / 2, my = g.tall ? (sy + y) / 2 : Math.min(sy, y) - g.H * 0.1 + (y - sy) * 0.2;
        dot(c, w * w * sx + 2 * w * ut * mx + ut * ut * xe, w * w * sy + 2 * w * ut * my + ut * ut * y, 4.5, col, (1 - E(ub, 0.75, 1)) * E(ut, 0, 0.1));
      }
      text(c, v.toFixed(2), Q.x + Q.w + (g.tall ? 12 : 14), y + 0.5, g.fVal, th.ink, qa * E(t, MARK[m] + 1.6, MARK[m] + 2.2), "left", "middle");
    }
    // the spike-time level carried down across the two tokenizers
    const ref = E5(t, CLOSE, CLOSE + 1.0);
    if (ref > 0) {
      const x = g.qx(M.poyo.values.baseline), y0 = Q.ys[0] + g.bh / 2 + 3, y1 = Q.ys[2] + g.bh / 2 + 4;
      c.save();
      c.setLineDash([3, 3]);
      hair(c, x, y0, x, y0 + (y1 - y0) * ref, th.muted, qa);
      c.restore();
    }
  }
}

// horizontal bar: square at the baseline (left), rounded at the data end (right)
function barH(c, x, y, w, h, r) {
  const q = Math.max(0, Math.min(r, h / 2, w));
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(x + w - q, y);
  c.arcTo(x + w, y, x + w, y + q, q);
  c.lineTo(x + w, y + h - q);
  c.arcTo(x + w, y + h, x + w - q, y + h, q);
  c.lineTo(x, y + h);
  c.closePath();
}

/* ------------------------------------------------------------------ the scene object */
const scene = {
  id: "fig4",
  duration: D,
  aspect: { wide: 2.35, tall: 0.62 },
  // rows that stay empty for the whole animation (px, wide composition), measured 2026-11-23: see the engine
  margins: { w: [640, 656, 682, 712, 752, 802, 852, 912, 972, 1052, 1132, 1216], top: [6, 8, 10, 13, 17, 22, 27, 32, 38, 42, 47, 51], bottom: [3, 3, 3, 3, 3, 3, 3, 3, 6, 10, 15, 19] },
  chapters: [
    { id: "spikes", label: "Spike times", t: 0, poster: 7.9 },
    { id: "unit", label: "Single-unit tokens", t: 8.0, poster: 13.6 },
    { id: "pop", label: "Population tokens", t: 13.7, poster: 20.3 },
    { id: "result", label: "Result", t: CLOSE },
  ],
  files: ["poyo_means.json"],
  caption: "Schematic; R² values from the appendix POYO table",
  label: "Animation: one decoder predicts cursor velocity from spike times, then from the tokens of a frozen single-unit tokenizer, and then from the tokens of a frozen population tokenizer.",
  describe(M) {
    const v = M.poyo.values;
    return (
      `A schematic built from synthetic spikes. A decoder takes spike times as input and gives cursor velocity as output. The picture draws the true reach and the decoded reach. ` +
      `Next, the input changes to the tokens of a frozen single-unit tokenizer, and the decoder predicts the reach again. Then the input changes to the tokens of a frozen population tokenizer. ` +
      `The last picture adds three bars with values from the appendix table of plotted POYO means in the paper. The bars show R² on held-out test data for single-session decoding with full data, averaged over ${M.poyo.sessions} sessions and ${M.poyo.seeds} seeds: ` +
      `${v.baseline.toFixed(2)} from spike times, ${v.single_unit.toFixed(2)} from single-unit tokens and ${v.pop_level.toFixed(2)} from population tokens.`
    );
  },
  prepare,
  layout,
  draw,
};
export default scene;
