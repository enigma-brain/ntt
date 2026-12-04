// Built from src/story-fig1b.js. Edited in place on 2026-11-23 (the two tokenizer chapters run at double speed; labels).
// Story scene 1b, "The evaluation axes" (second stage of chapter 1, after the title animation).
// Built to site/assets/ntt-story-fig1b.js.
// The token grid of the title animation stays on stage. Two objectives leave it (reconstruct the spikes,
// serve downstream tasks; Figure 1A), then the seven evaluation axes draw themselves as a radar with the
// two reference rings (Poisson floor = 0, perfect = 1; Figure 1C). The polygon of one tokenizer grows from
// the floor ring, then the polygon of a second tokenizer with a different profile: the benchmark compares
// tokenizers on the same axes.
// Truth: schematic. The token levels and both polygons are illustrative; no score of a real tokenizer is drawn.
//   The only numbers are the ring values 0 and 1 (the site's score convention "0 = Poisson floor, 1 = perfect")
//   and the count of axes, which is the length of AXES (data/metrics.json -> axes: 7 entries;
//   data/summary.json -> entries["framework.n_axes"].value = 7).
import { E, E5, lerp, ramp, mulberry32, rr, text, hair, dot, bez } from "./ntt-story-engine.js";

const NR = 12, NC = 12; //  the 12 x 12 token grid of the title animation
const SEED = 1107;
// The two tokenizer chapters are written on the original clock (10.0 s to 20.2 s) and played SPEED times
// faster: draw() maps the stage time to that clock with warp(), and the scene object maps the chapter
// starts back with unwarp().
const T_TOK = 10.0; //   start of the first tokenizer chapter
const T_END = 20.2; //   end of the scene on the original clock
const SPEED = 2;
const warp = (t) => (t <= T_TOK ? t : T_TOK + (t - T_TOK) * SPEED);
const unwarp = (t) => (t <= T_TOK ? t : T_TOK + (t - T_TOK) / SPEED);
const D = unwarp(T_END);
// The seven axes, clockwise from the top in the order of Figure 1C. Names as on the Evaluation page.
const AXES = [
  ["single-neuron", "reconstruction"],
  ["population", "structure"],
  ["encoding"],
  ["decoding"],
  ["generalization"],
  ["latent structure", "and robustness"],
  ["compression"],
];
const NA = AXES.length;
const COUNT_WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][NA] || String(NA);
// Two illustrative polygons (positions between the floor ring, 0, and the outer ring, 1). Not data.
// A is strong on single-neuron reconstruction and weak on population structure, encoding and decoding;
// B is the reverse. `t0` is the start of the tokenizer's chapter. They are generic, so they are drawn in neutral ink
// and grey, never in a family colour of the palette (which would tie an invented profile to a real family).
const TOKS = [
  { name: "tokenizer A", shape: [0.9, 0.4, 0.34, 0.38, 0.7, 0.5, 0.8], t0: T_TOK, ink: "ink" },
  { name: "tokenizer B", shape: [0.5, 0.84, 0.78, 0.86, 0.5, 0.74, 0.4], t0: 14.7, ink: "muted" },
];
const FLOOR = 0.34; // radius of the floor ring as a fraction of the outer ring, about as drawn in Figure 1C

/* ------------------------------------------------------------------ the scene (layout independent) */
function prepare() {
  const rnd = mulberry32(SEED);
  const lv = [];
  for (let r = 0; r < NR; r++) {
    const row = [], f = 0.45 + rnd() * 0.5, ph = rnd() * 6.283, base = 1.5 + rnd() * 1.5;
    for (let c = 0; c < NC; c++) {
      const v = base + 1.4 * Math.sin(c * f + ph) + (rnd() - 0.5) * 2.6;
      row.push(Math.max(0, Math.min(6, Math.round(v))));
    }
    lv.push(row);
  }
  // per tokenizer, one token per axis leaves the grid and becomes that axis' score: spread over the rows,
  // from the right half; the second tokenizer takes other cells
  const used = new Set();
  const picks = TOKS.map((_, j) => {
    const pick = [];
    for (let k = 0; k < NA; k++) {
      const r = Math.max(0, Math.min(NR - 1, Math.round(((k + 0.5) / NA) * NR - 0.5 + (j ? (k % 2 ? 1 : -1) : 0))));
      let c = NC - 1 - Math.floor(rnd() * 5);
      for (let i = 0; i < NC && (lv[r][c] < 3 || used.has(r * NC + c)); i++) c = (c + NC - 1) % NC;
      if (lv[r][c] < 3) lv[r][c] = 4;
      used.add(r * NC + c);
      pick.push({ r, c });
    }
    return pick;
  });
  return { lv, picks };
}

/* ------------------------------------------------------------------ layout (per size) */
function layout(W, H, M, th) {
  const tall = W < 640;
  const s = tall ? 1 : Math.min(1, W / 1200);
  const fs = (px, min) => Math.max(min, px * (tall ? 0.92 : Math.max(0.8, s)));
  const g = { W, H, tall, s };
  g.fHead = th.display(fs(22, 16.5));
  g.fName = th.display(fs(19, 15));
  g.fLab = th.body(fs(11.5, 10));
  g.fAx = th.body(fs(12, 10.5), 500);
  g.fNote = th.body(fs(10.5, 9.5));
  g.lh = Math.round(fs(14.5, 12.5)); // line height of the two-line axis names
  if (tall) {
    g.q = Math.max(6, Math.floor(W * 0.0195)); g.gap = 2;
    g.side = NC * g.q + (NC - 1) * g.gap;
    g.G0 = { x: Math.round((W - g.side) / 2), y: Math.round(H * 0.4 - g.side / 2) };
    g.G1 = { x: Math.round((W - g.side) / 2), y: Math.round(H * 0.075) };
    g.cx = Math.round(W / 2); g.cy = Math.round(H * 0.685); g.R = Math.round(Math.min(W * 0.25, H * 0.2));
    // the two objectives, side by side under the grid
    g.O = [{ x: W * 0.27, y: H * 0.56 }, { x: W * 0.73, y: H * 0.56 }];
    g.arrow = { x0: W / 2, y0: g.G1.y + g.side + 10, x1: W / 2, y1: g.cy - g.R - g.lh * 2 - 16 };
  } else {
    g.q = Math.max(9, Math.round(15 * s)); g.gap = 3;
    g.side = NC * g.q + (NC - 1) * g.gap;
    g.G0 = { x: Math.round((W - g.side) / 2), y: Math.round(H / 2 - g.side / 2 + 6 * s) };
    g.G1 = { x: Math.round(W * 0.1), y: Math.round(H / 2 - g.side / 2 + 6 * s) };
    g.cx = Math.round(W * 0.69); g.cy = Math.round(H * 0.5 + 4 * s); g.R = Math.round(H * 0.32);
    g.O = [{ x: W * 0.52, y: H * 0.3 }, { x: W * 0.52, y: H * 0.7 }];
    // the single arrow from the grid to the radar stops short of the widest label on the left
    const wl = Math.max(...AXES[5].map((l) => th.measure(l, g.fAx)));
    g.arrow = { x0: g.G1.x + g.side + 16, y0: g.G1.y + g.side / 2, x1: g.cx - g.R - 14 - wl - 18, y1: g.G1.y + g.side / 2 };
  }
  g.arrowOne = tall || th.measure(`scored on ${COUNT_WORD} axes`, g.fLab) < g.arrow.x1 - g.arrow.x0 - 8;
  g.R0 = g.R * FLOOR;
  // unit vectors of the axes, first axis straight up, clockwise
  g.ax = AXES.map((_, k) => {
    const a = -Math.PI / 2 + (k * 2 * Math.PI) / NA;
    return { ux: Math.cos(a), uy: Math.sin(a) };
  });
  // depth of the flat bottom edge of a ring below the centre (per unit radius)
  g.edge = Math.cos(Math.PI / NA);
  g.bgc = th.bg;
  g.col = TOKS.map((tk) => th[tk.ink]);
  g.wName = TOKS.map((tk) => th.measure(tk.name, g.fName));
  return g;
}

/* ------------------------------------------------------------------ one frame */
const P = [0, 0];
function cellXY(g, gx, gy, r, c) {
  P[0] = gx + c * (g.q + g.gap);
  P[1] = gy + r * (g.q + g.gap);
  return P;
}
// regular polygon ring of radius r, drawn up to `prog` of its perimeter, starting at the top
function ring(c, g, r, prog, color, a, lw, dash) {
  if (a <= 0.004 || prog <= 0) return;
  c.save();
  if (dash) c.setLineDash(dash);
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = lw;
  c.beginPath();
  c.moveTo(g.cx + g.ax[0].ux * r, g.cy + g.ax[0].uy * r);
  const n = prog * NA;
  for (let k = 1; k <= NA; k++) {
    const u = Math.min(1, n - (k - 1));
    if (u <= 0) break;
    const p = g.ax[k - 1], q = g.ax[k % NA];
    c.lineTo(g.cx + lerp(p.ux, q.ux, u) * r, g.cy + lerp(p.uy, q.uy, u) * r);
  }
  if (prog >= 1) c.closePath();
  c.stroke();
  c.restore();
}
function arrow(c, x0, y0, x1, y1, color, a, lw = 1) {
  if (a <= 0.004) return;
  const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L;
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = lw;
  c.beginPath();
  c.moveTo(x0, y0); c.lineTo(x1, y1);
  c.moveTo(x1 - ux * 6 - uy * 3.6, y1 - uy * 6 + ux * 3.6);
  c.lineTo(x1, y1);
  c.lineTo(x1 - ux * 6 + uy * 3.6, y1 - uy * 6 - ux * 3.6);
  c.stroke();
}
function keyed(c, str, x, y, font, color, mark, a, align) {
  if (a <= 0.004) return;
  c.font = font;
  const w = c.measureText(str).width, left = align === "center" ? x - w / 2 + 4.5 : x + 9;
  c.globalAlpha = a; c.fillStyle = mark;
  c.fillRect(left - 9, y - 12, 1.8, 13);
  text(c, str, left, y, font, color, a, "left");
}

function draw(c, t, g, th, M) {
  const q = g.q, gp = g.gap;
  const um = E5(t, 2.2, 3.5); // the grid moves to its place
  const gx = lerp(g.G0.x, g.G1.x, um), gy = lerp(g.G0.y, g.G1.y, um);

  /* ---- the token grid */
  for (let r = 0; r < NR; r++) {
    for (let k = 0; k < NC; k++) {
      const a = E(t, 0.15 + 0.1 * k + 0.02 * r, 0.6 + 0.1 * k + 0.02 * r);
      if (a <= 0.004) continue;
      const p = cellXY(g, gx, gy, r, k), l = M.lv[r][k];
      const sz = q * (0.6 + 0.4 * a), o = (q - sz) / 2;
      rr(c, p[0] + o, p[1] + o, sz, sz, Math.min(3, q * 0.22));
      c.globalAlpha = a;
      if (l === 0) { c.strokeStyle = th.line; c.lineWidth = 1; c.stroke(); }
      else { c.fillStyle = th.tok[l]; c.fill(); }
    }
  }
  text(c, "tokens", gx, gy - Math.max(9, 12 * g.s), g.fHead, th.ink, E(t, 0.4, 1.1), "left");

  /* ---- two objectives leave the grid; then they become the one arrow to the radar */
  const A = g.arrow;
  const fan = E5(t, 3.1, 4.1), merge = E5(t, 6.0, 7.0);
  const oa = E(t, 3.5, 4.2) * (1 - E(t, 5.9, 6.5)); // the two named objectives
  if (fan > 0.004) {
    for (let i = 0; i < 2; i++) {
      const O = g.O[i];
      // start on the grid's edge, end short of the objective's glyph
      let x0, y0, x1, y1;
      if (g.tall) {
        x0 = gx + g.side * (i ? 0.7 : 0.3); y0 = gy + g.side + 9; x1 = O.x; y1 = O.y - 30;
        x0 = lerp(x0, A.x0, merge); x1 = lerp(x1, A.x1, merge); y1 = lerp(y1, A.y1, merge);
      } else {
        x0 = gx + g.side + 16; y0 = gy + g.side * (i ? 0.66 : 0.34); x1 = O.x - 84 * Math.max(0.8, g.s); y1 = O.y;
        y0 = lerp(y0, A.y0, merge); x1 = lerp(x1, A.x1, merge); y1 = lerp(y1, A.y1, merge);
      }
      arrow(c, x0, y0, lerp(x0, x1, fan), lerp(y0, y1, fan), th.muted, Math.min(1, fan * 3) * (i ? 1 - E(merge, 0.35, 0.95) : 1));
    }
  }
  if (oa > 0.004) {
    const O0 = g.O[0], O1 = g.O[1], gs = g.tall ? 0.8 : Math.max(0.8, g.s);
    // reconstructed spikes: a small royal raster
    const a0 = oa * E(t, 3.5, 4.2), a1 = oa * E(t, 3.9, 4.6);
    const gw = (g.tall ? 52 : 60) * gs, gh = (g.tall ? 36 : 42) * gs, gl = g.tall ? gw / 2 : 70 * gs;
    glyphRaster(c, O0.x - gl, O0.y - gh / 2, gw, gh, th.royal, a0);
    glyphTask(c, O1.x - gl, O1.y - gh / 2, gw, gh, th, a1);
    if (g.tall) {
      text(c, "reconstruction", O0.x, O0.y + 36, g.fName, th.ink, a0, "center");
      text(c, "the decoded spikes", O0.x, O0.y + 52, g.fNote, th.muted, a0, "center");
      text(c, "match the input", O0.x, O0.y + 64, g.fNote, th.muted, a0, "center");
      text(c, "downstream use", O1.x, O1.y + 36, g.fName, th.ink, a1, "center");
      text(c, "the tokens are useful", O1.x, O1.y + 52, g.fNote, th.muted, a1, "center");
      text(c, "for other tasks", O1.x, O1.y + 64, g.fNote, th.muted, a1, "center");
    } else {
      const tx = O0.x + 8 * gs;
      text(c, "reconstruction", tx, O0.y - 1, g.fHead, th.ink, a0, "left");
      text(c, "the decoded spikes match the input", tx, O0.y + 17, g.fLab, th.muted, a0, "left");
      text(c, "downstream use", tx, O1.y - 1, g.fHead, th.ink, a1, "left");
      text(c, "useful for downstream tasks", tx, O1.y + 17, g.fLab, th.muted, a1, "left");
    }
  }
  // what the single arrow means
  const al = E(t, 6.8, 7.5);
  if (g.tall) text(c, `scored on ${COUNT_WORD} axes`, A.x0 + 10, (A.y0 + A.y1) / 2 + 4, g.fLab, th.muted, al, "left");
  else if (g.arrowOne) text(c, `scored on ${COUNT_WORD} axes`, (A.x0 + A.x1) / 2, A.y0 - 10, g.fLab, th.muted, al, "center");
  else {
    // narrow stage: the arrow is shorter than its label, which is set on two lines
    text(c, "scored on", (A.x0 + A.x1) / 2, A.y0 - 10 - g.lh, g.fLab, th.muted, al, "center");
    text(c, `${COUNT_WORD} axes`, (A.x0 + A.x1) / 2, A.y0 - 10, g.fLab, th.muted, al, "center");
  }

  /* ---- the radar: spokes, the two reference rings, the axis names */
  const ra = E(t, 6.4, 7.0);
  if (ra > 0.004) {
    const cx = g.cx, cy = g.cy, R = g.R, R0 = g.R0;
    for (let k = 0; k < NA; k++) {
      const u = E5(t, 6.5 + 0.16 * k, 7.5 + 0.16 * k), v = g.ax[k];
      hair(c, cx + v.ux * R0, cy + v.uy * R0, cx + v.ux * lerp(R0, R, u), cy + v.uy * lerp(R0, R, u), th.line, ra * Math.min(1, u * 6));
    }
    ring(c, g, (R0 + R) / 2, E5(t, 7.9, 9.1), th.grid, ra, 1);
    ring(c, g, R0, E5(t, 6.4, 7.6), th.muted, ra, 1, [3, 3]);
    ring(c, g, R, E5(t, 8.2, 9.5), th.ink2, ra, 1.25);
    const fa = E(t, 8.3, 9.0), fl = Math.max(11, g.lh - 2);
    text(c, "Poisson", cx, cy - 2, g.fNote, th.muted, fa, "center");
    text(c, "floor (0)", cx, cy - 2 + fl, g.fNote, th.muted, fa, "center");
    text(c, "perfect (1)", cx, cy + R * g.edge + Math.max(14, g.lh + 2), g.fNote, th.muted, E(t, 9.2, 9.9), "center");
    for (let k = 0; k < NA; k++) {
      const v = g.ax[k], la = E(t, 7.3 + 0.16 * k, 8.0 + 0.16 * k), lines = AXES[k];
      const x = cx + v.ux * (R + 12), y = cy + v.uy * (R + 12);
      const align = Math.abs(v.ux) < 0.3 ? "center" : v.ux > 0 ? "left" : "right";
      // first baseline: above the vertex at the top, below it at the bottom, centred on it at the sides
      let y0;
      if (v.uy < -0.7) y0 = y - 2 - (lines.length - 1) * g.lh;
      else if (v.uy > 0.7) y0 = y + g.lh * 0.8;
      else y0 = y + 4 - ((lines.length - 1) * g.lh) / 2 + (v.uy > 0.3 ? 4 : v.uy < -0.3 ? -4 : 0);
      for (let i = 0; i < lines.length; i++) text(c, lines[i], x, y0 + i * g.lh, g.fAx, th.ink2, la, align);
    }
  }

  /* ---- the tokenizers, one after the other: seven tokens leave the grid, land on the floor ring, and move
     out to their scores. Both polygons are drawn first, then the points, so no outline is hidden.
     From here on the clock is the faster one. */
  t = warp(t);
  const rd = Math.max(3, 3.6 * Math.max(0.85, g.s));
  const XY = TOKS.map((tk) => {
    const X = [], Y = [];
    for (let k = 0; k < NA; k++) {
      const v = g.ax[k], out = E5(t, tk.t0 + 2.3 + 0.12 * k, tk.t0 + 3.2 + 0.12 * k);
      const r = g.R0 + (g.R - g.R0) * tk.shape[k] * out;
      X.push(g.cx + v.ux * r); Y.push(g.cy + v.uy * r);
    }
    return { X, Y };
  });
  for (let j = 0; j < TOKS.length; j++) {
    const tk = TOKS[j], { X, Y } = XY[j];
    const pa = E(t, tk.t0 + 1.7, tk.t0 + 2.3); // the polygon through the seven points
    const fill = E(t, tk.t0 + 2.5, tk.t0 + 3.9);
    if (pa <= 0.004) continue;
    c.beginPath();
    for (let k = 0; k < NA; k++) k ? c.lineTo(X[k], Y[k]) : c.moveTo(X[k], Y[k]);
    c.closePath();
    if (fill > 0.004) { c.globalAlpha = (th.dark ? 0.12 : 0.085) * fill; c.fillStyle = g.col[j]; c.fill(); }
    c.globalAlpha = pa; c.strokeStyle = g.col[j]; c.lineWidth = 1.75; c.stroke();
  }
  for (let j = 0; j < TOKS.length; j++) {
    const tk = TOKS[j], { X, Y } = XY[j], col = g.col[j];
    for (let k = 0; k < NA; k++) {
      const u = E5(t, tk.t0 + 0.1 + 0.12 * k, tk.t0 + 1.5 + 0.12 * k);
      if (u <= 0) continue;
      const pk = M.picks[j][k], p = cellXY(g, gx, gy, pk.r, pk.c), sx = p[0] + q / 2, sy = p[1] + q / 2;
      // the token keeps a thin outline in the grid while its copy travels
      const mark = Math.sin(ramp(t, tk.t0 + 0.12 * k, tk.t0 + 1.6 + 0.12 * k) * Math.PI);
      if (mark > 0.004) { rr(c, p[0] - 1.5, p[1] - 1.5, q + 3, q + 3, 3.5); c.globalAlpha = mark; c.strokeStyle = col; c.lineWidth = 1.25; c.stroke(); }
      let x = X[k], y = Y[k], half = rd;
      if (u < 1) {
        const ex = X[k], ey = Y[k];
        if (g.tall) bez(P, sx, sy, sx, sy + (ey - sy) * 0.45, g.cx + (k > 0 && k < 4 ? 0.78 : -0.78) * g.R, g.cy - g.R * 1.12, ex, ey, u);
        else if (u < 0.3) bez(P, sx, sy, sx + (A.x0 - sx) * 0.6, sy, A.x0 - 14, A.y0, A.x0, A.y0, u / 0.3); // to the arrow
        else if (u < 0.62) { P[0] = lerp(A.x0, A.x1, (u - 0.3) / 0.32); P[1] = A.y0; } //                                 along it
        else bez(P, A.x1, A.y1, g.cx - g.R * 0.62, A.y1, lerp(g.cx - g.R * 0.62, ex, 0.5), ey, ex, ey, (u - 0.62) / 0.38); // to its axis
        x = P[0]; y = P[1]; half = lerp(q / 2, rd, E(u, 0.1, 0.8));
      }
      const rad = lerp(Math.min(3, q * 0.22), half, E(u, 0.2, 0.8));
      if (u >= 1) dot(c, x, y, half + 1.6, g.bgc, 1);
      rr(c, x - half, y - half, half * 2, half * 2, rad);
      c.globalAlpha = Math.min(1, u * 8);
      c.fillStyle = col;
      c.fill();
    }
  }
  // the names of the polygons, by the grid their tokens came from
  for (let j = 0; j < TOKS.length; j++) {
    const ka = E(t, TOKS[j].t0 + 0.2, TOKS[j].t0 + 0.9);
    if (g.tall) keyed(c, TOKS[j].name, gx + g.side + 16, gy + g.side / 2 - 5 + j * (g.lh + 8), g.fName, th.ink, g.col[j], ka, "left");
    else keyed(c, TOKS[j].name, gx + j * (g.wName[0] + 9 + Math.max(16, 22 * g.s)), gy + g.side + Math.max(22, 28 * g.s), g.fName, th.ink, g.col[j], ka, "left");
  }
}

// a small raster of ticks (the reconstructed spikes)
function glyphRaster(c, x, y, w, h, color, a) {
  if (a <= 0.004) return;
  const rows = 5, rp = h / rows, xs = [[0.08, 0.3, 0.36, 0.7], [0.18, 0.52, 0.9], [0.05, 0.42, 0.6, 0.66, 0.86], [0.26, 0.74], [0.12, 0.34, 0.56, 0.8, 0.94]];
  c.globalAlpha = a; c.fillStyle = color;
  for (let r = 0; r < rows; r++) for (const f of xs[r]) c.fillRect(x + f * w, y + r * rp + rp * 0.18, 1.5, rp * 0.64);
}
// a small readout: a decoded trace (downstream tasks)
function glyphTask(c, x, y, w, h, th, a) {
  if (a <= 0.004) return;
  hair(c, x, y + h, x + w, y + h, th.line, a);
  hair(c, x, y, x, y + h, th.line, a);
  c.globalAlpha = a; c.strokeStyle = th.ink2; c.lineWidth = 1.5;
  c.beginPath();
  for (let i = 0; i <= 24; i++) {
    const u = i / 24, v = 0.5 + 0.34 * Math.sin(u * 5.2 + 0.6) * (0.5 + 0.5 * u);
    i ? c.lineTo(x + 3 + u * (w - 4), y + h * (1 - v)) : c.moveTo(x + 3, y + h * (1 - v));
  }
  c.stroke();
}

/* ------------------------------------------------------------------ the scene object */
const scene = {
  id: "fig1b",
  duration: D,
  aspect: { wide: 2.35, tall: 0.8 },
  // rows that stay empty for the whole animation (px, wide composition), measured 2026-11-23: see the engine
  margins: { w: [640, 656, 682, 712, 752, 802, 852, 912, 972, 1052, 1132, 1216], top: [16, 18, 19, 22, 26, 29, 33, 38, 43, 50, 55, 60], bottom: [32, 34, 36, 38, 42, 47, 51, 56, 62, 68, 74, 81] },
  chapters: [
    { id: "tokens", label: "Tokens", t: 0, poster: 2.1 },
    { id: "objectives", label: "Two goals", t: 2.2, poster: 5.8 },
    { id: "axes", label: `${COUNT_WORD[0].toUpperCase()}${COUNT_WORD.slice(1)} axes`, t: 6.0, poster: 9.95 },
    { id: "tokenizer-a", label: "Tokenizer A", t: unwarp(TOKS[0].t0), poster: unwarp(TOKS[1].t0 - 0.1) },
    { id: "tokenizer-b", label: "Tokenizer B", t: unwarp(TOKS[1].t0) },
  ],
  files: [],
  caption: "Schematic (Figure 1C)",
  label: `Animation: a radar chart scores two tokenizers on the same ${COUNT_WORD} evaluation axes.`,
  describe() {
    const names = AXES.map((l) => l.join(" "));
    return (
      `A schematic after Figure 1C of the paper. A grid of tokens appears with the two goals of a tokenizer: the decoded spikes should match the input, and the tokens should be useful for downstream tasks. ` +
      `A radar chart then scores the tokens on ${COUNT_WORD} axes: ${names.slice(0, -1).join(", ")}, and ${names[NA - 1]}. ` +
      `Two rings mark the Poisson floor (score 0) and a perfect score (1). The polygon of tokenizer A grows from the floor ring. It scores high on single-neuron reconstruction and low on population structure, encoding and decoding. ` +
      `The polygon of tokenizer B follows in a second color and has the opposite profile. Both shapes are illustrative.`
    );
  },
  prepare,
  layout,
  draw,
};
export default scene;
