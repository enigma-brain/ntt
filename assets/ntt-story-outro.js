// Story scene "NTT in one picture": the closing stage of the Home page. Hand-written module (no src/).
// One pipeline, left to right (top to bottom in the tall composition), four stations and a destination:
//   data        small rasters, one per public dataset, gather into one corpus
//   tokenizers  spikes of the corpus enter three tokenizers (encoder, tokens, decoder) and come out as tokens
//   scores      seven tokens of each tokenizer become the points of its polygon on the radar of evaluation axes
//   release     the scored tokenizers become tiles on a shelf: one tile per public model
//   destination tokens from the shelf feed a dashed block: foundation models of neuronal spiking activity
// Truth: schematic. Rasters and token levels are illustrative; the three polygons are the Table 2 scores of the
// three tokenizers followed (see TK below). No result is shown for the destination. The numbers on the stage are real:
//   data/summary.json -> entries["corpus.n_datasets"].value        number of rasters and "10 datasets"
//                        entries["corpus.n_species"].value         "3 species"
//                        entries["corpus.units"].value             "266,660 units"
//                        entries["corpus.public_spikes"].value     1.42e10, written "over 14 billion spikes" (the paper's wording)
//                        entries["framework.n_axes"].value         number of radar axes and "7 axes"
//                        entries["framework.n_metrics"].value      "39 metrics"
//   data/models.json  -> n_models                                  number of tiles and "46 public models"
//                        models[].family_slug                      colour of each tile (family colours of the palette)
import { E, E5, lerp, ramp, mulberry32, parseColor, rr, text, hair, dot, bez, fmtInt } from "./ntt-story-engine.js";

const SEED = 2611;
const D = 27.6;
const TA = 5, TC = 4; // token grid of one tokenizer: cells along the flow, cells across it
const NS = 12; //        spikes drawn on their way into each encoder
const NF = 15, FCOLS = 5; // tokens drawn in the destination block
const SCOLS = 8; //      tiles per shelf row
const FLOOR = 0.34; //   radius of the floor ring as a fraction of the outer ring (as in scene 1b)
// Fallback used only when a file cannot be loaded. Copied 2026-11-22 (species, metrics: 2026-11-24; families: 2026-12-03) from data/summary.json (entries[id].value
// for the ids listed above) and data/models.json (n_models; models[].family_slug counted per family).
const FALLBACK = {
  datasets: 10, species: 3, units: 266660, spikes: 14192880000, axes: 7, metrics: 39, models: 46,
  families: { "conv-vae": 20, "conv-discrete": 8, "transformer-vq": 2, "perceiver-ldns": 1, "wavelet-fsq": 8, ldns: 1, pca: 2, "compressed-sensing": 4 },
};
// shelf order: the family order of the palette
const FAM_ORDER = ["conv-vae", "conv-discrete", "transformer-vq", "perceiver-ldns", "wavelet-fsq", "ldns", "pca", "compressed-sensing"];
// The three tokenizers that are followed through the pipeline, in their family colours. Their polygons are their Table 2
// composites (data/table2.json), between the floor ring (0) and the outer ring (1), in the axis order of Figure 1's radar
// (ntt-story-fig1b.js): reconstruction, population, encoding, decoding, generalization, latent, compression. Compression
// is placed on a log scale over Table 2's range: 0.1 + 0.9 * ln(ratio / 0.31) / ln(62 / 0.31).
const TK = [
  { family: "conv-vae", shape: [0.98, 0.72, 0.33, 0.53, 0.88, 0.45, 0.14] }, //       Conv-VAE (0.1 s), 0.39x
  { family: "perceiver-ldns", shape: [0.35, 0.18, 0.12, 0.46, 0.86, 0.74, 0.27] }, //  LDNS-Perceiver, 0.86x
  { family: "transformer-vq", shape: [0.61, 0.14, 0.21, 0.53, 0.83, 0.53, 0.67] }, //  Transformer-VQ (0.1 s), 9.1x
];
// timeline (seconds)
const T_ARROW = [5.2, 11.0, 18.6, 23.0]; //       the arrow into station 1..4 draws
const T_LABEL = [3.7, 9.9, 17.7, 21.9, 26.0]; //  the name of station 0..4 appears
const T_SCORE = (j) => 12.6 + 1.6 * j; //         tokenizer j is scored
const T_TILE = (j) => 19.3 + 0.45 * j; //         its polygon becomes a tile
const T_FILL = 21.0; //                           the other tiles fill the shelf
const T_FEED = 24.0; //                           tokens leave the shelf for the destination

/* ------------------------------------------------------------------ the scene (layout independent) */
function prepare(data) {
  const files = (data && data.files) || {};
  const entries = files["summary.json"] && files["summary.json"].entries;
  const num = (id, fb) => {
    const e = entries && entries[id];
    return e && typeof e.value === "number" && isFinite(e.value) ? e.value : fb;
  };
  const N = {
    datasets: num("corpus.n_datasets", FALLBACK.datasets),
    species: num("corpus.n_species", FALLBACK.species),
    units: num("corpus.units", FALLBACK.units),
    spikes: num("corpus.public_spikes", FALLBACK.spikes),
    axes: num("framework.n_axes", FALLBACK.axes),
    metrics: num("framework.n_metrics", FALLBACK.metrics),
  };
  const mf = files["models.json"];
  let fams = mf && Array.isArray(mf.models) && mf.models.length ? mf.models.map((m) => (m && m.family_slug) || "") : null;
  N.models = mf && typeof mf.n_models === "number" ? mf.n_models : fams ? fams.length : FALLBACK.models;
  if (!fams) {
    fams = [];
    for (const f in FALLBACK.families) for (let i = 0; i < FALLBACK.families[f]; i++) fams.push(f);
  }
  const rank = (f) => { const i = FAM_ORDER.indexOf(f); return i < 0 ? FAM_ORDER.length : i; };
  const tiles = fams.slice().sort((a, b) => rank(a) - rank(b)).map((fam) => ({ fam }));
  while (tiles.length < N.models) tiles.push({ fam: "" });
  tiles.length = Math.max(TK.length, Math.min(N.models, 96));
  // the tile each followed tokenizer lands on: the first tile of its family
  const land = TK.map((tk, j) => { const i = tiles.findIndex((x) => x.fam === tk.family); return i < 0 ? j : i; });

  const rnd = mulberry32(SEED);
  // one small raster per dataset: a few neurons, a duration, spike ticks
  const nR = Math.max(2, Math.min(16, Math.round(N.datasets)));
  const rasters = [];
  for (let i = 0; i < nR; i++) {
    const rows = 3 + Math.floor(rnd() * 3), wf = 0.6 + rnd() * 0.4, ticks = [];
    for (let r = 0; r < rows; r++) {
      const n = 3 + Math.floor(rnd() * 5);
      let f = rnd() * 0.14;
      for (let q = 0; q < n && f < 0.97; q++) { ticks.push({ r, f }); f += 0.07 + rnd() * (1.5 / n); }
    }
    rasters.push({ rows, wf, ticks, jx: rnd(), jy: rnd() });
  }
  // per tokenizer: token levels, the spikes that enter it, the tokens that become its scores
  const nA = Math.max(3, Math.min(12, Math.round(N.axes)));
  const tok = [], spk = [], picks = [];
  for (let j = 0; j < TK.length; j++) {
    const lv = [];
    for (let a = 0; a < TA; a++) {
      const col = [];
      for (let c = 0; c < TC; c++) col.push(Math.max(0, Math.min(5, Math.round(1.2 + rnd() * 4.2 - (rnd() < 0.14 ? 3 : 0)))));
      lv.push(col);
    }
    const order = [];
    for (let i = 0; i < TA * TC; i++) order.push(i);
    for (let i = order.length - 1; i > 0; i--) { const s = Math.floor(rnd() * (i + 1)), x = order[i]; order[i] = order[s]; order[s] = x; }
    const pick = [];
    for (let k = 0; k < nA; k++) {
      const id = order[k % order.length], a = Math.floor(id / TC), c = id % TC;
      if (lv[a][c] < 2) lv[a][c] = 3;
      pick.push({ a, c });
    }
    const s = [];
    for (let m = 0; m < NS; m++) {
      const ras = Math.floor(rnd() * nR), r = rasters[ras];
      s.push({ ras, tick: Math.floor(rnd() * r.ticks.length), v: (m / (NS - 1)) * 2 - 1 + (rnd() - 0.5) * 0.2 });
    }
    tok.push(lv); picks.push(pick); spk.push(s);
  }
  // tokens that reach the destination: one each from tiles spread over the shelf
  const feed = [];
  for (let m = 0; m < NF; m++) feed.push({ tile: Math.min(tiles.length - 1, Math.floor(((m * 7 + 3) % NF + 0.5) / NF * tiles.length)) });

  const spikesWord = N.spikes >= 2e9 ? `over ${Math.floor(N.spikes / 1e9)} billion spikes` : `${fmtInt(Math.round(N.spikes))} spikes`;
  const labels = [
    { name: "data", sub: [`${N.datasets} datasets, ${N.species} species`, `${fmtInt(N.units)} units`, spikesWord] },
    { name: "tokenizers", sub: ["trained on one corpus"] },
    { name: "scores", sub: [`${N.axes} axes, ${N.metrics} metrics`] },
    { name: "release", sub: [`${N.models} public models`] },
    { name: "foundation models", sub: ["of neuronal", "spiking activity"] },
  ];
  return { N, nA, rasters, tiles, land, tok, picks, spk, feed, labels };
}

/* ------------------------------------------------------------------ layout (per size) */
function layout(W, H, M, th) {
  const tall = W < 640;
  const k = tall ? Math.max(0.84, Math.min(1.3, W / 380)) : Math.max(0.72, Math.min(1.35, W / 850));
  const fz = (px, min) => Math.max(min, px * (tall ? 0.92 : Math.max(0.8, Math.min(1, W / 1200))));
  const g = { W, H, tall, k };
  g.fName = th.display(fz(20, 15.5));
  g.fLab = th.body(fz(11.5, 10));
  g.lh = Math.round(fz(14.5, 12.5));

  /* sizes of the five stations */
  const nR = M.rasters.length, rRows = Math.ceil(nR / 2), rgx = 10 * k, rgy = 7 * k;
  g.rw = 46 * k; g.rh = 22 * k;
  const stackW = 2 * g.rw + rgx, stackH = rRows * g.rh + (rRows - 1) * rgy;
  g.cell = 5.5 * k; g.cg = 1.5 * k;
  const cp = g.cell + g.cg, tokA = TA * cp - g.cg, tokC = TC * cp - g.cg;
  const trL = 32 * k, trW = 19 * k, trN = 9 * k, tgap = 6 * k, nT = TK.length, pitch = 50 * k;
  const tkL = 2 * trL + 2 * tgap + tokA, tkCross = (nT - 1) * pitch + 2 * trW;
  g.R = 66 * k; g.R0 = g.R * FLOOR;
  g.tile = 10 * k; g.rowP = 19 * k;
  const tg = 3.5 * k, sRows = Math.ceil(M.tiles.length / SCOLS);
  const shW = SCOLS * (g.tile + tg) - tg, shH = (sRows - 1) * g.rowP + g.tile + 3 * k;
  g.dW = 100 * k; g.dH = 84 * k;
  g.dq = 11 * k;
  const dg = 4.5 * k;

  /* the stations along the flow: x in the wide composition, y in the tall one */
  const along = tall ? [stackH, tkL, 2 * g.R, shH, g.dH] : [stackW, tkL, 2 * g.R, shW, g.dW];
  const cross = tall ? [stackW, tkCross, 2 * g.R, shW, g.dW] : [stackH, tkCross, 2 * g.R, shH, g.dH];
  const span = tall ? H : W, m = (tall ? 18 : 22) * k;
  const gap = (span - along.reduce((s, v) => s + v, 0) - 2 * m) / 4;
  let a0 = m;
  const st = along.map((len) => { const s = { a0, a1: a0 + len, ac: a0 + len / 2 }; a0 += len + gap; return s; });
  const maxC = Math.max(...cross);
  let cc; // centre line of the pipeline on the other axis
  if (tall) cc = Math.round(W * 0.3);
  else {
    const nameH = fz(20, 15.5), blockH = maxC + 20 * k + nameH + 3 * g.lh;
    const top = Math.max(6, (H - blockH) / 2);
    cc = Math.round(top + maxC / 2);
    g.yName = Math.round(top + maxC + 20 * k + nameH * 0.78);
  }
  const X = (i, da, dc) => (tall ? cc + dc : st[i].ac + da);
  const Y = (i, da, dc) => (tall ? st[i].ac + da : cc + dc);

  /* data: scattered at first, then one stack of two columns */
  const sc = tall
    ? { x0: 0.04 * W, x1: 0.96 * W, y0: 0.012 * H, y1: 0.27 * H, cols: 3 }
    : { x0: 0.015 * W, x1: 0.52 * W, y0: 0.05 * H, y1: 0.9 * H, cols: Math.ceil(nR / 2) };
  const scRows = Math.ceil(nR / sc.cols), cw = (sc.x1 - sc.x0) / sc.cols, chh = (sc.y1 - sc.y0) / scRows;
  const sx = X(0, 0, 0) - stackW / 2, sy = Y(0, 0, 0) - stackH / 2;
  g.ras = M.rasters.map((r, i) => ({
    x0: sc.x0 + (i % sc.cols) * cw + r.jx * Math.max(0, cw - g.rw),
    y0: sc.y0 + Math.floor(i / sc.cols) * chh + r.jy * Math.max(0, chh - g.rh),
    x1: sx + (i % 2) * (g.rw + rgx),
    y1: sy + Math.floor(i / 2) * (g.rh + rgy),
  }));
  g.rpx = 4 * k; g.rpy = 3 * k; // padding of the ticks inside a raster
  g.rp = (g.rh - 2 * g.rpy) / 5; //   row pitch (five rows at most)
  const tickXY = (ras, tick) => {
    const r = M.rasters[ras], tk = r.ticks[tick], p = g.ras[ras];
    return [p.x1 + g.rpx + tk.f * (g.rw - 2 * g.rpx) * r.wf, p.y1 + (g.rh - r.rows * g.rp) / 2 + (tk.r + 0.5) * g.rp];
  };

  /* arrows between the stations */
  const pad = Math.max(4, Math.min(10 * k, gap * 0.2));
  g.ar = [0, 1, 2, 3].map((i) => (tall
    ? { x0: cc + 0.5, y0: st[i].a1 + pad, x1: cc + 0.5, y1: st[i + 1].a0 - pad }
    : { x0: st[i].a1 + pad, y0: cc + 0.5, x1: st[i + 1].a0 - pad, y1: cc + 0.5 }));

  /* tokenizers: encoder, token grid, decoder, in a row along the flow */
  g.trR = Math.max(2.5, 4 * k);
  g.tk = TK.map((_, j) => {
    const dc = (j - (nT - 1) / 2) * pitch;
    // a trapezoid as four corners: the side the stroke starts on (at da0, half width h0), then the other side
    const trap = (da0, h0, da1, h1) => [X(1, da0, dc - h0), Y(1, da0, dc - h0), X(1, da0, dc + h0), Y(1, da0, dc + h0), X(1, da1, dc - h1), Y(1, da1, dc - h1), X(1, da1, dc + h1), Y(1, da1, dc + h1)];
    const cells = [];
    for (let a = 0; a < TA; a++) for (let c = 0; c < TC; c++) {
      const da = -tokA / 2 + a * cp, dcc = dc - tokC / 2 + c * cp;
      cells.push([X(1, da, dcc), Y(1, da, dcc)]);
    }
    const spk = M.spk[j].map((s) => {
      const [x0, y0] = tickXY(s.ras, s.tick);
      const da = -tkL / 2 - 4 * k, db = -tkL / 2 + trL * 0.86;
      return { x0, y0, x1: X(1, da, dc + s.v * trW * 0.8), y1: Y(1, da, dc + s.v * trW * 0.8), x2: X(1, db, dc + s.v * trN * 0.6), y2: Y(1, db, dc + s.v * trN * 0.6) };
    });
    return { enc: trap(-tkL / 2, trW, -tkL / 2 + trL, trN), dec: trap(tkL / 2 - trL, trN, tkL / 2, trW), cells, spk };
  });

  /* radar */
  g.cx = X(2, 0, 0); g.cy = Y(2, 0, 0);
  g.ax = [];
  for (let i = 0; i < M.nA; i++) { const a = -Math.PI / 2 + (i * 2 * Math.PI) / M.nA; g.ax.push({ ux: Math.cos(a), uy: Math.sin(a) }); }

  /* shelf */
  const shx = X(3, 0, 0) - shW / 2, shy = Y(3, 0, 0) - shH / 2;
  g.tiles = M.tiles.map((_, i) => [shx + (i % SCOLS) * (g.tile + tg), shy + Math.floor(i / SCOLS) * g.rowP]);
  g.shelf = [];
  for (let r = 0; r < sRows; r++) g.shelf.push({ x0: shx - 3 * k, x1: shx + shW + 3 * k, y: shy + r * g.rowP + g.tile + 3 * k });

  /* destination: a dashed block with a short sequence of tokens */
  g.dx = X(4, 0, 0) - g.dW / 2; g.dy = Y(4, 0, 0) - g.dH / 2;
  const fRows = Math.ceil(NF / FCOLS), fw = FCOLS * (g.dq + dg) - dg, fh = fRows * (g.dq + dg) - dg;
  g.feed = M.feed.map((_, i) => [g.dx + (g.dW - fw) / 2 + (i % FCOLS) * (g.dq + dg), g.dy + (g.dH - fh) / 2 + Math.floor(i / FCOLS) * (g.dq + dg)]);

  /* names and numbers: under each station (wide), beside it (tall) */
  g.lab = M.labels.map((L, i) => {
    if (tall) return { x: Math.round(W * 0.57), y: Math.round(st[i].ac - (L.sub.length * g.lh) / 2 + 4), align: "left" };
    const w = Math.max(th.measure(L.name, g.fName), ...L.sub.map((s) => th.measure(s, g.fLab)));
    return { x: Math.round(Math.max(8 + w / 2, Math.min(W - 8 - w / 2, st[i].ac))), y: g.yName, align: "center" };
  });

  /* colours */
  const bg = th.rgb.bg, neutral = th.pal.families["poisson-baseline"] || th.muted;
  const steps = [0, 0.26, 0.44, 0.62, 0.8, 1];
  g.tkc = TK.map((tk) => {
    const hex = th.pal.families[tk.family] || th.royal, rgb = parseColor(hex, "#4d2719");
    return { css: hex, ramp: steps.map((u) => th.mix(bg, rgb, u)) };
  });
  g.famc = {};
  for (const t of M.tiles) {
    if (g.famc[t.fam]) continue;
    const hex = th.pal.families[t.fam] || neutral, rgb = parseColor(hex, "#8a90a6");
    g.famc[t.fam] = { css: hex, soft: th.mix(bg, rgb, th.dark ? 0.6 : 0.5) };
  }
  g.bgc = th.bg;
  return g;
}

/* ------------------------------------------------------------------ one frame */
const P = [0, 0];
// path from one object to the next: leaves and arrives along the flow
function flow(g, x0, y0, x1, y1, u) {
  if (g.tall) { const d = (y1 - y0) * 0.5; return bez(P, x0, y0, x0, y0 + d, x1, y1 - d, x1, y1, u); }
  const d = (x1 - x0) * 0.5;
  return bez(P, x0, y0, x0 + d, y0, x1 - d, y1, x1, y1, u);
}
function arrow(c, x0, y0, x1, y1, color, a, dashed) {
  if (a <= 0.004) return;
  const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L;
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = 1;
  if (dashed) c.setLineDash([3, 3]);
  c.beginPath();
  c.moveTo(x0, y0); c.lineTo(x1, y1);
  c.stroke();
  if (dashed) c.setLineDash([]);
  if (L < 7) return;
  c.beginPath();
  c.moveTo(x1 - ux * 6 - uy * 3.6, y1 - uy * 6 + ux * 3.6);
  c.lineTo(x1, y1);
  c.lineTo(x1 - ux * 6 + uy * 3.6, y1 - uy * 6 - ux * 3.6);
  c.stroke();
}
// trapezoid with rounded corners (as in the title animation); p = how much of the outline is drawn
function trap(c, q, r, p, color, a) {
  if (p <= 0 || a <= 0.004) return;
  c.beginPath();
  c.moveTo((q[0] + q[2]) / 2, (q[1] + q[3]) / 2);
  c.arcTo(q[0], q[1], q[4], q[5], r);
  c.arcTo(q[4], q[5], q[6], q[7], r);
  c.arcTo(q[6], q[7], q[2], q[3], r);
  c.arcTo(q[2], q[3], q[0], q[1], r);
  c.closePath();
  c.globalAlpha = a * 0.07 * E(p, 0.6, 1);
  c.fillStyle = color;
  c.fill();
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = 1.5;
  if (p < 1) {
    const per = Math.hypot(q[2] - q[0], q[3] - q[1]) + Math.hypot(q[6] - q[4], q[7] - q[5]) + Math.hypot(q[4] - q[0], q[5] - q[1]) + Math.hypot(q[6] - q[2], q[7] - q[3]);
    c.setLineDash([per * p, per * 1.2]);
    c.stroke();
    c.setLineDash([]);
  } else c.stroke();
}
// the polygon of tokenizer j around (cx, cy), scaled by sc; `out` moves the points from the floor ring to their scores
function polygon(c, g, shape, cx, cy, sc, out) {
  c.beginPath();
  for (let i = 0; i < g.ax.length; i++) {
    const r = (g.R0 + (g.R - g.R0) * shape[i % shape.length] * out) * sc;
    const x = cx + g.ax[i].ux * r, y = cy + g.ax[i].uy * r;
    i ? c.lineTo(x, y) : c.moveTo(x, y);
  }
  c.closePath();
}
function ring(c, g, r, color, a, lw, dash) {
  if (a <= 0.004) return;
  c.save();
  if (dash) c.setLineDash(dash);
  c.globalAlpha = a; c.strokeStyle = color; c.lineWidth = lw;
  c.beginPath();
  for (let i = 0; i < g.ax.length; i++) i ? c.lineTo(g.cx + g.ax[i].ux * r, g.cy + g.ax[i].uy * r) : c.moveTo(g.cx + g.ax[i].ux * r, g.cy + g.ax[i].uy * r);
  c.closePath();
  c.stroke();
  c.restore();
}

function draw(c, t, g, th, M) {
  const k = g.k, nT = TK.length, nA = g.ax.length, cell = g.cell, tile = g.tile;

  /* ---- arrows between the stations; the last one is dashed: what the release is for */
  for (let i = 0; i < 4; i++) {
    const p = E5(t, T_ARROW[i], T_ARROW[i] + 0.7), a = g.ar[i];
    arrow(c, a.x0, a.y0, lerp(a.x0, a.x1, p), lerp(a.y0, a.y1, p), th.muted, Math.min(1, p * 3), i === 3);
  }

  /* ---- data: one small raster per dataset; they gather into one corpus */
  const tw = Math.max(1, 1.2 * k), thh = g.rp * 0.72;
  for (let i = 0; i < M.rasters.length; i++) {
    const a = E(t, 0.15 + 0.14 * i, 0.75 + 0.14 * i);
    if (a <= 0.004) continue;
    const r = M.rasters[i], p = g.ras[i], u = E5(t, 2.2 + 0.07 * i, 3.5 + 0.07 * i);
    const x = lerp(p.x0, p.x1, u), y = lerp(p.y0, p.y1, u) + (1 - a) * 5;
    rr(c, x, y, g.rw, g.rh, 3 * k);
    c.globalAlpha = a; c.strokeStyle = th.line; c.lineWidth = 1; c.stroke();
    c.globalAlpha = a * 0.92; c.fillStyle = th.data;
    const w = (g.rw - 2 * g.rpx) * r.wf, y0 = y + (g.rh - r.rows * g.rp) / 2;
    for (const tk of r.ticks) c.fillRect(x + g.rpx + tk.f * w - tw / 2, y0 + (tk.r + 0.5) * g.rp - thh / 2, tw, thh);
  }

  /* ---- tokenizers: spikes of the corpus enter each encoder; its tokens fill; the decoder closes it */
  for (let j = 0; j < nT; j++) {
    const T = g.tk[j], col = g.tkc[j];
    trap(c, T.enc, g.trR, E(t, 5.6 + 0.2 * j, 6.6 + 0.2 * j), col.css, 1);
    trap(c, T.dec, g.trR, E(t, 9.3 + 0.15 * j, 10.1 + 0.15 * j), col.css, 1);
    for (let i = 0; i < T.cells.length; i++) {
      const ia = Math.floor(i / TC), ic = i % TC, t0 = 7.4 + 0.3 * j + 0.3 * ia + 0.05 * ic;
      const a = E(t, t0, t0 + 0.4);
      if (a <= 0.004) continue;
      const l = M.tok[j][ia][ic], sz = cell * (0.6 + 0.4 * a), o = (cell - sz) / 2;
      rr(c, T.cells[i][0] + o, T.cells[i][1] + o, sz, sz, Math.min(2.5, cell * 0.24));
      c.globalAlpha = a;
      if (l === 0) { c.strokeStyle = th.line; c.lineWidth = 1; c.stroke(); }
      else { c.fillStyle = col.ramp[l]; c.fill(); }
    }
    c.fillStyle = th.data;
    for (let m = 0; m < T.spk.length; m++) {
      const u = ramp(t, 6.3 + 0.3 * j + 0.11 * m, 7.6 + 0.3 * j + 0.11 * m);
      if (u <= 0 || u >= 1) continue;
      const s = T.spk[m];
      if (u < 0.72) flow(g, s.x0, s.y0, s.x1, s.y1, E5(u, 0, 0.72));
      else { const v = (u - 0.72) / 0.28; P[0] = lerp(s.x1, s.x2, v); P[1] = lerp(s.y1, s.y2, v); }
      c.globalAlpha = Math.min(1, u * 10) * (1 - E(u, 0.8, 1));
      c.fillRect(P[0] - tw / 2, P[1] - thh * 0.8, tw + 0.3, thh * 1.6);
    }
  }

  /* ---- scores: the radar, then one polygon per tokenizer */
  const ra = E(t, 11.3, 11.9);
  if (ra > 0.004) {
    for (let i = 0; i < nA; i++) {
      const u = E5(t, 11.4 + 0.08 * i, 12.1 + 0.08 * i), v = g.ax[i];
      hair(c, g.cx + v.ux * g.R0, g.cy + v.uy * g.R0, g.cx + v.ux * lerp(g.R0, g.R, u), g.cy + v.uy * lerp(g.R0, g.R, u), th.line, ra * Math.min(1, u * 6));
    }
    ring(c, g, (g.R0 + g.R) / 2, th.grid, ra * E(t, 11.9, 12.5), 1);
    ring(c, g, g.R0, th.muted, ra, 1, [3, 3]);
    ring(c, g, g.R, th.ink2, E(t, 11.8, 12.5), 1.25);
  }
  for (let j = 0; j < nT; j++) {
    const t0 = T_SCORE(j), pa = E(t, t0 + 1.15, t0 + 1.5);
    if (pa <= 0.004) continue;
    polygon(c, g, TK[j].shape, g.cx, g.cy, 1, E5(t, t0 + 1.25, t0 + 2.1));
    c.globalAlpha = (th.dark ? 0.11 : 0.08) * E(t, t0 + 1.5, t0 + 2.3); c.fillStyle = g.tkc[j].css; c.fill();
    c.globalAlpha = pa; c.strokeStyle = g.tkc[j].css; c.lineWidth = 1.5; c.stroke();
  }
  const rd = Math.max(2, 2.5 * k);
  for (let j = 0; j < nT; j++) {
    const t0 = T_SCORE(j), T = g.tk[j], col = g.tkc[j].css;
    for (let i = 0; i < nA; i++) {
      const u = E5(t, t0 + 0.05 * i, t0 + 0.95 + 0.05 * i);
      if (u <= 0) continue;
      const pk = M.picks[j][i], cl = T.cells[pk.a * TC + pk.c], v = g.ax[i];
      // the token keeps a thin outline in its grid while its copy travels
      const mark = Math.sin(ramp(t, t0 + 0.05 * i, t0 + 1.1 + 0.05 * i) * Math.PI);
      if (mark > 0.004) { rr(c, cl[0] - 1.5, cl[1] - 1.5, cell + 3, cell + 3, 3); c.globalAlpha = mark; c.strokeStyle = col; c.lineWidth = 1; c.stroke(); }
      const out = E5(t, t0 + 1.25, t0 + 2.1), r = g.R0 + (g.R - g.R0) * TK[j].shape[i % TK[j].shape.length] * out;
      let x = g.cx + v.ux * r, y = g.cy + v.uy * r, half = rd;
      if (u < 1) {
        flow(g, cl[0] + cell / 2, cl[1] + cell / 2, x, y, u);
        x = P[0]; y = P[1]; half = lerp(cell / 2, rd, E(u, 0.1, 0.8));
      } else dot(c, x, y, half + 1.2, g.bgc, 1);
      rr(c, x - half, y - half, half * 2, half * 2, lerp(Math.min(2.5, cell * 0.24), half, E(u, 0.2, 0.8)));
      c.globalAlpha = Math.min(1, u * 8); c.fillStyle = col; c.fill();
    }
  }

  /* ---- release: each polygon becomes a tile; then the shelf fills, one tile per public model */
  for (let r = 0; r < g.shelf.length; r++) {
    const s = g.shelf[r];
    hair(c, s.x0, s.y, s.x1, s.y, th.line, E(t, 18.9 + 0.06 * r, 19.5 + 0.06 * r));
  }
  for (let i = 0; i < M.tiles.length; i++) {
    const j = M.land.indexOf(i), fc = g.famc[M.tiles[i].fam];
    const a = j >= 0 ? E(E5(t, T_TILE(j), T_TILE(j) + 1.2), 0.72, 1) : E(t, T_FILL + 0.022 * i, T_FILL + 0.35 + 0.022 * i);
    if (a <= 0.004) continue;
    const sz = tile * (0.55 + 0.45 * a), o = (tile - sz) / 2;
    rr(c, g.tiles[i][0] + o, g.tiles[i][1] + o, sz, sz, Math.min(3, tile * 0.24));
    c.globalAlpha = a; c.fillStyle = j >= 0 ? fc.css : fc.soft; c.fill();
  }
  for (let j = 0; j < nT; j++) {
    const u = E5(t, T_TILE(j), T_TILE(j) + 1.2);
    if (u <= 0 || u >= 1) continue;
    const to = g.tiles[M.land[j]];
    flow(g, g.cx, g.cy, to[0] + tile / 2, to[1] + tile / 2, u);
    polygon(c, g, TK[j].shape, P[0], P[1], lerp(1, (tile * 0.62) / g.R, E(u, 0, 0.62)), 1);
    const a = 1 - E(u, 0.74, 1);
    c.globalAlpha = 0.1 * a; c.fillStyle = g.tkc[j].css; c.fill();
    c.globalAlpha = a; c.strokeStyle = g.tkc[j].css; c.lineWidth = 1.5; c.stroke();
  }

  /* ---- destination: a dashed block; tokens from the shelf settle in it as a sequence */
  const da = E(t, 23.4, 24.2);
  if (da > 0.004) {
    c.save();
    c.setLineDash([4, 4]);
    rr(c, g.dx + 0.5, g.dy + 0.5, g.dW, g.dH, 8 * k);
    c.globalAlpha = da; c.strokeStyle = th.muted; c.lineWidth = 1.25; c.stroke();
    c.restore();
  }
  for (let m = 0; m < M.feed.length; m++) {
    const u = E5(t, T_FEED + 0.11 * m, T_FEED + 1.3 + 0.11 * m);
    if (u <= 0) continue;
    const from = g.tiles[M.feed[m].tile], to = g.feed[m], fc = g.famc[M.tiles[M.feed[m].tile].fam];
    const mark = Math.sin(ramp(t, T_FEED + 0.11 * m, T_FEED + 1.3 + 0.11 * m) * Math.PI);
    if (mark > 0.004) { rr(c, from[0] - 1.5, from[1] - 1.5, tile + 3, tile + 3, 3.5); c.globalAlpha = mark; c.strokeStyle = fc.css; c.lineWidth = 1; c.stroke(); }
    const sz = lerp(tile * 0.7, g.dq, E(u, 0.2, 1));
    flow(g, from[0] + tile / 2, from[1] + tile / 2, to[0] + g.dq / 2, to[1] + g.dq / 2, u);
    rr(c, P[0] - sz / 2, P[1] - sz / 2, sz, sz, Math.min(2.5, sz * 0.24));
    c.globalAlpha = Math.min(1, u * 8); c.fillStyle = fc.soft; c.fill();
  }

  /* ---- names and numbers */
  for (let i = 0; i < M.labels.length; i++) {
    const L = M.labels[i], p = g.lab[i], a = E(t, T_LABEL[i], T_LABEL[i] + 0.7), b = E(t, T_LABEL[i] + 0.3, T_LABEL[i] + 1.0);
    text(c, L.name, p.x, p.y, g.fName, i === 4 ? th.ink2 : th.ink, a, p.align);
    for (let s = 0; s < L.sub.length; s++) text(c, L.sub[s], p.x, p.y + 4 + (s + 1) * g.lh, g.fLab, th.muted, b, p.align);
  }
}

/* ------------------------------------------------------------------ the scene object */
const scene = {
  id: "outro",
  duration: D,
  aspect: { wide: 3, tall: 0.5 },
  // rows that stay empty for the whole animation (px, wide composition), measured 2026-11-23: see the engine
  margins: { w: [640, 656, 682, 712, 752, 802, 852, 912, 972, 1052, 1132, 1216], top: [18, 20, 22, 24, 27, 31, 34, 39, 43, 49, 52, 63], bottom: [17, 19, 20, 22, 26, 29, 33, 37, 42, 47, 51, 62] },
  chapters: [
    { id: "data", label: "Data", t: 0, poster: 5.0 },
    { id: "tokenizers", label: "Tokenizers", t: T_ARROW[0], poster: 10.8 },
    { id: "scores", label: "Scores", t: T_ARROW[1], poster: 18.5 },
    { id: "release", label: "Release", t: T_ARROW[2], poster: 22.9 },
    { id: "use", label: "Foundation models", t: T_ARROW[3] },
  ],
  files: ["summary.json", "models.json"],
  caption: "Schematic",
  label: "Animation: public spike recordings form one corpus. We train tokenizers on the corpus, score them on the same axes, and release them for use in foundation models of neuronal spiking activity.",
  describe(M) {
    const N = M.N;
    return (
      `A schematic that shows the project as one pipeline with four stages and a final use. ` +
      `Data: ${N.datasets} small spike rasters, one for each public dataset, move together and form one corpus. The corpus has ${N.datasets} datasets from ${N.species} species, ${fmtInt(N.units)} units and ${M.labels[0].sub[2]}. ` +
      `Tokenizers: spikes from the corpus enter three tokenizers. Each tokenizer appears as an encoder, a grid of tokens and a decoder. ` +
      `Scores: the tokens of each tokenizer become the points of a polygon on a radar chart. The chart has ${N.axes} evaluation axes, which summarize ${N.metrics} metrics. The three polygons are the Table 2 scores of the 100 ms Conv-VAE, LDNS-Perceiver and Transformer-VQ. ` +
      `Release: the polygons become tiles on a shelf of ${N.models} public models. Each tile has the color of its tokenizer family. ` +
      `A dashed arrow leads from the shelf to a dashed block that the tokens enter. The block stands for foundation models of neuronal spiking activity, which are the intended use of the released tokenizers. The animation shows no result for this last stage.`
    );
  },
  prepare,
  layout,
  draw,
};
export default scene;
