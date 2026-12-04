// Built from src/story-fig5.js. Edited in place on 2026-11-23 (label and description), on 2026-11-24
// (panels re-ordered to the camera-ready Figure 5) and on 2026-12-01 (the real composites replace the synthetic cloud).
// Story scene for Figure 5, "Tokenizer dissociations". Built to site/assets/ntt-story-fig5.js.
// One dot per tokenizer, coloured by bottleneck type, moves between the four pairs of axes of the camera-ready
// figure (caption: "axes are the composite scores of Table 2, and A, B, D omit the 1 s-token tokenizers"):
//   A reconstruction x decoding          no clear relation            (export: Pearson r = -0.14, n = 42)
//   B reconstruction x encoding          a loose positive trend       (r = +0.37, n = 42)
//   C reconstruction x latent structure  the best reconstructions sit low on latent structure (r = -0.44, n = 47)
//   D decoding x encoding                strong decoders span nearly the full range of encoding (r = +0.44, n = 42)
// The scene closes on the four views side by side and the paper's section title.
// Truth: DATA. Each dot is one tokenizer of the result export (ntt_camera_ready_results_v3, merged/category_scores.csv,
//   bottleneck type from merged/metadata_rows.csv), the values the paper's Figure 5 plots. The five tokenizers with
//   1 s tokens appear in C only. Each axis spans that score's range over the plotted tokenizers; no axis carries
//   numbers and no trend line is drawn (the paper draws none).
import { E, E5, lerp, text, hair, dot } from "./ntt-story-engine.js";

// [reconstruction, decoding, encoding, latent structure, discrete (1/0), 1 s tokens (1/0)] per tokenizer, copied
// 2026-12-01 from the result export (composites rounded to 3 decimals; decoding is the export's POYO re-run, which the
// paper's figure uses; decoding and encoding are left out for the 1 s tokenizers, as in the paper).
const PTS = [
  [0.498, 0.522, 0.363, 0.575, 1, 0], // calm_transformer_no_context
  [0.614, 0.529, 0.205, 0.531, 1, 0], // calm_transformer_pop_context
  [0.933, 0.425, 0.347, 0.405, 0, 0], // compressed_sensing_gaussian-100ms
  [0.786, 0.573, -0, 0.54, 0, 0], // compressed_sensing_sinusoidal-100ms
  [0.903, 0.397, 0.007, 0.39, 0, 0], // cosmos_public_lc2_ae
  [0.9, 0.392, 0.137, 0.506, 1, 0], // cosmos_public_lc2_fsq
  [0.953, 0.403, 0.007, 0.571, 1, 0], // cosmos_public_lc2_rfsq
  [0.89, 0.365, 0.169, 0.54, 0, 0], // cosmos_public_lc2_vae
  [0.96, 0.446, 0.176, 0.596, 0, 0], // cosmos_public_lc4_ae
  [0.833, 0.422, 0.186, 0.573, 1, 0], // cosmos_public_lc4_fsq
  [0.956, 0.365, 0.005, 0.542, 1, 0], // cosmos_public_lc4_rfsq
  [0.936, 0.368, 0.177, 0.541, 0, 0], // cosmos_public_lc4_vae
  [0.221, 0.486, 0.003, 0.53, 0, 0], // LDNS baseline @ 10 ms
  [0.347, 0.461, 0.117, 0.745, 0, 0], // LDNS - Perceiver
  [-0.18, 0.515, 0.091, 0.465, 1, 0], // wanx_A_bsq_bce_dw_k1_lightdec_noncausal_z8_zeta0
  [0.5, 0.517, 0.089, 0.463, 1, 0], // wanx_A_bsq_bce_dw_k2_lightdec_noncausal_z16_zeta0
  [0.846, 0.527, 0.08, 0.449, 1, 0], // wanx_A_bsq_bce_dw_k2_lightdec_noncausal_z32_zeta0
  [0.499, 0.498, 0.306, 0.466, 1, 0], // wanx_A_fsq_bce_dw_k2_z5
  [0.742, 0.515, 0.307, 0.46, 1, 0], // wanx_A_fsq_bce_dw_k2_z8
  [0.976, 0.521, 0.349, 0.429, 0, 0], // wanx_A_mmd_bce_dw_k1_lightdec_noncausal_lam0.01
  [0.986, 0.509, 0.341, 0.443, 0, 0], // wanx_A_mmd_bce_dw_k1_lightdec_noncausal_lam0.01_sigreg_b1e
  [0.989, 0.481, 0.331, 0.427, 0, 0], // wanx_A_mmd_bce_dw_k1_lightdec_noncausal_lam0.01_sigreg_b1e
  [0.973, 0.498, 0.34, 0.447, 0, 0], // wanx_A_mmd_bce_dw_k1_lightdec_noncausal_lam0.01_z32_aug_xs
  [0.955, 0.515, 0.34, 0.38, 0, 0], // wanx_A_mmd_bce_dw_k1_lightdec_noncausal_lam0.1_z32
  [0.923, 0.494, 0.305, 0.41, 0, 0], // wanx_A_vae_bce_dw_k1_b1e-7_lightdec_noncausal_ffn
  [0.977, 0.529, 0.329, 0.451, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.962, 0.529, 0.33, 0.443, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.966, 0.521, 0.32, 0.443, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.813, 0.528, 0.347, 0.359, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.971, 0.514, 0.346, 0.448, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.99, 0.513, 0.343, 0.428, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.989, 0.511, 0.35, 0.435, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.807, 0.516, 0.17, 0.372, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.941, 0.529, 0.317, 0.457, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.966, 0.521, 0.35, 0.444, 0, 0], // wanx_A_vae_bce_dw_k1_lightdec_noncausal_anneal1e-6_sigreg_
  [0.717, 0.552, 0.343, 0.294, 0, 0], // wanx_A_vae_bce_dw_k2
  [0.884, 0.525, 0.369, 0.361, 0, 0], // wanx_A_vae_bce_dw_k2_b1e-7_curveloss_hi
  [0.782, 0.575, 0.336, 0.378, 0, 0], // wanx_A_vae_bce_dw_k2_b1e-7_merged
  [0.869, 0.576, 0.306, 0.431, 0, 0], // wanx_A_vae_bce_dw_k2_b1e-7_merged_curveloss_hi
  [0.656, 0.508, 0.01, 0.442, 1, 0], // wanx_A_vqpt_fsq_bce_dw_k2_z16
  [0.806, 0.521, 0.325, 0.369, 1, 0], // wanx_A_vqpt_rfsq_bce_dw_k2_z16
  [0.861, 0.519, 0.248, 0.443, 1, 0], // wanx_A_vqpt_rlfq_bce_dw_k2_z16
  [0.802, null, null, 0.401, 0, 1], // compressed_sensing_gaussian-1000ms
  [0.786, null, null, 0.476, 0, 1], // compressed_sensing_sinusoidal-1000ms
  [-0.119, null, null, 0.632, 0, 1], // PCA_1000_1
  [0.002, null, null, 0.575, 0, 1], // PCA_1000_10
  [-0.009, null, null, 0.555, 0, 1], // wanx_B_vae_bce_dw_k2_z32_w5s_deeper_noncausal_tempattn_h4_
];
const N = PTS.length; //                                 47 tokenizers
const ND = PTS.filter((p) => p[4] === 1).length; //      14 of them discrete
const D = 25;
const VIEWS = [
  { id: "A", x: "rec", y: "dec", xl: "reconstruction", yl: "decoding", find: "Uncorrelated", say: ["Near-perfect reconstructions span", "most of the decoding range"] },
  { id: "B", x: "rec", y: "enc", xl: "reconstruction", yl: "encoding", find: "Weak trend", say: ["Near-perfect reconstructions span", "encoding scores from 0 to 0.35"] },
  { id: "C", x: "rec", y: "lat", xl: "reconstruction", yl: "latent structure", find: "Trade-off", say: ["Top 4 reconstructors rank 29th to", "36th of 47 on latent structure"] },
  { id: "D", x: "dec", y: "enc", xl: "decoding", yl: "encoding", find: "Divergent", say: ["Top 10 decoders span nearly", "the full encoding range"] },
];
// timeline (seconds): start of each view, and of the closing picture
const TV = [2.2, 6.6, 10.8, 15.0];
const MOVE = [2.7, 6.9, 11.1, 15.3]; // the dots start to travel
const FIN = 19.4;
const STATEMENT = "reconstruction is necessary but not sufficient";

/* ------------------------------------------------------------------ the scene (layout independent) */
function prepare() {
  const disc = PTS.map((p) => p[4] === 1);
  const raw = { rec: PTS.map((p) => p[0]), dec: PTS.map((p) => p[1]), enc: PTS.map((p) => p[2]), lat: PTS.map((p) => p[3]) };
  // each score spans its range over the tokenizers that have it
  const norm = (v) => {
    const xs = v.filter((x) => x != null), lo = Math.min(...xs), hi = Math.max(...xs);
    return v.map((x) => (x == null ? null : 0.07 + (0.86 * (x - lo)) / (hi - lo)));
  };
  const val = { rec: norm(raw.rec), dec: norm(raw.dec), enc: norm(raw.enc), lat: norm(raw.lat) };
  // a dot is in a view when it has both scores; elsewhere it waits, faded, at its place in the first view that has it
  const has = VIEWS.map((v) => PTS.map((_, i) => val[v.x][i] != null && val[v.y][i] != null));
  const pos = VIEWS.map((v, k) => PTS.map((_, i) => {
    const w = VIEWS[has[k][i] ? k : has.findIndex((h) => h[i])];
    return [val[w.x][i], val[w.y][i]];
  }));
  const nIn = has.map((h) => h.filter(Boolean).length);
  // draw order: shuffled once so the two colours interleave
  const order = Array.from({ length: N }, (_, i) => i).sort((a, b) => ((a * 7919 + 13) % 53) - ((b * 7919 + 13) % 53));
  return { disc, has, pos, nIn, order };
}

/* ------------------------------------------------------------------ layout (per size) */
function layout(W, H, M, th) {
  const tall = W < 640;
  const s = tall ? 1 : Math.min(1, W / 1200);
  const fs = (px, min) => Math.max(min, px * (tall ? 0.92 : Math.max(0.8, s)));
  const g = { W, H, tall, s };
  g.fHead = th.display(fs(22, 16.5));
  g.fFind = th.display(fs(34, 24));
  g.fTitle = th.display(fs(22, 17));
  g.fState = th.display(fs(31, 21));
  g.fAxis = th.display(fs(19, 15.5));
  g.fAxisS = th.body(fs(11, 9.5));
  g.fLab = th.body(fs(11.5, 10));
  g.fSay = th.body(fs(13, 11));
  g.fNote = th.body(fs(10.5, 9.5));
  if (tall) {
    g.F = { x: 50, y: Math.round(H * 0.06), w: W - 50 - 24, h: Math.round(H * 0.47) };
    g.TX = 30; g.TY = Math.round(H * 0.675);
    const sw = Math.round((W - 46 - 22 - 44) / 2), sh = Math.round(H * 0.245);
    g.S = [0, 1, 2, 3].map((k) => ({ x: 46 + (k % 2) * (sw + 44), y: Math.round(H * (k < 2 ? 0.07 : 0.425)), w: sw, h: sh }));
    g.stY = Math.round(H * 0.925); g.keyY = Math.round(H * 0.765);
    g.blocks = { cx: W / 2, y: Math.round(H * 0.3), pitch: 17, cols: [9, 5], stack: true };
    g.rd = 3.7; g.rs = 2.3;
  } else {
    const fw = Math.round(W * 0.335), fh = Math.round(H * 0.62);
    g.F = { x: Math.round(W * 0.2), y: Math.round(H * 0.13), w: fw, h: fh };
    g.TX = g.F.x + fw + Math.round(W * 0.07); g.TY = Math.round(H * 0.31);
    const sw = Math.round(W * 0.165), sh = Math.round(H * 0.42), gap = Math.round(W * 0.066), left = Math.round((W - 4 * sw - 3 * gap) / 2 + W * 0.012);
    g.S = [0, 1, 2, 3].map((k) => ({ x: left + k * (sw + gap), y: Math.round(H * 0.145), w: sw, h: sh }));
    g.stY = Math.round(H * 0.895); g.keyY = Math.round(H * 0.69);
    g.blocks = { cx: W / 2, y: Math.round(H * 0.44), pitch: Math.max(18, Math.round(26 * s)), cols: [9, 5], stack: false };
    g.rd = Math.max(3.6, 4.6 * s); g.rs = Math.max(2.3, 2.8 * s);
  }
  // the first picture: two tidy blocks of dots, continuous and discrete
  const B = g.blocks, p = B.pitch, nc = N - ND;
  const wC = (B.cols[0] - 1) * p, wD = (B.cols[1] - 1) * p, gapB = p * 3.2;
  const rowsC = Math.ceil(nc / B.cols[0]), rowsD = Math.ceil(ND / B.cols[1]);
  const xC = B.stack ? B.cx - wC / 2 : B.cx - (wC + gapB + wD) / 2, yC = B.y;
  const xD = B.stack ? B.cx - wD / 2 : xC + wC + gapB, yD = B.stack ? B.y + rowsC * p + p * 3.4 : B.y;
  g.bx = new Array(N); g.by = new Array(N);
  let ic = 0, id = 0;
  for (let i = 0; i < N; i++) {
    if (M.disc[i]) { g.bx[i] = xD + (id % B.cols[1]) * p; g.by[i] = yD + Math.floor(id / B.cols[1]) * p; id++; }
    else { g.bx[i] = xC + (ic % B.cols[0]) * p; g.by[i] = yC + Math.floor(ic / B.cols[0]) * p; ic++; }
  }
  g.blockLab = [
    { x: xC + wC / 2, y: yC + rowsC * p + 12 },
    { x: xD + wD / 2, y: yD + rowsD * p + 12 },
  ];
  g.blockHead = { x: B.cx, y: yC - Math.max(26, 34 * s) };
  // statement: one line when it fits, two on narrow stages
  g.stLines = th.measure(STATEMENT, g.fState) < W - 40 ? [STATEMENT] : ["reconstruction is necessary", "but not sufficient"];
  g.bgc = th.bg;
  return g;
}

/* ------------------------------------------------------------------ one frame */
const RC = { x: 0, y: 0, w: 0, h: 0 };
function mixRect(out, a, b, u) {
  out.x = lerp(a.x, b.x, u); out.y = lerp(a.y, b.y, u); out.w = lerp(a.w, b.w, u); out.h = lerp(a.h, b.h, u);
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
// axes of a plot: two hairlines with open arrow tips (no numbers: the scene is schematic)
function axes(c, R, th, a, grow) {
  if (a <= 0.004) return;
  const x0 = R.x, yb = R.y + R.h;
  hair(c, x0, yb, x0 + R.w * grow, yb, th.line, a);
  hair(c, x0, yb, x0, yb - R.h * grow, th.line, a);
  if (grow > 0.98) {
    c.globalAlpha = a; c.strokeStyle = th.line; c.lineWidth = 1;
    c.beginPath();
    c.moveTo(x0 - 3.5, R.y + 6.5); c.lineTo(x0 + 0.5, R.y); c.lineTo(x0 + 4.5, R.y + 6.5);
    c.moveTo(x0 + R.w - 6, yb - 3.5); c.lineTo(x0 + R.w + 0.5, yb + 0.5); c.lineTo(x0 + R.w - 6, yb + 4.5);
    c.stroke();
  }
}

function draw(c, t, g, th, M) {
  const cD = th.pal.bottleneck.discrete, cC = th.pal.bottleneck.continuous;
  // the one plot becomes four: first four copies move apart, then each returns to its own pair of axes
  const F = g.F, ur = E5(t, FIN + 0.2, FIN + 1.6);
  const back = (k) => E5(t, FIN + 1.5 + 0.12 * k, FIN + 2.7 + 0.12 * k);
  // which view the cloud is in: v0 -> v1 by um
  let v0 = 0, v1 = 0, um = 0;
  for (let k = 1; k < 4; k++) if (t >= MOVE[k]) { v0 = k - 1; v1 = k; }
  const enter = (i) => E5(t, MOVE[0] + 0.014 * i, MOVE[0] + 1.3 + 0.014 * i); // from the blocks into the first plot
  const shift = (i) => (v1 === 0 ? 0 : E5(t, MOVE[v1] + 0.012 * i, MOVE[v1] + 1.25 + 0.012 * i));
  um = v1 === 0 ? 0 : E5(t, MOVE[v1], MOVE[v1] + 1.6);

  /* ---- the first picture: one dot per tokenizer, two bottleneck types */
  const ba = 1 - E(t, MOVE[0] - 0.3, MOVE[0] + 0.4);
  text(c, "one dot per tokenizer", g.blockHead.x, g.blockHead.y, g.fHead, th.ink, E(t, 0.3, 1.0) * ba, "center");
  text(c, "continuous", g.blockLab[0].x, g.blockLab[0].y + 8, g.fLab, th.ink2, E(t, 0.7, 1.4) * ba, "center");
  text(c, "discrete", g.blockLab[1].x, g.blockLab[1].y + 8, g.fLab, th.ink2, E(t, 1.1, 1.8) * ba, "center");

  /* ---- the plots: one until the closing picture, then four */
  const nPlots = ur > 0 ? 4 : 1;
  for (let k = nPlots - 1; k >= 0; k--) {
    const view = nPlots === 1 ? -1 : k; // -1: the travelling cloud
    const R = nPlots === 1 ? F : mixRect(RC, F, g.S[k], ur);
    const uf = nPlots === 1 ? 0 : back(k);
    const pa = E(t, TV[0], TV[0] + 0.7);
    axes(c, R, th, pa, nPlots === 1 ? E5(t, TV[0], TV[0] + 1.0) : 1);
    // axis names
    if (nPlots === 1) {
      const nameX = (i) => VIEWS[i].xl, nameY = (i) => VIEWS[i].yl;
      const xa = nameX(v0) === nameX(v1) ? 1 : -1, ya = nameY(v0) === nameY(v1) ? 1 : -1;
      const out = 1 - E(t, MOVE[v1] - 0.2, MOVE[v1] + 0.35), inn = E(t, MOVE[v1] + 0.45, MOVE[v1] + 1.1);
      const base = pa * E(t, TV[0] + 0.5, TV[0] + 1.2) * (1 - E(t, FIN - 0.3, FIN + 0.2));
      const xy = R.y + R.h + Math.max(22, 28 * g.s), yx = R.x - Math.max(11, 14 * g.s);
      if (v1 === 0 || xa > 0) text(c, nameX(v1), R.x + R.w / 2, xy, g.fAxis, th.ink, base, "center");
      else { text(c, nameX(v0), R.x + R.w / 2, xy, g.fAxis, th.ink, base * out, "center"); text(c, nameX(v1), R.x + R.w / 2, xy, g.fAxis, th.ink, base * inn, "center"); }
      if (v1 === 0 || ya > 0) vtext(c, nameY(v1), yx, R.y + R.h / 2, g.fAxis, th.ink, base);
      else { vtext(c, nameY(v0), yx, R.y + R.h / 2, g.fAxis, th.ink, base * out); vtext(c, nameY(v1), yx, R.y + R.h / 2, g.fAxis, th.ink, base * inn); }
    } else {
      const la = E(t, FIN + 2.3 + 0.12 * k, FIN + 3.0 + 0.12 * k);
      text(c, VIEWS[k].xl, R.x + R.w / 2, R.y + R.h + 17, g.fAxisS, th.ink2, la, "center");
      vtext(c, VIEWS[k].yl, R.x - 8, R.y + R.h / 2, g.fAxisS, th.ink2, la);
      // the finding of this view, above its plot
      const ta = E(t, FIN + 2.5 + 0.15 * k, FIN + 3.2 + 0.15 * k);
      text(c, VIEWS[k].id, R.x, R.y - 12, g.fNote, th.muted, ta, "left");
      text(c, VIEWS[k].find, R.x + 14, R.y - 12, g.fTitle, th.ink, ta, "left");
    }
    // the dots
    const rad = lerp(g.rd, g.rs, ur);
    for (let j = 0; j < N; j++) {
      const i = M.order[j];
      let x, y, a = 1;
      const on = (k2) => (M.has[k2][i] ? 1 : 0);
      if (view < 0) {
        const P0 = M.pos[v0][i], P1 = M.pos[v1][i], u = shift(j);
        x = R.x + R.w * lerp(P0[0], P1[0], u); y = R.y + R.h * (1 - lerp(P0[1], P1[1], u));
        a = lerp(on(v0), on(v1), u);
        if (v1 === 0) {
          const e = enter(j);
          x = lerp(g.bx[i], x, e); y = lerp(g.by[i], y, e);
          a = E(t, 0.15 + 0.022 * j, 0.6 + 0.022 * j) * lerp(1, on(0), e);
        }
      } else {
        const P0 = M.pos[3][i], P1 = M.pos[k][i];
        x = R.x + R.w * lerp(P0[0], P1[0], uf); y = R.y + R.h * (1 - lerp(P0[1], P1[1], uf));
        a = lerp(on(3), on(k), uf);
      }
      if (a <= 0.004) continue;
      dot(c, x, y, rad + 1.3, g.bgc, a);
      dot(c, x, y, rad, M.disc[i] ? cD : cC, a);
    }
  }

  /* ---- what the view shows (beside the one plot), and the colour key */
  const ka = E(t, MOVE[0] + 0.6, MOVE[0] + 1.3) * (1 - E(t, FIN, FIN + 0.5));
  if (ka > 0.004) {
    const x = g.TX, y = g.tall ? g.TY + 114 : g.F.y + g.F.h - 4;
    text(c, "bottleneck", x, y - 17, g.fNote, th.muted, ka, "left");
    dot(c, x + 4, y - 4, 4, cD, ka);
    text(c, "discrete", x + 14, y, g.fLab, th.ink2, ka, "left");
    const w = th.measure("discrete", g.fLab);
    dot(c, x + 14 + w + 20, y - 4, 4, cC, ka);
    text(c, "continuous", x + 14 + w + 30, y, g.fLab, th.ink2, ka, "left");
  }
  for (let k = 0; k < 4; k++) {
    const tin = MOVE[k] + (k === 0 ? 2.0 : 1.4), tout = k < 3 ? MOVE[k + 1] - 0.3 : FIN;
    const a = E(t, tin, tin + 0.7) * (1 - E(t, tout, tout + 0.4));
    if (a <= 0.004) continue;
    const V = VIEWS[k], x = g.TX, y = g.TY;
    text(c, `${V.id} · ${V.xl} and ${V.yl} · ${M.nIn[k]} tokenizers`, x, y, g.fLab, th.muted, a, "left");
    text(c, V.find, x, y + (g.tall ? 30 : 40 * Math.max(0.8, g.s)), g.fFind, th.ink, a, "left");
    const ly = y + (g.tall ? 52 : 68 * Math.max(0.8, g.s));
    for (let i = 0; i < V.say.length; i++) text(c, V.say[i], x, ly + i * (g.tall ? 15 : 18), g.fSay, th.ink2, a, "left");
  }

  // the colour key again, under the four views
  const kc = E(t, FIN + 3.0, FIN + 3.7);
  if (kc > 0.004) {
    const w0 = th.measure("bottleneck", g.fNote), w1 = th.measure("discrete", g.fLab), w2 = th.measure("continuous", g.fLab);
    const tot = w0 + 16 + 14 + w1 + 18 + 14 + w2;
    let x = g.W / 2 - tot / 2;
    const y = g.keyY;
    text(c, "bottleneck", x, y, g.fNote, th.muted, kc, "left");
    x += w0 + 16;
    dot(c, x + 4, y - 4, 4, cD, kc);
    text(c, "discrete", x + 14, y, g.fLab, th.ink2, kc, "left");
    x += 14 + w1 + 18;
    dot(c, x + 4, y - 4, 4, cC, kc);
    text(c, "continuous", x + 14, y, g.fLab, th.ink2, kc, "left");
  }

  /* ---- the statement */
  const sa = E(t, FIN + 3.5, FIN + 4.3);
  if (sa > 0.004) {
    const n = g.stLines.length, lh = g.tall ? 25 : 34, y = g.stY - (n - 1) * lh;
    const rw = 34 * E5(t, FIN + 3.3, FIN + 4.0);
    hair(c, g.W / 2 - rw / 2, y - (g.tall ? 30 : 40), g.W / 2 + rw / 2, y - (g.tall ? 30 : 40), th.gold, 1, 1.5);
    for (let i = 0; i < n; i++) text(c, g.stLines[i], g.W / 2, y + i * lh, g.fState, th.ink, sa, "center");
  }
}

/* ------------------------------------------------------------------ the scene object */
const scene = {
  id: "fig5",
  duration: D,
  aspect: { wide: 2.35, tall: 0.72 },
  // rows that stay empty for the whole animation (px, wide composition), measured 2026-11-23: see the engine
  margins: { w: [640, 656, 682, 712, 752, 802, 852, 912, 972, 1052, 1132, 1216], top: [14, 15, 17, 19, 21, 24, 28, 31, 35, 39, 43, 47], bottom: [22, 22, 23, 25, 27, 29, 31, 34, 36, 39, 42, 45] },
  chapters: [
    { id: "cloud", label: "Dots", t: 0, poster: 2.1 },
    { id: "a", label: "A · Decoding", t: TV[0], poster: TV[1] - 0.1 },
    { id: "b", label: "B · Encoding", t: TV[1], poster: TV[2] - 0.1 },
    { id: "c", label: "C · Latent", t: TV[2], poster: TV[3] - 0.1 },
    { id: "d", label: "D · Range", t: TV[3], poster: FIN - 0.1 },
    { id: "all", label: "Four views", t: FIN },
  ],
  files: [],
  caption: "Figure 5 composite scores",
  label: "Animation: one dot per tokenizer moves between four pairs of evaluation axes, after Figure 5 of the paper.",
  describe(M) {
    return (
      `After Figure 5 of the paper. Each dot is one tokenizer's composite scores, colored by bottleneck type (discrete or continuous). ` +
      `The dots move between four pairs of axes. A: reconstruction against behavioral decoding, ${M.nIn[0]} tokenizers, with no clear relation; tokenizers that reconstruct almost perfectly still span most of the decoding range. ` +
      `B: reconstruction against encoding, ${M.nIn[1]} tokenizers; encoding rises loosely with reconstruction, yet the near-perfect reconstructions range from 0 to 0.35 in encoding. ` +
      `C: reconstruction against latent structure preservation, all ${M.nIn[2]} tokenizers; the four best reconstructions rank 29th to 36th on latent structure. ` +
      `D: decoding against encoding, ${M.nIn[3]} tokenizers; the ten strongest decoders span almost the full range of encoding. A, B and D leave out the five tokenizers with 1 second tokens, as the paper does. ` +
      `The last picture shows the four views side by side above this statement: ${STATEMENT}.`
    );
  },
  prepare,
  layout,
  draw,
};
export default scene;
