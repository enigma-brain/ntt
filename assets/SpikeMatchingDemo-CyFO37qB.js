import { r as o, j as s } from "./index-Ci_kntPc.js";
import {
  B as se,
  C as te,
  h as m,
  E as re,
  F as ae,
  G as P,
  J as RS,
  K as SR,
  L as useC,
  Q as RL,
} from "./evaluation-Ca2g6OWf.js";
import { L as le, B as me } from "./colors-BNFIJF04.js";
import { m as de } from "./rng-BW95R0eh.js";
import {
  g as pe,
  p as he,
  m as L,
  a as A,
  b as E,
  c as ue,
  s as be,
  r as N,
  B as pf,
} from "./spikes-Dr-Ms6Pe.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const u = 2e3,
  d = [0, 400];
function _e({ focus: t = "f1" }) {
  const a = useC(),
    [f, B] = o.useState(7),
    [S, O] = o.useState(20),
    [j, q] = o.useState(1),
    [v, z] = o.useState(0.1),
    [F, G] = o.useState(0.05),
    [p, H] = o.useState(1),
    [c, I] = o.useState(10),
    [l, U] = o.useState(5),
    e = o.useMemo(() => {
      const r = de(f * 1009 + 17),
        i = pe(r, S, u, 2),
        b = he(r, i, u, { jitterMs: j, jitterFrac: 1, dropFrac: v, addFrac: F }),
        g = L(i, b, p),
        W = A(g.tp, g.fp, g.fn),
        h = E(i, 1, u),
        x = E(b, 1, u),
        sm = L(i, b, 0.5);
      /* strict F1: same greedy spike-time matching, ±0.5 ms tolerance */
      const Q = A(sm.tp, sm.fp, sm.fn),
        Z = L(i, b, 5),
        K = ue(Z.deltas),
        X = be(h, x, c),
        k = N(h, l),
        Y = N(x, l);
      let y = 0;
      for (let n = 0; n < k.length; n++) y += Math.abs(k[n] - Y[n]) * (1e3 / l);
      y /= Math.max(1, k.length);
      /* rate-matched Poisson floor of the same train, scored with the same functions (own random stream) */
      const fl = pf(de(f * 1009 + 23), h, 10),
        fm = L(i, fl.times, p),
        fs = L(i, fl.times, 0.5);
      const fk = N(fl.counts, l);
      let fb = 0;
      for (let n = 0; n < k.length; n++) fb += Math.abs(k[n] - fk[n]) * (1e3 / l);
      fb /= Math.max(1, k.length);
      const floor = {
        f1: A(fm.tp, fm.fp, fm.fn).f1,
        strict: A(fs.tp, fs.fp, fs.fn).f1,
        precision: ue(L(i, fl.times, 5).deltas),
        sse: be(h, fl.counts, c).value,
        brd: fb,
      };
      return { orig: i, recon: b, m: g, ms: sm, scores: W, strict: Q, precisionMs: K, sse: X, brd: y, bo: h, br: x, floor };
    }, [f, S, j, v, F, p, c, l]),
    w = Array.from({ length: d[1] }, (r, i) => i + 0.5),
    CAP =
      t === "precision"
        ? "Simulated data. Temporal precision uses only matched spikes, so dropping spikes leaves it unchanged while jitter moves it directly."
        : t === "sse"
          ? "Simulated data. One missed or spurious spike adds about one unit before the division by the spike count; jitter smaller than σ has little effect."
          : t === "brd"
            ? `Simulated data. At ${l} ms bins, jitter below the bin width is invisible; dropped and added spikes change the per-bin rates.`
            : "Simulated data. Raising the tolerance recovers jittered spikes but never dropped ones.";
  return s.jsxs(se, {
    caption: CAP,
    children: [
      s.jsxs(te, {
        children: [
          s.jsx(m, {
            label: "Jitter",
            value: j,
            min: 0,
            max: 6,
            step: 0.25,
            onChange: q,
            unit: "ms",
            format: (r) => r.toFixed(2),
          }),
          s.jsx(m, {
            label: "Dropped spikes",
            value: v,
            min: 0,
            max: 0.5,
            step: 0.01,
            onChange: z,
            format: (r) => `${Math.round(r * 100)}%`,
          }),
          s.jsx(m, {
            label: "Added spikes",
            value: F,
            min: 0,
            max: 0.5,
            step: 0.01,
            onChange: G,
            format: (r) => `${Math.round(r * 100)}%`,
          }),
          s.jsx(m, {
            label: "F1 tolerance",
            value: p,
            min: 0,
            max: 5,
            step: 0.5,
            onChange: H,
            unit: "ms",
            format: (r) => r.toFixed(1),
          }),
          t === "sse"
            ? s.jsx(m, { label: "Smoothing σ", value: c, min: 1, max: 50, step: 1, onChange: I, unit: "ms" })
            : null,
          t === "brd"
            ? s.jsx(m, { label: "Rate bin", value: l, min: 1, max: 50, step: 1, onChange: U, unit: "ms" })
            : null,
          s.jsx(m, { label: "Firing rate", value: S, min: 2, max: 60, step: 1, onChange: O, unit: "Hz" }),
          s.jsx(re, { seed: f, onChange: B }),
        ],
      }),
      s.jsx(RS, {
        label:
          t === "precision"
            ? "Temporal precision (median |Δt| of matches within ±5 ms)"
            : t === "sse"
              ? `Smoothed squared error (σ = ${c} ms)`
              : t === "brd"
                ? `Binned rate difference (${l} ms bins)`
                : t === "strict"
                  ? "Strict F1 (±0.5 ms)"
                  : `Spike-detection F1 (±${p} ms)`,
        value: t === "precision" ? e.precisionMs : t === "sse" ? e.sse.value : t === "brd" ? e.brd : t === "strict" ? e.strict.f1 : e.scores.f1,
        unit: t === "precision" ? "ms" : t === "brd" ? "Hz" : void 0,
        marks: [
          { kind: "floor", label: "Poisson floor", at: e.floor[t] ?? e.floor.f1 },
        ],
        items:
          t === "f1" || t === "strict"
            ? t === "strict"
              ? [
                  { label: "Precision (±0.5 ms)", value: e.strict.precision },
                  { label: "Recall (±0.5 ms)", value: e.strict.recall },
                  { label: "Matched / spurious / missed", value: `${e.ms.tp} / ${e.ms.fp} / ${e.ms.fn}` },
                ]
              : [
                { label: "Precision", value: e.scores.precision },
                { label: "Recall", value: e.scores.recall },
                { label: "Matched / spurious / missed", value: `${e.m.tp} / ${e.m.fp} / ${e.m.fn}` },
              ]
            : [],
      }),
      s.jsx(RL, { tolerance: p }),
      s.jsx(SR, {
        ariaLabel: `Original and reconstructed spike trains, first ${d[1]} ms: ${e.m.tp} matched, ${e.m.fn} missed and ${e.m.fp} spurious spikes over the whole train`,
        orig: e.orig,
        recon: e.recon,
        pairs: e.m.pairs,
        window: d,
        tolerance: p,
      }),
      s.jsxs(ae, {
        children: [
          t === "sse"
            ? s.jsx(P, {
                title: `Gaussian-smoothed traces (σ = ${c} ms, L2-normalized kernel)`,
                children: s.jsx(le, {
                  ariaLabel: "Smoothed original and reconstructed traces",
                  series: [
                    { x: w, y: Array.from(e.sse.gx.subarray(0, d[1])), color: a.original },
                    { x: w, y: Array.from(e.sse.gy.subarray(0, d[1])), color: a.recon, dashed: !0 },
                  ],
                  xDomain: d,
                  xLabel: "time (ms)",
                  yLabel: "smoothed count",
                  height: 180,
                }),
              })
            : s.jsx(P, {
                title: "Precision, recall and F1 at the chosen tolerance",
                children: s.jsx(me, {
                  ariaLabel: "Precision, recall and F1",
                  values: [e.scores.precision, e.scores.recall, e.scores.f1, e.strict.f1],
                  labels: ["precision", "recall", "F1", "strict F1"],
                  colors: [a.neutral, a.neutral, t === "strict" ? a.neutral : a.recon, t === "strict" ? a.recon : a.neutral],
                  yDomain: [0, 1],
                  height: 180,
                  valueLabels: !0,
                }),
              }),
        ],
      }),
    ],
  });
}
export { _e as default };
