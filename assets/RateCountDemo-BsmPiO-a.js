import { r as b, j as e } from "./index-Ci_kntPc.js";
import {
  B as ee,
  C as ae,
  h as S,
  E as se,
  F as oe,
  G as H,
  J as RS,
  L as useC,
} from "./evaluation-Ca2g6OWf.js";
import { P as ie, L as A, f as le, B as Bars } from "./colors-BNFIJF04.js";
import { p as ce, m as me } from "./rng-BW95R0eh.js";
import { d as he, p as de, b as T, e as F, r as M, f as D, h as z } from "./spikes-Dr-Ms6Pe.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const y = 6e3,
  /* paper: count correlation and NMI at 1, 5, 10, 25, 50 ms bins, scores averaged over bins */
  P = [1, 5, 10, 25, 50];
const avg = (a) => {
  const f = a.filter(Number.isFinite);
  return f.length ? f.reduce((s, v) => s + v, 0) / f.length : NaN;
};
const nmiOf = (m) => (m.reliable ? m.nmi : NaN);
function ue(n, l, u = 10) {
  const c = new Float64Array(l.length);
  for (let m = 0; m < l.length; m += u) {
    let s = 0;
    const o = Math.min(l.length, m + u);
    for (let h = m; h < o; h++) s += l[h];
    const g = s / (o - m);
    for (let h = m; h < o; h++) c[h] = ce(n, g);
  }
  return c;
}
function ve({ focus: n = "count" }) {
  const l = useC(),
    [c, m] = b.useState(3),
    [s, o] = b.useState(2),
    [g, h] = b.useState(0.1),
    [i, C] = b.useState(0.1),
    [r, p] = b.useState(10),
    t = b.useMemo(() => {
      const a = me(c * 733 + 5),
        x = (d) => 12 + 10 * Math.sin((2 * Math.PI * d) / 1e3) + 6 * Math.sin((2 * Math.PI * d) / 230),
        R = he(a, x, y, 30, 1.5),
        _ = de(a, R, y, { jitterMs: s, jitterFrac: 1, dropFrac: g, addFrac: i }),
        f = T(R, 1, y),
        N = T(_, 1, y),
        w = ue(a, f),
        G = P.map((d) => F(M(f, d), M(N, d))),
        J = P.map((d) => F(M(f, d), M(w, d))),
        U = D(M(f, r), M(N, r)),
        V = D(M(f, r), M(w, r)),
        miAllR = P.map((d) => nmiOf(D(M(f, d), M(N, d)))),
        miAllP = P.map((d) => nmiOf(D(M(f, d), M(w, d)))),
        X = z(R, y),
        Q = z(_, y);
      let $ = 0;
      for (let d = 0; d < w.length; d++) $ += w[d];
      const W = ($ / y) * 1e3;
      return {
        orig: R,
        recon: _,
        bo: f,
        br: N,
        bp: w,
        corrRecon: G,
        corrPoisson: J,
        miRecon: U,
        miPoisson: V,
        miMeanR: avg(miAllR),
        miMeanP: avg(miAllP),
        corrMeanR: avg(G),
        corrMeanP: avg(J),
        rateO: X,
        rateR: Q,
        rateP: W,
        rateFn: x,
      };
    }, [c, s, g, i, r]),
    K = (a) => String(Math.round(Math.pow(2, a)));
  return e.jsxs(ee, {
    caption: n === "rate"
      ? "Simulated data. Dropping spikes lowers the rate in proportion, adding spikes raises it, and jitter leaves it unchanged."
      : "Simulated data. The rate-matched Poisson floor preserves the firing rate and the slow count correlation, but not the fine-bin correlation or the mutual information.",
    children: [
      e.jsxs(ae, {
        children: [
          e.jsx(S, {
            label: "Jitter",
            value: s,
            min: 0,
            max: 20,
            step: 0.5,
            onChange: o,
            unit: "ms",
            format: (a) => a.toFixed(1),
          }),
          e.jsx(S, {
            label: "Dropped spikes",
            value: g,
            min: 0,
            max: 0.5,
            step: 0.01,
            onChange: h,
            format: (a) => `${Math.round(a * 100)}%`,
          }),
          e.jsx(S, {
            label: "Added spikes",
            value: i,
            min: 0,
            max: 0.5,
            step: 0.01,
            onChange: C,
            format: (a) => `${Math.round(a * 100)}%`,
          }),
          n === "mi" ? e.jsx(S, { label: "Explore one bin", value: r, min: 1, max: 50, step: 1, onChange: p, unit: "ms" }) : null,
          e.jsx(se, { seed: c, onChange: m }),
        ],
      }),
      e.jsx(RS, {
        label:
          n === "rate"
            ? "Firing-rate error"
            : n === "mi"
              ? "Normalized mutual information (mean over 1, 5, 10, 25, 50 ms bins)"
              : "Spike-count correlation (mean over 1, 5, 10, 25, 50 ms bins)",
        value:
          n === "rate"
            ? Math.abs(t.rateO - t.rateR)
            : n === "mi"
              ? Number.isFinite(t.miMeanR)
                ? t.miMeanR
                : "NaN"
              : t.corrMeanR,
        unit: n === "rate" ? "Hz" : void 0,
        marks: [
          {
            kind: "floor",
            label: "Poisson floor",
            at:
              n === "rate"
                ? Math.abs(t.rateO - t.rateP)
                : n === "mi"
                  ? t.miMeanP
                  : t.corrMeanP,
          },
        ],
        items:
          n === "rate"
            ? [
                { label: "Original rate", value: t.rateO, unit: "Hz", digits: 2 },
                { label: "Reconstruction rate", value: t.rateR, unit: "Hz", digits: 2 },
              ]
            : n === "mi"
              ? [
                  { label: `NMI at ${r} ms`, value: t.miRecon.reliable ? t.miRecon.nmi : "NaN (unreliable)" },
                  { label: `MI at ${r} ms`, value: t.miRecon.mi, unit: "bits" },
                  { label: "Samples per occupied cell", value: t.miRecon.ratio, digits: 1 },
                ]
              : [
                  { label: "Count r at 1 ms (finest bin)", value: t.corrRecon[0] },
                  { label: "Poisson floor at 1 ms", value: t.corrPoisson[0] },
                ],
      }),
      n !== "count"
        ? null
        : e.jsx(ie, {
            items: [
              { label: "reconstruction", color: l.recon },
              { label: "Poisson floor (10 ms)", color: l.poisson, dashed: !0 },
            ],
          }),
      e.jsxs(oe, {
        children: [
          n !== "rate" ? null : e.jsx(H, {
            children: e.jsx(Bars, {
              ariaLabel: "Mean firing rate of the original, the reconstruction and the Poisson floor",
              values: [t.rateO, t.rateR, t.rateP],
              labels: ["original", "reconstruction", "Poisson floor"],
              colors: [l.original, l.recon, l.poisson],
              yLabel: "firing rate (Hz)",
              height: 200,
              valueLabels: !0,
            }),
          }),
          n !== "count" ? null : e.jsx(H, {
            title: "Spike-count correlation vs bin width",
            children: e.jsx(A, {
              ariaLabel:
                "Spike-count correlation as a function of bin width for the reconstruction and the Poisson floor",
              series: [
                { x: P.map((a) => Math.log2(a)), y: t.corrRecon, color: l.recon, points: !0 },
                { x: P.map((a) => Math.log2(a)), y: t.corrPoisson, color: l.poisson, dashed: !0, points: !0 },
              ],
              xTickValues: P.map((a) => Math.log2(a)),
              xTickFormat: K,
              yDomain: [-0.1, 1],
              xLabel: "bin width (ms)",
              yLabel: "Pearson r",
              height: 200,
              hlines: [{ at: 1, label: "perfect", dashed: !1 }],
            }),
          }),
          n !== "mi" ? null : e.jsx(H, {
            title: `Contingency table of counts at ${r} ms`,
            children: e.jsx(pe, { mi: t.miRecon, ramp: l.seqRamp }),
          }),
        ],
      }),
    ],
  });
}
function pe({ mi: n, ramp: l }) {
  var g;
  if (!n.table.length) return e.jsx("p", { className: "small muted", children: "Not enough samples." });
  const u = Math.min(n.table.length, 8),
    c = Math.min(((g = n.table[0]) == null ? void 0 : g.length) ?? 0, 8),
    m = Math.max(1, ...n.table.flat()),
    s = 26,
    o = 22;
  return e.jsxs("svg", {
    viewBox: `0 0 ${o + c * s + 4} ${o + u * s + 4}`,
    width: "100%",
    style: { maxWidth: o + c * s + 4 },
    className: "plot",
    role: "img",
    "aria-label": "Contingency table of original versus reconstructed counts",
    children: [
      Array.from({ length: c }, (h, i) =>
        e.jsx(
          "text",
          { x: o + i * s + s / 2, y: 12, textAnchor: "middle", className: "plot-tick", children: i },
          `c${i}`,
        ),
      ),
      Array.from({ length: u }, (h, i) =>
        e.jsx(
          "text",
          {
            x: o - 6,
            y: o + i * s + s / 2,
            dy: "0.32em",
            textAnchor: "end",
            className: "plot-tick",
            children: i,
          },
          `r${i}`,
        ),
      ),
      Array.from({ length: u }, (h, i) =>
        Array.from({ length: c }, (C, r) => {
          const p = n.table[i][r] ?? 0;
          return e.jsxs(
            "g",
            {
              children: [
                e.jsx("rect", {
                  x: o + r * s,
                  y: o + i * s,
                  width: s - 1,
                  height: s - 1,
                  fill: p > 0 ? l(Math.log1p(p) / Math.log1p(m)) : "var(--surface-2)",
                  rx: 2,
                }),
                e.jsx("text", {
                  x: o + r * s + s / 2,
                  y: o + i * s + s / 2,
                  dy: "0.32em",
                  textAnchor: "middle",
                  className: "plot-tick",
                  style: { fill: p > m / 3 ? "var(--surface)" : "var(--ink-2)" },
                  children: p > 0 ? (p >= 1e3 ? `${Math.round(p / 1e3)}k` : p) : "",
                }),
              ],
            },
            `${i}-${r}`,
          );
        }),
      ),
      e.jsx("text", {
        x: o + (c * s) / 2,
        y: o + u * s + 2,
        className: "plot-tick",
        textAnchor: "middle",
        style: { display: "none" },
        children: le(m),
      }),
    ],
  });
}
export { ve as default };
