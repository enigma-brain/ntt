import { r as m, j as o } from "./index-Ci_kntPc.js";
import {
  B as ia,
  C as la,
  S as ma,
  h as x,
  E as ca,
  F as ha,
  G as E,
  J as RS,
  L as useC,
} from "./evaluation-Ca2g6OWf.js";
import { P as da, H as pa, L as ga } from "./colors-BNFIJF04.js";
import { p as va, m as fa } from "./rng-BW95R0eh.js";
import {
  j as W,
  k as ba,
  d as Ia,
  p as xa,
  b as $,
  l as A,
  n as Sa,
  o as k,
  w as q,
  q as R,
  t as D,
  u as O,
  r as G,
} from "./spikes-Dr-Ms6Pe.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const c = 2e4,
  f = [1, 5, 10, 25, 50];
/* mean over windows of the per-window absolute Fano error (paper: windows 1, 5, 10, 25, 50 ms, averaged) */
const fe = (x, y) => x.reduce((s, v, i) => s + Math.abs(v - y[i]), 0) / x.length;
function Fa(t, r) {
  const p = [];
  for (let i = 0; i < t.length; i++) for (let n = 0; n < t[i]; n++) p.push(i + r());
  return p.sort((i, n) => i - n);
}
function ka({ focus: t = "isi" }) {
  const r = useC(),
    [p, i] = m.useState(11),
    [n, H] = m.useState(t === "fano" ? "modulated" : "regular"),
    [h, z] = m.useState(15),
    [C, B] = m.useState(3),
    [y, J] = m.useState(0.1),
    [M, Q] = m.useState(0.1),
    [u, U] = m.useState(10),
    a = m.useMemo(() => {
      const e = fa(p * 311 + 9),
        l =
          n === "regular"
            ? W(e, h, c, 6, 2)
            : n === "poisson"
              ? W(e, h, c, 1, 2)
              : n === "bursty"
                ? ba(e, h, c, 4, 4)
                : Ia(
                    e,
                    (s) => Math.max(0.5, h * (1 + 0.8 * Math.sin((2 * Math.PI * s) / 1500))),
                    c,
                    h * 1.8,
                    2,
                  ),
        j = xa(e, l, c, { jitterMs: C, jitterFrac: 1, dropFrac: y, addFrac: M }),
        g = $(l, 1, c),
        S = new Float64Array(g.length);
      for (let s = 0; s < g.length; s += 10) {
        let w = 0;
        const _ = Math.min(g.length, s + 10);
        for (let d = s; d < _; d++) w += g[d];
        const ra = w / (_ - s);
        for (let d = s; d < _; d++) S[d] = va(e, ra);
      }
      const L = Fa(S, e),
        v = A(l),
        b = A(j),
        I = A(L),
        F = Sa(0, 250, 26),
        Y = { o: k(v, F), r: k(b, F), p: k(I, F) },
        aa = { r: q(v, b), p: q(v, I) },
        ea = { o: R(v), r: R(b), p: R(I) },
        oa = { o: D(v), r: D(b), p: D(I) },
        T = $(j, 1, c),
        V = (s) => f.map((w) => O(G(s, w))),
        ta = { o: V(g), r: V(T), p: V(S) },
        P = (s) => O(G(s, u)),
        sa = { o: P(g), r: P(T), p: P(S) };
      return {
        orig: l,
        recon: j,
        pois: L,
        iO: v,
        iR: b,
        iP: I,
        edges: F,
        hist: Y,
        w1: aa,
        cvs: ea,
        cv2s: oa,
        fanos: ta,
        fanoAt: sa,
      };
    }, [p, n, h, C, y, M, u]),
    X = (e) => String(Math.round(Math.pow(2, e)));
  return o.jsxs(ia, {
    caption: t === "fano"
      ? "Simulated data. Regular firing gives F < 1 at short windows, bursts give F > 1, and slow rate modulation raises F above 1 only at long windows."
      : "Simulated data. The rate-matched Poisson floor does not preserve the ISI shape, CV or CV2 of the original, so these metrics measure structure beyond the rate.",
    children: [
      o.jsxs(la, {
        children: [
          o.jsx(ma, {
            label: "Firing regime",
            value: n,
            onChange: H,
            options: [
              { value: "regular", label: "regular (γ = 6)" },
              { value: "poisson", label: "Poisson" },
              { value: "bursty", label: "bursty" },
              { value: "modulated", label: "rate-modulated" },
            ],
          }),
          o.jsx(x, { label: "Firing rate", value: h, min: 3, max: 50, step: 1, onChange: z, unit: "Hz" }),
          o.jsx(x, {
            label: "Jitter",
            value: C,
            min: 0,
            max: 20,
            step: 0.5,
            onChange: B,
            unit: "ms",
            format: (e) => e.toFixed(1),
          }),
          o.jsx(x, {
            label: "Dropped spikes",
            value: y,
            min: 0,
            max: 0.5,
            step: 0.01,
            onChange: J,
            format: (e) => `${Math.round(e * 100)}%`,
          }),
          o.jsx(x, {
            label: "Added spikes",
            value: M,
            min: 0,
            max: 0.5,
            step: 0.01,
            onChange: Q,
            format: (e) => `${Math.round(e * 100)}%`,
          }),
          t === "fano"
            ? o.jsx(x, { label: "Explore one window", value: u, min: 1, max: 50, step: 1, onChange: U, unit: "ms" })
            : null,
          o.jsx(ca, { seed: p, onChange: i }),
        ],
      }),
      o.jsx(RS, {
        label:
          t === "cv"
            ? "ISI CV error"
            : t === "cv2"
              ? "ISI CV2 error"
              : t === "fano"
                ? "Fano factor error (mean over 1, 5, 10, 25, 50 ms windows)"
                : "ISI divergence (1-Wasserstein)",
        value:
          t === "cv"
            ? Math.abs(a.cvs.o - a.cvs.r)
            : t === "cv2"
              ? Math.abs(a.cv2s.o - a.cv2s.r)
              : t === "fano"
                ? fe(a.fanos.o, a.fanos.r)
                : a.w1.r,
        unit: t === "isi" ? "ms" : void 0,
        marks: [
          {
            kind: "floor",
            label: "Poisson floor",
            at:
              t === "cv"
                ? Math.abs(a.cvs.o - a.cvs.p)
                : t === "cv2"
                  ? Math.abs(a.cv2s.o - a.cv2s.p)
                  : t === "fano"
                    ? fe(a.fanos.o, a.fanos.p)
                    : a.w1.p,
          },
        ],
        items:
          t === "cv"
            ? [
                { label: "CV original", value: a.cvs.o },
                { label: "CV reconstruction", value: a.cvs.r },
                { label: "CV Poisson floor", value: a.cvs.p },
              ]
            : t === "cv2"
              ? [
                  { label: "CV2 original", value: a.cv2s.o },
                  { label: "CV2 reconstruction", value: a.cv2s.r },
                  { label: "CV2 Poisson floor", value: a.cv2s.p },
                ]
              : t === "fano"
                ? [
                    { label: `F original (${u} ms)`, value: a.fanoAt.o },
                    { label: `F reconstruction (${u} ms)`, value: a.fanoAt.r },
                    { label: `F Poisson floor (${u} ms)`, value: a.fanoAt.p },
                    { label: `Error at ${u} ms`, value: Math.abs(a.fanoAt.o - a.fanoAt.r) },
                  ]
                : [
                    { label: "Spikes, original", value: a.orig.length },
                    { label: "Spikes, reconstruction", value: a.recon.length },
                  ],
      }),
      o.jsx(da, {
        items: [
          { label: "original", color: r.original },
          { label: "reconstruction", color: r.recon },
          { label: "Poisson floor (10 ms)", color: r.poisson, dashed: !0 },
        ],
      }),
      o.jsxs(ha, {
        children: [
          t === "fano" ? null : o.jsxs(E, {
            title: "Inter-spike-interval distributions",
            children: [
              o.jsx(pa, {
                ariaLabel: "ISI histograms of original, reconstruction and Poisson floor",
                edges: a.edges,
                series: [
                  { values: a.hist.o, color: r.original },
                  { values: a.hist.r, color: r.recon },
                  { values: a.hist.p, color: r.poisson },
                ],
                xLabel: "ISI (ms)",
                yLabel: "fraction",
                normalize: !0,
                height: 200,
              }),
            ],
          }),
          t !== "fano" ? null : o.jsxs(E, {
            title: "Fano factor against window length",
            children: [
              o.jsx(ga, {
                ariaLabel: "Fano factor against window length for original, reconstruction and Poisson floor",
                series: [
                  { x: f.map((e) => Math.log2(e)), y: a.fanos.o, color: r.original, points: !0 },
                  { x: f.map((e) => Math.log2(e)), y: a.fanos.r, color: r.recon, points: !0 },
                  { x: f.map((e) => Math.log2(e)), y: a.fanos.p, color: r.poisson, dashed: !0, points: !0 },
                ],
                xTickValues: f.map((e) => Math.log2(e)),
                xTickFormat: X,
                xLabel: "window (ms)",
                yLabel: "Fano factor",
                height: 200,
                hlines: [{ at: 1, label: "Poisson F = 1" }],
                vlines: [{ at: Math.log2(u), label: `${u} ms` }],
              }),
            ],
          }),
        ],
      }),
    ],
  });
}
export { ka as default };
