import { r as v, j as e } from "./index-Ci_kntPc.js";
import {
  B as Z,
  C as J,
  h as R,
  E as Y,
  F as ee,
  G as N,
  J as RS,
  L as useC,
} from "./evaluation-Ca2g6OWf.js";
import { P as te, B as L, a as q } from "./colors-BNFIJF04.js";
import { r as C, m as oe } from "./rng-BW95R0eh.js";
import {
  c as E,
  s as I,
  p as K,
  t as B,
  a as se,
  b as D,
  d as F,
  e as ne,
  o as V,
} from "./linalg-D26bNsTG.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const f = 12,
  z = 400;
function ie(n, s, u, P, g) {
  const h = oe(n * 419 + 3),
    c = Array.from({ length: s }, () => Array.from({ length: f }, () => C(h))),
    l = Array.from({ length: s }, () => Array.from({ length: f }, () => C(h))),
    r = V(c),
    x = V([...r, ...l]).slice(r.length),
    m = (u * Math.PI) / 180,
    j = r.map((y, b) => y.map((p, o) => Math.cos(m) * p + Math.sin(m) * (x[b] ?? x[0] ?? y)[o])),
    d = Array.from({ length: s }, (y, b) => 3 / Math.sqrt(b + 1)),
    w = [],
    a = [];
  for (let y = 0; y < z; y++) {
    const b = d.map((t) => t * C(h)),
      p = new Array(f).fill(0),
      o = new Array(f).fill(0);
    for (let t = 0; t < s; t++)
      for (let i = 0; i < f; i++) ((p[i] = p[i] + b[t] * r[t][i]), (o[i] = o[i] + b[t] * j[t][i]));
    for (let t = 0; t < f; t++) {
      const i = P * C(h);
      ((p[t] = p[t] + i), (o[t] = o[t] + i + g * C(h)));
    }
    (w.push(p), a.push(o));
  }
  return { X: w, Xr: a };
}
function ve({ focus: n = "pr" }) {
  const s = useC(),
    [u, P] = v.useState(2),
    [g, h] = v.useState(3),
    [c, l] = v.useState(20),
    [r, x] = v.useState(1),
    [m, j] = v.useState(0.8),
    [d, w] = v.useState(3),
    a = v.useMemo(() => {
      const { X: o, Xr: t } = ie(u, g, c, r, m),
        i = E(o),
        _ = E(t),
        A = I(i).values,
        k = I(_).values,
        T = K(A),
        O = K(k),
        X = B(i, d),
        G = B(_, d),
        W = se(X, G),
        S = D(i),
        M = D(_),
        Q = F(i),
        U = F(_);
      return {
        eig: A,
        eigR: k,
        pr: T,
        prR: O,
        so: W,
        cpl: S,
        cplR: M,
        R: Q,
        Rr: U,
        pcc: ne(S, M),
      };
    }, [u, g, c, r, m, d]),
    p = Array.from({ length: f }, (o, t) => `u${t}`);
  return e.jsxs(Z, {
    caption:
      n === "so"
        ? "Simulated data: a low-rank population of 12 units. Raising the subspace rotation lowers the overlap even when the eigen-spectrum, participation ratio and coupling vector barely change."
        : n === "pc"
          ? "Simulated data: a low-rank population of 12 units. Each point is one unit. A unit on the diagonal keeps its coupling to the population."
          : "Simulated data: a low-rank population of 12 units. Independent reconstruction noise flattens the eigen-spectrum and raises the participation ratio.",
    children: [
      e.jsxs(J, {
        children: [
          e.jsx(R, {
            label: "Latent rank",
            value: g,
            min: 1,
            max: 6,
            step: 1,
            onChange: (o) => {
              (h(o), d > o + 2 && w(o));
            },
          }),
          e.jsx(R, {
            label: "Subspace rotation θ",
            value: c,
            min: 0,
            max: 90,
            step: 1,
            onChange: l,
            unit: "°",
          }),
          e.jsx(R, {
            label: "Private noise",
            value: r,
            min: 0.1,
            max: 3,
            step: 0.1,
            onChange: x,
            format: (o) => o.toFixed(1),
          }),
          e.jsx(R, {
            label: "Reconstruction noise",
            value: m,
            min: 0,
            max: 3,
            step: 0.1,
            onChange: j,
            format: (o) => o.toFixed(1),
          }),
          n === "so" ? e.jsx(R, { label: "Subspace K", value: d, min: 1, max: 8, step: 1, onChange: w }) : null,
          e.jsx(Y, { seed: u, onChange: P }),
        ],
      }),
      e.jsx(RS, {
        label:
          n === "so"
            ? `Subspace overlap (chordal, 1 − √(mean sin²θ), top-${d} subspaces)`
            : n === "pc"
              ? "Population coupling preservation (concordance correlation, CCC)"
              : "Participation-ratio error",
        value: n === "so" ? a.so.chordal : n === "pc" ? a.pcc : Math.abs(a.pr - a.prR),
        items:
          n === "so"
            ? [{ label: "Mean cos θ (saturates; not scored)", value: a.so.meanCos }]
            : n === "pc"
            ? []
            : [
                  { label: "PR original", value: a.pr, digits: 2 },
                  { label: "PR reconstruction", value: a.prR, digits: 2 },
                ],
      }),
      e.jsx(te, {
        items: [
          { label: "original", color: s.original },
          { label: "reconstruction", color: s.recon },
        ],
      }),
      e.jsxs(ee, {
        children: [
          n === "so" || n === "pc" ? null : e.jsxs(N, {
            title: "Covariance eigen-spectrum",
            children: [
              e.jsx(L, {
                ariaLabel: "Covariance eigenvalues of the original population",
                values: a.eig,
                labels: a.eig.map((o, t) => `${t + 1}`),
                colors: s.original,
                yLabel: "eigenvalue λ",
                xLabel: "component (original)",
                height: 150,
              }),
              e.jsx(L, {
                ariaLabel: "Covariance eigenvalues of the reconstruction",
                values: a.eigR,
                labels: a.eigR.map((o, t) => `${t + 1}`),
                colors: s.recon,
                yLabel: "eigenvalue λ",
                xLabel: "component (reconstruction)",
                height: 150,
              }),
            ],
          }),
          n !== "so" ? null : e.jsxs(N, {
            title: `Principal angles between the top-${d} subspaces`,
            children: [
              e.jsx(le, { angles: a.so.angles, color: s.recon }),
            ],
          }),
          n !== "pc" ? null : e.jsxs(N, {
            title: "Population coupling per unit",
            children: [
              e.jsx(ce, { a: a.cpl, b: a.cplR, color: s.recon }),
            ],
          }),
          e.jsxs(N, {
            title: "Noise-correlation matrices",
            children: [
              e.jsxs("div", {
                className: "demo-grid",
                style: { padding: 0, gridTemplateColumns: "repeat(2, minmax(0, 1fr))" },
                children: [
                  e.jsx(q, {
                    ariaLabel: "Pairwise correlation matrix of the original population",
                    matrix: a.R,
                    domain: [-1, 1],
                    ramp: s.ramp,
                    size: 200,
                    labels: p,
                    title: "original",
                  }),
                  e.jsx(q, {
                    ariaLabel: "Pairwise correlation matrix of the reconstruction",
                    matrix: a.Rr,
                    domain: [-1, 1],
                    ramp: s.ramp,
                    size: 200,
                    labels: p,
                    title: "reconstruction",
                  }),
                ],
              }),
            ],
          }),
        ],
      }),
    ],
  });
}
function le({ angles: n, color: s }) {
  return e.jsxs("svg", {
    viewBox: "0 0 340 184",
    width: "100%",
    style: { maxWidth: 340 },
    className: "plot",
    role: "img",
    "aria-label": "Principal angles drawn as arcs from the horizontal axis",
    children: [
      e.jsx("path", { d: "M24,166 L174,166 A150,150 0 0 0 24,16", fill: "none", className: "plot-grid" }),
      e.jsx("line", { x1: 24, y1: 166, x2: 174, y2: 166, className: "plot-axis" }),
      [15, 30, 45, 60, 75].map((l) => {
        const r = (l * Math.PI) / 180;
        return e.jsxs(
          "text",
          {
            x: 24 + 162 * Math.cos(r),
            y: 166 - 162 * Math.sin(r),
            className: "plot-tick",
            textAnchor: "middle",
            dy: "0.32em",
            children: [l, "°"],
          },
          l,
        );
      }),
      n.map((l, r) =>
        e.jsx(
          "line",
          {
            x1: 24,
            y1: 166,
            x2: 24 + 150 * Math.cos(l),
            y2: 166 - 150 * Math.sin(l),
            stroke: s,
            strokeWidth: 2,
            opacity: 0.9 - r * 0.08,
          },
          r,
        ),
      ),
      e.jsx("text", { x: 178, y: 180, className: "plot-tick", children: "original subspace" }),
    ],
  });
}
function ce({ a: n, b: s, color: u }) {
  const c = Math.min(-0.2, ...n, ...s),
    l = Math.max(0.6, ...n, ...s),
    r = (m) => 46 + ((m - c) / (l - c)) * 254,
    x = (m) => 166 - ((m - c) / (l - c)) * 156,
    /* ticks on both axes (the plot had axis titles only): multiples of 0.2, or of 0.4 on a long range */
    step = l - c > 1.2 ? 0.4 : 0.2,
    tk = [];
  for (let m = Math.ceil(c / step - 1e-9) * step; m <= l + 1e-9; m += step) tk.push(Math.abs(m) < 1e-9 ? 0 : +m.toFixed(1));
  const fmt = (m) => String(m).replace("-", "−");
  return e.jsxs("svg", {
    viewBox: "0 0 310 206",
    width: "100%",
    style: { maxWidth: 310 },
    className: "plot",
    role: "img",
    "aria-label": "Per-unit population coupling in the original against the reconstruction",
    children: [
      tk.map((m) =>
        e.jsxs(
          "g",
          {
            children: [
              e.jsx("line", { x1: r(m), x2: r(m), y1: 10, y2: 166, className: "plot-grid" }),
              e.jsx("line", { x1: 46, x2: 300, y1: x(m), y2: x(m), className: "plot-grid" }),
              e.jsx("text", { x: r(m), y: 181, textAnchor: "middle", className: "plot-tick", children: fmt(m) }),
              e.jsx("text", {
                x: 40,
                y: x(m),
                dy: "0.32em",
                textAnchor: "end",
                className: "plot-tick",
                children: fmt(m),
              }),
            ],
          },
          m,
        ),
      ),
      e.jsx("line", { x1: r(c), y1: x(c), x2: r(l), y2: x(l), className: "plot-ref is-dashed" }),
      e.jsx("line", { x1: 46, x2: 300, y1: 166, y2: 166, className: "plot-axis" }),
      e.jsx("line", { x1: 46, x2: 46, y1: 10, y2: 166, className: "plot-axis" }),
      n.map((m, j) =>
        e.jsx("circle", { cx: r(m), cy: x(s[j]), r: 4.5, fill: u, stroke: "var(--surface)", strokeWidth: 1.5 }, j),
      ),
      e.jsx("text", {
        x: 173,
        y: 201,
        textAnchor: "middle",
        className: "plot-label",
        children: "coupling, original",
      }),
      e.jsx("text", {
        transform: "translate(10,88) rotate(-90)",
        textAnchor: "middle",
        className: "plot-label",
        children: "coupling, reconstruction",
      }),
    ],
  });
}
export { ve as default };
