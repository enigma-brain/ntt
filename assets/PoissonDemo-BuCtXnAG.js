import { u as _, r as j, j as e, C as F, R as y, ag as z, Y as S } from "./index-Ci_kntPc.js";
const v = 1e3,
  P = 12,
  L = [1, 10, 100, 1e3];
function V(p, t) {
  const n = S(p * 104729 + 7),
    o = [];
  for (let c = 0; c < P; c++) {
    const a = n() * Math.PI * 2,
      k = 0.4 + 0.5 * n(),
      h = 0.5 + 2 * n(),
      l = t * (0.4 + 1.2 * n()),
      m = [];
    let u = -10,
      i = 0;
    for (let d = 0; d < v; d++) {
      const x = 1 + k * Math.sin(2 * Math.PI * h * (d / 1e3) + a);
      let f = (l * x) / 1e3;
      (i > 0 ? ((f = 0.45), i--) : n() < 0.0015 && (i = 3 + Math.floor(n() * 3)),
        d - u > 2 && n() < f && (m.push(d), (u = d)));
    }
    o.push(m);
  }
  return o;
}
function q(p, t, n) {
  const o = S(n * 7 + 42);
  return p.map((c) => {
    const a = new Array(v).fill(0);
    for (const l of c) a[Math.floor(l)]++;
    const k = [],
      h = Math.floor(v / t);
    for (let l = 0; l < h; l++) {
      let m = 0;
      for (let i = 0; i < t; i++) m += a[l * t + i];
      const u = m / t;
      for (let i = 0; i < t; i++) {
        const d = z(o, u);
        for (let x = 0; x < d; x++) k.push(l * t + i + x * 0.3);
      }
    }
    return k;
  });
}
function w(p) {
  if (p.length < 3) return null;
  const t = p.slice(1).map((c, a) => c - p[a]),
    n = t.reduce((c, a) => c + a, 0) / t.length,
    o = t.reduce((c, a) => c + (a - n) ** 2, 0) / t.length;
  return n > 0 ? Math.sqrt(o) / n : null;
}
function U() {
  const p = _(),
    [t, n] = j.useState(20),
    [o, c] = j.useState(10),
    [a, k] = j.useState(1),
    h = j.useMemo(() => V(a, t), [a, t]),
    l = j.useMemo(() => q(h, o, a), [h, o, a]),
    m = j.useMemo(() => Array.from({ length: P }, (s, r) => `u${r + 1}`), []),
    u = h.map((s, r) => ({ unit: m[r], nIn: s.length, nOut: l[r].length, cvIn: w(s), cvOut: w(l[r]) })),
    i = (s) => {
      const r = s.filter((g) => g !== null);
      return r.length ? r.reduce((g, N) => g + N, 0) / r.length : null;
    },
    d = i(u.map((s) => s.cvIn)),
    x = i(u.map((s) => s.cvOut)),
    f = u.reduce((s, r) => s + r.nIn, 0),
    I = u.reduce((s, r) => s + r.nOut, 0),
    C = h.reduce((s, r, g) => s + r.filter((O) => l[g].some((T) => Math.abs(T - O) <= 0.5)).length, 0),
    M = e.jsxs("div", {
      className: "tk-toolbar",
      children: [
        e.jsxs("label", {
          className: "tk-field tk-slider",
          children: [
            e.jsxs("span", {
              className: "tk-field-head",
              children: [
                e.jsx("span", { className: "tk-label", children: "Mean rate" }),
                e.jsxs("output", { className: "tk-value", children: ["≈ ", t, " Hz"] }),
              ],
            }),
            e.jsx("input", {
              type: "range",
              min: 2,
              max: 80,
              value: t,
              onChange: (s) => n(Number(s.target.value)),
            }),
          ],
        }),
        e.jsxs("div", {
          className: "tk-field",
          children: [
            e.jsxs("span", { className: "tk-label", children: ["Rate bin ", e.jsx("i", { children: "Δr" })] }),
            e.jsx("div", {
              className: "seg",
              role: "group",
              "aria-label": "Rate-estimation bin",
              children: L.map((s) =>
                e.jsx(
                  "button",
                  {
                    type: "button",
                    className: "seg-btn",
                    "aria-pressed": o === s,
                    onClick: () => c(s),
                    children: s >= 1e3 ? `${s / 1e3} s` : `${s} ms`,
                  },
                  s,
                ),
              ),
            }),
          ],
        }),
        e.jsx("button", {
          type: "button",
          className: "btn btn-sm",
          onClick: () => k((s) => s + 1),
          children: "Redraw",
        }),
      ],
    });
  return e.jsxs(F, {
    caption:
      "Simulated data. The Poisson resample keeps every unit's expected spike count per rate bin but scatters the spikes, so bursts and regular ISIs disappear while the slow rate profile remains.",
    children: [
      M,
      e.jsxs("div", {
        className: "tk-rasters",
        children: [
          e.jsxs("div", {
            className: "tk-raster-box",
            children: [
              e.jsxs("div", {
                className: "tk-raster-title",
                children: [
                  e.jsx("span", { children: "Input raster" }),
                  e.jsxs("span", {
                    className: "muted",
                    children: [f, " spikes, mean ISI CV ", d === null ? "n/a" : d.toFixed(2)],
                  }),
                ],
              }),
              e.jsx(y, {
                spikes: { unitIds: m, times: h },
                window: [0, v],
                height: 220,
                showLabels: !0,
                ariaLabel: "Simulated input spike raster",
              }),
            ],
          }),
          e.jsxs("div", {
            className: "tk-raster-box",
            children: [
              e.jsxs("div", {
                className: "tk-raster-title",
                children: [
                  e.jsxs("span", {
                    children: ["Poisson resample at Δr = ", o >= 1e3 ? `${o / 1e3} s` : `${o} ms`],
                  }),
                  e.jsxs("span", {
                    className: "muted",
                    children: [I, " spikes, mean ISI CV ", x === null ? "n/a" : x.toFixed(2)],
                  }),
                ],
              }),
              e.jsx(y, {
                spikes: { unitIds: m, times: l },
                window: [0, v],
                height: 220,
                showLabels: !0,
                color: p.tokenizerFamilies["poisson-baseline"],
                ariaLabel: "Poisson resampled raster",
              }),
            ],
          }),
        ],
      }),
      e.jsxs("p", {
        className: "tk-readline",
        "aria-live": "polite",
        children: [
          f ? Math.round((100 * C) / f) : 0,
          " % of the input spikes have a resampled spike within ±0.5 ms (the strict-F1 tolerance).",
        ],
      }),
    ],
  });
}
export { U as PoissonDemo };
