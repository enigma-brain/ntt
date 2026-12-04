import { r as x, j as t, T as E } from "./index-Ci_kntPc.js";
import { B as q, C as B, h as y, S as G, F, G as $, J as RS, L as useC } from "./evaluation-Ca2g6OWf.js";
import { B as O, P as k, f as N } from "./colors-BNFIJF04.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const j = [
    { metric: "Spike-detection F1", direction: "higher", xT: 0.72, sensitivity: 1 },
    { metric: "Spike-count correlation", direction: "higher", xT: 0.55, sensitivity: 1.3 },
    { metric: "Firing-rate error (Hz)", direction: "lower", xT: 0.4, sensitivity: 1.6 },
    { metric: "ISI divergence (ms)", direction: "lower", xT: 6, sensitivity: 0.8 },
    { metric: "Participation-ratio error", direction: "lower", xT: 1.2, sensitivity: 1.1 },
  ],
  m = ["xS", "xSub", "xSrc"];
function V(f, l, c) {
  return f === "higher" ? (l !== 0 ? c / l : NaN) : c !== 0 ? l / c : NaN;
}
function Y({ focus: f = "retention" }) {
  const l = useC(),
    [c, C] = x.useState({ xT: 0, xS: 12, xSub: 15, xSrc: 35 }),
    [w, P] = x.useState(-3),
    [b, A] = x.useState("none"),
    [d, D] = x.useState("geometric"),
    g = Math.pow(10, w),
    a = x.useMemo(() => {
      const e = m.map((s) => {
          const h = c[s] / 100,
            p = j.map((i, u) => {
              const T = Math.max(0, 1 - h * i.sensitivity);
              let v = i.direction === "higher" ? i.xT * T : i.xT / Math.max(1e-6, T);
              b === "zero" && s === "xSrc" && u === 1 && (v = 0);
              const M = V(i.direction, i.xT, v),
                S = Math.min(1, Math.max(0, M));
              return { ...i, held: v, raw: M, clipped: S, floored: Math.max(S, g) };
            }),
            _ = p.reduce((i, u) => i + u.clipped, 0) / p.length,
            z = Math.exp(p.reduce((i, u) => i + Math.log(u.floored), 0) / p.length);
          return { tier: s, rows: p, arith: _, geo: z };
        }),
        /* only the cross-source (xSrc) tier is scored; xS and xSub are reported, not scored */
        o = e.find((s) => s.tier === "xSrc").rows,
        n = Math.exp(o.reduce((s, h) => s + Math.log(h.floored), 0) / o.length),
        r = o.reduce((s, h) => s + h.clipped, 0) / o.length;
      return { perTier: e, G: n, A: r };
    }, [c, g, b]);
  return t.jsxs(q, {
    caption: "Illustrative values. Because G is a geometric mean with floor ε = 10⁻³, a single collapsed metric pulls G down to roughly a quarter of the remaining metrics' level (for M = 5), while the arithmetic mean barely moves.",
    children: [
      t.jsxs(B, {
        children: [
          m.map((e) =>
            t.jsx(
              y,
              {
                label: `${E[e]} (${e}) degradation`,
                value: c[e],
                min: -20,
                max: 100,
                step: 1,
                onChange: (o) => C((n) => ({ ...n, [e]: o })),
                unit: "%",
              },
              e,
            ),
          ),
          t.jsx(y, {
            label: "ε floor (log10)",
            value: w,
            min: -6,
            max: -1,
            step: 0.5,
            onChange: P,
            format: (e) => `1e${e}`,
          }),
          t.jsx(G, {
            label: "Collapse one term",
            value: b,
            onChange: A,
            options: [
              { value: "none", label: "none" },
              { value: "zero", label: "count r = 0 on xSrc" },
            ],
          }),
          t.jsx(G, {
            label: "Aggregate",
            value: d,
            onChange: D,
            options: [
              { value: "geometric", label: "geometric mean" },
              { value: "arithmetic", label: "arithmetic mean" },
            ],
          }),
        ],
      }),
      t.jsx(RS, {
        label:
          d === "geometric"
            ? "Generalization G (geometric mean over metrics of xSrc retention)"
            : "Arithmetic mean over metrics of clipped xSrc retention",
        value: d === "geometric" ? a.G : a.A,
        items: [
          {
            label: d === "geometric" ? "Arithmetic mean, for comparison" : "Geometric mean, for comparison",
            value: d === "geometric" ? a.A : a.G,
          },
          ...a.perTier
            .filter((e) => e.tier !== "xSrc")
            .map((e) => ({ label: `${e.tier} (not scored)`, value: d === "geometric" ? e.geo : e.arith })),
        ],
      }),
      t.jsxs(F, {
        children: [
          t.jsxs($, {
            title: "Per-tier aggregate retention (only xSrc enters G; we report xS and xSub but do not score them)",
            children: [
              t.jsx(O, {
                ariaLabel: "Aggregate retention per held-out tier, geometric and arithmetic",
                values: a.perTier.flatMap((e) => [e.geo, e.arith]),
                labels: a.perTier.flatMap((e) => [`${e.tier} geo`, `${e.tier} arith`]),
                colors: a.perTier.flatMap((e) => [l.pal.tiers[e.tier], l.neutral]),
                yDomain: [0, 1.05],
                yLabel: "retention",
                height: 210,
                hlines: [{ at: 1, label: "no degradation", dashed: !1 }],
                valueLabels: !0,
              }),
              t.jsx(k, {
                items: [
                  ...m.map((e) => ({ label: `${e} geometric`, color: l.pal.tiers[e] })),
                  { label: "arithmetic", color: l.neutral },
                ],
              }),
            ],
          }),
          f === "composite" ? null : t.jsxs($, {
            title: "Per-metric clipped retention",
            children: [
              t.jsxs("table", {
                "aria-label": "Per-metric retention by tier",
                children: [
                  t.jsx("thead", {
                    children: t.jsxs("tr", {
                      children: [
                        t.jsx("th", { children: "Metric" }),
                        t.jsx("th", { children: "dir." }),
                        m.map((e) => t.jsx("th", { children: e }, e)),
                      ],
                    }),
                  }),
                  t.jsx("tbody", {
                    children: j.map((e, o) =>
                      t.jsxs(
                        "tr",
                        {
                          children: [
                            t.jsx("td", { children: e.metric }),
                            t.jsx("td", { children: e.direction === "higher" ? "↑" : "↓" }),
                            a.perTier.map((n) => {
                              const r = n.rows[o];
                              return t.jsxs(
                                "td",
                                {
                                  className: "num",
                                  title: r ? `raw ratio ${N(r.raw)}` : "",
                                  children: [
                                    r ? N(r.clipped, 3) : "—",
                                    r && r.raw > 1
                                      ? t.jsx("span", { className: "xs muted", children: " (clipped)" })
                                      : null,
                                  ],
                                },
                                n.tier,
                              );
                            }),
                          ],
                        },
                        e.metric,
                      ),
                    ),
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
export { Y as default };
