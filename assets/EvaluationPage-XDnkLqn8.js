import {
  i as G,
  Z,
  r as b,
  $ as Pe,
  j as e,
  C as U,
  F as je,
  h as P,
  e as Te,
} from "./index-Ci_kntPc.js";
import {
  useTable2 as Fe,
  useTokenizers as Ie,
  A as C,
  axisShort as q,
  axisName as D,
  useMetrics as Y,
  C as B,
  S as H,
  h as I,
  D as y,
  RichText as V,
  L as useC,
  J as Readout,
  MetricList,
} from "./evaluation-Ca2g6OWf.js";
import { C as Be } from "./CompositeRadar-BmI7IuKD.js";
import { l as _e } from "./d3-BAmWK87L.js";
import { M as pe } from "./Math-BUuwxK60.js";
import { f as ye } from "./colors-BNFIJF04.js";
import { T as Term } from "./Term-DRTKHrHY.js";
import { DesiderataMap } from "./DesiderataMap.js";
import "./katex-Dg_knMyg.js";
const Ve = ["conv_vae_100", "wavelet_fsq", "compressed_sensing_100"],
  xe = 8;
function Xe(t, n) {
  return n === null || !Number.isFinite(n)
    ? 0
    : t === "compression"
      ? Math.max(-1.25, Math.min(1.25, Math.log10(Math.max(n, 0.001))))
      : n;
}
function Ge() {
  var w, c;
  const t = G(),
    n = Z(t),
    m = Fe(),
    f = Ie(),
    [p, r] = b.useState(Ve),
    ink = b.useMemo(
      () => (typeof document > "u" ? "" : getComputedStyle(document.documentElement).getPropertyValue("--ink").trim()),
      [t],
    ),
    j = b.useMemo(() => {
      var i;
      const a = new Map();
      for (const u of ((i = f.data) == null ? void 0 : i.tokenizers) ?? []) a.set(u.id, u.family_slug);
      return a;
    }, [f.data]),
    o = b.useMemo(() => {
      const rows = ((w = m.data) == null ? void 0 : w.rows) ?? [],
        seen = new Map();
      for (const r of rows) seen.set(r.label, (seen.get(r.label) ?? 0) + 1);
      return rows.map((r) => (seen.get(r.label) > 1 && r.token ? { ...r, label: `${r.label} (${r.token})` } : r));
    }, [m.data]),
    l = b.useMemo(() => {
      const a = new Map();
      return o
        .filter((i) => p.includes(i.tokenizer_id))
        .map((i) => {
          const u = j.get(i.tokenizer_id) ?? "poisson-baseline",
            d = a.get(u) ?? 0;
          a.set(u, d + 1);
          const k = n.tokenizerFamilies[u] ?? n.tokenizerFamilies["poisson-baseline"],
            T = d === 0 || !ink ? k : Pe(k, ink, 0.3 * d);
          /* † marks a decoding score from 1 s tokens (Table 2 footnote) */
          return {
            id: i.tokenizer_id,
            label: i.footnotes ? `${i.label} †` : i.label,
            color: T,
            values: C.map((L) => Xe(L, i.values[L])),
          };
        });
    }, [o, p, j, n, t, ink]),
    x = o
      .filter((a) => p.includes(a.tokenizer_id))
      .flatMap((a) => C.filter((i) => a.values[i] === null).map((i) => `${a.label}: ${q[i]}`)),
    S = (a) => r((i) => (i.includes(a) ? i.filter((u) => u !== a) : i.length >= xe ? i : [...i, a])),
    R = Object.entries(((c = m.data) == null ? void 0 : c.groups) ?? {});
  return e.jsxs(U, {
    title: "Compare Table 2 tokenizers",
    caption: e.jsxs(e.Fragment, {
      children: [
        "Dashed ring: Poisson floor (0). Solid ring: perfect (1). Compression is plotted as log10 of the bit ratio.",
        x.length ? ` Unevaluated axes are plotted at 0: ${x.join(", ")}.` : null,
        o.some((a) => p.includes(a.tokenizer_id) && a.footnotes)
          ? " † Decoding: 1 s tokens hold a whole decoding window, so their score is not directly comparable."
          : null,
      ],
    }),
    children: [
      e.jsx("div", {
        className: "radar-pick",
        role: "group",
        "aria-label": "Tokenizers to overlay (up to 8)",
        children: R.map(([a, i]) =>
          e.jsxs(
            "div",
            {
              children: [
                e.jsx("div", { className: "radar-pick-group", children: i }),
                e.jsx("div", {
                  className: "ev-check-row",
                  children: o
                    .filter((u) => u.group === a)
                    .map((u) => {
                      const d = j.get(u.tokenizer_id) ?? "poisson-baseline",
                        k = p.includes(u.tokenizer_id);
                      return e.jsxs(
                        "button",
                        {
                          type: "button",
                          className: "ev-check",
                          "aria-pressed": k,
                          disabled: !k && p.length >= xe,
                          onClick: () => S(u.tokenizer_id),
                          style: { "--sw": n.tokenizerFamilies[d] },
                          title: je[d],
                          children: [
                            e.jsx("span", {
                              className: "swatch",
                              style: { background: n.tokenizerFamilies[d] },
                            }),
                            u.label,
                          ],
                        },
                        u.tokenizer_id,
                      );
                    }),
                }),
              ],
            },
            a,
          ),
        ),
      }),
      m.loading
        ? e.jsx("div", { className: "chart-skeleton", style: { height: 380 } })
        : m.error
          ? e.jsx("p", {
              className: "small muted",
              style: { padding: 16 },
              children: "The axis scores could not be loaded.",
            })
          : l.length
            ? e.jsx(Be, {
                series: l,
                floor: 0,
                ceiling: 1,
                range: [-1.25, 1.25],
                ceilingLabel: "perfect",
                ariaLabel: "Radar of the seven evaluation axes for the selected tokenizers of the main table",
              })
            : e.jsx("p", {
                className: "small muted",
                style: { padding: 16 },
                children: "Select at least one tokenizer.",
              }),
    ],
  });
}
const O = [
  {
    id: "f1",
    label: "Spike-detection F1",
    direction: "higher",
    range: [0, 1],
    poisson: 0.25,
    perfect: 1,
    raw: 0.7,
    step: 0.01,
    unit: "",
  },
  {
    id: "fre",
    label: "Firing-rate error",
    direction: "lower",
    range: [0, 5],
    /* paper: FRE is not Poisson-normalised; its floor m_ref gives every unit the population mean rate,
       so the score is 1 − m / m_ref (the same expression below with perfect = 0) */
    poisson: 2,
    floorLabel: "Mean-rate reference m_ref",
    perfect: 0,
    raw: 0.5,
    step: 0.01,
    unit: "Hz",
  },
  {
    id: "scc",
    label: "Spike-count correlation (10 ms)",
    direction: "higher",
    range: [-1, 1],
    poisson: 0.4,
    perfect: 1,
    raw: 0.6,
    step: 0.01,
    unit: "r",
  },
  {
    id: "ffe",
    label: "Fano factor error",
    direction: "lower",
    range: [0, 2],
    poisson: 0.3,
    perfect: 0,
    raw: 0.8,
    step: 0.01,
    unit: "",
  },
];
/* (value − floor) / (perfect − floor): the same expression for higher-is-better and lower-is-better metrics */
function Ze(t, n, m) {
  const f = m - n,
    p = Math.abs(f) < 1e-9,
    r = p ? NaN : (t - n) / f;
  return { score: r, clipped: Math.max(-1, r), degenerate: p };
}
/* the number lines draw at the measured width of their box, so their 11px text is 11px on screen */
function useLineWidth(max) {
  const ref = b.useRef(null),
    [w, setW] = b.useState(max);
  return (
    b.useLayoutEffect(() => {
      const el = ref.current;
      if (!el) return;
      const upd = () => {
        const x = Math.min(max, Math.floor(el.getBoundingClientRect().width));
        x > 0 && setW(x);
      };
      if ((upd(), typeof ResizeObserver > "u")) return;
      const ro = new ResizeObserver(upd);
      return (ro.observe(el), () => ro.disconnect());
    }, [max]),
    [ref, w]
  );
}
function ue({ domain: t, floor: n, ceiling: m, value: f, color: p, label: r, clipBelow: j, width: o0 = 560 }) {
  const [box, o] = useLineWidth(o0),
    h = _e()
      .domain(t)
      .range([24, o - 24])
      .clamp(!0),
    S = h.ticks(o < 400 ? 4 : 6),
    R = m >= n == f >= n;
  return e.jsx("div", { className: "nl-box", ref: box, style: { maxWidth: o0 }, children: e.jsxs("svg", {
    viewBox: `0 0 ${o} 64`,
    width: o,
    height: 64,
    className: "numberline",
    role: "img",
    "aria-label": r,
    children: [
      j !== void 0
        ? e.jsx("rect", {
            x: h(t[0]),
            y: 22,
            width: Math.max(0, h(j) - h(t[0])),
            height: 20,
            className: "nl-clip",
          })
        : null,
      e.jsx("line", { x1: h(t[0]), x2: h(t[1]), y1: 32, y2: 32, className: "nl-axis" }),
      S.map((w) =>
        e.jsxs(
          "g",
          {
            children: [
              e.jsx("line", { x1: h(w), x2: h(w), y1: 28, y2: 36, className: "nl-axis" }),
              e.jsx("text", {
                x: h(w),
                y: 52,
                textAnchor: "middle",
                className: "nl-tick",
                children: ye(w, 2),
              }),
            ],
          },
          w,
        ),
      ),
      e.jsx("line", {
        x1: h(n),
        x2: h(f),
        y1: 32,
        y2: 32,
        className: "nl-span",
        stroke: R ? p : "var(--bad)",
      }),
      e.jsx("line", { x1: h(n), x2: h(n), y1: 14, y2: 44, className: "nl-floor" }),
      e.jsx("text", {
        x: h(n),
        y: 10,
        textAnchor: "middle",
        className: "nl-anchor-label",
        children: "floor",
      }),
      e.jsx("line", { x1: h(m), x2: h(m), y1: 14, y2: 44, className: "nl-ceiling" }),
      e.jsx("text", {
        x: h(m),
        y: 10,
        textAnchor: "middle",
        className: "nl-anchor-label",
        children: "ceiling",
      }),
      e.jsx("circle", { cx: h(f), cy: 32, r: 5, className: "nl-dot" }),
    ],
  }) });
}
function Ue() {
  const t = useC(),
    [n, m] = b.useState("f1"),
    f = O.find((l) => l.id === n) ?? O[0],
    [p, r] = b.useState(f.raw),
    [j, o] = b.useState(f.poisson),
    [l, x] = b.useState(f.perfect),
    h = (c) => {
      const a = O.find((i) => i.id === c);
      a && (m(c), r(a.raw), o(a.poisson), x(a.perfect));
    },
    S = Ze(p, j, l),
    R = (c) => c.toFixed(2);
  return e.jsx(U, {
    className: "ev-narrow",
    title: "Normalization calculator",
    caption:
      "Illustrative values. Scores below −1 (shaded) are clipped to −1 before entering the composite. Firing-rate error uses the constant population-mean-rate reference (m_ref) as 0, giving 1 − m / m_ref.",
    children: e.jsxs("div", {
      className: "demo-body",
      children: [
        e.jsxs(B, {
          children: [
            e.jsx(H, {
              label: "Example metric",
              value: n,
              onChange: h,
              options: O.map((c) => ({ value: c.id, label: c.label })),
            }),
            e.jsx(I, {
              label: `Raw value${f.unit ? ` (${f.unit})` : ""}`,
              value: p,
              min: f.range[0],
              max: f.range[1],
              step: f.step,
              onChange: r,
              format: R,
            }),
            e.jsx(I, {
              label: f.floorLabel ?? "Poisson floor",
              value: j,
              min: f.range[0],
              max: f.range[1],
              step: f.step,
              onChange: o,
              format: R,
            }),
            e.jsx(I, {
              label: "Perfect value",
              value: l,
              min: f.range[0],
              max: f.range[1],
              step: f.step,
              onChange: x,
              format: R,
            }),
          ],
        }),
        e.jsx(Readout, {
          label: "Normalized score",
          value: S.degenerate ? "undefined" : S.score,
          items: [{ label: "after the −1 clip", value: S.degenerate ? "undefined" : S.clipped }],
        }),
        e.jsxs("div", {
          className: "nl-stack",
          children: [
            e.jsx("h5", { className: "demo-panel-title", children: "Raw scale" }),
            e.jsx(ue, {
              domain: f.range,
              floor: j,
              ceiling: l,
              value: p,
              color: t.recon,
              label: `Raw metric value between the ${f.floorLabel ? "mean-rate reference" : "Poisson floor"} and the perfect ceiling`,
            }),
            e.jsx("h5", { className: "demo-panel-title", children: "Normalized scale" }),
            e.jsx(ue, {
              domain: [-1.5, 1.25],
              floor: 0,
              ceiling: 1,
              value: Number.isFinite(S.score) ? Math.max(-1.5, Math.min(1.25, S.score)) : 0,
              color: t.recon,
              label: "Normalized score on the −1.5 to 1.25 scale with the clip region",
              clipBelow: -1,
            }),
          ],
        }),
      ],
    }),
  });
}
function rs() {
  var j;
  Te("Evaluation framework");
  const m = Y(),
    p = ((j = m.data) == null ? void 0 : j.metrics) ?? [];
  return e.jsxs("article", {
    className: "ev-page",
    children: [
      e.jsxs("header", {
        children: [
          e.jsx("h1", { children: y.title }),
          e.jsxs("p", {
            children: [
              y.intro[0],
              e.jsx(Term, { id: "poisson-floor", children: "Poisson floor" }),
              y.intro[1],
              e.jsx(Term, { id: "composite-score", children: "composite" }),
              y.intro[2],
            ],
          }),
          e.jsx(DesiderataMap, {}),
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "axes",
        children: [e.jsx("h2", { id: "axes", children: "Seven axes" }), e.jsx(Ge, {})],
      }),
      e.jsxs("section", {
        "aria-labelledby": "normalization",
        children: [
          e.jsx("h2", { id: "normalization", children: "Score normalization" }),
          e.jsx("p", { children: e.jsx(V, { text: y.normalizationIntro }) }),
          e.jsx("div", {
            className: "metric-formula",
            children: e.jsx(pe, {
              display: !0,
              tex: "\\tilde m=\\frac{m_{\\text{model}}-m_{\\text{Poisson}}}{m_{\\text{perfect}}-m_{\\text{Poisson}}}",
            }),
          }),
          e.jsx(Ue, {}),
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "catalogue",
        children: [
          e.jsx("h2", { id: "catalogue", children: "Metrics by axis" }),
          e.jsxs("p", {
            children: [
              y.listIntro,
              " See ",
              e.jsx("a", { href: P("explorer"), children: "Explorer" }),
              " for per-model scores and ",
              e.jsx("a", { href: P("results"), children: "Results" }),
              " for summary tables.",
            ],
          }),
          m.loading && !m.data
            ? e.jsx("div", { className: "chart-skeleton", style: { height: 320 } })
            : m.data
              ? C.map((l) =>
                  e.jsxs(
                    b.Fragment,
                    {
                      children: [
                        e.jsx("h3", { id: `axis-${l}`, children: D[l] }),
                        e.jsx(MetricList, { metrics: p, axis: l }),
                      ],
                    },
                    l,
                  ),
                )
              : e.jsx("p", { className: "small muted", children: "The list of metrics could not be loaded." }),
        ],
      }),
    ],
  });
}
export { rs as default };
