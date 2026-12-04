const __vite__mapDeps = (
  i,
  m = __vite__mapDeps,
  d = m.f ||
    (m.f = [
      "./SpikeMatchingDemo-CyFO37qB.js",
      "./index-Ci_kntPc.js",
      "./index-CyAAZJgQ.css",
      "./Math-BUuwxK60.js",
      "./katex-Dg_knMyg.js",
      "./katex-DLVrwanO.css",
      "./evaluation-Ca2g6OWf.js",
      "./Term-DRTKHrHY.js",
      "./evaluation-Q32rsxm9.css",
      "./colors-BNFIJF04.js",
      "./d3-BAmWK87L.js",
      "./rng-BW95R0eh.js",
      "./spikes-Dr-Ms6Pe.js",
      "./RateCountDemo-BsmPiO-a.js",
      "./IsiFanoDemo-CdDU2FyY.js",
      "./CorrelogramDemo-BtM-tCri.js",
      "./PopulationGeometryDemo-v8IUI9mH.js",
      "./linalg-D26bNsTG.js",
      "./LatentStructureDemo-DPBxSpY8.js",
      "./GeneralizationDemo-CDmEitJr.js",
      "./CompressionDemo-DIUuJG4B.js",
    ]),
) => i.map((i) => d[i]);
import { r as b, _ as N, j as e, h as d, e as ue, N as Num } from "./index-Ci_kntPc.js";
import { M as he } from "./Math-BUuwxK60.js";
import {
  useRuns as J,
  useMetrics as be,
  findMetric as ye,
  V as we,
  RichText as z,
  axisName,
  N as Re2,
  MetricList,
  definitionOf,
  inExport,
} from "./evaluation-Ca2g6OWf.js";
import "./katex-Dg_knMyg.js";
import "./Term-DRTKHrHY.js";
const I = (s) => b.lazy(s),
  T = I(() =>
    N(
      () => import("./SpikeMatchingDemo-CyFO37qB.js"),
      __vite__mapDeps([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
      import.meta.url,
    ),
  ),
  K = I(() =>
    N(
      () => import("./RateCountDemo-BsmPiO-a.js"),
      __vite__mapDeps([13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
      import.meta.url,
    ),
  ),
  Z = I(() =>
    N(
      () => import("./IsiFanoDemo-CdDU2FyY.js"),
      __vite__mapDeps([14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
      import.meta.url,
    ),
  ),
  X = I(() =>
    N(
      () => import("./CorrelogramDemo-BtM-tCri.js"),
      __vite__mapDeps([15, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
      import.meta.url,
    ),
  ),
  Y = I(() =>
    N(
      () => import("./PopulationGeometryDemo-v8IUI9mH.js"),
      __vite__mapDeps([16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17]),
      import.meta.url,
    ),
  ),
  S = I(() =>
    N(
      () => import("./LatentStructureDemo-DPBxSpY8.js"),
      __vite__mapDeps([18, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 12]),
      import.meta.url,
    ),
  ),
  re = I(() =>
    N(
      () => import("./GeneralizationDemo-CDmEitJr.js"),
      __vite__mapDeps([19, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
      import.meta.url,
    ),
  ),
  q = I(() =>
    N(
      () => import("./CompressionDemo-DIUuJG4B.js"),
      __vite__mapDeps([20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
      import.meta.url,
    ),
  ),
  n = (s, o) => ({ component: s, focus: o }),
  De = {
    spike_detection_f1: n(T, "f1"),
    spike_detection_f1_strict: n(T, "strict"),
    temporal_precision: n(T, "precision"),
    smoothed_squared_error: n(T, "sse"),
    binned_rate_difference: n(T, "brd"),
    firing_rate_error: n(K, "rate"),
    spike_count_correlation: n(K, "count"),
    mutual_information: n(K, "mi"),
    isi_divergence: n(Z, "isi"),
    cv_error: n(Z, "cv"),
    cv2_error: n(Z, "cv2"),
    fano_factor_error: n(Z, "fano"),
    acg_correlation: n(X, "acg"),
    ccg_correlation: n(X, "ccg"),
    connectivity_f1: n(X, "fc"),
    dimensionality_error: n(Y, "pr"),
    subspace_overlap: n(Y, "so"),
    population_coupling: n(Y, "pc"),
    population_structure_preservation: n(S, "rsa"),
    per_unit_structure_preservation: n(S, "rsa_sn"),
    knn_neighborhood_overlap: n(S, "knn"),
    repeats_snr: n(S, "snr"),
    robustness_input: n(S, "robust_in"),
    robustness_latent: n(S, "robust_lat"),
    latent_robustness: n(S, "robust_in"),
    generalization_retention: n(re, "retention"),
    generalization: n(re, "composite"),
    compression_rate: n(q, "rate"),
    compression: n(q, "rate"),
    token_dims_per_second: n(q, "tdps"),
  };
/* a composite page is the page of its axis: it carries the full axis name, not the table abbreviation */
const titleOf = (s) => (s.code_category === "composite" ? (axisName[s.axis] ?? s.display_name) : s.display_name);
function Ge({ rest: s }) {
  var i;
  const o = be(),
    t = ((i = o.data) == null ? void 0 : i.metrics) ?? [],
    m = b.useMemo(() => (t.length ? ye(t, s) : null), [t, s]);
  ue(m ? titleOf(m) : o.loading ? null : "Metric not found");
  return o.loading
    ? e.jsxs("div", {
        "aria-busy": "true",
        children: [
          e.jsx("div", {
            className: "chart-skeleton",
            style: { height: 28, width: "40%", marginBottom: 12 },
          }),
          e.jsx("div", { className: "chart-skeleton", style: { height: 14, width: "80%" } }),
        ],
      })
    : m
      ? e.jsx(Ve, { metric: m, list: t })
      : e.jsxs("article", {
          className: "ev-page",
          children: [
            e.jsx("h1", { children: o.error || !o.data ? "Metrics unavailable" : "Metric not found" }),
            e.jsx("p", {
              children:
                o.error || !o.data ? "The list of metrics failed to load." : "No metric has this address.",
            }),
            e.jsx("p", {
              children: e.jsx("a", { href: d("evaluation"), children: "Evaluation framework" }),
            }),
          ],
        });
}
function Ve({ metric: s, list: o }) {
  const k = J(),
    f = we[s.id],
    i = De[s.id] ?? null,
    y = s.code_category === "composite",
    /* a composite page separates the metrics that enter the score from the others on the axis */
    mem = o.filter((r) => r.axis === s.axis && r.code_category !== "composite"),
    nIn = mem.filter((r) => r.in_aggregate).length,
    split = y && nIn > 0 && nIn < mem.length,
    $ = i == null ? void 0 : i.component,
    [j, M] = b.useState(0),
    D = b.useCallback(() => M((r) => r + 1), []);
  return e.jsxs("article", {
    className: "ev-page",
    "data-axis": s.axis,
    children: [
      e.jsxs("header", {
        children: [
          axisName[s.axis] ? e.jsx("p", { className: "axis-chip", children: axisName[s.axis] }) : null,
          e.jsx("h1", { children: titleOf(s) }),
          e.jsx("p", { className: "lede", children: definitionOf(s) }),
        ],
      }),
      s.formula_latex
        ? e.jsx("div", {
            className: "metric-formula",
            role: "group",
            "aria-label": "Formula",
            children: e.jsx(he, { display: !0, tex: s.formula_latex }),
          })
        : null,
      $ && i
        ? e.jsxs("section", {
            "aria-labelledby": "demo",
            children: [
              e.jsx("h2", { id: "demo", children: "Demo" }),
              e.jsx(Re2.Provider, {
                value: D,
                children: e.jsx(b.Suspense, {
                  fallback: e.jsx("div", { className: "chart-skeleton", style: { height: 320 } }),
                  children: e.jsx($, { focus: i.focus }, j),
                }),
              }),
            ],
          })
        : null,
      y
        ? e.jsxs("section", {
            "aria-labelledby": "members",
            children: [
              e.jsx("h2", { id: "members", children: "Metrics on this axis" }),
              split
                ? e.jsxs(e.Fragment, {
                    children: [
                      e.jsx("h3", { children: "In the composite score" }),
                      e.jsx(MetricList, { metrics: o, axis: s.axis, composite: !1, only: !0 }),
                      e.jsx("h3", { children: "Not in the composite score" }),
                      e.jsx(MetricList, { metrics: o, axis: s.axis, composite: !1, only: !1 }),
                    ],
                  })
                : e.jsx(MetricList, { metrics: o, axis: s.axis, composite: !1 }),
            ],
          })
        : null,
      e.jsxs("section", {
        "aria-labelledby": "read",
        children: [
          e.jsx("h2", { id: "read", children: "Reading the score" }),
          f && f.read ? e.jsx("p", { children: e.jsx(z, { text: f.read }) }) : null,
          k.data && inExport(s, k.data)
            ? e.jsxs("p", {
                children: [
                  "Compare all ",
                  e.jsx(Num, { id: "zoo.n_runs_viewer", fallback: "47" }),
                  " tokenizers in the ",
                  e.jsx("a", { href: d("explorer"), children: "Explorer" }),
                  ".",
                ],
              })
            : null,
        ],
      }),
    ],
  });
}
export { Ge as default };
