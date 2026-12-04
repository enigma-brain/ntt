/* Reconstruction, a part of the Results page (#results-reconstruction opens it): a simulated raster comparison,
   the per-metric table of the convolutional variants and the population-tokenizer table. */
import { j as e, h as J, r as g, b as P, u as L, R as K, F as ee, C as k } from "./index-Ci_kntPc.js";
import { E as M } from "./EChart-BOop5Y2T.js";
import {
  h as se,
  P as V,
  a as H,
  c as w,
  L as T,
  b as R,
  S as E,
  u as G,
  H as B,
  Next,
  AllModels,
  PaperLink,
  Legend,
  cleanLabel,
} from "./results-D8Eewq7m.js";
const oe = ["conv-vae", "compressed-sensing", "wavelet-fsq", "conv-discrete", "transformer-vq"],
  /* gallery button labels: the names of the Table 2 rows (all five are 100 ms or population tokenizers) */
  GALLERY_LABELS = {
    "conv-vae": "Conv-VAE",
    "compressed-sensing": "Compressed Sensing",
    "wavelet-fsq": "Wavelet-FSQ",
    "conv-discrete": "Conv-RFSQ",
    "transformer-vq": "Transformer-VQ",
  },
  A = 300,
  $ = 22,
  S = 50;
function ae({ f1: d, n: h, height: i }) {
  const n = i / Math.max(1, h);
  return e.jsxs("svg", {
    className: "gal-f1",
    viewBox: `0 0 34 ${i + $}`,
    width: 34,
    height: i + $,
    "aria-label": "Per-unit F1",
    role: "img",
    children: [
      d.map((u, o) =>
        e.jsxs(
          "g",
          {
            children: [
              e.jsx("rect", {
                className: "f1-track",
                x: 2,
                y: o * n + 0.5,
                width: 30,
                height: Math.max(0.5, n - 1),
              }),
              e.jsx("rect", {
                className: "f1-bar",
                x: 2,
                y: o * n + 0.5,
                width: 30 * Math.max(0, Math.min(1, u)),
                height: Math.max(0.5, n - 1),
              }),
            ],
          },
          o,
        ),
      ),
      e.jsx("text", { x: 1, y: i + 14, children: "0" }),
      e.jsx("text", { x: 17, y: i + 14, textAnchor: "middle", children: "F1" }),
      e.jsx("text", { x: 33, y: i + 14, textAnchor: "end", children: "1" }),
    ],
  });
}
function re() {
  var I;
  const [d, h] = g.useState("conv-vae"),
    [i, n] = g.useState(null),
    [u, o] = g.useState(null),
    b = `examples/reconstruction/${d}.json`,
    l = P(b),
    x = L(),
    s = H(x, d),
    t = x.reference.recording,
    a = g.useMemo(() => {
      const c = l.data;
      if (!c) return null;
      const j = Math.ceil(c.duration_ms / S),
        z = (p) => {
          const m = new Array(j).fill(0);
          for (const _ of p)
            for (const N of _) {
              const C = Math.min(j - 1, Math.floor(N / S));
              m[C] = m[C] + 1;
            }
          return m.map((_) => _ / (c.unit_ids.length * (S / 1e3)));
        },
        f = Array.from({ length: j }, (p, m) => (m + 0.5) * S),
        F = z(c.original),
        Z = z(c.reconstruction),
        Y = {
          tooltip: { trigger: "axis", confine: !0, valueFormatter: (p) => `${w(Number(p), 1)} Hz` },
          xAxis: {
            type: "value",
            min: 0,
            max: c.duration_ms,
            name: "ms",
            nameLocation: "middle",
          },
          yAxis: {
            type: "value",
            name: "Population rate (Hz)",
            nameLocation: "middle",
          },
          series: [
            {
              type: "line",
              name: "Original",
              data: f.map((p, m) => [p, F[m]]),
              showSymbol: !1,
              lineStyle: { width: 2, color: t },
              itemStyle: { color: t },
              step: "middle",
            },
            {
              type: "line",
              name: "Reconstruction",
              data: f.map((p, m) => [p, Z[m]]),
              showSymbol: !1,
              lineStyle: { width: 2, color: s },
              itemStyle: { color: s },
              step: "middle",
            },
            ...(u !== null
              ? [
                  {
                    type: "line",
                    name: "cursor",
                    data: [],
                    markLine: {
                      silent: !0,
                      symbol: "none",
                      data: [{ xAxis: u }],
                      lineStyle: { type: "solid", width: 1 },
                      label: { show: !1 },
                    },
                  },
                ]
              : []),
          ],
        },
        v = c.acg_example,
        W = v
          ? {
              tooltip: { trigger: "axis", confine: !0 },
                  xAxis: {
                type: "value",
                name: "lag (ms)",
                nameLocation: "middle",
                min: v.lags_ms[0],
                max: v.lags_ms[v.lags_ms.length - 1],
              },
              yAxis: {
                type: "value",
                name: "Coincidences",
                nameLocation: "middle",
              },
              series: [
                {
                  type: "line",
                  name: "Original",
                  data: v.lags_ms.map((p, m) => [p, v.original[m]]),
                  showSymbol: !1,
                  lineStyle: { width: 2, color: t },
                  itemStyle: { color: t },
                },
                {
                  type: "line",
                  name: "Reconstruction",
                  data: v.lags_ms.map((p, m) => [p, v.reconstruction[m]]),
                  showSymbol: !1,
                  lineStyle: { width: 2, color: s },
                  itemStyle: { color: s },
                },
              ],
            }
          : null;
      return { rateOpt: Y, acgOpt: W };
    }, [l.data, u, s, t]),
    r = l.data,
    Q = r
      ? `Synthetic demo: spikes are dropped, added, and jittered so mean per-unit F1 (${w(r.mean_f1, 2)}) matches the Table 2 SN Recon composite of ${GALLERY_LABELS[d] ?? cleanLabel(r.label)} (${w(r.table2_sn_recon, 2)}). SN Recon is a Poisson-normalized composite, not raw F1. Right bars show per-unit F1.`
      : "Synthetic demo: spikes are dropped, added, and jittered so mean per-unit F1 matches a tokenizer's Table 2 SN Recon composite. SN Recon is a Poisson-normalized composite, not raw F1.";
  return e.jsx(k, {
    caption: Q,
    children: e.jsxs(e.Fragment, {
      children: [
        e.jsxs("div", {
          className: "res-ctl-row",
          children: [
            e.jsx(E, {
              label: "Tokenizer",
              value: d,
              onChange: h,
              options: oe.map((c) => ({ id: c, label: GALLERY_LABELS[c] ?? ee[c] })),
            }),
            e.jsx(Legend, {
              label: "Traces",
              items: [
                { id: "orig", label: "Original", color: t, shape: "line" },
                { id: "recon", label: "Reconstruction", color: s, shape: "line" },
              ],
            }),
          ],
        }),
        l.error
      ? e.jsx(T, { error: l.error })
      : !r || !a
        ? e.jsx(R, { height: A + 260 })
        : e.jsxs(e.Fragment, {
            children: [
              e.jsx("div", {
                className: "gal",
                children: [
                  ["Original (simulated)", r.original, t],
                  ["Reconstruction", r.reconstruction, s],
                ].map(([c, j, z]) =>
                  e.jsxs(
                    "div",
                    {
                      className: "gal-pane",
                      children: [
                        e.jsx("div", { className: "gal-pane-head", children: c }),
                        e.jsxs("div", {
                          className: "gal-raster",
                          children: [
                            e.jsx(K, {
                              spikes: { unitIds: r.unit_ids, times: j },
                              window: [0, r.duration_ms],
                              height: A,
                              color: z,
                              highlightUnit: i,
                              cursor: u,
                              onHoverUnit: (f) => n(f),
                              onHoverTime: (f) => o(f),
                              ariaLabel: `${c} raster`,
                            }),
                            e.jsx(ae, { f1: r.per_unit_f1, n: r.unit_ids.length, height: A - $ }),
                          ],
                        }),
                      ],
                    },
                    c,
                  ),
                ),
              }),
              e.jsxs("div", {
                className: "gal-status num",
                children: [
                  i
                    ? `Unit ${i}: F1 ${w(r.per_unit_f1[r.unit_ids.indexOf(i)] ?? null, 2)}`
                    : "Hover the rasters to inspect a unit.",
                  u !== null ? ` · t = ${Math.round(u)} ms` : "",
                ],
              }),
              e.jsxs("div", {
                className: "res-grid-2 gal-charts",
                children: [
                  e.jsxs("div", {
                    className: "res-panel",
                    children: [
                      e.jsx("div", {
                        className: "res-panel-title",
                        children: e.jsxs("span", { children: ["Population rate, ", S, " ms bins"] }),
                      }),
                      e.jsx(M, { option: a.rateOpt, height: 200, ariaLabel: "Population rate traces" }),
                    ],
                  }),
                  e.jsxs("div", {
                    className: "res-panel",
                    children: [
                      e.jsx("div", {
                        className: "res-panel-title",
                        children: e.jsxs("span", {
                          children: [
                            "Autocorrelogram of unit ",
                            ((I = r.acg_example) == null ? void 0 : I.unit_id) ?? r.example_unit,
                          ],
                        }),
                      }),
                      a.acgOpt
                        ? e.jsx(M, { option: a.acgOpt, height: 200, ariaLabel: "Autocorrelogram comparison" })
                        : e.jsx(V, { children: "No example autocorrelogram in this file." }),
                    ],
                  }),
                ],
              }),
            ],
          }),
      ],
    }),
  });
}
/* the paper prints small errors as 3.6×10⁻⁴ */
function sci(v) {
  const [m, x] = v.toExponential(1).split("e");
  return `${m}×10${[...String(Number(x))].map((c) => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]).join("")}`;
}
const U = [
  { id: "xT", label: "xT" },
  { id: "xS", label: "xS" },
  { id: "xSub", label: "xSub" },
  { id: "xSrc", label: "xSrc" },
  { id: "all", label: "All tiers" },
];
function ie() {
  const d = P("table_s6_recon_regimes.json"),
    h = G(),
    i = L(),
    [n, u] = g.useState("xT"),
    o = d.data,
    b = g.useMemo(
      () =>
        ((o == null ? void 0 : o.columns) ?? []).map((s) => {
          var t, a;
          return {
            id: s.tokenizer_id,
            label: s.label,
            sub: s.resolution,
            swatch: H(i, (t = h.byId.get(s.tokenizer_id)) == null ? void 0 : t.family_slug),
            title: (a = h.byId.get(s.tokenizer_id)) == null ? void 0 : a.paper_label,
          };
        }),
      [o, h, i],
    ),
    l = g.useMemo(
      () =>
        ((o == null ? void 0 : o.rows) ?? [])
          .filter((s) => n === "all" || s.tier === n)
          .map((s) => ({
            id: `${s.metric_id}-${s.tier}`,
            label: s.label,
            sub: n === "all" ? s.tier : void 0,
            group: n === "all" ? s.label : void 0,
            direction: s.direction,
            values: s.values,
            format: o.sci_metrics.includes(s.metric_id) ? sci : void 0,
            marks: Object.fromEntries(
              Object.keys(s.values).map((t) => [t, ["bold", "italic"].filter((m) => s[m].includes(t))]),
            ),
          })),
      [o, n],
    );
  return e.jsx(k, {
    caption: `Reconstruction quality across generalization tiers. Shaded per row (darker is better); arrows show metric direction. ${(o == null ? void 0 : o.caption) ?? ""}`,
    controls: e.jsx(E, { label: "Held-out tier", value: n, onChange: u, options: U }),
    children: d.error
      ? e.jsx(T, { error: d.error })
      : o
        ? e.jsx(B, {
            cols: b,
            rows: l,
            normalize: "row",
            ramp: i.sequential,
            digits: 2,
            rowHeader: "Metric",
            bestInRow: !0,
            ariaLabel: "Reconstruction quality across generalization tiers",
          })
        : e.jsx(R, { height: 320 }),
  });
}
/* LDNS-Perceiver against the rate-matched Poisson floor: raw values and normalized scores, printed as in the paper */
function PopRecon() {
  const d = P("table_pop_recon_spike.json"),
    i = L(),
    o = d.data;
  return e.jsx(k, {
    caption: `Population-level reconstruction (10 ms bins, LDNS-Perceiver vs. Poisson floor). ${(o == null ? void 0 : o.caption) ?? ""}`,
    children: d.error
      ? e.jsx(T, { error: d.error })
      : o
        ? e.jsx(B, {
            cols: o.columns.map((c) => ({ id: c.id, label: c.label, sub: c.kind === "raw" ? "Raw" : "Norm.", plain: !0 })),
            rows: o.rows.map((r) => ({ id: r.label, label: r.label, direction: r.direction, values: r.values })),
            normalize: "row",
            ramp: i.sequential,
            digits: 3,
            rowHeader: "Metric",
            scaleNote: !1,
            ariaLabel: "Population-level reconstruction",
          })
        : e.jsx(R, { height: 320 }),
  });
}
function he() {
  return e.jsxs("div", {
    className: "res-part",
    children: [
      e.jsx(se, { topic: "reconstruction" }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "reconstruction-gallery", children: "Original and reconstructed spikes" }),
          e.jsxs("p", {
            children: [
              "Conv-VAE (100 ms) aligns reconstructed spikes with held-out ground truth over multi-second windows and recovers single-unit autocorrelograms. Below is a synthetic demo; see ",
              e.jsx(PaperLink, { file: "tokenizer/fig3.png", children: "Figure 3" }),
              " for recorded rasters and training-data scaling.",
            ],
          }),
          e.jsx(re, {}),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "reconstruction-bottlenecks", children: "Continuous vs. discrete bottlenecks" }),
          e.jsx("p", {
            children:
              "Six convolutional variants compared across all metrics and tiers: continuous Conv-VAE and four quantizers (RFSQ, RLFQ, FSQ, BSQ) at 100 ms tokens (HR), plus Conv-VAE at 1 s tokens (LR). Continuous 100 ms Conv-VAE leads every metric in every tier; 1 s tokens lose sub-second timing. Quantizers degrade more on autocorrelogram shape than on spike detection, and all variants drop in spike-count correlation on unseen datasets.",
          }),
          e.jsx(ie, {}),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "reconstruction-population", children: "Population-level reconstruction (LDNS-Perceiver)" }),
          e.jsx("p", {
            children:
              "Because LDNS-Perceiver outputs 10 ms firing rates rather than spike times, it is evaluated only on rate- and count-based metrics. It beats the Poisson floor on most metrics, falling below on 50 ms and 100 ms smoothed SE, subspace overlap, and (slightly) 10 ms binned rate difference. Its raw firing-rate error is 1.578 Hz versus 0.102 Hz for the Poisson floor (normalized against the population mean-rate reference).",
          }),
          e.jsx(PopRecon, {}),
        ],
      }),
      e.jsxs(Next, {
        children: [
          "Metric definition: ",
          e.jsx("a", { href: J("metrics", "single_neuron_recon"), children: "single-neuron reconstruction" }),
          " · ",
          e.jsx(AllModels, {}),
        ],
      }),
    ],
  });
}
export { he as default };
