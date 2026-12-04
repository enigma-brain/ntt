/* Compression, a part of the Results page (#results-compression opens it): compression against the other axes,
   and the bit rate per tokenizer. */
import { j as t, N as k, h as D, b as B, u as $, a1 as F, r as w, C as A } from "./index-Ci_kntPc.js";
import { E } from "./EChart-BOop5Y2T.js";
import {
  h as G,
  d as Q,
  u as P,
  i as S,
  e as R,
  a as V,
  t as L,
  c as h,
  f as y,
  L as U,
  b as M,
  F as W,
  Next,
  Scroll,
  useHidden,
  useChartFinder,
  labelPlacer,
  variantLabels,
  cleanLabel,
  useChartInk,
} from "./results-D8Eewq7m.js";
import { b as g, a as Y } from "./types-CUuJqUXJ.js";
function Z() {
  const n = Q(),
    d = B("table2.json"),
    b = P(),
    c = $(),
    u = F("framework.arithmetic_coding_reference"),
    p = u.entry && typeof u.entry.value == "number" ? u.entry.value : null,
    [a, _] = w.useState("single_neuron_recon"),
    [l, z] = w.useState(null),
    [hid, toggle] = useHidden(),
    ink = useChartInk(),
    findChart = useChartFinder(),
    host = w.useRef(null),
    f = Y.filter((o) => o !== "compression"),
    e = w.useMemo(() => {
      var T, N;
      const o = (((T = n.data) == null ? void 0 : T.rows) ?? []).filter(
          (s) => S(s.composites.compression) && s.composites.compression > 0,
        ),
        x = (((N = d.data) == null ? void 0 : N.rows) ?? [])
          .filter((s) => S(s.values.compression))
          .map((s) => {
            var r;
            return {
              ...s,
              slug: ((r = b.byId.get(s.tokenizer_id)) == null ? void 0 : r.family_slug) ?? "poisson-baseline",
            };
          }),
        C = [...new Set([...o.map((s) => s.family_slug), ...x.map((s) => s.slug)])].sort(
          (s, r) => R(s) - R(r),
        ),
        v = [],
        /* two Table 2 rows can share a name (Conv-VAE at 0.1 s and at 1 s): the token duration tells them apart */
        short = variantLabels(x),
        place = labelPlacer(
          () => findChart(host.current),
          x
            .filter((s) => !hid.has(s.slug) && S(s.values[a]))
            .map((s) => [s.values.compression, s.values[a], short(s)]),
        );
      for (const s of C) {
        if (hid.has(s)) continue;
        const r = l && l !== s,
          j = V(c, s);
        (v.push({
          type: "scatter",
          name: y(s),
          symbolSize: 8,
          itemStyle: { color: j, opacity: r ? 0.08 : 0.55 },
          data: o
            .filter((i) => i.family_slug === s)
            .map((i) => ({
              name: i.title ? cleanLabel(i.title) : "Tokenizer",
              value: [i.composites.compression, i.composites[a]],
              /* 1 s tokens hold a whole decoding window: the paper's dagger */
              dag: a === "downstream_decoding" && i.cohort === "1000 ms",
            })),
          tooltip: {
            formatter: (i) => {
              const m = i;
              return L(
                m.name,
                [
                  ["Compression", `${h(m.value[0] ?? null, 2)}×`],
                  [g[a], h(m.value[1] ?? null) + (m.data && m.data.dag ? " †" : "")],
                  ...(m.data && m.data.dag ? [["†", "1 s tokens hold a whole decoding window, so their score is not directly comparable"]] : []),
                ],
                j,
              );
            },
          },
        }),
          v.push({
            type: "scatter",
            name: `${y(s)} (main table)`,
            symbolSize: 13,
            itemStyle: { color: j, opacity: r ? 0.08 : 0.95, borderWidth: 1.5 },
            label: {
              show: !0,
              position: "right",
              color: r ? "transparent" : void 0,
              textBorderColor: r ? "transparent" : ink.surface,
              textBorderWidth: 3,
              formatter: (i) => String(i.name ?? "") + (i.data && i.data.dag ? " †" : ""),
            },
            labelLayout: place,
            data: x
              .filter((i) => i.slug === s)
              .map((i) => ({
                name: short(i),
                value: [i.values.compression, i.values[a]],
                dag: !!(i.footnotes && i.footnotes[a]),
              })),
            tooltip: {
              formatter: (i) => {
                const m = i;
                return L(
                  m.name,
                  [
                    ["Compression", `${h(m.value[0] ?? null, 1)}×`],
                    [g[a], h(m.value[1] ?? null) + (m.data && m.data.dag ? " †" : "")],
                    ...(m.data && m.data.dag ? [["†", "1 s tokens hold a whole decoding window, so their score is not directly comparable"]] : []),
                    ["Row of", "Table 2"],
                  ],
                  j,
                );
              },
            },
          }));
      }
      p &&
        v.push({
          type: "line",
          name: "Arithmetic coding",
          data: [],
          markLine: {
            silent: !0,
            symbol: "none",
            data: [{ xAxis: p }],
            lineStyle: { type: "dashed", width: 1.5 },
            label: { formatter: `arithmetic coding ~${p}×`, position: "end" },
          },
        });
      const q = {
          tooltip: { trigger: "item", confine: !0 },
          xAxis: {
            type: "log",
            name: "compression ratio (input bits / output bits, log)",
            nameLocation: "middle",
            axisLabel: { formatter: (s) => `${s}×` },
            min: 0.03,
            max: 100,
          },
          yAxis: {
            type: "value",
            name: g[a],
            nameLocation: "middle",
            scale: !0,
          },
          series: v,
        };
      return { option: q, fams: C };
    }, [n.data, d.data, b, c, a, l, p, hid, ink, findChart]);
  return t.jsx(A, {
    caption: t.jsxs(t.Fragment, {
      children: [
        "Faint dots: all ",
        t.jsx(k, { id: "zoo.n_runs_viewer", fallback: "47" }),
        " tokenizers; labeled dots: Table 2 models. Values left of 1× expand the bit rate; dashed line marks lossless arithmetic coding.",
      ],
    }),
    controls: t.jsxs("div", {
      className: "res-controls",
      children: [
        t.jsx("label", { htmlFor: "rd-y", children: "Y axis" }),
        t.jsx("select", {
          id: "rd-y",
          className: "res-select",
          value: a,
          onChange: (o) => _(o.target.value),
          children: f.map((o) => t.jsx("option", { value: o, children: g[o] }, o)),
        }),
      ],
    }),
    children: n.error
      ? t.jsx(U, { error: n.error })
      : n.loading || d.loading
        ? t.jsx(M, { height: 380 })
        : t.jsxs(t.Fragment, {
            children: [
              t.jsx("div", {
                ref: host,
                children: t.jsx(E, {
                  option: e.option,
                  height: 380,
                  ariaLabel: "Compression ratio versus the selected composite",
                }),
              }),
              t.jsx(W, { slugs: e.fams, shape: "dot", active: l, onHover: z, hidden: hid, onToggle: toggle }),
            ],
          }),
  });
}
/* Input bits per neuron per second (paper Appendix B.5): log2(Δ+1) bits per Δ-ms bin, so 1,000 at 1 ms. LDNS and
   LDNS-Perceiver read 10 ms bins (Appendix E), about 346 bits; every other tokenizer reads 1 ms bins. */
const INPUT_BIN_MS = { ldns: 10, "perceiver-ldns": 10 };
const inputBitsPerSecond = (slug) => {
  const d = INPUT_BIN_MS[slug] || 1;
  return (1e3 / d) * Math.log2(d + 1);
};
function K() {
  const n = P(),
    d = $(),
    b = F("framework.arithmetic_coding_reference"),
    c = b.entry && typeof b.entry.value == "number" ? b.entry.value : null,
    u = 1e3,
    p = w.useMemo(() => {
      const a = n.list
          .filter((e) => S(e.compression_ratio_bits) && e.compression_ratio_bits > 0)
          .map((e) => ({
            id: e.id,
            label: cleanLabel(e.paper_label),
            slug: e.family_slug,
            ratio: e.compression_ratio_bits,
            bps: inputBitsPerSecond(e.family_slug) / e.compression_ratio_bits,
            kind: "tokenizer",
          })),
        _ = [
          {
            id: "raw",
            label: "Raw 1 ms binary spikes",
            slug: "poisson-baseline",
            ratio: 1,
            bps: u,
            kind: "reference",
          },
          ...(c
            ? [
                {
                  id: "ac",
                  label: `Arithmetic coding (~${c}×)`,
                  slug: "poisson-baseline",
                  ratio: c,
                  bps: u / c,
                  kind: "reference",
                },
              ]
            : []),
        ],
        l = [...a, ..._].sort((e, o) => e.bps - o.bps),
        z = {
          tooltip: { trigger: "item", confine: !0 },
          xAxis: {
            type: "log",
            name: "output bits per neuron-second (log)",
            nameLocation: "middle",
            min: 10,
            max: 5e3,
          },
          grid: { right: 56 },
          yAxis: { type: "category", data: l.map((e) => e.label) },
          series: [
            {
              type: "bar",
              name: "bits per second",
              barMaxWidth: 14,
              data: l.map((e) => ({
                name: e.label,
                value: e.bps,
                ratio: e.ratio,
                itemStyle: {
                  color: e.kind === "reference" ? d.tokenizerFamilies["poisson-baseline"] : V(d, e.slug),
                  borderRadius: [0, 3, 3, 0],
                  opacity: e.kind === "reference" ? 0.6 : 1,
                },
              })),
              label: {
                show: !0,
                position: "right",
                formatter: (e) => `${h(e.data.ratio, 1)}×`,
              },
              tooltip: {
                formatter: (e) => {
                  const o = e;
                  return L(o.name, [
                    ["Output bits / s", h(o.value, 0)],
                    ["Compression ratio", `${h(o.data.ratio, 2)}×`],
                  ]);
                },
              },
            },
          ],
        };
      return { option: z, height: 40 + l.length * 30 };
    }, [n.list, d, c]);
  return t.jsx(A, {
    caption:
      "Output bits per neuron per second: input bits per neuron per second divided by the compression ratio. Input counts log2(Δ+1) bits per Δ-ms bin (Appendix B.5): 1,000 bits per second at 1 ms, about 346 at the 10 ms bins of LDNS and LDNS-Perceiver. Gray bars are references: the raw spike train and a lossless arithmetic coder.",
    children: n.loading
      ? t.jsx(M, { height: 300 })
      : t.jsx(Scroll, {
          children: t.jsx(E, { option: p.option, height: p.height, ariaLabel: "Output bits per neuron per second for each tokenizer" }),
        }),
  });
}
function oe() {
  return t.jsxs("div", {
    className: "res-part",
    children: [
      t.jsx(G, { topic: "compression" }),
      t.jsxs("section", {
        children: [
          t.jsx("h4", { id: "compression-tradeoff", children: "Compression vs. other axes" }),
          t.jsxs("p", {
            children: [
              "Compression ratio is input bits divided by output bits: log₂(Δ + 1) bits per Δ-ms input bin (1 bit at 1 ms) over log₂ V bits per discrete token or 16 bits per continuous latent dimension. Values above 1× compress; lossless arithmetic coding reaches ~",
              t.jsx(k, { id: "framework.arithmetic_coding_reference" }),
              "× for 1 ms single-neuron spikes. Conv-VAE (100 ms) expands the stream (",
              t.jsx(k, { id: "tokenizer.t2.conv_vae_100.compression" }),
              "×), LDNS is near parity (",
              t.jsx(k, { id: "tokenizer.t2.ldns.compression" }),
              "×), and Transformer-VQ compresses to ",
              t.jsx(k, { id: "tokenizer.t2.transformer_vq_100.compression" }),
              "×.",
            ],
          }),
          t.jsx(Z, {}),
        ],
      }),
      t.jsxs("section", {
        children: [
          t.jsx("h4", { id: "compression-bitrates", children: "Output bit rates" }),
          t.jsx("p", {
            children:
              "At one bit per 1 ms bin, a raw spike train costs 1,000 bits per neuron per second. Transformer-VQ, Conv-RFSQ and the two PCA baselines emit fewer bits than a lossless arithmetic coder. The Conv-VAE and compressed sensing at 100 ms emit more than twice the raw rate.",
          }),
          t.jsx(K, {}),
        ],
      }),
      t.jsxs(Next, {
        children: [
          "Bit-rate calculator: ",
          t.jsx("a", { href: D("tokenizers", "bottlenecks"), children: "Bottleneck playground" }),
          " · Metric definition: ",
          t.jsx("a", { href: D("metrics", "compression"), children: "compression" }),
        ],
      }),
    ],
  });
}
export { oe as default };
