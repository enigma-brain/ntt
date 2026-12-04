/* Results (#results): Table 2, then "Per-axis results": six parts that open in place, one disclosure row each.
   #results-<part> opens the row with id "sec-<part>" (the shell scrolls to it). A part is loaded the first time
   its row is opened. Compiled-JSX style (e.jsx / e.jsxs). */
import {
  b as useData,
  u as usePalette,
  r as React,
  j as e,
  C as ChartFrame,
  h as href,
  N as Num,
  _ as preload,
} from "./index-Ci_kntPc.js";
import {
  u as useTokenizers,
  a as familyColor,
  L as LoadError,
  b as Skeleton,
  H as HeatTable,
  PARTS,
  PART_IDS,
} from "./results-D8Eewq7m.js";
import { C as AXIS_TITLES } from "./types-CUuJqUXJ.js";
import { Disclosure, useDisclosures } from "./ntt-disclosure.js";

/* Latent type, drawn as everywhere on the site: a circle for a continuous latent, a diamond for a discrete one,
   in the two bottleneck colors of the palette (the same marks as the legend of the Explorer). */
const LATENT_LABEL = { continuous: "continuous latent", discrete: "discrete latent" };
function LatentMark({ type: t, color: c, named: n }) {
  return e.jsxs("svg", {
    className: "latent-mark",
    width: "12",
    height: "12",
    viewBox: "0 0 12 12",
    role: n ? "img" : void 0,
    "aria-label": n ? LATENT_LABEL[t] : void 0,
    "aria-hidden": n ? void 0 : "true",
    children: [
      n ? e.jsx("title", { children: LATENT_LABEL[t] }) : null,
      t === "discrete"
        ? e.jsx("path", { d: "M6 1 11 6 6 11 1 6z", fill: c })
        : e.jsx("circle", { cx: "6", cy: "6", r: "4.5", fill: c }),
    ],
  });
}
function LatentLegend({ palette: p }) {
  return e.jsx("span", {
    className: "latent-legend",
    children: ["continuous", "discrete"].map((t) =>
      e.jsxs(
        "span",
        {
          className: "latent-legend-item",
          children: [e.jsx(LatentMark, { type: t, color: p.bottleneck[t] }), LATENT_LABEL[t]],
        },
        t,
      ),
    ),
  });
}

/* The main table (composite scores of the paper's Table 2) as a heat table, with the paper's two design columns:
   the latent type and the time span of one token. Click a column header to sort within each group. */
/* the column order of Table 2 in the paper (the data file keeps its own order for other uses) */
const TABLE2_ORDER = ["single_neuron_recon", "population_stats", "latent_robustness", "downstream_decoding", "downstream_encoding", "generalization", "compression"];
function Table2() {
  const file = useData("table2.json"),
    zoo = useTokenizers(),
    palette = usePalette(),
    view = React.useMemo(() => {
      const d = file.data;
      if (!d) return null;
      return {
        cols: [...d.columns].sort((a, b) => TABLE2_ORDER.indexOf(a.id) - TABLE2_ORDER.indexOf(b.id)).map((c) => ({
          id: c.id,
          label: c.label,
          sub: c.unit === "×" ? "ratio" : c.range,
          title: AXIS_TITLES[c.id],
          direction: "higher",
          scale: c.unit === "×" ? "log" : void 0,
          /* the paper prints compression with 2 significant figures (0.31, 9.1, 62) */
          format: c.unit === "×" ? (v) => v.toPrecision(2) : void 0,
        })),
        rows: d.rows.map((r) => {
          const t = zoo.byId.get(r.tokenizer_id);
          return {
            id: r.tokenizer_id,
            label: r.label,
            group: r.group,
            swatch: familyColor(palette, t == null ? void 0 : t.family_slug),
            latent: r.latent,
            token: r.token,
            tokenMs: r.token_ms,
            values: r.values,
            marks: Object.fromEntries(r.bold.map((c) => [c, ["bold"]])),
            notes: r.footnotes ? Object.fromEntries(Object.entries(r.footnotes).map(([c, f]) => [c, d.footnotes[f]])) : void 0,
            nullReasons: r.null_reasons,
          };
        }),
        groups: d.groups,
      };
    }, [file.data, zoo, palette]),
    lead = React.useMemo(
      () => [
        {
          id: "latent",
          label: "Latent",
          title: "Latent type: continuous or discrete tokens",
          align: "center",
          sort: (r) => (r.latent === "discrete" ? 1 : 0),
          cell: (r) => (r.latent ? e.jsx(LatentMark, { type: r.latent, color: palette.bottleneck[r.latent], named: !0 }) : "--"),
        },
        {
          id: "token",
          label: "Token",
          title: "Time span of one token",
          align: "right",
          sort: (r) => r.tokenMs ?? 0,
          cell: (r) => e.jsx("span", { className: "num", children: r.token ?? "--" }),
        },
      ],
      [palette],
    );
  return e.jsx(ChartFrame, {
    className: "res-t2",
    caption:
      "Table 2 composite scores, latent type, and token window length. Higher is better in every column; shading is normalized per column and bold marks the best value per group. † 1 s tokens span a full decoding window and are not directly comparable. Hover empty cells for details.",
    children: file.error
      ? e.jsx(LoadError, { error: file.error })
      : view
        ? e.jsx(HeatTable, {
            cols: view.cols,
            rows: view.rows,
            lead,
            legend: e.jsx(LatentLegend, { palette }),
            normalize: "col",
            ramp: palette.sequential,
            digits: 2,
            sortable: !0,
            rowHeader: "Tokenizer",
            groupLabels: view.groups,
            nullReason: "No score in the benchmark",
            ariaLabel: "Latent type, token duration and composite scores of eleven tokenizers on seven axes",
            scaleNote: "shaded within each column; compression on a log scale",
          })
        : e.jsx(Skeleton, { height: 360 }),
  });
}

/* The link under the table. */
function More({ to: t, children: c }) {
  return e.jsx("p", {
    className: "res-more",
    children: e.jsxs("a", { href: t, children: [c, " →"] }),
  });
}

/* The six parts. Each module is fetched when its row is first opened. */
const load = (f) => React.lazy(() => preload(f, [], import.meta.url)),
  PART_VIEWS = {
    reconstruction: load(() => import("./ReconstructionPage-D2Qo0AIB.js")),
    generalization: load(() => import("./GeneralizationPage-CGZDXvlA.js")),
    decoding: load(() => import("./DecodingPage-BU7ZGmHW.js")),
    encoding: load(() => import("./EncodingPage-DbDPJGcl.js")),
    latent: load(() => import("./LatentPage-BXnuu-_a.js")),
    compression: load(() => import("./CompressionPage-GL98zDkj.js")),
  };

function ResultsPage({ rest: rest }) {
  const [open, toggle] = useDisclosures(PART_IDS.includes(rest) ? rest : "");
  return e.jsxs("article", {
    className: "res",
    children: [
      e.jsxs("header", {
        children: [
          e.jsx("h1", { children: "Results" }),
          e.jsx("p", {
            className: "lede",
            children: "Summary of the eleven Table 2 tokenizers across all seven axes.",
          }),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h2", { id: "table", children: "Main results (Table 2)" }),
          e.jsxs("p", {
            children: [
              "Among 100 ms single-neuron tokenizers, Conv-VAE leads reconstruction, population statistics, and generalization (",
              e.jsx(Num, { id: "tokenizer.t2.conv_vae_100.compression" }),
              "× compression), while Transformer-VQ compresses most (",
              e.jsx(Num, { id: "tokenizer.t2.transformer_vq_100.compression" }),
              "×) with the highest latent robustness. Among population tokenizers, Wavelet-AE leads reconstruction, population statistics, encoding, and generalization; Wavelet-FSQ compresses most; LDNS decodes best; and LDNS-Perceiver has the highest latent robustness.",
            ],
          }),
          e.jsx("p", {
            children:
              "The three 1 s single-neuron tokenizers form a separate cohort: because one token spans a full decoding window, their decoding scores (†) are not directly comparable to 100 ms models, and encoding is omitted.",
          }),
          e.jsx(Table2, {}),
          e.jsx(More, {
            to: href("explorer"),
            children: e.jsxs(e.Fragment, {
              children: ["Explore all ", e.jsx(Num, { id: "zoo.n_runs_viewer", fallback: "47" }), " tokenizers"],
            }),
          }),
        ],
      }),
      e.jsxs("section", {
        className: "res-detailed",
        children: [
          e.jsx("h2", { id: "detailed", children: "Per-axis results" }),
          e.jsx("div", {
            className: "res-parts",
            children: PART_IDS.map((id) => {
              const View = PART_VIEWS[id];
              return e.jsx(
                Disclosure,
                {
                  id: `sec-${id}`,
                  title: PARTS[id].title,
                  open: open.has(id),
                  onToggle: () => toggle(id),
                  children: e.jsx(React.Suspense, {
                    fallback: e.jsx(Skeleton, { height: 320 }),
                    children: e.jsx(View, {}),
                  }),
                },
                id,
              );
            }),
          }),
        ],
      }),
    ],
  });
}
export { ResultsPage as default };
