/* Encoding, a part of the Results page (#results-encoding opens it): stimulus-driven prediction through the
   token space, and Figure 5 of the paper (reconstruction against decoding, encoding and latent structure). */
import { j as e, N as h, h as m, b as z, u as j, r as n, C as g } from "./index-Ci_kntPc.js";
import { E as v } from "./EChart-BOop5Y2T.js";
import {
  h as S,
  u as H,
  n as P,
  c as V,
  L as R,
  b as L,
  H as A,
  S as f,
  Next,
  AllModels,
  Legend,
  Scroll,
  PaperFigure,
  useHidden,
} from "./results-D8Eewq7m.js";
function M() {
  const t = z("table_s5_encoding.json"),
    d = H(),
    p = j(),
    [l, i] = n.useState("bars"),
    [hid, toggle] = useHidden(),
    s = t.data,
    k = n.useMemo(() => ((s == null ? void 0 : s.columns) ?? []).map((o) => o.tokenizer_id), [s]),
    c = P(k, d),
    x = n.useMemo(
      () =>
        ((s == null ? void 0 : s.columns) ?? []).map((o) => ({
          id: o.tokenizer_id,
          label: o.label,
          swatch: c[o.tokenizer_id],
        })),
      [s, c],
    ),
    _ = n.useMemo(
      () =>
        ((s == null ? void 0 : s.rows) ?? []).map((o) => ({
          id: o.metric_id,
          label: o.label,
          sub: o.score,
          group: o.group,
          direction: o.direction,
          values: o.values,
          marks: Object.fromEntries([
            ...o.bold.map((r) => [r, ["bold"]]),
            ...o.underline.map((r) => [r, ["underline"]]),
          ]),
        })),
      [s],
    ),
    u = n.useMemo(
      () =>
        s
          ? {
              tooltip: { trigger: "axis", confine: !0, valueFormatter: (o) => V(Number(o), 3) },
              xAxis: {
                type: "category",
                data: s.rows.map(
                  (o) => `${o.label}
(${o.score}, ${o.group === "roundtrip" ? "roundtrip" : "stimulus → neural"})`,
                ),
                axisLabel: { interval: 0, lineHeight: 14 },
              },
              yAxis: {
                type: "value",
                name: "correlation or R²",
                nameLocation: "middle",
                min: 0,
                max: 1,
              },
              series: s.columns.filter((o) => !hid.has(o.tokenizer_id)).map((o) => ({
                type: "bar",
                name: o.label,
                barMaxWidth: 14,
                barGap: "15%",
                itemStyle: { color: c[o.tokenizer_id] },
                data: s.rows.map((r) => r.values[o.tokenizer_id] ?? null),
              })),
            }
          : null,
      [s, c, hid],
    );
  return e.jsx(g, {
    caption: `Downstream encoding on macaque V4. Roundtrip rows decode recorded responses directly; stimulus rows decode responses predicted from held-out images. Bold: best; underline: second best. ${(s == null ? void 0 : s.note) ?? ""}`,
    controls: e.jsx(f, {
      label: "View",
      value: l,
      onChange: i,
      options: [
        { id: "bars", label: "Bars" },
        { id: "heat", label: "Table" },
      ],
    }),
    children: t.error
      ? e.jsx(R, { error: t.error })
      : !s || !u
        ? e.jsx(L, { height: 340 })
        : l === "bars"
          ? e.jsxs(e.Fragment, {
              children: [
                e.jsx(Scroll, {
                  children: e.jsx(v, { option: u, height: 360, ariaLabel: "Downstream encoding as grouped bars" }),
                }),
                e.jsx(Legend, {
                  label: "Tokenizers",
                  hidden: hid,
                  onToggle: toggle,
                  items: x.map((o) => ({ id: o.id, label: o.label, color: o.swatch })),
                }),
              ],
            })
          : e.jsx(A, {
              cols: x,
              rows: _,
              normalize: "row",
              ramp: p.sequential,
              digits: 3,
              rowHeader: "Metric",
              groupLabels: s.groups,
              ariaLabel: "Downstream encoding",
            }),
  });
}
function I() {
  return e.jsxs("div", {
    className: "res-part",
    children: [
      e.jsx(S, { topic: "encoding" }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "encoding-scores", children: "Image-to-spike encoding (macaque V4)" }),
          e.jsxs("p", {
            children: [
              "A Hiera image encoder predicts macaque V4 tokens, which the frozen tokenizer decodes into neural responses; a Poisson rate model with the same backbone serves as the baseline. Compressed sensing reaches the highest noise-corrected R², ",
              e.jsx(h, { id: "encoding.encoding_nc_r2.compressed_sensing_100" }),
              ", followed by the Conv-VAE at ",
              e.jsx(h, { id: "encoding.encoding_nc_r2.conv_vae_100" }),
              ", against ",
              e.jsx(h, { id: "encoding.encoding_nc_r2.poisson_10ms" }),
              " for the Poisson model. The Poisson model still leads on PSTH temporal correlation.",
            ],
          }),
          e.jsx(M, {}),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "encoding-dissociation", children: "Reconstruction is necessary but not sufficient" }),
          e.jsxs("p", {
            children: [
              "Compressed sensing (a fixed random projection) reaches ",
              e.jsx(h, { id: "tokenizer.t2.compressed_sensing_100.single_neuron_recon" }),
              " on single-neuron reconstruction, yet linear velocity decoding from its tokens gets only ",
              e.jsx(h, { id: "runs.cs_100to1.ridge_cursor_vel", digits: 2 }),
              " R² (vs. ",
              e.jsx(h, { id: "runs.conv_vae_100to1.ridge_cursor_vel", digits: 2 }),
              " for Conv-VAE). Across all ",
              e.jsx(h, { id: "zoo.n_runs_viewer", fallback: "47" }),
              " tokenizers (Figure 5), reconstruction shows no monotonic relationship with decoding or encoding. High-fidelity reconstructors do not rank highest on latent structure, and strong decoders span nearly the full encoding range.",
            ],
          }),
          e.jsxs("p", {
            children: [
              "Across the ",
              e.jsx(h, { id: "runs.n_cohort_200ms" }),
              " tokenizers in the 200 ms cohort, single-neuron reconstruction does not correlate with linear velocity-decoding R² (r = ",
              e.jsx(h, { id: "runs.corr.recon_vs_ridge_vel" }),
              ") and correlates only moderately with encoding R² (r = ",
              e.jsx(h, { id: "runs.corr.recon_vs_encoding" }),
              "). Population latent structure correlates moderately with linear decoding R² (r = ",
              e.jsx(h, { id: "runs.corr.popstruct_vs_ridge_vel" }),
              ").",
            ],
          }),
          e.jsx(PaperFigure, {
            file: "tokenizer/fig5.png",
            alt: "Four scatter plots of tokenizers: reconstruction against decoding, reconstruction against encoding, reconstruction against latent structure, and decoding against encoding",
            caption:
              "Figure 5 of the paper. Each point is a tokenizer in the zoo, colored by bottleneck type (discrete, pink; continuous, green); axes are the composite scores of the main table, and A, B and D omit the 1 s-token tokenizers.",
          }),
        ],
      }),
      e.jsxs(Next, {
        children: [
          "Metric definition: ",
          e.jsx("a", { href: m("metrics", "downstream_encoding"), children: "encoding" }),
          " · ",
          e.jsx(AllModels, {}),
        ],
      }),
    ],
  });
}
export { I as default };
