import { r as a, j as t } from "./index-Ci_kntPc.js";
import { B as L, C as N, S as I, h as d, F as V, G as B, J as RS, L as useC } from "./evaluation-Ca2g6OWf.js";
import { B as E, P as LG } from "./colors-BNFIJF04.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const v = [
    {
      id: "conv_vae_100",
      label: "Conv-VAE (100 ms)",
      U: 1,
      T: 100,
      delta: 1,
      kind: "continuous",
      bits: 16,
    },
    {
      id: "conv_vae_1000",
      label: "Conv-VAE (1 s)",
      U: 1,
      T: 1e3,
      delta: 1,
      kind: "continuous",
      bits: 32,
    },
    {
      id: "conv_rfsq_100",
      label: "Conv-RFSQ (100 ms)",
      U: 1,
      T: 100,
      delta: 1,
      kind: "discrete",
      /* tokenizers.json compression_ratio_bits 2.509 -> 100 / 2.509 = 39.9, i.e. 40 bits per 100 ms token (2.5x) */
      bits: 40,
    },
    {
      id: "transformer_vq_100",
      label: "Transformer-VQ (100 ms)",
      U: 1,
      T: 100,
      delta: 1,
      kind: "discrete",
      bits: 11,
    },
    {
      id: "cs_100",
      label: "Compressed Sensing (100 ms)",
      U: 1,
      T: 100,
      delta: 1,
      kind: "continuous",
      /* tokenizers.json compression_ratio_bits 0.312 -> 100 / (16 x 0.312) = 20.0 measurements (0.3125x) */
      bits: 20,
    },
    {
      id: "custom",
      label: "Custom",
      U: 1,
      T: 100,
      delta: 1,
      kind: "continuous",
      bits: 16,
    },
  ],
  m = 2.1;
function G({ focus: g = "rate" }) {
  const f = useC(),
    [P, i] = a.useState("conv_vae_100"),
    [r, k] = a.useState(1),
    [l, C] = a.useState(100),
    [c, S] = a.useState(1),
    [n, T] = a.useState("continuous"),
    [p, j] = a.useState(11),
    [u, _] = a.useState(16),
    D = (e) => {
      const o = v.find((x) => x.id === e);
      o &&
        (i(e),
        e !== "custom" &&
          (k(o.U), C(o.T), S(o.delta), T(o.kind), o.kind === "discrete" ? j(o.bits) : _(o.bits)));
    },
    s = a.useMemo(() => {
      const e = r * l * Math.log2(c + 1),
        o = n === "discrete" ? p : 16 * u,
        x = o > 0 ? e / o : NaN,
        h = (l * c) / 1e3;
      return {
        bIn: e,
        bOut: o,
        ratio: x,
        bitsPerSecIn: e / h,
        bitsPerSecOut: o / h,
        tdps: n === "continuous" ? u / h / r : NaN,
        patchSec: h,
      };
    }, [r, l, c, n, p, u]),
    b = v
      .filter((e) => e.id !== "custom")
      .map((e) => ({
        label: e.label,
        value: (e.U * e.T * Math.log2(e.delta + 1)) / (e.kind === "discrete" ? e.bits : 16 * e.bits),
      }));
  return t.jsxs(L, {
    caption: "Calculator with illustrative presets. A 16-dimensional 16-bit latent per 100 ms of one neuron costs 256 output bits for 100 input bits, so most continuous single-neuron tokenizers expand.",
    children: [
      t.jsxs(N, {
        children: [
          t.jsx(I, {
            label: "Preset",
            value: P,
            onChange: D,
            options: v.map((e) => ({ value: e.id, label: e.label })),
          }),
          t.jsx(d, {
            label: "Neurons per patch U",
            value: r,
            min: 1,
            max: 128,
            step: 1,
            onChange: (e) => {
              (k(e), i("custom"));
            },
          }),
          t.jsx(d, {
            label: "Bins per patch T",
            value: l,
            min: 1,
            max: 1e3,
            step: 1,
            onChange: (e) => {
              (C(e), i("custom"));
            },
          }),
          t.jsx(d, {
            label: "Bin size Δ",
            value: c,
            min: 1,
            max: 20,
            step: 1,
            onChange: (e) => {
              (S(e), i("custom"));
            },
            unit: "ms",
          }),
          t.jsx(I, {
            label: "Latent type",
            value: n,
            onChange: (e) => {
              (T(e), i("custom"));
            },
            options: [
              { value: "continuous", label: "continuous (16-bit)" },
              { value: "discrete", label: "discrete (codebook)" },
            ],
          }),
          n === "discrete"
            ? t.jsx(d, {
                label: "Codebook bits log2 V",
                value: p,
                min: 1,
                max: 200,
                step: 1,
                onChange: (e) => {
                  (j(e), i("custom"));
                },
              })
            : t.jsx(d, {
                label: "Latent dimension D",
                value: u,
                min: 1,
                max: 128,
                step: 1,
                onChange: (e) => {
                  (_(e), i("custom"));
                },
              }),
        ],
      }),
      t.jsx(RS, {
        label: g === "tdps" ? "Token dimensions per second, per neuron" : "Compression rate (input bits / output bits)",
        value: g === "tdps" ? s.tdps : s.ratio,
        unit: g === "tdps" ? "values / s" : "×",
        digits: g === "tdps" ? 1 : 3,
        items:
          g === "tdps"
            ? [{ label: "Compression rate", value: s.ratio, unit: "×" }]
            : [
                { label: "Input bits per patch", value: s.bIn, digits: 1 },
                { label: "Output bits per patch", value: s.bOut, digits: 1 },
              ],
      }),
      t.jsxs(V, {
        children: [
          t.jsxs(B, {
            title: "Presets against the arithmetic-coding reference",
            children: [
              t.jsx(LG, {
                items: [
                  { label: "compresses (ratio of 1 or more)", color: f.recon },
                  { label: "expands (ratio below 1)", color: f.neutral },
                ],
              }),
              t.jsx(E, {
              ariaLabel: "Compression rate of each preset with the arithmetic-coding reference line",
              values: b.map((e) => e.value),
              /* keep the ratio: two presets are Conv-VAE; the bar primitive wraps the label onto two lines */
              labels: b.map((e) => e.label.replace("Compressed Sensing", "C.S.")),
              colors: b.map((e) => (e.value >= 1 ? f.recon : f.neutral)),
              yLabel: "compression (×)",
              height: 210,
              hlines: [
                { at: m, label: `arithmetic coding ≈ ${m}×` },
                { at: 1, label: "no compression", dashed: !1 },
              ],
              valueLabels: !0,
            }),
            ],
          }),
        ],
      }),
    ],
  });
}
export { G as default };
