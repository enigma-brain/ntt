/* Compression calculator: input bits against output bits by the paper's formula. */
import { k as useTokenizers, r as React, U as compressionPreset, V as compressionOf, x as fmtRatio, j as e, C as ChartFrame } from "./index-Ci_kntPc.js";
import { M as Tex } from "./Math-BUuwxK60.js";
import "./katex-Dg_knMyg.js";
const START = {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "continuous",
    latentDim: 16,
    bitsPerLatent: 16,
    vocab: 1024,
  },
  /* examples whose formula value is the one the paper reports */
  EXAMPLES = ["conv_vae_100", "conv_rfsq_100", "transformer_vq_100", "compressed_sensing_100", "pca_k10", "pca_k1"];
function bits(r) {
  return r >= 1e6
    ? `${(r / 1e6).toFixed(2)} Mbit`
    : r >= 1e3
      ? `${(r / 1e3).toFixed(1)} kbit`
      : `${r.toFixed(r < 10 ? 2 : 0)} bit`;
}
function CompressionCalculator() {
  const registry = useTokenizers(),
    examples = React.useMemo(() => {
      const all = (registry.data?.tokenizers ?? []).map(compressionPreset).filter((t) => t !== null);
      return EXAMPLES.map((id) => all.find((t) => t.id === id)).filter(Boolean);
    }, [registry.data]),
    [n, setN] = React.useState(START),
    [chosen, setChosen] = React.useState("custom"),
    o = compressionOf(n),
    set = (key, value) => {
      (setChosen("custom"), setN((a) => ({ ...a, [key]: value })));
    },
    choose = (id) => {
      setChosen(id);
      const s = examples.find((a) => a.id === id);
      s &&
        setN({
          units: s.units,
          binMs: s.binMs,
          windowMs: s.windowMs,
          tokens: s.tokens,
          mode: s.mode,
          latentDim: s.latentDim,
          bitsPerLatent: s.bitsPerLatent,
          vocab: s.vocab,
        });
    },
    /* number field: optional italic symbol, label, exact value */
    field = (label, sym, key, min, step = 1) =>
      e.jsxs("label", {
        className: "tk-field",
        children: [
          e.jsxs("span", {
            className: "tk-label",
            children: [sym ? e.jsxs(e.Fragment, { children: [e.jsx("i", { children: sym }), " · "] }) : null, label],
          }),
          e.jsx("input", {
            type: "number",
            min,
            step,
            value: n[key],
            onChange: (c) => set(key, Math.max(min, Number(c.target.value))),
          }),
        ],
      });
  return e.jsx(ChartFrame, {
    caption:
      "Input bits grow with neurons, bins and bin width. Output bits are 16 per continuous latent value or log₂ V per code, so most 100 ms single-neuron tokens expand the data.",
    children: e.jsxs("div", {
      className: "tk-calc",
      children: [
        e.jsxs("div", {
          className: "tk-calc-form",
          children: [
            e.jsxs("label", {
              className: "tk-field",
              children: [
                e.jsx("span", { className: "tk-label", children: "Example" }),
                e.jsxs("select", {
                  value: chosen,
                  style: { width: "100%" },
                  onChange: (t) => choose(t.target.value),
                  children: [
                    e.jsx("option", { value: "custom", children: "Custom" }),
                    examples.map((t) => e.jsx("option", { value: t.id, children: t.label }, t.id)),
                  ],
                }),
              ],
            }),
            e.jsxs("fieldset", {
              className: "tk-fieldset",
              children: [
                e.jsxs("legend", { children: ["Input bits", e.jsx("small", { children: "U · T · log₂(Δ + 1)" })] }),
                field("neurons per patch", "U", "units", 1),
                field("bin (ms)", "Δ", "binMs", 1),
                field("window per patch (ms)", null, "windowMs", 1),
                e.jsxs("div", {
                  className: "tk-field",
                  children: [
                    e.jsxs("span", { className: "tk-label", children: [e.jsx("i", { children: "T" }), " · bins per patch"] }),
                    e.jsx("output", {
                      className: "tk-value",
                      style: { lineHeight: "32px" },
                      children: Math.round(o.bins).toLocaleString("en-US"),
                    }),
                  ],
                }),
              ],
            }),
            e.jsxs("fieldset", {
              className: "tk-fieldset",
              children: [
                e.jsxs("legend", { children: ["Output bits", e.jsx("small", { children: "tokens × bits per token" })] }),
                e.jsxs("div", {
                  className: "tk-field tk-span",
                  children: [
                    e.jsx("span", { className: "tk-label", children: "Output type" }),
                    e.jsxs("div", {
                      className: "seg",
                      role: "group",
                      "aria-label": "Output type",
                      children: [
                        e.jsx("button", {
                          type: "button",
                          className: "seg-btn",
                          "aria-pressed": n.mode === "continuous",
                          onClick: () => set("mode", "continuous"),
                          children: "continuous (D × bits)",
                        }),
                        e.jsx("button", {
                          type: "button",
                          className: "seg-btn",
                          "aria-pressed": n.mode === "discrete",
                          onClick: () => set("mode", "discrete"),
                          children: "discrete (log₂ V)",
                        }),
                      ],
                    }),
                  ],
                }),
                field("tokens per patch", null, "tokens", 1),
                n.mode === "continuous" ? field("latent dim", "D", "latentDim", 1) : field("codebook size", "V", "vocab", 2),
                n.mode === "continuous" ? field("bits per latent value", null, "bitsPerLatent", 1) : null,
              ],
            }),
          ],
        }),
        e.jsxs("div", {
          className: "tk-result",
          "aria-live": "polite",
          children: [
            e.jsxs("p", {
              className: "tk-result-ratio",
              children: [
                e.jsx("span", { className: "tk-label", children: "Compression ratio" }),
                e.jsx("b", { children: fmtRatio(o.ratio) }),
              ],
            }),
            e.jsxs("p", {
              className: "tk-result-io",
              children: [bits(o.inputBits), " in, ", bits(o.outputBits), " out per patch"],
            }),
            e.jsx("div", {
              className: "tk-formula",
              children: e.jsx(Tex, {
                display: !0,
                tex: `\\text{ratio} = \\frac{U\\,T\\,\\log_2(\\Delta+1)}{${n.mode === "continuous" ? `n_{\\text{tok}}\\cdot ${n.bitsPerLatent}\\,D` : "n_{\\text{tok}}\\cdot \\log_2 V"}} = \\frac{${n.units}\\cdot ${Math.round(o.bins)}\\cdot ${Math.log2(n.binMs + 1).toFixed(2)}}{${n.tokens}\\cdot ${n.mode === "continuous" ? `${n.bitsPerLatent}\\cdot ${n.latentDim}` : `\\log_2 ${n.vocab}`}} = ${o.ratio.toFixed(2)}`,
              }),
            }),
          ],
        }),
      ],
    }),
  });
}
export { CompressionCalculator };
