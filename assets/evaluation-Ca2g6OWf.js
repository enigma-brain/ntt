import { j as i, r as m, b as u, C as g, h as hrefOf } from "./index-Ci_kntPc.js";
import { T as f } from "./Term-DRTKHrHY.js";
import { u as colorsHook } from "./colors-BNFIJF04.js";
const S = [
    "single_neuron_recon",
    "population_stats",
    "downstream_decoding",
    "downstream_encoding",
    "latent_robustness",
    "generalization",
    "compression",
  ],
  C = {
    single_neuron_recon: "Single-neuron reconstruction",
    population_stats: "Population statistics",
    downstream_decoding: "Downstream decoding",
    downstream_encoding: "Downstream encoding",
    latent_robustness: "Latent structure and robustness",
    generalization: "Generalization",
    compression: "Compression",
  },
  j = {
    single_neuron_recon: "SN recon",
    population_stats: "Pop. stats",
    downstream_decoding: "Decoding",
    downstream_encoding: "Encoding",
    latent_robustness: "Latent rob.",
    generalization: "Generalization",
    compression: "Compression",
  };
const w = /(\[\[[^\]]+\]\]|`[^`]+`|#[a-z0-9_-]+\|[^#]+#)/g;
function b({ text: e }) {
  const r = e.split(w);
  return i.jsx(i.Fragment, {
    children: r.map((t, o) => {
      if (!t) return null;
      if (t.startsWith("[[") && t.endsWith("]]")) {
        const s = t.slice(2, -2),
          n = s.indexOf("|"),
          a = n === -1 ? s : s.slice(0, n),
          c = n === -1 ? void 0 : s.slice(n + 1);
        return i.jsx(f, { id: a, children: c }, o);
      }
      if (t.startsWith("`") && t.endsWith("`")) return i.jsx("code", { children: t.slice(1, -1) }, o);
      if (t.startsWith("#") && t.endsWith("#") && t.includes("|")) {
        const s = t.slice(1, -1),
          n = s.indexOf("|");
        return i.jsx("a", { href: `#${s.slice(0, n)}`, children: s.slice(n + 1) }, o);
      }
      return i.jsx(m.Fragment, { children: t }, o);
    }),
  });
}
/* Page text. Per metric: `short` is the half line in the list of metrics, `read` says how to read the
   score, `def` is the one-sentence definition where the first sentence of the registry definition
   does not stand on its own or is long (parentheses and lists cut, nothing else changed). */
const D = {
    title: "Evaluation framework",
    /* the paragraph under the title; the glossary terms "Poisson floor" and "composite score" sit between the parts */
    intro: [
      "NTT evaluates four desiderata across seven axes. Reconstruction metrics are scaled between a rate-matched ",
      " (0) and perfect reconstruction (1). Each axis ",
      " is a family-weighted mean of its metrics (multi-bin variants of one metric sum to weight 1), and generalization is the geometric mean of cross-source (xSrc) retention. Axes are reported separately rather than collapsed into a single score.",
    ],
    normalizationIntro:
      "Reconstruction metrics have different units, so each is linearly scaled between a [[poisson-floor|10 ms rate-matched Poisson baseline]] (0) and [[perfect-ceiling|perfect reconstruction]] (1). [[poisson-normalized-score|Scores]] below 0 are worse than Poisson and are clipped at −1 before averaging. Because Poisson resampling preserves mean firing rates by construction, firing-rate error uses a constant population-mean-rate baseline as 0 instead.",
    listIntro: "Click a metric for its formula and demo.",
  },
  V = {
    spike_detection_f1: {
      short: "matched spikes within ±1 ms, as F1",
      def: "F1 is the harmonic mean of precision and recall, where an original spike is a true positive if a reconstructed spike lies within ±1 ms (greedy one-to-one matching).",
      read: "Higher is better: values near 1 mean the tokenizer reproduces almost every spike in the right millisecond. The [[poisson-floor|Poisson floor]] is low because redrawn spikes rarely land within 1 ms of the originals, giving the normalized score wide dynamic range.",
    },
    spike_detection_f1_strict: {
      short: "the same with a stricter ±0.5 ms tolerance",
      read: "Higher is better. Expect strict F1 to be below the ±1 ms F1 for any tokenizer that smooths or quantizes time.",
    },
    temporal_precision: {
      short: "median timing error of matched spikes",
      def: "Median absolute timing error of matched spikes, using the F1 matching with a wider ±5 ms tolerance.",
      read: "Lower is better, with 0 ms the ceiling. The [[poisson-floor|Poisson floor]] is around half the tolerance window, so normalized scores above zero mean timing beyond chance.",
    },
    firing_rate_error: {
      short: "absolute error of the mean firing rate",
      read: "Lower is better, ceiling 0 Hz. The [[poisson-floor|Poisson floor]] matches this metric by construction, so the normalized score uses a reference that gives every neuron its population's mean rate instead: it is 1 − m/m_ref, and 0 means no better than that reference.",
    },
    binned_rate_difference: {
      short: "mean absolute difference between binned rates",
      read: "Lower is better, ceiling 0 Hz. The value scales with firing rate, so compare tokenizers within a dataset, not across datasets.",
    },
    smoothed_squared_error: {
      short: "squared error between Gaussian-smoothed traces",
      read: "Lower is better, ceiling 0. The [[poisson-floor|Poisson floor]] is roughly 1 to 2 at fine σ (every redrawn spike is mislocalized) and shrinks as σ grows, so at coarse scales the normalized score mainly measures slow-rate fidelity.",
    },
    spike_count_correlation: {
      short: "Pearson correlation of binned spike counts",
      read: "Higher is better, ceiling 1. The [[poisson-floor|Poisson floor]] rises with bin width because the baseline is rate-matched at 10 ms: at 25 and 50 ms its correlation is already high, so normalized scores at coarse bins have little headroom.",
    },
    mutual_information: {
      short: "entropy-normalized mutual information between binned counts",
      read: "Higher is better, ceiling 1.",
    },
    isi_divergence: {
      short: "1-Wasserstein distance between inter-spike-interval distributions",
      read: "Lower is better, ceiling 0 ms. The value is in the units of the ISIs, so slow-firing units dominate unless rates are matched.",
    },
    cv_error: {
      short: "error in the coefficient of variation of inter-spike intervals",
      read: "Lower is better, ceiling 0. Because the [[poisson-floor|Poisson floor]] has CV near 1 regardless of the original, the floor error equals |CV − 1| of the original neuron. The normalized score is therefore most informative for regular or bursty neurons.",
    },
    cv2_error: {
      short: "error in the local irregularity statistic CV2",
      read: "Lower is better, ceiling 0. CV2 is about 1 for Poisson firing and smaller for regular trains.",
    },
    fano_factor_error: {
      short: "error of the Fano factor of binned counts, averaged over 1 to 50 ms windows",
      read: "Lower is better, ceiling 0. The [[poisson-floor|Poisson floor]] is near F = 1 at short windows but inherits slow rate modulation at long windows, so its own Fano factor is above 1 there.",
    },
    acg_correlation: {
      short: "correlation between autocorrelograms",
      read: "Higher is better, ceiling 1. A rate-matched Poisson reconstruction has a flat ACG and a low correlation whenever the original has structure.",
    },
    subspace_overlap: {
      short: "chordal overlap of the principal angles between top-K PCA subspaces",
      read: "Higher is better, ceiling 1. The chordal form stays informative near perfect overlap, where the mean cosine of the angles saturates.",
    },
    ccg_correlation: {
      short: "correlation between pairwise cross-correlograms",
      read: "Higher is better, ceiling 1. We compute it on a sample of 50 neuron pairs per session.",
    },
    connectivity_f1: {
      short: "F1 between the sets of functionally connected pairs",
      def: "F1 between the sets of functionally connected unit pairs identified from original and reconstruction, where a pair is connected if its CCG has a peak with |z| above 3.",
      read: "Higher is better, ceiling 1; one value per session. With few connected pairs the score is coarse, and it is undefined when neither set contains a pair.",
    },
    population_coupling: {
      short: "concordance of the population-coupling vectors",
      def: "Each neuron's population coupling is its correlation with the population-summed activity excluding itself (Okun et al., 2015); the metric is the concordance correlation coefficient between the coupling vectors of original and reconstruction.",
      read: "Higher is better, ceiling 1.",
    },
    dimensionality_error: {
      short: "error of the participation ratio of the population covariance",
      read: "Lower is better, ceiling 0. The [[poisson-floor|Poisson floor]] adds independent noise and therefore raises PR, so a normalized score above zero means the reconstruction is closer to the original dimensionality than independent noise would be.",
    },
    population_structure_preservation: {
      short: "representational similarity over time windows, input against latent",
      def: "Representational similarity analysis over time windows: we compare an RDM over windows in input space with one in latent space by the Spearman correlation of their upper triangles.",
      read: "Higher is better, ceiling 1. The metric is rank-based, so a monotone rescaling of either distance does not change it.",
    },
    per_unit_structure_preservation: {
      short: "representational similarity over neurons",
      read: "Higher is better, ceiling 1. Expect it to be defined for the compressed-sensing and single-neuron convolutional tokenizers and absent for population tokenizers. We do not Poisson-normalize it.",
    },
    knn_neighborhood_overlap: {
      short: "shared k nearest neighbors in input and latent space",
      def: "Fraction of each entity's k nearest neighbors under the input RDM that are also among its k nearest neighbors under the latent RDM.",
      read: "Higher is better, in [0, 1]. We report it as a function of k, as a diagnostic and not as a scalar score.",
    },
    repeats_snr: {
      short: "signal over noise variance in latent space across repeats",
      def: "Signal variance over noise variance in latent space, on a stimulus-locked session with repeated images.",
      read: "Higher is better, from 0 upward. We compute it on one session of the macaque V4 dataset with 11 to 12 repeats per image.",
    },
    robustness_input: {
      short: "latent displacement under corrupted input",
      read: "Lower displacement is better. The Latent Rob. axis averages the distance over the three corruptions into d and maps it to a soft retention 1/(1+d).",
    },
    robustness_latent: {
      short: "ACG correlation of reconstructions after latent noise",
      def: "We perturb latents with Gaussian noise of standard deviation 0.1 × the per-dimension token standard deviation, decode, and report the ACG correlation between unperturbed and perturbed reconstructions.",
      read: "Higher is better, ceiling 1.",
    },
    generalization_retention: {
      short: "ratio of a held-out session's value to the held-out-time (xT) mean of its dataset (for cross-source sessions, of all xT sessions)",
      def: "For each reconstruction metric and held-out session, the direction-aware ratio of the session's value to its held-out-time (xT) reference, clipped to [0, 1].",
      read: "Higher is better, in [0, 1]. After clipping, an improvement over xT counts as full retention and cannot offset a loss on another metric.",
    },
    compression_rate: {
      short: "input bits over output bits",
      def: "Ratio of input bits to output bits per tokenizer patch.",
      read: "Higher is better; values above 1 compress and below 1 expand. Expect a rate above the arithmetic-coding reference to discard information.",
    },
    token_dims_per_second: {
      short: "latent values emitted per second of input",
      read: "Lower means a sparser token stream. Compare it with the compression rate: the two differ by the bit width per value and the input bit accounting.",
    },
    behavioral_regression_cursor_pos: {
      short: "ridge regression from latents to cursor position",
      read: "Higher is better, ceiling 1; negative values mean worse than predicting the mean. Velocity is easier than position for most tokenizers.",
    },
    behavioral_regression_cursor_vel: {
      short: "ridge regression from latents to cursor velocity",
      def: "Ridge regression from 200 ms segments of concatenated frozen latents to 10 ms cursor velocity, trained on all phases and scored by R² on reach and random-target phases of valid trials.",
      read: "Higher is better, ceiling 1. Expect higher values than for position.",
    },
    behavioral_classification_trial_target_id: {
      short: "classification of the reach target",
      read: "Higher is better, in [0, 1]; chance is one over the number of targets, typically eight.",
    },
    behavioral_classification_movement_phase: {
      short: "classification of the movement phase",
      read: "Higher is better (4 balanced classes; chance = 0.25). Most tokenizers score well above chance with small spreads, so read this alongside regression probes.",
    },
    behavioral_classification_trial_result: {
      short: "classification of the trial outcome",
      read: "Higher is better, in [0, 1].",
    },
    behavioral_temporal_decoder_cursor_vel: {
      short: "small temporal convolutional decoder to cursor velocity",
      def: "R² of a small temporal convolutional decoder from latents to cursor velocity.",
      read: "Higher is better, ceiling 1.",
    },
    poyo_r2: {
      short: "cursor velocity decoded by a POYO-style transformer",
      def: "We train a POYO-style transformer on frozen tokenizer latents to decode cursor velocity (divided by 20, as in POYO) and report the stitched held-out R².",
      read: "Higher is better, ceiling 1. The design of [[poyo|POYO]] assumes spike-time inputs, so adapting the architecture could raise the ceiling for tokenized inputs.",
    },
    encoding_nc_r2: {
      short: "noise-corrected squared correlation with single-trial responses",
      def: "Pospisil & Bair ER estimator of the squared correlation between predicted conditional-mean responses and recorded single-trial responses, corrected for trial-to-trial noise.",
      read: "Higher is better, ceiling 1 after correction.",
    },
    encoding_rate_pearson: {
      short: "cross-image correlation of time-summed responses",
      read: "Higher is better, ceiling 1. Compare with the PSTH version: trial-to-trial noise bounds the single-trial version.",
    },
    encoding_temp_pearson: {
      short: "per-image correlation of response time courses",
      read: "Higher is better, ceiling 1. Values are lower than rate correlations because single-trial time courses are noisy; the PSTH version is the fairer ceiling.",
    },
    encoding_rate_pearson_psth: {
      short: "rate correlation against repeat-averaged PSTHs",
      read: "Higher is better, ceiling 1. The roundtrip metrics show the ceiling that the tokenizer itself imposes: encode and decode a recorded response without any encoding model.",
    },
    encoding_temp_pearson_psth: {
      short: "temporal correlation against repeat-averaged PSTHs",
      read: "Higher is better, ceiling 1. The tokenizer's roundtrip temporal correlation is its ceiling for this metric.",
    },
    tokenizer_roundtrip_temporal_r: {
      short: "time-course correlation through the tokenizer alone",
      def: "Correlation between the time course of a recorded response and its reconstruction through the frozen tokenizer, bypassing any encoding model.",
      read: "Higher is better, ceiling 1. Read every encoding metric against its roundtrip ceiling: a low encoding score with a high roundtrip means the encoding model is the bottleneck, not the tokenizer.",
    },
    tokenizer_roundtrip_rate_r: {
      short: "window-count correlation through the tokenizer alone",
      read: "Higher is better, ceiling 1. Most tokenizers preserve rates well, so this ceiling is usually high and the temporal roundtrip is the limiting one.",
    },
    single_neuron_recon: {
      short: "family-weighted mean of normalized scores",
      def: "Family-weighted mean of normalized scores over the single-neuron reconstruction metrics.",
      read: "Higher is better; 0 matches the [[poisson-floor|Poisson floor]] and 1 is perfect.",
    },
    population_stats: {
      short: "family-weighted mean of Poisson-normalized scores",
      def: "Family-weighted mean of Poisson-normalized scores over CCG correlation, functional-connectivity F1, participation-ratio error, population coupling and subspace overlap, each clipped at −1.",
      read: "Higher is better; 0 is Poisson, 1 is perfect.",
    },
    downstream_decoding: {
      short: "mean of the POYO and linear-probe R²",
      def: "Equal-weighted mean of the POYO cursor-velocity R² and the mean R² of the linear ridge probes for cursor velocity and position.",
      read: "Higher is better, in [0, 1]. Decodability varies widely across sessions, so the standard deviation across sessions is large relative to differences between tokenizers. Scores of 1 s tokens (†) are not directly comparable, because each 1 s decoding window holds a single token.",
    },
    downstream_encoding: {
      short: "mean noise-corrected R²",
      def: "Mean noise-corrected R² of the image-to-response encoding model.",
      read: "Higher is better, ceiling 1 after noise correction. The roundtrip ceiling bounds tokenizers with coarse tokens.",
    },
    latent_robustness: {
      short: "mean of RSA, input-corruption and latent-noise scores",
      def: "Mean of up to four scores in [0, 1]: population and single-neuron RSA, input-corruption retention 1/(1+d) and the ACG correlation after latent noise.",
      read: "Higher is better, in [0, 1]. Negative RSA and latent-noise correlations count as 0; an input-corruption retention of 1 means the latent does not move.",
    },
    generalization: {
      short: "geometric mean of cross-source retention",
      def: "Geometric mean, over the reconstruction metrics, of the retention on the cross-source (xSrc) tier.",
      read: "Higher is better, in [0, 1]; 1 means no degradation on any reconstruction metric on datasets unseen in training. The geometric mean is high only if retention is consistent: strong retention on one metric cannot mask collapse on another.",
    },
    compression: {
      short: "input-to-output bit ratio",
      def: "Input-to-output bit ratio of the tokenizer.",
      read: "Higher is better; above 1 compresses, below 1 expands. For the 100 ms Conv-VAE, a ratio of 0.39× means the token stream is about 2.6 times larger than the input bits.",
    },
  },
  v = "metrics.json",
  y = "results_runs.json",
  k = "table2.json",
  _ = "tokenizers.json";
function G() {
  return u(v);
}
function $() {
  return u(y);
}
function W() {
  return u(k);
}
function B() {
  return u(_);
}
const T = new Set([
  "single_neuron_recon",
  "population_stats",
  "downstream_decoding",
  "downstream_encoding",
  "latent_robustness",
  "generalization",
  "compression",
]);
function Y(e, r) {
  const t = r.toLowerCase(),
    o = t.replace(/_/g, "-");
  return (
    e.find((s) => s.id.toLowerCase() === t) ??
    e.find((s) => s.id.toLowerCase().replace(/_/g, "-") === o) ??
    null
  );
}
/* true when the result export has at least one column for this metric */
const metricHref = (e) => hrefOf("metrics", e);
function inExport(e, r) {
  return e.viewer_columns.some(
    (t) => !!r.columns[t] || (T.has(t) && r.rows.some((o) => typeof o.composites[t] == "number")),
  );
}
/* the first sentence of a registry definition ("0.1 ×" and "et al." do not end a sentence) */
function firstSentence(e) {
  const r = e.match(/^[\s\S]*?[.!?](?=\s+[A-Z]|\s*$)/);
  return (r ? r[0] : e).trim();
}
function definitionOf(e) {
  const r = V[e.id];
  return r && r.def ? r.def : firstSentence(e.definition_md);
}
/* plain list of metric links with half a line each; the composite score of the axis comes first.
   `only`: true keeps the metrics the registry counts into the composite score, false the others. */
function MetricList({ metrics: e, axis: r, composite: t = !0, only: k }) {
  const o = e.filter(
      (s) => s.axis === r && (t || s.code_category !== "composite") && (k === void 0 || !!s.in_aggregate === k),
    ),
    s = [...o.filter((n) => n.code_category === "composite"), ...o.filter((n) => n.code_category !== "composite")];
  return i.jsx("ul", {
    className: "metric-list",
    children: s.map((n) => {
      const a = V[n.id];
      return i.jsxs(
        "li",
        {
          children: [
            i.jsx("a", {
              href: metricHref(n.id),
              children: n.code_category === "composite" ? "Composite score" : n.display_name,
            }),
            a && a.short ? i.jsxs("span", { className: "metric-list-note", children: [": ", a.short] }) : null,
          ],
        },
        n.id,
      );
    }),
  });
}
/* ---- shared demo kit (controls, result strip, spike raster) ------------------------------------ */
const ResetCtx = m.createContext(null);
/* Demo colors: the original train is the data blue, the reconstruction is the accent, everywhere. */
function useDemoColors() {
  const e = colorsHook();
  /* original and recon come from the shared hook (data blue and accent) */
  return { ...e, second: "var(--violet)", neutral: "var(--line)" };
}
function fmtNum(e, r = 3) {
  return e == null
    ? "—"
    : typeof e == "string"
      ? e
      : Number.isFinite(e)
        ? e.toLocaleString("en-US", { minimumFractionDigits: Number.isInteger(e) ? 0 : r, maximumFractionDigits: r })
        : "NaN";
}
function ee({ label: e, value: r, min: t, max: o, step: s = 1, onChange: n, unit: a, format: c, disabled: h }) {
  const l = m.useId(),
    d = c ? c(r) : r;
  return i.jsxs("label", {
    className: "ev-slider",
    htmlFor: l,
    children: [
      i.jsxs("span", {
        className: "ev-slider-head",
        children: [
          i.jsx("span", { className: "ev-label", children: e }),
          i.jsxs("span", {
            className: "ev-slider-value num",
            children: [d, a ? i.jsxs("span", { className: "ev-unit", children: [" ", a] }) : null],
          }),
        ],
      }),
      i.jsx("input", {
        id: l,
        type: "range",
        min: t,
        max: o,
        step: s,
        value: r,
        disabled: h,
        "aria-label": typeof e == "string" ? e : void 0,
        onChange: (x) => n(Number(x.target.value)),
        "aria-valuetext": `${d}${a ? ` ${a}` : ""}`,
      }),
    ],
  });
}
function te({ label: e, value: r, options: t, onChange: o }) {
  /* how many slider columns the control takes in the control grid, from the text it has to hold */
  const w = t.reduce((n, s) => n + String(s.label).length * 6 + 24, 6),
    span = w <= 168 ? "ev-span-1" : w <= 392 ? "" : "ev-span-all";
  return i.jsxs("div", {
    className: `ev-seg ${span}`,
    role: "group",
    "aria-label": e,
    children: [
      i.jsx("span", { className: "ev-label", children: e }),
      i.jsx("div", {
        className: "seg",
        children: t.map((s) =>
          i.jsx(
            "button",
            {
              type: "button",
              className: "seg-btn",
              "aria-pressed": r === s.value,
              onClick: () => o(s.value),
              children: s.label,
            },
            s.value,
          ),
        ),
      }),
    ],
  });
}
function re({ seed: e, onChange: r }) {
  const t = m.useId();
  return i.jsxs("div", {
    className: "ev-seed",
    children: [
      i.jsx("label", { htmlFor: t, className: "ev-label", children: "Seed" }),
      i.jsx("input", {
        id: t,
        type: "number",
        className: "num",
        value: e,
        min: 0,
        max: 99999,
        onChange: (o) => r(Math.max(0, Math.floor(Number(o.target.value) || 0))),
      }),
      i.jsx("button", {
        type: "button",
        className: "btn btn-ghost btn-sm",
        onClick: () => r((e * 7 + 13) % 10007),
        title: "Draw a new random seed",
        children: "Reseed",
      }),
    ],
  });
}
/* One labelled control row per demo. Seed and reset sit together at the end as quiet actions. */
function oe({ children: e }) {
  const r = m.useContext(ResetCtx),
    t = m.Children.toArray(e),
    o = t.filter((s) => s && s.type === re),
    s = t.filter((n) => !(n && n.type === re));
  return i.jsxs("div", {
    className: "ev-controls",
    role: "group",
    "aria-label": "Controls",
    children: [
      i.jsx("div", { className: "ev-controls-main", children: s }),
      o.length || r
        ? i.jsxs("div", {
            className: "ev-controls-actions",
            children: [
              o,
              r
                ? i.jsx("button", {
                    type: "button",
                    className: "btn btn-ghost btn-sm",
                    onClick: r,
                    title: "Restore the default settings of this demo",
                    children: "Reset",
                  })
                : null,
            ],
          })
        : null,
    ],
  });
}
/* Demo frame: an optional short title, the demo, one caption. The caption says the data are simulated. */
function ie({ title: e, caption: t, children: o, height: s }) {
  return i.jsx(g, {
    title: e,
    caption: t,
    height: s,
    className: "cf-demo",
    children: i.jsx("div", { className: "demo-body", children: o }),
  });
}
function ne({ children: e }) {
  return i.jsx("div", { className: "demo-grid demo-grid-2", children: e });
}
function ae({ title: e, children: r, className: t }) {
  return i.jsxs("section", {
    className: `demo-panel ${t ?? ""}`,
    children: [e ? i.jsx("h5", { className: "demo-panel-title", children: e }) : null, r],
  });
}
/* Live read-out of a demo: one quiet line of "label value" pairs, placed directly under the controls.
   The first pair is the metric of the page; the reference values (Poisson floor) follow it. */
function ResultStrip({ label: e, value: r, unit: t, digits: o = 3, marks: s = [], items: n = [] }) {
  const a = [
    { label: e, value: r, unit: t, digits: o, main: !0 },
    ...s.filter((c) => c && c.kind !== "perfect" && Number.isFinite(c.at)).map((c) => ({ label: c.label, value: c.at, digits: c.digits ?? 3, unit: t })),
    ...n,
  ];
  return i.jsx("p", {
    className: "ev-readout",
    role: "status",
    "aria-live": "polite",
    children: a.map((c) =>
      i.jsxs(
        "span",
        {
          className: c.main ? "ev-readout-pair is-main" : "ev-readout-pair",
          title: c.hint,
          children: [
            i.jsx("span", { className: "ev-readout-label", children: c.label }),
            " ",
            i.jsxs("span", {
              className: "ev-readout-value num",
              children: [fmtNum(c.value, c.digits ?? 3), c.unit ? ` ${c.unit}` : ""],
            }),
          ],
        },
        c.label,
      ),
    ),
  });
}
/* Spike raster for the matching demo: original in ink, reconstruction in the accent. Matched spikes are
   plain ticks joined by a hairline; a missed original carries an open ring, a spurious reconstructed
   spike a filled diamond, so the three cases differ by shape as well as colour. */
function SpikeRaster({ orig: e, recon: r, pairs: t, window: o, tolerance: s, ariaLabel: n }) {
  const [a, W0] = m.useState(720),
    H0 = m.useRef(null),
    c = 100,
    h = a - 12,
    l = 12,
    d = 30,
    x = 14,
    p = l + d + x,
    v = p + d,
    f = (b) => c + ((b - o[0]) / (o[1] - o[0])) * (h - c),
    [u, y] = m.useState(null),
    w = m.useRef(null),
    A = m.useMemo(() => new Map(t.map(([b, k]) => [b, k])), [t]),
    P = m.useMemo(() => new Map(t.map(([b, k]) => [k, b])), [t]),
    _ = (b) => b >= o[0] && b <= o[1],
    C = (b) => {
      const k = w.current;
      if (!k) return;
      const z = k.getBoundingClientRect(),
        q = ((b.clientX - z.left) / z.width) * a,
        j = ((b.clientY - z.top) / z.height) * (v + 26),
        E = j < l + d + x / 2 ? 0 : 1,
        F = E === 0 ? e : r;
      let L = -1,
        T = 9;
      for (let $ = 0; $ < F.length; $++) {
        if (!_(F[$])) continue;
        const M = Math.abs(f(F[$]) - q);
        M < T && ((T = M), (L = $));
      }
      y(L < 0 ? null : { row: E, i: L });
    },
    R = u ? (u.row === 0 ? u.i : (P.get(u.i) ?? -1)) : -1,
    D = u ? (u.row === 1 ? u.i : (A.get(u.i) ?? -1)) : -1,
    I = (b, k) => (u ? (b === 0 ? k === R : k === D) : !0),
    B = [];
  m.useEffect(() => {
    const b = H0.current;
    if (!b || typeof ResizeObserver > "u") return;
    const k = new ResizeObserver(() => W0(Math.max(300, Math.round(b.clientWidth))));
    return (k.observe(b), () => k.disconnect());
  }, []);
  for (let b = Math.ceil(o[0] / 50) * 50; b <= o[1]; b += a < 520 ? 100 : 50) B.push(b);
  let G = null;
  if (u) {
    const b = R >= 0 ? e[R] : null,
      k = D >= 0 ? r[D] : null;
    G =
      b !== null && k !== null
        ? { x: f(u.row === 0 ? b : k), lines: [`original ${b.toFixed(2)} ms`, `reconstruction ${k.toFixed(2)} ms`, `Δt ${(k - b >= 0 ? "+" : "−") + Math.abs(k - b).toFixed(2)} ms · matched`] }
        : b !== null
          ? { x: f(b), lines: [`original ${b.toFixed(2)} ms`, `missed: no reconstructed spike within ±${s} ms`] }
          : k !== null
            ? { x: f(k), lines: [`reconstruction ${k.toFixed(2)} ms`, "spurious: matches no original spike"] }
            : null;
  }
  return i.jsxs("div", {
    className: "sr-wrap",
    ref: H0,
    children: [
      i.jsxs("svg", {
        ref: w,
        viewBox: `0 0 ${a} ${v + 26}`,
        className: `plot sr ${u ? "is-hover" : ""}`,
        role: "img",
        "aria-label": n,
        onPointerMove: C,
        onPointerLeave: () => y(null),
        children: [
          i.jsx("text", { x: c - 10, y: l + d / 2, dy: "0.32em", textAnchor: "end", className: "sr-row-label", children: "original" }),
          i.jsx("text", { x: c - 10, y: p + d / 2, dy: "0.32em", textAnchor: "end", className: "sr-row-label", children: "reconstruction" }),
          t.map(([b, k]) =>
            _(e[b])
              ? i.jsx(
                  "line",
                  { x1: f(e[b]), x2: f(r[k]), y1: l + d + 1, y2: p - 1, className: `sr-link ${I(0, b) ? "" : "is-dim"}` },
                  `l${b}`,
                )
              : null,
          ),
          e.map((b, k) => {
            if (!_(b)) return null;
            const z = A.has(k);
            return i.jsxs(
              "g",
              {
                className: `sr-spike sr-orig ${z ? "" : "is-miss"} ${I(0, k) ? "" : "is-dim"}`,
                style: { transform: `translateX(${f(b).toFixed(2)}px)` },
                children: [
                  i.jsx("line", { x1: 0, x2: 0, y1: z ? l : l + 7, y2: l + d }),
                  z ? null : i.jsx("circle", { cx: 0, cy: l + 3.5, r: 3 }),
                ],
              },
              `o${k}`,
            );
          }),
          r.map((b, k) => {
            if (!_(b)) return null;
            const z = P.has(k);
            return i.jsxs(
              "g",
              {
                className: `sr-spike sr-recon ${z ? "" : "is-extra"} ${I(1, k) ? "" : "is-dim"}`,
                style: { transform: `translateX(${f(b).toFixed(2)}px)` },
                children: [
                  i.jsx("line", { x1: 0, x2: 0, y1: p, y2: z ? p + d : p + d - 7 }),
                  z ? null : i.jsx("path", { d: `M0,${p + d - 7.5}l3.5,3.75l-3.5,3.75l-3.5,-3.75z` }),
                ],
              },
              `r${k}`,
            );
          }),
          i.jsx("line", { x1: c, x2: h, y1: v + 5, y2: v + 5, className: "axis-line" }),
          B.map((b) =>
            i.jsxs(
              "g",
              {
                children: [
                  i.jsx("line", { x1: f(b), x2: f(b), y1: v + 5, y2: v + 9, className: "axis-line" }),
                  i.jsx("text", { x: f(b), y: v + 21, textAnchor: "middle", children: b }),
                ],
              },
              b,
            ),
          ),
          i.jsx("text", { x: c - 10, y: v + 21, textAnchor: "end", className: "axis-label", children: "time (ms)" }),
        ],
      }),
      G
        ? i.jsx("div", {
            className: "viz-tip sr-tip",
            style: { left: `${(G.x / a) * 100}%` },
            children: G.lines.map((b, k) => i.jsx("div", { children: k === 0 ? i.jsx("strong", { children: b }) : b }, k)),
          })
        : null,
    ],
  });
}
/* legend for the raster: glyphs match the marks */
function RasterLegend({ tolerance: e }) {
  const r = (t) => i.jsx("svg", { viewBox: "0 0 14 14", width: 14, height: 14, className: "sr-key", "aria-hidden": "true", children: t });
  return i.jsxs("ul", {
    className: "plot-legend",
    "aria-label": "Legend",
    children: [
      i.jsxs("li", { children: [r(i.jsx("line", { x1: 7, x2: 7, y1: 1, y2: 13, className: "sr-key-orig" })), "original"] }),
      i.jsxs("li", { children: [r(i.jsx("line", { x1: 7, x2: 7, y1: 1, y2: 13, className: "sr-key-recon" })), "reconstruction"] }),
      i.jsxs("li", {
        children: [
          r(i.jsxs(i.Fragment, { children: [i.jsx("line", { x1: 7, x2: 7, y1: 7, y2: 13, className: "sr-key-bad" }), i.jsx("circle", { cx: 7, cy: 4, r: 3, className: "sr-key-ring" })] })),
          `missed (no match within ±${e} ms)`,
        ],
      }),
      i.jsxs("li", {
        children: [
          r(i.jsxs(i.Fragment, { children: [i.jsx("line", { x1: 7, x2: 7, y1: 1, y2: 7, className: "sr-key-bad" }), i.jsx("path", { d: "M7,6l3.5,3.5l-3.5,3.5l-3.5,-3.5z", className: "sr-key-fill" })] })),
          "spurious",
        ],
      }),
    ],
  });
}
export {
  S as A,
  ie as B,
  oe as C,
  D,
  re as E,
  ne as F,
  ae as G,
  ResultStrip as J,
  SpikeRaster as K,
  useDemoColors as L,
  MetricList,
  ResetCtx as N,
  RasterLegend as Q,
  te as S,
  V,
  j as axisShort,
  C as axisName,
  b as RichText,
  definitionOf,
  Y as findMetric,
  ee as h,
  inExport,
  G as useMetrics,
  $ as useRuns,
  W as useTable2,
  B as useTokenizers,
};
