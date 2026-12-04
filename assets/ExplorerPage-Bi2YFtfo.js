import {
  b as je,
  r as j,
  v as st,
  F as ne,
  Z as it,
  j as e,
  a4 as at,
  i as oe,
  m as ye,
  h as X,
  C as $e,
  a6 as lt,
  e as ct,
  g as Ye,
} from "./index-Ci_kntPc.js";
import { a as H, b as J, C as dt, c as ut } from "./CompositeRadar-BmI7IuKD.js";
import { r as Ze, E as We } from "./EChart-BOop5Y2T.js";
/* empty css                 */ import "./d3-BAmWK87L.js";
function Z(t, i = 3) {
  if (t == null || !Number.isFinite(t)) return "—";
  if (t === 0) return "0";
  const n = Math.abs(t);
  return Number.isInteger(t) && n < 1e6
    ? t.toLocaleString("en-US")
    : n >= 1e3
      ? t.toLocaleString("en-US", { maximumFractionDigits: 0 })
      : n >= 100
        ? t.toLocaleString("en-US", { maximumFractionDigits: 1 })
        : n >= 10
          ? t.toLocaleString("en-US", { maximumFractionDigits: 2 })
          : n >= 0.001
            ? t.toLocaleString("en-US", { maximumFractionDigits: i, minimumFractionDigits: 0 })
            : t.toExponential(1);
}
/* Tokenizers with 1 s tokens: each token holds a whole decoding window, so their decoding composite is marked † (paper, Table 2). */
const ONE_S_NOTE = "1 s tokens hold a whole decoding window, so their score is not directly comparable";
function dag1s(t, i) {
  return !!(t && t.oneSecond && i && i.isComposite && i.compositeKey === "downstream_decoding");
}
function Ue(t) {
  if (!Number.isFinite(t)) return "";
  if (t === 0) return "0";
  const i = Math.abs(t);
  return i >= 1e5
    ? t.toExponential(0)
    : i >= 100
      ? t.toLocaleString("en-US", { maximumFractionDigits: 0 })
      : i >= 1
        ? t.toLocaleString("en-US", { maximumFractionDigits: 1 })
        : i >= 0.001
          ? Number(t.toPrecision(2)).toString()
          : t.toExponential(0);
}
function ee(t, i, n) {
  const r = Z(t),
    o = i == null || !Number.isFinite(i) || (n != null && n < 2) ? "" : ` ± ${Z(i)}`,
    s = n == null ? "" : ` (n = ${n})`;
  return `${r}${o}${s}`;
}
function he(t, i = 24) {
  if (t.length <= i) return t;
  const n = Math.max(3, Math.floor((i - 1) / 2));
  return `${t.slice(0, n)}…${t.slice(t.length - (i - 1 - n))}`;
}
function G(t) {
  return t.replace(
    /[&<>"']/g,
    (i) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[i],
  );
}
const mt = {
    "conv-vae": "Conv-VAE",
    "conv-mmd-vae": "Conv-MMD-VAE",
    "conv-dprior": "Conv-DPrior",
    "conv-bsq": "Conv-BSQ",
    "conv-fsq": "Conv-FSQ",
    "conv-vq": "Conv-VQPT (RFSQ, RLFQ, FSQ)",
    wavelet: "Wavelet",
    "transformer-vq": "Transformer-VQ",
    cs: "Compressed Sensing",
    pca: "PCA",
    ldns: "LDNS",
    "ldns-perceiver": "LDNS-Perceiver",
  },
  /* export families the paper does not describe */
  NOT_IN_PAPER = new Set(["conv-dprior"]),
  /* families and tokenizers of the paper's 47-tokenizer evaluation that its appendix does not describe */
  NOT_IN_APPENDIX = new Set([
    "conv-mmd-vae",
    "wavelet-rfsq-4-stages",
    "wavelet-rfsq-2-stages",
    "wavelet-vae-4-channels",
    "wavelet-vae-2-channels",
  ]),
  Fe = {
    "per-neuron · 100ms→1tok": "Per-neuron, 100 ms → 1 token",
    "population · 1000ms→500tok": "Population, 1000 ms → 500 tokens",
    "per-neuron · 1000ms→1tok per neuron": "Per-neuron, 1000 ms → 1 token",
    "population · 10ms→1tok": "Population, 10 ms → 1 token",
  },
  Ee = Object.keys(Fe),
  /* The 10-component PCA keeps ten numbers per second of each neuron, one per 100 ms, so it is filed with the
     100 ms tokenizers. */
  REGIME_ALIAS = { "per-neuron · 1000ms→10tok per neuron": "per-neuron · 100ms→1tok" },
  fe = ["continuous", "discrete"],
  ve = { continuous: "Continuous", discrete: "Discrete" },
  He = [
    "composite",
    "decoding",
    "downstream_decoding",
    "encoding",
    "latent_quality",
    "population_structure",
    "robustness",
    "robustness_latent",
    "single_unit_statistics",
    "temporal_fidelity",
  ],
  me = {
    composite: "Composite scores",
    decoding: "Decoding (POYO test R²)",
    downstream_decoding: "Decoding probes (in-process)",
    encoding: "Encoding",
    latent_quality: "Latent quality",
    population_structure: "Population structure",
    robustness: "Robustness (input corruptions)",
    robustness_latent: "Robustness (latent noise)",
    single_unit_statistics: "Single-unit statistics",
    temporal_fidelity: "Temporal fidelity",
  },
  pt = {
    single_neuron_recon: "Single-neuron reconstruction",
    population_stats: "Population statistics",
    downstream_decoding: "Downstream decoding",
    downstream_encoding: "Downstream encoding",
    latent_robustness: "Latent structure and robustness",
    generalization: "Generalization",
    compression: "Compression",
  },
  ht = {
    single_neuron_recon: "score, 0 = Poisson floor, 1 = perfect",
    population_stats: "score, 0 = Poisson floor, 1 = perfect",
    downstream_decoding: "R²",
    downstream_encoding: "R²",
    latent_robustness: "score, 1 = best",
    generalization: "retention, 1 = no loss",
    compression: "×",
  };
function ft(t) {
  return Fe[t] ?? t;
}
function gt(t) {
  if (t.length < 2) return 0;
  const i = t.map((o) => o.split("_")),
    n = i[0];
  let r = 0;
  for (; r < n.length - 1 && i.every((o) => o[r] === n[r]);) r++;
  return r;
}
function xt(t) {
  const i = t.corruption_type ?? "",
    n = t.corruption_params ?? {},
    r = i.replace(/_/g, " ").replace("drop and add", "drop-and-add"),
    o = [];
  for (const [a, l] of Object.entries(n))
    if (a === "fraction") o.push(`fraction ${l}`);
    else if (a === "k_ms") {
      const [c, f] = String(l).split("|");
      (o.push(`k = ${c} ms`), f && o.push(f.replace("=", " = ")));
    } else a === "max_shift_ms" ? o.push(`max shift ${l} ms`) : o.push(`${a} ${l}`);
  const s = Object.values(n).some((a) => String(a).startsWith("0.0")) ? " (zero-strength baseline)" : "";
  return o.length ? `${r}, ${o.join(", ")}${s}` : r;
}
function Ne(t) {
  return t.replace(/_/g, " ").replace(/\b\w/, (i) => i.toUpperCase());
}
function bt(t, hfModels) {
  const n = t.rows,
    hfUrls = new Map(((hfModels == null ? void 0 : hfModels.models) ?? []).map((c) => [c.name, c.url])),
    a = new Map();
  for (const c of n) a.set(c.family, [...(a.get(c.family) ?? []), c.run]);
  const l = new Map();
  for (const [c, f] of a) l.set(c, gt(f));
  return n.map((c) => {
    const f = st[c.family] ?? c.family_slug ?? "poisson-baseline",
      w =
        c.run
          .split("_")
          .slice(l.get(c.family) ?? 0)
          .join("_") || c.run,
      C = mt[c.family] ?? ne[f] ?? c.family,
      $ = c.title ?? `${C} · ${w}`,
      x = c.latent_type === "discrete" ? "discrete" : "continuous",
      u = {};
    for (const d of H) {
      const k = c.composites[d];
      u[d] = typeof k == "number" && Number.isFinite(k) ? k : null;
    }
    const reg = REGIME_ALIAS[c.regime_short] ?? c.regime_short;
    return {
      id: c.run,
      label: $,
      shortLabel: he(c.title ?? w, 28),
      hfName: c.hf_name ?? null,
      hfUrl: c.hf_name ? (hfUrls.get(c.hf_name) ?? null) : null,
      slug: f,
      familyLabel:
        (ne[f] ?? f) +
        (NOT_IN_PAPER.has(c.family)
          ? " (not in the paper)"
          : NOT_IN_APPENDIX.has(c.family) || NOT_IN_APPENDIX.has(c.run)
            ? " (in the benchmark; not in the appendix)"
            : ""),
      viewerFamily: c.family,
      regime: reg,
      regimeLabel: ft(reg),
      latent: x,
      oneSecond: c.cohort === "1000 ms",
      composites: u,
      metrics: c.metrics,
    };
  });
}
function yt(t, i) {
  const n = t.filter((o) => o.code_category !== "composite" && (o.viewer_columns ?? []).includes(i.id));
  return n[0]
    ? n[0]
    : (t.find(
        (o) =>
          o.code_category !== "composite" &&
          (o.id === i.base_metric || o.id === `${i.block}_${i.base_metric}` || o.id === i.metric),
      ) ?? null);
}
function vt(t, i) {
  const n = (i == null ? void 0 : i.metrics) ?? [],
    r = new Map(),
    o = (a) => t.rows.filter((l) => l.composites[a] !== null && l.composites[a] !== void 0).length;
  for (const a of H) {
    const l = n.find((c) => c.code_category === "composite" && c.id === a) ?? null;
    r.set(`composite/${a}`, {
      id: `composite/${a}`,
      block: "composite",
      blockLabel: me.composite,
      label: pt[a],
      shortLabel: J[a],
      direction: "higher",
      unit: ht[a],
      hasNorm: !1,
      definition: (l == null ? void 0 : l.definition_md) ?? null,
      metricId: (l == null ? void 0 : l.id) ?? a,
      nRuns: o(a),
      isComposite: !0,
      compositeKey: a,
    });
  }
  for (const a of Object.values(t.columns)) {
    /* a latent-noise column is named and directed by the reconstruction metric it reports */
    const lat = a.block === "robustness_latent",
      l = lat
        ? (n.find(
            (o) =>
              o.code_category !== "composite" &&
              o.id !== "robustness_latent" &&
              (o.viewer_columns ?? []).some((v) => v.split("/")[1] === a.base_metric),
          ) ?? null)
        : yt(n, a);
    let c = (l == null ? void 0 : l.display_name) ?? Ne(a.base_metric);
    a.block === "robustness"
      ? (c = `${a.id.includes("robustness_input_per_dim") ? "Per-dim" : "Joint"} input robustness · ${xt(a)}`)
      : a.timescale_ms !== null
        ? (c = `${c} (${a.timescale_ms} ms)`)
        : a.block === "decoding" && (c = "POYO decoder test R²");
    lat && a.corruption_params && (c = `${c} · latent noise ε = ${a.corruption_params.eps}`);
    const f = (l == null ? void 0 : l.direction) === "lower" ? "lower" : "higher";
    r.set(a.id, {
      id: a.id,
      block: a.block,
      blockLabel: me[a.block] ?? Ne(a.block),
      label: c,
      shortLabel: c.length > 44 ? `${c.slice(0, 43)}…` : c,
      direction: f,
      unit: (l == null ? void 0 : l.unit) ?? "",
      hasNorm: a.has_norm,
      definition: lat
        ? `We compute this metric on reconstructions decoded from latents with added Gaussian noise of strength ε = ${a.corruption_params ? a.corruption_params.eps : "?"}.${l && l.definition_md ? ` ${l.definition_md}` : ""}`
        : ((l == null ? void 0 : l.definition_md) ?? null),
      metricId: (l == null ? void 0 : l.id) ?? null,
      nRuns: a.n_runs_with_value,
      isComposite: !1,
    });
  }
  const s = [];
  for (const a of He) {
    const l = [...r.values()].filter((c) => c.block === a);
    l.length &&
      (a !== "composite" && l.sort((c, f) => c.label.localeCompare(f.label, "en", { numeric: !0 })),
      s.push({ block: a, label: me[a] ?? Ne(a), options: l }));
  }
  return { groups: s, options: r };
}
function wt() {
  const t = je("results_runs.json"),
    i = je("metrics.json"),
    hf = je("models.json");
  return {
    data: j.useMemo(() => {
      if (!t.data) return null;
      const o = bt(t.data, hf.data),
        { groups: s, options: a } = vt(t.data, i.data);
      return { runs: o, groups: s, options: a, nRuns: t.data.n_runs ?? o.length, models: hf.data ?? null };
    }, [t.data, i.data, hf.data]),
    loading: t.loading || (!t.data && i.loading),
    error: t.error,
  };
}
const qe = j.createContext(null);
/* External-link mark (same drawing as on the Resources page). */
function XpExt() {
  return e.jsx("svg", {
    className: "xp-ext",
    width: 9,
    height: 9,
    viewBox: "0 0 9 9",
    "aria-hidden": "true",
    children: e.jsx("path", { d: "M2.5 1.5h5v5M7.5 1.5 1.5 7.5", fill: "none", stroke: "currentColor", strokeWidth: 1.2 }),
  });
}
/* Copy button. Clipboard writes happen inside the click; without a clipboard the text is selected instead. */
function XpCopy({ text: t, label: i, targetRef: n }) {
  const [r, o] = j.useState("idle");
  j.useEffect(() => {
    if (r === "idle") return;
    const a = window.setTimeout(() => o("idle"), r === "select" ? 4e3 : 1600);
    return () => window.clearTimeout(a);
  }, [r]);
  const s = () => {
    try {
      const a = n == null ? void 0 : n.current,
        l = window.getSelection == null ? void 0 : window.getSelection();
      if (a && l) {
        const c = document.createRange();
        (c.selectNodeContents(a), l.removeAllRanges(), l.addRange(c));
      }
    } catch {}
    o("select");
  };
  return e.jsx("button", {
    type: "button",
    className: "btn btn-ghost btn-sm xp-copy",
    title: i,
    "aria-label": r === "idle" ? i : void 0,
    onClick: () => {
      const a = typeof navigator < "u" ? navigator : null;
      a != null && a.clipboard && a.clipboard.writeText ? a.clipboard.writeText(t).then(() => o("copied"), s) : s();
    },
    children: r === "copied" ? "Copied" : r === "select" ? "Selected. Press Ctrl+C" : "Copy",
  });
}
/* Download block of the details drawer: link to the model folder, its name, and the load snippet. */
function XpDownload({ run: t }) {
  const { models: i } = se(),
    n = j.useRef(null),
    r = j.useRef(null);
  if (!t.hfName)
    return e.jsxs("section", {
      className: "xp-get",
      children: [
        e.jsx("h4", { children: "Download" }),
        e.jsx("p", { className: "xs muted xp-get-none", children: "No separate model on Hugging Face." }),
      ],
    });
  const o = i != null && i.load_snippet ? i.load_snippet.replace("{name}", t.hfName) : null;
  return e.jsxs("section", {
    className: "xp-get",
    children: [
      e.jsx("h4", { children: "Download" }),
      t.hfUrl
        ? e.jsx("p", {
            className: "xp-get-link",
            children: e.jsxs("a", {
              className: "btn btn-sm",
              href: t.hfUrl,
              target: "_blank",
              rel: "noopener noreferrer",
              children: ["Model on Hugging Face", e.jsx(XpExt, {})],
            }),
          })
        : null,
      e.jsxs("div", {
        className: "xp-get-row",
        children: [
          e.jsx("code", { ref: n, className: "mono xs xp-get-name", children: t.hfName }),
          e.jsx(XpCopy, { text: t.hfName, label: "Copy the model name", targetRef: n }),
        ],
      }),
      o
        ? e.jsxs("div", {
            className: "xp-get-row xp-get-snippet",
            children: [
              e.jsx("pre", { className: "mono xs", children: e.jsx("code", { ref: r, children: o }) }),
              e.jsx(XpCopy, { text: o, label: "Copy the load snippet", targetRef: r }),
            ],
          })
        : null,
    ],
  });
}
function se() {
  const t = j.useContext(qe);
  if (!t) throw new Error("ExplorerDataContext missing");
  return t;
}
function pe(t, i, n) {
  if (
    (n !== "families" && i.families && !i.families.includes(t.slug)) ||
    (n !== "regimes" && i.regimes && !i.regimes.includes(t.regime)) ||
    (n !== "latents" && i.latents && !i.latents.includes(t.latent))
  )
    return !1;
  if (n !== "search") {
    const r = i.search.trim().toLowerCase();
    if (
      r &&
      !(
        t.id.toLowerCase().includes(r) ||
        t.label.toLowerCase().includes(r) ||
        t.viewerFamily.toLowerCase().includes(r)
      )
    )
      return !1;
  }
  return !0;
}
function jt(t, i) {
  return t.filter((n) => pe(n, i));
}
function ie(t, i, n) {
  if (i.isComposite) return { value: t.composites[i.compositeKey] ?? null, cell: null, normalized: !1 };
  const r = t.metrics[i.id];
  return r
    ? n && i.hasNorm && r.norm !== null && Number.isFinite(r.norm)
      ? { value: r.norm, cell: r, normalized: !0 }
      : { value: Number.isFinite(r.mean) ? r.mean : null, cell: r, normalized: !1 }
    : { value: null, cell: null, normalized: !1 };
}
function ge(t, i) {
  return i && t.hasNorm ? "higher" : t.direction;
}
function xe(t) {
  return t === "higher" ? "↑" : "↓";
}
function be(t) {
  return t === "higher" ? "higher is better" : "lower is better";
}
function ae(t, i) {
  if (i && t.hasNorm) return `${t.shortLabel}, Poisson-normalized ↑`;
  const n = t.unit ? ` (${t.unit})` : "";
  return `${t.shortLabel}${n} ${xe(t.direction)}`;
}
function Ke(t, i, n) {
  return i === "latent" ? n.bottleneck[t.latent] : n.tokenizerFamilies[t.slug];
}
function kt(t, i) {
  return i === "latent" ? t.latent : t.slug;
}
function Nt(t, i) {
  return i === "latent" ? (ve[t] ?? t) : (ne[t] ?? t);
}
function le(t) {
  return it(t);
}
function re({ label: t, value: i, options: n, onChange: r, size: o = "sm" }) {
  return e.jsxs("div", {
    className: `xp-seg xp-seg-${o}`,
    role: "group",
    "aria-label": t,
    children: [
      e.jsx("span", { className: "xp-seg-label", children: t }),
      e.jsx("span", {
        className: "seg",
        children: n.map((s) =>
          e.jsx(
            "button",
            {
              type: "button",
              className: "seg-btn xp-seg-btn",
              "aria-pressed": i === s.id,
              onClick: () => r(s.id),
              title: s.title,
              disabled: s.disabled,
              children: s.label,
            },
            s.id,
          ),
        ),
      }),
    ],
  });
}
function ue({ active: t, onClick: i, color: n, count: r, children: o, title: s, dim: a }) {
  return e.jsx("span", {
    className: "xp-chip-wrap",
    children: e.jsxs("button", {
      type: "button",
      className: `chip xp-chip ${a ? "is-dim" : ""}`,
      "aria-pressed": t,
      onClick: i,
      title: s,
      children: [
        n ? e.jsx("span", { className: "swatch", style: { background: n }, "aria-hidden": "true" }) : null,
        e.jsx("span", { className: "xp-chip-text", children: o }),
        r !== void 0 ? e.jsx("span", { className: "xp-chip-count num", children: r }) : null,
      ],
    }),
  });
}
function Ge({ items: t }) {
  return e.jsx("ul", {
    className: "xp-key",
    "aria-label": "Legend",
    children: t.map((i) =>
      e.jsxs(
        "li",
        {
          children: [
            i.shape === "diamond"
              ? e.jsx("svg", {
                  width: "12",
                  height: "12",
                  viewBox: "0 0 12 12",
                  "aria-hidden": "true",
                  children: e.jsx("path", { d: "M6 1 11 6 6 11 1 6z", fill: i.color ?? "var(--ink-2)" }),
                })
              : e.jsx("svg", {
                  width: "12",
                  height: "12",
                  viewBox: "0 0 12 12",
                  "aria-hidden": "true",
                  children: e.jsx("circle", { cx: "6", cy: "6", r: "4.5", fill: i.color ?? "var(--ink-2)" }),
                }),
            e.jsx("span", { children: i.label }),
          ],
        },
        i.label,
      ),
    ),
  });
}
function Ct(t) {
  const [i, n] = j.useState(() =>
    typeof window < "u" && window.matchMedia ? window.matchMedia(t).matches : !1,
  );
  return (
    j.useEffect(() => {
      var s;
      if (typeof window > "u" || !window.matchMedia) return;
      const r = window.matchMedia(t),
        o = () => n(r.matches);
      return (
        o(),
        (s = r.addEventListener) == null || s.call(r, "change", o),
        () => {
          var a;
          return (a = r.removeEventListener) == null ? void 0 : a.call(r, "change", o);
        }
      );
    }, [t]),
    i
  );
}
function Mt(t) {
  const [i, n] = j.useState(0);
  return (
    j.useEffect(() => {
      const r = t.current;
      if (!r) return;
      const o = new ResizeObserver((s) => {
        for (const a of s) n(Math.round(a.contentRect.width));
      });
      return (o.observe(r), n(r.getBoundingClientRect().width), () => o.disconnect());
    }, [t]),
    i
  );
}
const Q = [
    { id: "scatter", label: "Scatter" },
    { id: "ranking", label: "Ranking" },
    { id: "radar", label: "Radar" },
  ],
  Qe = "composite/single_neuron_recon",
  et = "composite/downstream_decoding",
  tt = "composite/single_neuron_recon",
  /* the regime the radar starts with */
  R100 = "per-neuron · 100ms→1tok",
  /* A filter holds null while every chip of its group is on, otherwise the chips that are on. */
  flip = (t, i, n) => {
    const r = t ?? n,
      o = r.includes(i) ? r.filter((s) => s !== i) : [...r, i];
    return n.every((s) => o.includes(s)) ? null : o;
  },
  isOn = (t, i) => t === null || t.includes(i),
  _t = {
    view: "scatter",
    families: null,
    regimes: null,
    radarRegimes: [R100],
    latents: null,
    search: "",
    colorBy: "family",
    norm: !1,
    x: Qe,
    y: et,
    rankMetric: tt,
    radarLayout: "auto",
    drawerRun: null,
  },
  /* The state lasts while the site is open; every load starts from the defaults above. */
  A = at()((t) => ({
    ..._t,
    setView: (n) => t({ view: n }),
    toggleFamily: (n, r) => t((o) => ({ families: flip(o.families, n, r) })),
    /* the radar keeps its own regime choice, which starts with the 100 ms per-neuron tokenizers */
    toggleRegime: (n, r) =>
      t((o) =>
        o.view === "radar" ? { radarRegimes: flip(o.radarRegimes, n, r) } : { regimes: flip(o.regimes, n, r) },
      ),
    toggleLatent: (n, r) => t((o) => ({ latents: flip(o.latents, n, r) })),
    setSearch: (n) => t({ search: n }),
    clearFilters: () =>
      t((n) => ({
        families: null,
        latents: null,
        search: "",
        ...(n.view === "radar" ? { radarRegimes: [R100] } : { regimes: null }),
      })),
    setColorBy: (n) => t({ colorBy: n }),
    setNorm: (n) => t({ norm: n }),
    setX: (n) => t({ x: n }),
    setY: (n) => t({ y: n }),
    swapXY: () => t((n) => ({ x: n.y, y: n.x })),
    setRankMetric: (n) => t({ rankMetric: n }),
    setRadarLayout: (n) => t({ radarLayout: n }),
    openDrawer: (n) => t({ drawerRun: n }),
  }));
/* an earlier version kept the filters between visits; drop what it stored */
try {
  localStorage.removeItem("nt-explorer-v1");
} catch {}
/* the regime filter of the view on screen */
function regimesOf(t) {
  return t.view === "radar" ? t.radarRegimes : t.regimes;
}
/* number of filters that differ from where the view starts */
function Pt(t) {
  const i = t.view === "radar" ? !(t.radarRegimes && t.radarRegimes.length === 1 && t.radarRegimes[0] === R100) : !!t.regimes;
  return (t.families ? 1 : 0) + (i ? 1 : 0) + (t.latents ? 1 : 0) + (t.search.trim() ? 1 : 0);
}
function Rt({ filtered: t }) {
  const { runs: i, nRuns: n } = se(),
    r = oe(),
    o = le(r),
    s = A(),
    a = Ct("(max-width: 640px)"),
    [l, c] = j.useState(!a);
  j.useEffect(() => {
    c(!a);
  }, [a]);
  const f = j.useRef(null),
    regs = regimesOf(s),
    p = { families: s.families, regimes: regs, latents: s.latents, search: s.search },
    m = Pt(s),
    w = j.useMemo(() => {
      const u = new Map(),
        d = new Map(),
        k = new Map();
      for (const h of i)
        (pe(h, p, "families") && u.set(h.slug, (u.get(h.slug) ?? 0) + 1),
          pe(h, p, "regimes") && d.set(h.regime, (d.get(h.regime) ?? 0) + 1),
          pe(h, p, "latents") && k.set(h.latent, (k.get(h.latent) ?? 0) + 1));
      return { fam: u, reg: d, lat: k };
    }, [i, s.families, regs, s.latents, s.search]),
    C = j.useMemo(() => {
      const u = new Set(i.map((d) => d.slug));
      return ye.filter((d) => u.has(d));
    }, [i]),
    N = j.useMemo(() => {
      const u = new Set(i.map((d) => d.regime));
      return [...Ee.filter((d) => u.has(d)), ...[...u].filter((d) => !Ee.includes(d))];
    }, [i]),
    x = (u) => {
      var k, h;
      const d = Q.findIndex((y) => y.id === s.view);
      if (u.key === "ArrowRight" || u.key === "ArrowLeft") {
        u.preventDefault();
        const y = Q[(d + (u.key === "ArrowRight" ? 1 : Q.length - 1)) % Q.length];
        (s.setView(y.id),
          (h = (k = f.current) == null ? void 0 : k.querySelector(`[data-view="${y.id}"]`)) == null ||
            h.focus());
      }
    };
  return e.jsxs("div", {
    className: "xp-bar",
    role: "region",
    "aria-label": "Filters and views",
    children: [
      e.jsxs("div", {
        className: "xp-bar-row",
        children: [
          e.jsx("div", {
            className: "seg xp-tabs",
            role: "tablist",
            "aria-label": "View",
            ref: f,
            onKeyDown: x,
            children: Q.map((u) =>
              e.jsx(
                "button",
                {
                  type: "button",
                  role: "tab",
                  "data-view": u.id,
                  id: `xp-tab-${u.id}`,
                  "aria-selected": s.view === u.id,
                  "aria-controls": `xp-panel-${u.id}`,
                  tabIndex: s.view === u.id ? 0 : -1,
                  className: "seg-btn xp-tab",
                  onClick: () => s.setView(u.id),
                  children: u.label,
                },
                u.id,
              ),
            ),
          }),
          e.jsxs("p", {
            className: "xp-count",
            "aria-live": "polite",
            children: [
              e.jsx("strong", { className: "num", children: t.length }),
              " of ",
              e.jsx("span", { className: "num", children: n }),
              " tokenizers",
            ],
          }),
          e.jsxs("div", {
            className: "xp-bar-actions",
            children: [
              a
                ? e.jsxs("button", {
                    type: "button",
                    className: "btn btn-ghost btn-sm",
                    "aria-expanded": l,
                    "aria-controls": "xp-filters",
                    onClick: () => c((u) => !u),
                    children: [
                      "Filters",
                      m ? e.jsx("span", { className: "badge xp-badge-count", children: m }) : null,
                    ],
                  })
                : null,
              e.jsx("button", {
                type: "button",
                className: "btn btn-ghost btn-sm",
                onClick: s.clearFilters,
                disabled: !m,
                title: "Back to the filters this view starts with",
                children: "Reset filters",
              }),
            ],
          }),
        ],
      }),
      e.jsxs("div", {
        id: "xp-filters",
        className: "xp-filters",
        hidden: !l,
        children: [
          e.jsxs("div", {
            className: "xp-group",
            children: [
              e.jsx("span", { className: "eyebrow xp-group-label", children: "Family" }),
              e.jsx("div", {
                className: "xp-chips",
                children: C.map((u) =>
                  e.jsx(
                    ue,
                    {
                      active: isOn(s.families, u),
                      onClick: () => s.toggleFamily(u, C),
                      color: o.tokenizerFamilies[u],
                      count: w.fam.get(u) ?? 0,
                      dim: (w.fam.get(u) ?? 0) === 0,
                      children: ne[u],
                    },
                    u,
                  ),
                ),
              }),
            ],
          }),
          e.jsxs("div", {
            className: "xp-group",
            children: [
              e.jsx("span", { className: "eyebrow xp-group-label", children: "Regime" }),
              e.jsx("div", {
                className: "xp-chips",
                children: N.map((u) =>
                  e.jsx(
                    ue,
                    {
                      active: isOn(regs, u),
                      onClick: () => s.toggleRegime(u, N),
                      count: w.reg.get(u) ?? 0,
                      dim: (w.reg.get(u) ?? 0) === 0,
                      children: Fe[u] ?? u,
                    },
                    u,
                  ),
                ),
              }),
            ],
          }),
          e.jsxs("div", {
            className: "xp-group",
            children: [
              e.jsx("span", { className: "eyebrow xp-group-label", children: "Latent type" }),
              e.jsx("div", {
                className: "xp-chips",
                children: fe.map((u) =>
                  e.jsx(
                    ue,
                    {
                      active: isOn(s.latents, u),
                      onClick: () => s.toggleLatent(u, fe),
                      color: o.bottleneck[u],
                      count: w.lat.get(u) ?? 0,
                      dim: (w.lat.get(u) ?? 0) === 0,
                      children: ve[u],
                    },
                    u,
                  ),
                ),
              }),
            ],
          }),
          e.jsxs("div", {
            className: "xp-group xp-group-search",
            children: [
              e.jsx("label", { className: "eyebrow xp-group-label", htmlFor: "xp-search", children: "Search tokenizers" }),
              e.jsxs("div", {
                className: "xp-search",
                children: [
                  e.jsxs("svg", {
                    width: "14",
                    height: "14",
                    viewBox: "0 0 14 14",
                    "aria-hidden": "true",
                    children: [
                      e.jsx("circle", {
                        cx: "6",
                        cy: "6",
                        r: "4.2",
                        fill: "none",
                        stroke: "currentColor",
                        strokeWidth: "1.4",
                      }),
                      e.jsx("path", {
                        d: "m9.2 9.2 3.3 3.3",
                        stroke: "currentColor",
                        strokeWidth: "1.4",
                        strokeLinecap: "round",
                      }),
                    ],
                  }),
                  e.jsx("input", {
                    id: "xp-search",
                    type: "search",
                    value: s.search,
                    onChange: (u) => s.setSearch(u.target.value),
                    placeholder: "Name, e.g. z32, wavelet, PCA",
                    autoComplete: "off",
                    spellCheck: !1,
                  }),
                  s.search
                    ? e.jsx("button", {
                        type: "button",
                        className: "xp-search-clear",
                        onClick: () => s.setSearch(""),
                        "aria-label": "Clear search",
                        children: "×",
                      })
                    : null,
                ],
              }),
            ],
          }),
        ],
      }),
    ],
  });
}
const Me = [-1.25, 1.25],
  /* the radar draws the best tokenizer of each family by this composite */
  RADAR_BY = "single_neuron_recon";
function Ft({ filtered: t }) {
  const n = oe(),
    r = le(n),
    o = A(),
    f = j.useMemo(() => {
      const d = [];
      for (const k of ye) {
        const h = t
          .filter((y) => y.slug === k && y.composites[RADAR_BY] !== null)
          .sort((y, g) => g.composites[RADAR_BY] - y.composites[RADAR_BY])[0];
        h && d.push(h);
      }
      /* one tokenizer per family: nine families at most */
      return d.slice(0, 9);
    }, [t]),
    {
      series: p,
      missing: m,
      clipped: w,
    } = j.useMemo(() => {
      let k = 0,
        h = 0;
      return {
        series: f.map((g) => ({
          id: g.id,
          label: he(g.label, 40) + (g.oneSecond ? " †" : ""),
          color: r.tokenizerFamilies[g.slug],
          /* Compression is a bit ratio between about 0.2× and 60×, so the radar draws its log10, as on the
             Evaluation page; `shown` keeps the ratio itself for the tooltip. */
          values: H.map((v) => {
            const S = g.composites[v];
            if (S === null) return ((k += 1), Me[0]);
            const D = v === "compression" ? Math.log10(Math.max(S, 0.001)) : S;
            return (D > Me[1] && (h += 1), Math.max(Me[0], Math.min(Me[1], D)));
          }),
          shown: H.map((v) => {
            const S = g.composites[v];
            return S === null ? "—" : v === "compression" ? `${Z(S)}×` : S.toFixed(3);
          }),
        })),
        missing: k,
        clipped: h,
      };
    }, [f, r, n]),
    C = o.radarLayout,
    N = C === "overlay" ? 8 : C === "small" ? 0 : 4,
    x = e.jsx(re, {
      label: "Layout",
      value: C,
      options: [
        { id: "auto", label: "Auto", title: "Overlay up to 4 tokenizers, small multiples beyond" },
        { id: "overlay", label: "Overlay" },
        { id: "small", label: "Small multiples" },
      ],
      onChange: o.setRadarLayout,
    }),
    u = ["The compression axis shows log10 of the bit ratio."];
  return (
    w &&
      u.push(
        `${w} ${w === 1 ? "value lies" : "values lie"} beyond the outer ring; the radar draws ${w === 1 ? "it" : "them"} on the ring.`,
      ),
    m && u.push(`${m} missing ${m === 1 ? "score sits" : "scores sit"} at the center.`),
    f.some((d) => d.oneSecond) && u.push(`† Decoding: ${ONE_S_NOTE}.`),
    e.jsx($e, {
      title: `Top tokenizer per family by ${J[RADAR_BY]}`,
      caption: u.join(" "),
      controls: x,
      height: 420,
      className: "xp-frame",
      children: p.length
        ? e.jsxs("div", {
            className: "xp-radar-wrap",
            children: [
              e.jsx(dt, {
                axes: ut,
                series: p,
                floor: 0,
                ceiling: 1,
                range: Me,
                size: 440,
                smallMultiplesAbove: N,
                showLegend: !0,
                digits: 3,
                ariaLabel: `Composite radar for ${p.length} tokenizers`,
              }),
              e.jsx("ul", {
                className: "xp-radar-list",
                "aria-label": "Tokenizers on the radar",
                children: f.map((d, k) => {
                  var h;
                  return e.jsxs(
                    "li",
                    {
                      children: [
                        e.jsx("span", {
                          className: "swatch",
                          style: { background: (h = p[k]) == null ? void 0 : h.color },
                          "aria-hidden": "true",
                        }),
                        e.jsx("button", {
                          type: "button",
                          className: "xp-link",
                          onClick: () => o.openDrawer(d.id),
                          title: `${d.id}
Open details`,
                          children: d.oneSecond ? `${d.label} †` : d.label,
                        }),
                        e.jsxs("span", { className: "xs muted", children: [d.familyLabel, " · ", d.latent] }),
                      ],
                    },
                    d.id,
                  );
                }),
              }),
            ],
          })
        : e.jsx("div", {
            className: "cf-pending",
            children: e.jsx("p", {
              children: "None of the selected tokenizers has composite scores. Turn more filters on.",
            }),
          }),
    })
  );
}
/* Metric picker. The list shows names only; direction, unit and scale are on the axis title. */
function Pe({ label: t, value: i, groups: n, options: r, onChange: o }) {
  const [a, l] = j.useState(!1),
    [c, f] = j.useState(""),
    [p, m] = j.useState(0),
    w = j.useId(),
    C = j.useRef(null),
    N = j.useRef(null),
    $ = j.useRef(null),
    x = j.useRef(null),
    u = r.get(i) ?? null,
    d = j.useMemo(() => {
      const g = (v) =>
          v
            .toLowerCase()
            .replace(/[-_/·(),|=]+/g, " ")
            .replace(/\s+/g, " ")
            .trim(),
        b = g(c).split(" ").filter(Boolean),
        L = (v) => b.every((S) => v.includes(S)),
        I = n
          .map((v) => ({
            ...v,
            options: b.length
              ? v.options.filter((S) => L(`${g(S.label)} ${g(S.id)} ${g(v.label)}`))
              : v.options,
          }))
          .filter((v) => v.options.length),
        T = I.flatMap((v) => v.options);
      return { groups: I, flat: T };
    }, [n, c]);
  (j.useEffect(() => {
    if (!a) return;
    f("");
    const g = Math.max(
      0,
      n.flatMap((I) => I.options).findIndex((I) => I.id === i),
    );
    m(g);
    const b = window.setTimeout(() => {
        var I;
        return (I = $.current) == null ? void 0 : I.focus();
      }, 0),
      L = (I) => {
        C.current && !C.current.contains(I.target) && l(!1);
      };
    return (
      document.addEventListener("mousedown", L),
      () => {
        (window.clearTimeout(b), document.removeEventListener("mousedown", L));
      }
    );
  }, [a, n, i]),
    j.useEffect(() => {
      m(0);
    }, [c]),
    j.useEffect(() => {
      var b;
      if (!a) return;
      const g = (b = x.current) == null ? void 0 : b.querySelector(`[data-index="${p}"]`);
      g == null || g.scrollIntoView({ block: "nearest" });
    }, [p, a]));
  const k = (g) => {
      var b;
      (o(g.id), l(!1), (b = N.current) == null || b.focus());
    },
    h = (g) => {
      var b;
      if (g.key === "Escape") {
        (g.preventDefault(), l(!1), (b = N.current) == null || b.focus());
        return;
      }
      if (g.key === "ArrowDown") {
        (g.preventDefault(), m((L) => Math.min(d.flat.length - 1, L + 1)));
        return;
      }
      if (g.key === "ArrowUp") {
        (g.preventDefault(), m((L) => Math.max(0, L - 1)));
        return;
      }
      if (g.key === "Home") {
        (g.preventDefault(), m(0));
        return;
      }
      if (g.key === "End") {
        (g.preventDefault(), m(d.flat.length - 1));
        return;
      }
      if (g.key === "Enter") {
        g.preventDefault();
        const L = d.flat[p];
        L && k(L);
      }
    };
  let y = -1;
  return e.jsxs("div", {
    className: "xp-picker",
    ref: C,
    onKeyDown: a ? h : void 0,
    children: [
      e.jsx("span", { className: "xp-picker-label", id: `${w}-label`, children: t }),
      e.jsxs("button", {
        ref: N,
        type: "button",
        className: "xp-picker-btn",
        "aria-haspopup": "listbox",
        "aria-expanded": a,
        "aria-labelledby": `${w}-label ${w}-value`,
        onClick: () => l((g) => !g),
        children: [
          e.jsx("span", {
            id: `${w}-value`,
            className: "xp-picker-value",
            children: u ? u.label : "Choose a metric",
          }),
          e.jsx("svg", {
            width: "10",
            height: "10",
            viewBox: "0 0 10 10",
            "aria-hidden": "true",
            children: e.jsx("path", {
              d: "M2 3.5 5 6.5 8 3.5",
              fill: "none",
              stroke: "currentColor",
              strokeWidth: "1.4",
            }),
          }),
        ],
      }),
      a
        ? e.jsxs("div", {
            className: "xp-picker-pop",
            children: [
              e.jsx("input", {
                ref: $,
                type: "search",
                className: "xp-picker-search",
                placeholder: "Search metrics",
                value: c,
                autoFocus: !0,
                onChange: (g) => f(g.target.value),
                role: "combobox",
                "aria-expanded": "true",
                "aria-controls": `${w}-list`,
                "aria-activedescendant": d.flat[p] ? `${w}-opt-${p}` : void 0,
                "aria-autocomplete": "list",
                autoComplete: "off",
              }),
              e.jsxs("ul", {
                ref: x,
                id: `${w}-list`,
                role: "listbox",
                className: "xp-picker-list",
                "aria-labelledby": `${w}-label`,
                children: [
                  d.groups.length === 0
                    ? e.jsxs("li", {
                        className: "xp-picker-empty muted small",
                        children: ['No metric matches "', c, '".'],
                      })
                    : null,
                  d.groups.map((g) =>
                    e.jsxs(
                      "li",
                      {
                        role: "group",
                        "aria-labelledby": `${w}-g-${g.block}`,
                        children: [
                          e.jsx("div", {
                            className: "xp-picker-group",
                            id: `${w}-g-${g.block}`,
                            children: g.label,
                          }),
                          e.jsx("ul", {
                            role: "none",
                            children: g.options.map((b) => {
                              y += 1;
                              const L = y;
                              return e.jsx(
                                "li",
                                {
                                  id: `${w}-opt-${L}`,
                                  "data-index": L,
                                  role: "option",
                                  "aria-selected": b.id === i,
                                  className: `xp-picker-opt ${L === p ? "is-active" : ""}`,
                                  onMouseEnter: () => m(L),
                                  onMouseDown: (T) => T.preventDefault(),
                                  onClick: () => k(b),
                                  title: b.definition ?? void 0,
                                  children: e.jsx("span", { className: "xp-picker-opt-text", children: b.label }),
                                },
                                b.id,
                              );
                            }),
                          }),
                        ],
                      },
                      g.block,
                    ),
                  ),
                ],
              }),
            ],
          })
        : null,
    ],
  });
}
/* Every axis is linear. */
const zt = { fwd: (t) => t, label: (t) => Ue(t) };
function nt(t, i, n) {
  const r = `<div class="xp-tip-title">${G(t.label)}</div><div class="xp-tip-run">${G(t.id)}</div><div class="xp-tip-meta">${G(t.familyLabel)} · ${G(t.regimeLabel)} · ${G(t.latent)}</div>`,
    o = i.length
      ? `<table class="xp-tip-table">${i.map(([s, a]) => `<tr><td>${G(s)}</td><td class="num">${G(a)}</td></tr>`).join("")}</table>`
      : "";
  return `<div class="xp-tip">${r}${o}${n ? `<div class="xp-tip-foot">${n}</div>` : ""}</div>`;
}
const Oe = 5;
function Tt({ filtered: t }) {
  const { groups: i, options: n } = se(),
    r = oe(),
    o = le(r),
    s = A(),
    a = n.get(s.rankMetric) ?? null,
    c = j.useRef(null),
    f = Mt(c),
    p = f > 0 && f < 560,
    m = j.useMemo(() => {
      if (!a) return [];
      const v = ge(a, s.norm),
        S = t
          .map((P) => ({ run: P, cell: ie(P, a, s.norm) }))
          .filter((P) => P.cell.value !== null)
          .map((P) => ({ run: P.run, value: P.cell.value, cell: P.cell, rank: 0 }));
      return (
        S.sort((P, Y) => (v === "higher" ? Y.value - P.value : P.value - Y.value)),
        S.forEach((P, Y) => {
          P.rank = Y + 1;
        }),
        S
      );
    }, [t, a, s.norm]),
    w = !!a && s.norm && a.hasNorm,
    C = p ? 22 : 24,
    N = 44,
    $ = w ? 30 : 16,
    x = Math.max(240, m.length * C + N + $),
    u = p ? 118 : f >= 900 ? 312 : 210,
    d = j.useMemo(() => {
      if (!a || !m.length) return null;
      const v = Ze(),
        P = zt,
        W = new Map(m.map((M) => [M.run.id, M])),
        R = (x - N - $) / m.length,
        V = Math.max(5, Math.min(14, Math.floor(R - 2))),
        F = m.map((M) => {
          const z = Ke(M.run, s.colorBy, o),
            _ = M.rank <= Oe;
          return {
            value: P.fwd(M.value),
            runId: M.run.id,
            itemStyle: {
              color: z,
              opacity: 0.95,
              borderRadius: M.value >= 0 ? [0, 3, 3, 0] : [3, 0, 0, 3],
              borderWidth: 0,
            },
            label: _
              ? {
                  show: !0,
                  position: M.value >= 0 ? "right" : "left",
                  distance: 6,
                  formatter: Z(M.value) + (dag1s(M.run, a) ? " †" : ""),
                }
              : { show: !1 },
          };
        }),
        B = m.map((M, E) => {
          var O, D;
          const z = (O = M.cell.cell) == null ? void 0 : O.std,
            _ = ((D = M.cell.cell) == null ? void 0 : D.n) ?? 0;
          return M.cell.normalized || z === null || z === void 0 || _ < 2
            ? [E, NaN, NaN]
            : [E, P.fwd(M.value - z), P.fwd(M.value + z)];
        }),
        q = B.some((M) => Number.isFinite(M[1])),
        ce = (M, E) => {
          const z = E.value(0),
            _ = E.value(1),
            O = E.value(2);
          if (!Number.isFinite(_) || !Number.isFinite(O)) return null;
          const D = E.coord([_, z]),
            U = E.coord([O, z]),
            we = { stroke: v.ink2, lineWidth: 1.2, fill: "none" },
            de = Math.min(5, V / 2);
          return {
            type: "group",
            children: [
              { type: "line", shape: { x1: D[0], y1: D[1], x2: U[0], y2: U[1] }, style: we },
              { type: "line", shape: { x1: D[0], y1: D[1] - de, x2: D[0], y2: D[1] + de }, style: we },
              { type: "line", shape: { x1: U[0], y1: U[1] - de, x2: U[0], y2: U[1] + de }, style: we },
            ],
          };
        },
        K = [];
      return (
        w &&
          (K.push({
            xAxis: P.fwd(0),
            lineStyle: { color: v.ink2, type: "dashed", width: 1.25 },
            label: {
              formatter: "Poisson floor",
              position: "end",
              distance: 6,
              color: v.ink2,
            },
          }),
          K.push({
            xAxis: P.fwd(1),
            lineStyle: { color: v.inkMuted, type: "solid", width: 1 },
            label: {
              formatter: "ceiling",
              position: "end",
              distance: 6,
              color: v.inkMuted,
            },
          })),
        {
          animationDuration: 300,
          grid: { left: u + 12, right: 56, top: N, bottom: $ },
          xAxis: {
            type: "value",
            position: "top",
            name: ae(a, s.norm),
            nameLocation: "middle",
            nameGap: 28,
            scale: !0,
            axisLabel: { formatter: (M) => P.label(M), hideOverlap: !0 },
          },
          yAxis: {
            type: "category",
            inverse: !0,
            data: m.map((M) => M.run.label),
            axisLine: { show: !1 },
            axisTick: { show: !1 },
            axisLabel: {
              color: v.ink2,
              width: u,
              overflow: "truncate",
              formatter: (M) => he(M, p ? 18 : f >= 900 ? 48 : 36),
              interval: 0,
            },
            triggerEvent: !0,
          },
          tooltip: {
            trigger: "item",
            confine: !0,
            formatter: (M) => {
              const E = M;
              let z;
              if (E.seriesType === "custom" && typeof E.dataIndex == "number") z = m[E.dataIndex];
              else {
                const D = E.data;
                z = D != null && D.runId ? W.get(D.runId) : void 0;
              }
              if (!z) return "";
              const _ = z.cell.cell,
                O = [["Rank", `${z.rank} of ${m.length}`]];
              return (
                z.cell.normalized
                  ? (O.push(["Poisson-normalized", Z(z.value)]),
                    O.push([
                      "Raw mean ± std (n)",
                      ee(_ == null ? void 0 : _.mean, _ == null ? void 0 : _.std, _ == null ? void 0 : _.n),
                    ]))
                  : (O.push([
                      a.shortLabel,
                      ee(z.value, _ == null ? void 0 : _.std, _ == null ? void 0 : _.n),
                    ]),
                    (_ == null ? void 0 : _.norm) !== null &&
                      (_ == null ? void 0 : _.norm) !== void 0 &&
                      O.push(["Poisson-normalized", Z(_.norm)])),
                _ && _.n !== null && _.n < 2 && O.push(["Note", "single session, no spread"]),
                dag1s(z.run, a) && O.push(["†", ONE_S_NOTE]),
                nt(z.run, O, "Click for details")
              );
            },
          },
          series: [
            {
              type: "bar",
              name: a.shortLabel,
              data: F,
              barWidth: V,
              cursor: "pointer",
              emphasis: { focus: "none", itemStyle: { opacity: 1 } },
              markLine: K.length ? { symbol: "none", silent: !0, animation: !1, data: K } : void 0,
              z: 2,
            },
            ...(q
              ? [
                  {
                    type: "custom",
                    name: "± std",
                    renderItem: ce,
                    data: B,
                    encode: { x: [1, 2], y: 0 },
                    silent: !1,
                    z: 3,
                    tooltip: { show: !0 },
                  },
                ]
              : []),
          ],
        }
      );
    }, [m, a, s.colorBy, s.norm, w, o, x, u, p]);
  if (!a) return null;
  const h = ge(a, s.norm),
    y = t.length - m.length,
    b = ye.filter((v) => m.some((S) => S.run.slug === v)),
    L =
      s.colorBy === "latent"
        ? fe.map((v) => ({ color: o.bottleneck[v], label: ve[v] }))
        : b.map((v) => ({ color: o.tokenizerFamilies[v], label: ne[v] })),
    I = e.jsxs(e.Fragment, {
      children: [
        e.jsx(Pe, {
          label: "Metric",
          value: s.rankMetric,
          groups: i,
          options: n,
          onChange: s.setRankMetric,
        }),
        e.jsx(re, {
          label: "Values",
          value: s.norm ? "norm" : "raw",
          options: [
            { id: "raw", label: "Raw" },
            { id: "norm", label: "Poisson-normalized" },
          ],
          onChange: (v) => s.setNorm(v === "norm"),
        }),
        e.jsx(re, {
          label: "Color",
          value: s.colorBy,
          options: [
            { id: "family", label: "Family" },
            { id: "latent", label: "Latent type" },
          ],
          onChange: s.setColorBy,
        }),
      ],
    }),
    T = [`Tokenizers sorted best first (${be(h)}).`];
  return (
    s.norm &&
      !a.hasNorm &&
      T.push(
        a.isComposite
          ? "Composite scores stay as they are."
          : `${a.shortLabel} has no Poisson comparison: the chart shows raw values.`,
      ),
    w
      ? T.push("Dashed line: Poisson floor. Solid line: ceiling.")
      : a.isComposite || T.push("Whiskers: ± 1 cross-session std, hidden when n < 2."),
    y && T.push(`${y} of the selected tokenizers ${y === 1 ? "has" : "have"} no value for this metric.`),
    e.jsx($e, {
      caption: e.jsxs("div", {
        className: "xp-note-row",
        children: [e.jsx(Ge, { items: L }), e.jsx("span", { children: T.join(" ") })],
      }),
      controls: I,
      height: Math.min(x, 600),
      className: "xp-frame",
      children: e.jsx("div", {
        ref: c,
        children: d
          ? e.jsx(We, {
              option: d,
              height: x,
              ariaLabel: `Ranking of ${m.length} tokenizers by ${a.label}`,
              onEvents: {
                click: (v) => {
                  var P;
                  const S = v;
                  if (S.componentType === "yAxis") {
                    const Y =
                      m.find((W) => W.run.label === String(S.value)) ??
                      m[typeof S.dataIndex == "number" ? S.dataIndex : -1];
                    Y && A.getState().openDrawer(Y.run.id);
                    return;
                  }
                  (P = S.data) != null && P.runId
                    ? A.getState().openDrawer(S.data.runId)
                    : typeof S.dataIndex == "number" &&
                      m[S.dataIndex] &&
                      A.getState().openDrawer(m[S.dataIndex].run.id);
                },
              },
            })
          : e.jsx("div", {
              className: "cf-pending",
              children: e.jsx("p", { children: "None of the selected tokenizers has a value for this metric." }),
            }),
      }),
    })
  );
}
function Ot() {
  const { runs: t, options: i } = se(),
    n = oe(),
    r = le(n),
    o = A((h) => h.drawerRun),
    s = A((h) => h.openDrawer),
    c = j.useMemo(() => (o ? (t.find((h) => h.id === o) ?? null) : null), [o, t]),
    f = j.useRef(null),
    p = j.useRef(null);
  j.useEffect(() => {
    if (!c) return;
    p.current = document.activeElement;
    const h = window.setTimeout(() => {
        var b;
        return (b = f.current) == null ? void 0 : b.focus();
      }, 0),
      y = (b) => {
        b.key === "Escape" && s(null);
      };
    document.addEventListener("keydown", y);
    const g = document.body.style.overflow;
    return (
      (document.body.style.overflow = "hidden"),
      () => {
        var b, L;
        (window.clearTimeout(h),
          document.removeEventListener("keydown", y),
          (document.body.style.overflow = g),
          (L = (b = p.current) == null ? void 0 : b.focus) == null || L.call(b));
      }
    );
  }, [c, s]);
  const N = j.useMemo(() => {
      if (!c) return [];
      const h = [];
      for (const y of He) {
        if (y === "composite") continue;
        const g = Object.entries(c.metrics)
          .filter(([b]) => b.startsWith(`${y}/`))
          .map(([b, L]) => ({
            opt: i.get(b) ?? null,
            id: b,
            mean: L.mean,
            std: L.std,
            n: L.n,
            norm: L.norm,
          }));
        g.length &&
          (g.sort((b, L) => {
            var I, T;
            return (((I = b.opt) == null ? void 0 : I.label) ?? b.id).localeCompare(
              ((T = L.opt) == null ? void 0 : T.label) ?? L.id,
              "en",
              { numeric: !0 },
            );
          }),
          h.push({ block: y, label: me[y] ?? y, rows: g }));
      }
      return h;
    }, [c, i]);
  if (!c) return null;
  const x = c,
    k = e.jsxs("div", {
      className: "xp-drawer-root",
      children: [
        e.jsx("div", { className: "xp-scrim", onClick: () => s(null), "aria-hidden": "true" }),
        e.jsxs("aside", {
          className: "xp-drawer",
          role: "dialog",
          "aria-modal": "true",
          "aria-labelledby": "xp-drawer-title",
          children: [
            e.jsxs("header", {
              className: "xp-drawer-head",
              children: [
                e.jsxs("div", {
                  className: "xp-drawer-head-text",
                  children: [
                    e.jsx("h3", { id: "xp-drawer-title", children: x.label }),
                    e.jsx("p", { className: "xp-drawer-run mono xs", children: x.id }),
                    e.jsxs("p", {
                      className: "xp-drawer-meta",
                      children: [
                        e.jsx("span", {
                          className: "swatch",
                          style: { background: r.tokenizerFamilies[x.slug] },
                          "aria-hidden": "true",
                        }),
                        e.jsx("a", { href: X("tokenizers", x.slug), children: x.familyLabel }),
                        " · ",
                        x.regimeLabel,
                        " · ",
                        x.latent,
                        " latent",
                      ],
                    }),
                  ],
                }),
                e.jsx("button", {
                  ref: f,
                  type: "button",
                  className: "btn btn-ghost btn-sm xp-drawer-close",
                  onClick: () => s(null),
                  "aria-label": "Close details",
                  children: "×",
                }),
              ],
            }),
            e.jsxs("div", {
              className: "xp-drawer-body",
              children: [
                e.jsx(XpDownload, { run: x }),
                e.jsxs("section", {
                  children: [
                    e.jsx("h4", { children: "Composite scores" }),
                    e.jsxs("table", {
                      className: "xp-dtable",
                      children: [
                        e.jsx("thead", {
                          children: e.jsxs("tr", {
                            children: [
                              e.jsx("th", { scope: "col", children: "Composite" }),
                              e.jsx("th", { scope: "col", className: "num", children: "Value" }),
                            ],
                          }),
                        }),
                        e.jsx("tbody", {
                          children: H.map((h) =>
                            e.jsxs(
                              "tr",
                              {
                                children: [
                                  e.jsx("th", {
                                    scope: "row",
                                    children: e.jsx("a", { href: X("metrics", h), children: J[h] }),
                                  }),
                                  x.oneSecond && h === "downstream_decoding" && x.composites[h] !== null
                                    ? e.jsx("td", { className: "num", title: ONE_S_NOTE, children: `${Z(x.composites[h])} †` })
                                    : e.jsx("td", { className: "num", children: Z(x.composites[h]) }),
                                ],
                              },
                              h,
                            ),
                          ),
                        }),
                      ],
                    }),
                  ],
                }),
                N.length
                  ? e.jsxs("details", {
                      className: "xp-drawer-more",
                      children: [
                        e.jsx("summary", { children: "All metrics" }),
                        N.map((h) =>
                  e.jsxs(
                    "section",
                    {
                      children: [
                        e.jsx("h4", { children: h.label }),
                        e.jsxs("table", {
                          className: "xp-dtable",
                          children: [
                            e.jsx("thead", {
                              children: e.jsxs("tr", {
                                children: [
                                  e.jsx("th", { scope: "col", children: "Metric" }),
                                  e.jsx("th", { scope: "col", className: "num", children: "Mean" }),
                                  e.jsx("th", { scope: "col", className: "num", children: "Std" }),
                                  e.jsx("th", { scope: "col", className: "num", children: "n" }),
                                  e.jsx("th", {
                                    scope: "col",
                                    className: "num",
                                    title: "Poisson-normalized",
                                    children: "Norm",
                                  }),
                                ],
                              }),
                            }),
                            e.jsx("tbody", {
                              children: h.rows.map((y) => {
                                var g, b;
                                return e.jsxs(
                                  "tr",
                                  {
                                    children: [
                                      e.jsxs("th", {
                                        scope: "row",
                                        title: y.id,
                                        children: [
                                          (g = y.opt) != null && g.metricId
                                            ? e.jsx("a", {
                                                href: X("metrics", y.opt.metricId),
                                                children: y.opt.label,
                                              })
                                            : (((b = y.opt) == null ? void 0 : b.label) ?? y.id),
                                          y.opt
                                            ? e.jsxs("span", {
                                                className: "muted xs",
                                                children: [" ", xe(y.opt.direction)],
                                              })
                                            : null,
                                        ],
                                      }),
                                      e.jsx("td", { className: "num", children: Z(y.mean) }),
                                      e.jsx("td", {
                                        className: "num",
                                        children: y.n !== null && y.n < 2 ? "—" : Z(y.std),
                                      }),
                                      e.jsx("td", { className: "num", children: y.n === null ? "—" : y.n }),
                                      e.jsx("td", { className: "num", children: Z(y.norm) }),
                                    ],
                                  },
                                  y.id,
                                );
                              }),
                            }),
                          ],
                        }),
                      ],
                    },
                    h.block,
                  ),
                ),
                      ],
                    })
                  : null,
              ],
            }),
          ],
        }),
      ],
    });
  return lt.createPortal(k, document.body);
}
function De(t) {
  return t.reduce((i, n) => i + n, 0) / t.length;
}
function ze(t, i) {
  const n = t.length;
  if (n < 3) return null;
  const r = De(t),
    o = De(i);
  let s = 0,
    a = 0,
    l = 0;
  for (let c = 0; c < n; c++) {
    const f = t[c] - r,
      p = i[c] - o;
    ((s += f * p), (a += f * f), (l += p * p));
  }
  return a === 0 || l === 0 ? null : s / Math.sqrt(a * l);
}
function Xe(t) {
  const i = t.map((o, s) => [o, s]).sort((o, s) => o[0] - s[0]),
    n = new Array(t.length);
  let r = 0;
  for (; r < i.length;) {
    let o = r;
    for (; o + 1 < i.length && i[o + 1][0] === i[r][0];) o++;
    const s = (r + o) / 2 + 1;
    for (let a = r; a <= o; a++) n[i[a][1]] = s;
    r = o + 1;
  }
  return n;
}
function Dt(t, i) {
  return t.length < 3 ? null : ze(Xe(t), Xe(i));
}
function Le(t) {
  const i = [
    76.18009172947146, -86.50532032941678, 24.01409824083091, -1.231739572450155, 0.001208650973866179,
    -5395239384953e-18,
  ];
  let n = t,
    r = t,
    o = n + 5.5;
  o -= (n + 0.5) * Math.log(o);
  let s = 1.000000000190015;
  for (const a of i) ((r += 1), (s += a / r));
  return -o + Math.log((2.5066282746310007 * s) / n);
}
function Ve(t, i, n) {
  const a = t + i,
    l = t + 1,
    c = t - 1;
  let f = 1,
    p = 1 - (a * n) / l;
  (Math.abs(p) < 1e-300 && (p = 1e-300), (p = 1 / p));
  let m = p;
  for (let w = 1; w <= 200; w++) {
    const C = 2 * w;
    let N = (w * (i - w) * n) / ((c + C) * (t + C));
    ((p = 1 + N * p),
      Math.abs(p) < 1e-300 && (p = 1e-300),
      (f = 1 + N / f),
      Math.abs(f) < 1e-300 && (f = 1e-300),
      (p = 1 / p),
      (m *= p * f),
      (N = (-(t + w) * (a + w) * n) / ((t + C) * (l + C))),
      (p = 1 + N * p),
      Math.abs(p) < 1e-300 && (p = 1e-300),
      (f = 1 + N / f),
      Math.abs(f) < 1e-300 && (f = 1e-300),
      (p = 1 / p));
    const $ = p * f;
    if (((m *= $), Math.abs($ - 1) < 3e-14)) break;
  }
  return m;
}
function Xt(t, i, n) {
  if (n <= 0) return 0;
  if (n >= 1) return 1;
  const r = Math.exp(Le(t + i) - Le(t) - Le(i) + t * Math.log(n) + i * Math.log(1 - n));
  return n < (t + 1) / (t + i + 2) ? (r * Ve(t, i, n)) / t : 1 - (r * Ve(i, t, 1 - n)) / i;
}
function Vt(t, i) {
  if (i < 4 || !Number.isFinite(t)) return null;
  const n = i - 2,
    r = Math.min(t * t, 1 - 1e-12),
    o = (r * n) / (1 - r);
  return Xt(n / 2, 0.5, n / (n + o));
}
function Bt(t) {
  let i = t >>> 0;
  return () => {
    i = (i + 1831565813) >>> 0;
    let n = i;
    return (
      (n = Math.imul(n ^ (n >>> 15), n | 1)),
      (n ^= n + Math.imul(n ^ (n >>> 7), n | 61)),
      ((n ^ (n >>> 14)) >>> 0) / 4294967296
    );
  };
}
function Yt(t, i, n = 1e3, r = 42) {
  const o = t.length;
  if (o < 5) return null;
  const s = Bt(r),
    a = [],
    l = new Array(o),
    c = new Array(o);
  for (let p = 0; p < n; p++) {
    for (let w = 0; w < o; w++) {
      const C = Math.floor(s() * o);
      ((l[w] = t[C]), (c[w] = i[C]));
    }
    const m = ze(l, c);
    m !== null && a.push(m);
  }
  if (a.length < 20) return null;
  a.sort((p, m) => p - m);
  const f = (p) => a[Math.min(a.length - 1, Math.max(0, Math.floor(p * (a.length - 1))))];
  return [f(0.025), f(0.975)];
}
function Zt(t, i) {
  const n = t.length,
    r = ze(t, i);
  return { n, pearson: r, pValue: r === null ? null : Vt(r, n), spearman: Dt(t, i), ci: Yt(t, i) };
}
function Wt(t) {
  return t === null
    ? "—"
    : t < 1e-4
      ? "p < 1e-4"
      : t < 0.001
        ? `p = ${t.toExponential(1)}`
        : `p = ${t.toFixed(3)}`;
}
function Be(t, i) {
  return !i || t.hasNorm
    ? null
    : t.isComposite
      ? `${t.shortLabel} is a composite score and stays as it is.`
      : `${t.shortLabel} has no Poisson comparison: the chart shows raw values.`;
}
function Ut({ filtered: t }) {
  const { groups: i, options: n } = se(),
    r = oe(),
    o = le(r),
    s = A(),
    a = n.get(s.x) ?? null,
    l = n.get(s.y) ?? null,
    box = j.useRef(null),
    bw = Mt(box),
    /* the plot is a rectangle of about 4:3 at every width */
    ph = Math.round(Math.max(340, Math.min(640, (bw || 860) * 0.72))),
    f = j.useMemo(() => {
      if (!a || !l) return [];
      const d = [];
      for (const k of t) {
        const h = ie(k, a, s.norm),
          y = ie(k, l, s.norm);
        h.value === null ||
          y.value === null ||
          d.push({ run: k, x: h.value, y: y.value, xCell: h, yCell: y });
      }
      return d;
    }, [t, a, l, s.norm]),
    p = j.useMemo(
      () =>
        Zt(
          f.map((d) => d.x),
          f.map((d) => d.y),
        ),
      [f],
    ),
    m = j.useMemo(() => {
      if (!a || !l) return null;
      const d = Ze(),
        k = zt,
        h = zt,
        g = s.colorBy === "latent" ? fe : ye,
        b = new Map();
      for (const R of f) {
        const V = kt(R.run, s.colorBy);
        b.set(V, [...(b.get(V) ?? []), R]);
      }
      const L = g.filter((R) => b.has(R)),
        I = new Map(f.map((R) => [R.run.id, R]));
      const Y = L.map((R) => {
          const V = b.get(R),
            F = Ke(V[0].run, s.colorBy, o);
          return {
            type: "scatter",
            name: Nt(R, s.colorBy),
            color: F,
            cursor: "pointer",
            emphasis: { focus: "none", scale: 1.35 },
            data: V.map((B) => ({
              value: [k.fwd(B.x), h.fwd(B.y)],
              name: B.run.label,
              runId: B.run.id,
              symbol: B.run.latent === "discrete" ? "diamond" : "circle",
              symbolSize: B.run.latent === "discrete" ? 12 : 11,
              itemStyle: {
                color: F,
                opacity: 0.95,
                borderColor: d.surface,
                borderWidth: 1.5,
              },
            })),
          };
        }),
        W = (R, V, F) => ({
          type: "value",
          name: V,
          nameLocation: "middle",
          nameGap: F ? 52 : 34,
          scale: !0,
          axisLabel: { formatter: (B) => R.label(B), hideOverlap: !0 },
        });
      return {
        animationDuration: 300,
        /* the legend is drawn in HTML above the plot, where it wraps at any width */
        legend: { show: !1 },
        grid: { left: 72, right: 28, top: 16, bottom: 58 },
        xAxis: W(k, ae(a, s.norm), !1),
        yAxis: W(h, ae(l, s.norm), !0),
        tooltip: {
          trigger: "item",
          confine: !0,
          formatter: (R) => {
            var q, ce, K, M, E, z, _, O, D, U;
            const V = R.data,
              F = V != null && V.runId ? I.get(V.runId) : void 0;
            if (!F) return "";
            const B = [
              [
                ae(a, s.norm),
                F.xCell.normalized
                  ? `${Z(F.x)} (norm.) · raw ${ee((q = F.xCell.cell) == null ? void 0 : q.mean, (ce = F.xCell.cell) == null ? void 0 : ce.std, (K = F.xCell.cell) == null ? void 0 : K.n)}`
                  : ee(
                      F.x,
                      (M = F.xCell.cell) == null ? void 0 : M.std,
                      (E = F.xCell.cell) == null ? void 0 : E.n,
                    ),
              ],
              [
                ae(l, s.norm),
                F.yCell.normalized
                  ? `${Z(F.y)} (norm.) · raw ${ee((z = F.yCell.cell) == null ? void 0 : z.mean, (_ = F.yCell.cell) == null ? void 0 : _.std, (O = F.yCell.cell) == null ? void 0 : O.n)}`
                  : ee(
                      F.y,
                      (D = F.yCell.cell) == null ? void 0 : D.std,
                      (U = F.yCell.cell) == null ? void 0 : U.n,
                    ),
              ],
            ];
            (dag1s(F.run, a) || dag1s(F.run, l)) && B.push(["†", ONE_S_NOTE]);
            return nt(F.run, B, "Click for details");
          },
        },
        series: Y,
      };
    }, [f, a, l, s.colorBy, s.norm, o]);
  if (!a || !l) return null;
  const C = [Be(a, s.norm), Be(l, s.norm)].filter((d) => !!d),
    N = t.length - f.length,
    /* legend: one line for what the color says, one for what the shape says (one line when both say latent type) */
    $ =
      s.colorBy === "latent"
        ? [
            fe.map((d) => ({
              color: o.bottleneck[d],
              label: `${ve[d]} latent`,
              shape: d === "discrete" ? "diamond" : "circle",
            })),
          ]
        : [
            ye
              .filter((d) => f.some((k) => k.run.slug === d))
              .map((d) => ({ color: o.tokenizerFamilies[d], label: ne[d], shape: "circle" })),
            [
              { shape: "circle", label: "continuous latent" },
              { shape: "diamond", label: "discrete latent" },
            ],
          ],
    x = e.jsxs(e.Fragment, {
      children: [
        e.jsx(Pe, { label: "X axis", value: s.x, groups: i, options: n, onChange: s.setX }),
        e.jsx("button", {
          type: "button",
          className: "btn btn-ghost btn-sm xp-swap",
          onClick: s.swapXY,
          title: "Swap the axes",
          "aria-label": "Swap X and Y",
          children: "⇄",
        }),
        e.jsx(Pe, { label: "Y axis", value: s.y, groups: i, options: n, onChange: s.setY }),
        e.jsx(re, {
          label: "Values",
          value: s.norm ? "norm" : "raw",
          options: [
            { id: "raw", label: "Raw" },
            {
              id: "norm",
              label: "Poisson-normalized",
              title:
                "0 = rate-matched Poisson surrogate, 1 = perfect; only for metrics with a Poisson comparison",
            },
          ],
          onChange: (d) => s.setNorm(d === "norm"),
        }),
        e.jsx(re, {
          label: "Color",
          value: s.colorBy,
          options: [
            { id: "family", label: "Family" },
            { id: "latent", label: "Latent type" },
          ],
          onChange: s.setColorBy,
        }),
      ],
    }),
    u = e.jsxs("div", {
      className: "xp-readout",
      "aria-live": "polite",
      children: [
        e.jsxs("span", {
          children: [
            e.jsxs("strong", { className: "num", children: ["n = ", p.n] }),
            N > 0
              ? e.jsxs("span", {
                  className: "muted",
                  children: [" (", N, " of the selected ", N === 1 ? "tokenizers lacks" : "tokenizers lack", " a value)"],
                })
              : null,
          ],
        }),
        e.jsxs("span", {
          children: [
            "Pearson r = ",
            e.jsx("strong", { className: "num", children: p.pearson === null ? "—" : p.pearson.toFixed(3) }),
            p.ci
              ? e.jsxs("span", {
                  className: "muted num",
                  children: [" [", p.ci[0].toFixed(2), ", ", p.ci[1].toFixed(2), "]"],
                })
              : null,
            ", ",
            e.jsx("span", { className: "num", children: Wt(p.pValue) }),
          ],
        }),
        e.jsxs("span", {
          children: [
            "Spearman ρ = ",
            e.jsx("strong", {
              className: "num",
              children: p.spearman === null ? "—" : p.spearman.toFixed(3),
            }),
          ],
        }),
      ],
    });
  return e.jsx($e, {
    caption: e.jsxs(e.Fragment, {
      children: [u, e.jsx("span", { children: ["Each point is one tokenizer.", ...C].join(" ") })],
    }),
    controls: x,
    height: ph,
    className: "xp-frame",
    children: e.jsxs("div", {
      ref: box,
      className: "xp-plot",
      children: [
        $.map((d, k) => e.jsx(Ge, { items: d }, k)),
        m
          ? f.length
            ? e.jsx(We, {
                option: m,
                height: ph,
                ariaLabel: `Scatter of ${l.label} against ${a.label} for ${f.length} tokenizers`,
                onEvents: {
                  click: (d) => {
                    const k = d.data;
                    k != null && k.runId && A.getState().openDrawer(k.runId);
                  },
                },
              })
            : e.jsx("div", {
                className: "cf-pending",
                children: e.jsx("p", {
                  children:
                    "None of the selected tokenizers has values for both metrics. Turn more filters on or choose other metrics.",
                }),
              })
          : null,
      ],
    }),
  });
}
function Qt({ data: t }) {
  const i = A((m) => m.view),
    n = A((m) => m.families),
    r = A(regimesOf),
    o = A((m) => m.latents),
    s = A((m) => m.search),
    a = A((m) => m.x),
    l = A((m) => m.y),
    c = A((m) => m.rankMetric);
  j.useEffect(() => {
    const m = A.getState();
    (t.options.has(a) || m.setX(Qe), t.options.has(l) || m.setY(et), t.options.has(c) || m.setRankMetric(tt));
  }, [t, a, l, c]);
  const p = j.useMemo(
    () => jt(t.runs, { families: n, regimes: r, latents: o, search: s }),
    [t.runs, n, r, o, s],
  );
  return e.jsxs(qe.Provider, {
    value: t,
    children: [
      e.jsx(Rt, { filtered: p }),
      Q.map((m) =>
        e.jsx(
          "div",
          {
            id: `xp-panel-${m.id}`,
            role: "tabpanel",
            "aria-labelledby": `xp-tab-${m.id}`,
            hidden: i !== m.id,
            className: "xp-panel",
            children:
              i === m.id
                ? p.length === 0
                  ? e.jsx(Ye, {
                      kind: "note",
                      title: "No tokenizers match",
                      children: e.jsx("p", {
                        children:
                          "The filters leave no tokenizer. Turn a family, regime or latent type back on, or clear the search.",
                      }),
                    })
                  : m.id === "scatter"
                    ? e.jsx(Ut, { filtered: p })
                    : m.id === "ranking"
                      ? e.jsx(Tt, { filtered: p })
                      : e.jsx(Ft, { filtered: p })
                : null,
          },
          m.id,
        ),
      ),
      e.jsx(Ot, {}),
      e.jsxs("p", {
        className: "xp-next",
        children: [
          "All scores are session means. See ",
          e.jsx("a", { href: X("evaluation"), children: "Evaluation" }),
          " for metric definitions",
          t.models != null && t.models.repo
            ? e.jsxs(j.Fragment, {
                children: [
                  " and ",
                  e.jsxs("a", {
                    href: t.models.repo,
                    target: "_blank",
                    rel: "noopener noreferrer",
                    children: "Hugging Face",
                  }),
                  " for checkpoints",
                ],
              })
            : null,
          ".",
        ],
      }),
    ],
  });
}
function on() {
  ct("Explorer");
  const { data: t, loading: i, error: n } = wt();
  return e.jsxs("article", {
    className: "explorer",
    children: [
      e.jsxs("header", {
        className: "xp-head",
        children: [
          e.jsx("h1", { children: "Explorer" }),
          e.jsxs("p", {
            className: "lede",
            children: [
              "Compare all ",
              (t == null ? void 0 : t.nRuns) ?? 47,
              " tokenizers across pairwise scatter plots, single-metric rankings, and seven-axis radars.",
            ],
          }),
          e.jsx("p", {
            className: "small muted xp-note",
            children:
              "LDNS, Wavelet-FSQ, and Wavelet-AE decoding scores match Table 2; POYO decoding for six additional population models is being re-run. The five 1 s tokenizers form a separate cohort: decoding scores (†) are not directly comparable to 100 ms models, and encoding is omitted.",
          }),
        ],
      }),
      n
        ? e.jsx(Ye, {
            kind: "warn",
            title: "Results unavailable",
            children: e.jsxs("p", { children: ["The results could not be loaded (", n.message, ")."] }),
          })
        : t
          ? e.jsx(Qt, { data: t })
          : e.jsxs("div", {
              className: "xp-skeleton",
              "aria-busy": "true",
              "aria-live": "polite",
              children: [
                e.jsx("div", { className: "chart-skeleton", style: { height: 120 } }),
                e.jsx("div", { className: "chart-skeleton", style: { height: 460 } }),
                i ? e.jsx("span", { className: "sr-only", children: "Loading the results" }) : null,
              ],
            }),
    ],
  });
}
export { on as default };
