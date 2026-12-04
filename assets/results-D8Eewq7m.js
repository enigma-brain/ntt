/* Results section: pieces shared by the Results page (#results) and its six parts (the detail modules the
   page opens in place under "Per-axis results").
   Compiled-JSX style (n.jsx / n.jsxs). Imports from the main chunk, see ntt-react.js for the letters:
   j jsx runtime · b useData · r React · F family labels · a2 ramp interpolation · u usePalette ·
   m ordered family slugs · a3 hex → [r, g, b] · N Num (live number) · h href. */
import { j as n, b as V, r as R, F as P, a2 as X, u as U, m as A, a3 as L, N as Num, h as href } from "./index-Ci_kntPc.js";
import { l as loadECharts } from "./EChart-BOop5Y2T.js";

/* One entry per part: its name (the disclosure row) and its finding in one sentence (the first line of the part). */
const T = {
  reconstruction: {
    title: "Reconstruction",
    finding:
      "Continuous 100 ms Conv-VAE leads every reconstruction metric across all four generalization tiers.",
  },
  generalization: {
    title: "Generalization",
    finding: "Reconstruction holds on held-out sessions and subjects, then drops on unseen datasets.",
  },
  decoding: {
    title: "Decoding",
    finding: "Frozen single-unit and population tokens match native spike times in POYO cursor-velocity decoding.",
  },
  encoding: {
    title: "Encoding",
    finding: "Encoding accuracy varies widely across tokenizers, even at similar reconstruction scores.",
  },
  latent: {
    title: "Latent space",
    finding: "Most learned tokenizers score below a 100 ms Poisson rate baseline on latent geometry and robustness.",
  },
  compression: {
    title: "Compression",
    finding: "Most learned continuous single-neuron tokenizers expand the raw bit rate.",
  },
};
/* The parts in page order. */
const PART_IDS = ["reconstruction", "generalization", "decoding", "encoding", "latent", "compression"];

/* First line of a part: its finding in one sentence. The name of the part is the disclosure row above it. */
function le({ topic: e }) {
  return n.jsx("p", { className: "res-part-lede", children: T[e].finding });
}

/* A label without its compression level: "(100:1)" goes, "(1000:1)" becomes the token duration "(1 s)",
   and "C.S." is written out. "Conv-FSQ (100:1, 6 dims)" reads "Conv-FSQ (6 dims)". Applied to the labels of
   data files that other pages share. */
function cleanLabel(e) {
  return String(e ?? "")
    .replace(/\bC\.S\.(?=\s|$)/g, "Compressed Sensing")
    .replace(/\(\s*1000:1\s*(,\s*)?/g, (m, c) => (c ? "(1 s, " : "(1 s"))
    .replace(/\(\s*100:1\s*,\s*/g, "(")
    .replace(/\s*\(\s*100:1\s*\)/g, "")
    .replace(/\s+(at\s+)?100:1\b/g, "")
    .replace(/\s+(at\s+)?1000:1\b/g, " (1 s)");
}

/* Last line of a part: where the score is defined, then a second link, the two separated by " · ". */
function Next({ children: e }) {
  return n.jsx("p", { className: "res-next", children: e });
}
/* "All 47 models: Explorer": the second link of most parts. */
function AllModels() {
  return n.jsxs(n.Fragment, {
    children: [
      "All ",
      n.jsx(Num, { id: "zoo.n_runs_viewer", fallback: "47" }),
      " models: ",
      n.jsx("a", { href: href("explorer"), children: "Explorer" }),
    ],
  });
}

/* Address of a figure of the paper (an image under ./figures/). */
function figureSrc(e) {
  return `./figures/${e}`;
}
/* Plain link to a figure of the paper; opens the image. */
function PaperLink({ file: e, children: t }) {
  return n.jsx("a", { href: figureSrc(e), target: "_blank", rel: "noopener", children: t });
}
/* A figure of the paper shown as it is printed: the image and a short caption. */
function PaperFigure({ file: e, alt: t, caption: s }) {
  return n.jsxs("figure", {
    className: "cf res-paperfig",
    children: [
      n.jsx("div", {
        className: "res-scroll",
        tabIndex: 0,
        role: "region",
        "aria-label": "Figure, scrolls sideways on narrow screens",
        children: n.jsx("div", {
          className: "res-scroll-inner",
          children: n.jsx("img", { src: figureSrc(e), alt: t, loading: "lazy" }),
        }),
      }),
      n.jsx("figcaption", { className: "cf-caption", children: s }),
    ],
  });
}


function ue() {
  const { data: e, loading: t } = V("tokenizers.json");
  return R.useMemo(() => {
    const s = (e == null ? void 0 : e.tokenizers) ?? [],
      /* an entry's aliases are other ids the appendix tables use for the same model (conv_fsq_6) */
      byId = new Map(s.flatMap((a) => [[a.id, a], ...(a.aliases ?? []).map((k) => [k, a])]));
    return { byId, list: s, loading: t };
  }, [e, t]);
}
function de() {
  return V("results_runs.json");
}
function G(e, t) {
  return t && t in e.tokenizerFamilies ? e.tokenizerFamilies[t] : e.tokenizerFamilies["poisson-baseline"];
}
function te(e) {
  return e && e in P ? P[e] : (e ?? "Unknown family");
}
function O(e) {
  const t = A.indexOf(e ?? "");
  return t === -1 ? A.length : t;
}

/* Colour tokens read at render time, so canvas colours follow the theme without hard-coded hexes. */
function cssVar(e, t) {
  if (typeof document > "u") return t;
  return getComputedStyle(document.documentElement).getPropertyValue(e).trim() || t;
}
function useChartInk() {
  const e = U();
  return R.useMemo(
    () => ({
      surface: cssVar("--surface", e.theme === "dark" ? "#0f1430" : "#ffffff"),
      ink: cssVar("--ink", e.theme === "dark" ? "#eceefa" : "#0c1230"),
      ink2: cssVar("--ink-2", e.theme === "dark" ? "#c0c5de" : "#39415f"),
      muted: cssVar("--ink-muted", e.theme === "dark" ? "#8f96b8" : "#6a7190"),
      line: cssVar("--line", e.theme === "dark" ? "#353e6d" : "#d0d4e3"),
      grid: cssVar("--grid", e.theme === "dark" ? "#222a50" : "#e7e9f2"),
      gold: cssVar("--gold", e.theme === "dark" ? "#d38d5c" : "#a45631"),
    }),
    [e],
  );
}

/* One colour per tokenizer id: the family colour, tinted toward the surface for further members. */
function he(e, t) {
  const s = U();
  return R.useMemo(() => {
    var o;
    const a = new Map(),
      i = {},
      d0 = cssVar("--surface", s.theme === "dark" ? "#0f1430" : "#ffffff");
    for (const d of e) {
      const c = ((o = t.byId.get(d)) == null ? void 0 : o.family_slug) ?? "poisson-baseline",
        j = a.get(c) ?? 0;
      a.set(c, j + 1);
      const k = G(s, c);
      i[d] = j === 0 ? k : se(k, d0, 0.3 + Math.min(j - 1, 2) * 0.15);
    }
    return i;
  }, [e, t, s]);
}
function toHex(e) {
  const t = e.trim();
  if (/^#[0-9a-f]{6}$/i.test(t)) return t;
  if (/^#[0-9a-f]{3}$/i.test(t)) return `#${t[1]}${t[1]}${t[2]}${t[2]}${t[3]}${t[3]}`;
  const s = t.match(/rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i);
  return s
    ? `#${[s[1], s[2], s[3]].map((a) => Number(a).toString(16).padStart(2, "0")).join("")}`
    : "#ffffff";
}
function se(e, t, s) {
  const i = L(e),
    o = L(toHex(t));
  return `#${i
    .map((c, j) => Math.round(c + (o[j] - c) * s))
    .map((c) => c.toString(16).padStart(2, "0"))
    .join("")}`;
}

/* Relative luminance and the text class for a heat cell: white only where the cell is dark enough. */
function lum(e) {
  const [t, s, a] = L(e).map((o) => {
    const d = o / 255;
    return d <= 0.03928 ? d / 12.92 : ((d + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * t + 0.7152 * s + 0.0722 * a;
}
const ON_LIGHT_LUM = 0.008; /* luminance of --heat-on-light (results css) */
function onFill(e) {
  const t = lum(e),
    s = 1.05 / (t + 0.05),
    a = (t + 0.05) / (ON_LIGHT_LUM + 0.05);
  return s >= a ? { on: "dark", ratio: s } : { on: "light", ratio: a };
}
/* Shade for a normalised value. Where neither text colour reaches 4.5:1 on the exact shade, the shade
   moves by at most a few hundredths of the ramp until one does. */
function heatShade(e, t) {
  const s = X(e, t),
    a = onFill(s);
  if (a.ratio >= 4.5) return { bg: s, on: a.on };
  for (let i = 1; i <= 12; i++)
    for (const o of [i * 0.01, -i * 0.01]) {
      const d = X(e, Math.min(1, Math.max(0, t + o))),
        c = onFill(d);
      if (c.ratio >= 4.5) return { bg: d, on: c.on };
    }
  return { bg: s, on: a.on };
}

const me = (e, t, s) => Math.min(s, Math.max(t, e)),
  g = (e) => typeof e == "number" && Number.isFinite(e);
function B(e, t = 3) {
  return e == null || !Number.isFinite(e)
    ? "—"
    : e.toLocaleString("en-US", { minimumFractionDigits: t, maximumFractionDigits: t });
}
function pe(e, t = 0.001) {
  const s = e.filter(g);
  return s.length ? Math.exp(s.reduce((a, i) => a + Math.log(Math.max(t, i)), 0) / s.length) : null;
}
function _(e, t) {
  if (!e.length) return NaN;
  const s = (e.length - 1) * t,
    a = Math.floor(s),
    i = Math.ceil(s),
    o = e[a],
    d = e[i];
  return o + (d - o) * (s - a);
}
function be(e) {
  const t = e.filter(g).sort((s, a) => s - a);
  return t.length < 2 ? null : [t[0], _(t, 0.25), _(t, 0.5), _(t, 0.75), t[t.length - 1]];
}
function xe(e) {
  let t = 2166136261;
  for (let s = 0; s < e.length; s++) ((t ^= e.charCodeAt(s)), (t = Math.imul(t, 16777619)));
  return ((t >>> 0) % 1e3) / 500 - 1;
}

/* Retention of a metric on a held-out tier relative to its held-out-time (xT) value, direction-aware.
   Shared by the generalization page and the overview. */
const HELD_OUT_TIERS = ["xS", "xSub", "xSrc"],
  RETENTION_CAP = 1.5;
function retentionRatio(e, t, s) {
  return e === "higher" ? (t <= 0 || s < 0 ? null : s / t) : s === 0 ? (t === 0 ? 1 : 1 / 0) : t / s;
}
function useRetentionPoints(e, t) {
  return R.useMemo(() => {
    const s = [],
      a = (i, o, d) => {
        var j, k;
        const c = new Map();
        for (const $ of d) c.set(`${$.metric_id}|${$.tier}`, $.values);
        const M = [...new Map(d.map(($) => [$.metric_id, $])).values()];
        for (const $ of M)
          for (const f of o)
            for (const N of HELD_OUT_TIERS) {
              const v = (j = c.get(`${$.metric_id}|xT`)) == null ? void 0 : j[f.tokenizer_id],
                p = (k = c.get(`${$.metric_id}|${N}`)) == null ? void 0 : k[f.tokenizer_id];
              !g(v) ||
                !g(p) ||
                s.push({
                  source: i,
                  tokenizer_id: f.tokenizer_id,
                  tokenizer: f.resolution ? `${f.label} (${f.resolution})` : f.label,
                  metric: $.label,
                  direction: $.direction,
                  tier: N,
                  ref: v,
                  held: p,
                  ratio: retentionRatio($.direction, v, p),
                });
            }
      };
    return (e && a("S6", e.columns, e.rows), t && a("S7", t.columns, t.rows), s);
  }, [e, t]);
}

/* HTML of a chart tooltip: title with a colour key, then label / value rows. */
function ge(e, t, s) {
  const a = (o) => String(o).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  return (
    `<div class="rtip-title">${s ? `<span class="rtip-key" style="background:${s}"></span>` : ""}${a(e)}</div>` +
    t
      .map(
        ([o, d]) =>
          `<div class="rtip-row"><span class="rtip-label">${a(o)}</span><span class="rtip-value">${a(d)}</span></div>`,
      )
      .join("")
  );
}

/* Segmented control with a quiet label before it. */
function je({ options: e, value: t, onChange: s, label: a, hideLabel: i }) {
  return n.jsxs("div", {
    className: "res-ctl",
    children: [
      i ? null : n.jsx("span", { className: "res-ctl-label", "aria-hidden": "true", children: a }),
      n.jsx("div", {
        className: "seg res-seg",
        role: "group",
        "aria-label": a,
        children: e.map((o) =>
          n.jsx(
            "button",
            {
              type: "button",
              className: "seg-btn",
              "aria-pressed": o.id === t,
              onClick: () => s(o.id),
              title: o.title,
              children: o.label,
            },
            o.id,
          ),
        ),
      }),
    ],
  });
}
function ae({ children: e }) {
  return n.jsx("div", { className: "cf-pending", children: n.jsx("div", { className: "small", children: e }) });
}
function Ne({ height: e = 240 }) {
  return n.jsx("div", {
    className: "chart-skeleton",
    style: { height: e },
    "aria-busy": "true",
    "aria-label": "Loading",
  });
}
function ye({ error: e }) {
  return n.jsxs(ae, { children: ["We could not load the data for this figure (", e.message, ")."] });
}

/* Heat table: cells shaded with the sequential ramp, classical ruling, sticky first column. */
function ke({
  cols: e,
  rows: t,
  normalize: s,
  fixedRange: a,
  ramp: i,
  digits: o = 3,
  sortable: d,
  groupLabels: c,
  nullReason: j = "Not reported",
  rowHeader: k = "",
  bestInRow: $,
  onRowClick: M,
  selectedRow: f,
  compact: N,
  ariaLabel: v,
  scaleNote: sn,
  /* lead: text columns between the row name and the scores, never shaded:
     [{ id, label, title?, align?: "center" | "right", cell: (row) => node, sort?: (row) => number | string }] */
  lead: ld = [],
  /* legend: a node drawn in front of the worse / better ramp, under the table */
  legend: lg0,
}) {
  var E;
  const [p, q] = R.useState(null),
    W = R.useMemo(() => {
      const r = (m) => {
          const h = m.filter(g);
          return h.length ? [Math.min(...h), Math.max(...h)] : [0, 1];
        },
        b = t.flatMap((m) => e.map((h) => m.values[h.id])).filter(g),
        l = s === "fixed" && a ? a : r(b),
        u = new Map(t.map((m) => [m.id, r(e.map((h) => m.values[h.id]).filter(g))])),
        x = new Map(e.map((m) => [m.id, r(t.map((h) => h.values[m.id]).filter(g))]));
      return (m, h, y) => {
        const [w, S] = s === "row" ? u.get(m.id) : s === "col" ? x.get(h.id) : l,
          F = m.direction ?? h.direction ?? "higher",
          /* a column can ask for a log scale (ratios that span decades) */
          lg = h.scale === "log" && w > 0 && y > 0,
          I = S === w ? 0.5 : lg ? (Math.log(y) - Math.log(w)) / (Math.log(S) - Math.log(w)) : (y - w) / (S - w);
        return F === "lower" ? 1 - I : I;
      };
    }, [t, e, s, a]),
    Y = R.useMemo(() => {
      const r = new Map();
      if (!$) return r;
      for (const b of t) {
        const l = b.direction ?? "higher";
        let u = null,
          x = [];
        for (const m of e) {
          const h = b.values[m.id];
          if (!g(h)) continue;
          u === null || (l === "higher" ? h > u : h < u) ? ((u = h), (x = [m.id])) : h === u && x.push(m.id);
        }
        r.set(b.id, new Set(x));
      }
      return r;
    }, [t, e, $]),
    z = R.useMemo(() => {
      const r = new Map();
      for (const l of t) {
        const u = l.group ?? "";
        (r.has(u) || r.set(u, []), r.get(u).push(l));
      }
      const b = (l) => {
        if (!p) return l;
        const { col: u, dir: x } = p;
        const lc = ld.find((m) => `__lead:${m.id}` === u);
        return [...l].sort((m, h) => {
          if (u === "__label") return m.label.localeCompare(h.label) * x;
          if (lc) {
            const y = lc.sort ? lc.sort(m) : 0,
              w = lc.sort ? lc.sort(h) : 0;
            return (y < w ? -1 : y > w ? 1 : 0) * x;
          }
          const y = m.values[u],
            w = h.values[u];
          return g(y) ? (g(w) ? (w - y) * x : -1) : 1;
        });
      };
      return [...r.entries()].map(([l, u]) => ({ group: l, rows: b(u) }));
    }, [t, p, ld]),
    Z = (r) => {
      d && q((b) => (b && b.col === r ? (b.dir === 1 ? { col: r, dir: -1 } : null) : { col: r, dir: 1 }));
    },
    J = z.length > 1 || (((E = z[0]) == null ? void 0 : E.group) ?? "") !== "",
    sk = (r) => {
      (r.key === "Enter" || r.key === " ") && (r.preventDefault(), r.currentTarget.click());
    };
  return n.jsxs("div", {
    className: "heat-wrap",
    children: [
      n.jsx("div", {
        className: `heat ${N ? "heat-compact" : ""}`,
        role: "region",
        "aria-label": v ?? "Heat table",
        tabIndex: 0,
        children: n.jsxs("table", {
          className: "heat-table",
          children: [
            n.jsx("thead", {
              children: n.jsxs("tr", {
                children: [
                  n.jsx("th", {
                    scope: "col",
                    className: "heat-key",
                    "aria-sort": d
                      ? (p == null ? void 0 : p.col) === "__label"
                        ? p.dir === 1
                          ? "ascending"
                          : "descending"
                        : "none"
                      : void 0,
                    children: d
                      ? n.jsxs("button", {
                          type: "button",
                          className: "heat-sort",
                          onClick: () => Z("__label"),
                          title: `Sort by ${k.toLowerCase() || "name"}`,
                          children: n.jsxs("span", {
                            className: "heat-col-label",
                            children: [
                              k,
                              n.jsx("span", {
                                className: "heat-ind",
                                "aria-hidden": "true",
                                children:
                                  (p == null ? void 0 : p.col) === "__label" ? (p.dir === 1 ? "↑" : "↓") : "↕",
                              }),
                            ],
                          }),
                        })
                      : n.jsx("span", { className: "heat-col-label", children: k }),
                  }),
                  ld.map((r) => {
                    const id = `__lead:${r.id}`,
                      on = (p == null ? void 0 : p.col) === id;
                    return n.jsx(
                      "th",
                      {
                        scope: "col",
                        className: `heat-lead is-${r.align ?? "center"}`,
                        title: r.title,
                        "aria-sort": d && r.sort ? (on ? (p.dir === 1 ? "ascending" : "descending") : "none") : void 0,
                        children:
                          d && r.sort
                            ? n.jsx("button", {
                                type: "button",
                                className: "heat-sort",
                                onClick: () => Z(id),
                                children: n.jsxs("span", {
                                  className: "heat-col-label",
                                  children: [
                                    r.label,
                                    n.jsx("span", {
                                      className: "heat-ind",
                                      "aria-hidden": "true",
                                      children: on ? (p.dir === 1 ? "↑" : "↓") : "↕",
                                    }),
                                  ],
                                }),
                              })
                            : n.jsx("span", { className: "heat-col-label", children: r.label }),
                      },
                      id,
                    );
                  }),
                  e.map((r) =>
                    n.jsx(
                      "th",
                      {
                        scope: "col",
                        "data-col": r.id,
                        title: r.title,
                        "aria-sort": d
                          ? (p == null ? void 0 : p.col) === r.id
                            ? p.dir === 1
                              ? "descending"
                              : "ascending"
                            : "none"
                          : void 0,
                        children: d
                          ? n.jsxs("button", {
                              type: "button",
                              className: "heat-sort",
                              onClick: () => Z(r.id),
                              children: [
                                n.jsxs("span", {
                                  className: "heat-col-label",
                                  children: [
                                    r.swatch
                                      ? n.jsx("span", { className: "swatch", style: { background: r.swatch } })
                                      : null,
                                    r.label,
                                    n.jsx("span", {
                                      className: "heat-ind",
                                      "aria-hidden": "true",
                                      children:
                                        (p == null ? void 0 : p.col) === r.id ? (p.dir === 1 ? "↓" : "↑") : "↕",
                                    }),
                                  ],
                                }),
                                r.sub ? n.jsx("span", { className: "heat-sub", children: r.sub }) : null,
                              ],
                            })
                          : n.jsxs("span", {
                              className: "heat-sort",
                              children: [
                                n.jsxs("span", {
                                  className: "heat-col-label",
                                  children: [
                                    r.swatch
                                      ? n.jsx("span", { className: "swatch", style: { background: r.swatch } })
                                      : null,
                                    r.label,
                                  ],
                                }),
                                r.sub ? n.jsx("span", { className: "heat-sub", children: r.sub }) : null,
                              ],
                            }),
                      },
                      r.id,
                    ),
                  ),
                ],
              }),
            }),
            n.jsx("tbody", {
              children: z.map(({ group: r, rows: b }) =>
                n.jsx(
                  ie,
                  {
                    label: J ? ((c == null ? void 0 : c[r]) ?? (r || void 0)) : void 0,
                    span: e.length + ld.length + 1,
                    children: b.map((l) =>
                      n.jsxs(
                        "tr",
                        {
                          className: `${M ? "is-clickable" : ""} ${f === l.id ? "is-selected" : ""}`,
                          onClick: M ? () => M(l.id) : void 0,
                          onKeyDown: M ? sk : void 0,
                          tabIndex: M ? 0 : void 0,
                          "aria-selected": M ? f === l.id : void 0,
                          title: l.title,
                          children: [
                            n.jsxs("th", {
                              scope: "row",
                              className: "heat-key",
                              children: [
                                l.swatch
                                  ? n.jsx("span", { className: "swatch", style: { background: l.swatch } })
                                  : null,
                                n.jsx("span", { className: "heat-row-label", children: l.label }),
                                l.sub ? n.jsx("span", { className: "heat-sub", children: l.sub }) : null,
                                l.direction
                                  ? n.jsx("span", {
                                      className: "heat-dir",
                                      title: l.direction === "higher" ? "higher is better" : "lower is better",
                                      children: l.direction === "higher" ? "↑" : "↓",
                                    })
                                  : null,
                              ],
                            }),
                            ld.map((u) =>
                              n.jsx(
                                "td",
                                { className: `heat-lead is-${u.align ?? "center"}`, children: u.cell(l) },
                                `__lead:${u.id}`,
                              ),
                            ),
                            e.map((u) => {
                              var F, I;
                              const x = l.values[u.id];
                              if (!g(x))
                                return n.jsx("td", { className: "heat-null", title: (l.nullReasons && l.nullReasons[u.id]) || j, children: "--" }, u.id);
                              /* a plain column is printed without shading */
                              const h = u.plain ? null : heatShade(i, W(l, u, x)),
                                y = ((F = l.marks) == null ? void 0 : F[u.id]) ?? [],
                                w = (I = Y.get(l.id)) == null ? void 0 : I.has(u.id),
                                S = `${y.includes("bold") || w ? "is-bold" : ""} ${y.includes("italic") ? "is-italic" : ""} ${y.includes("underline") ? "is-underline" : ""}`,
                                /* a row or a column may print its own way (e.g. 2 significant figures); a cell may carry a footnote mark */
                                tx = l.format ? l.format(x) : u.format ? u.format(x) : B(x, o),
                                nt = l.notes && l.notes[u.id];
                              return n.jsx(
                                "td",
                                {
                                  className: `heat-cell num ${h ? `on-${h.on}` : ""} ${S}`,
                                  style: h ? { background: h.bg } : void 0,
                                  title: `${l.label} · ${u.label}: ${tx}${nt ? ` ${nt.mark} ${nt.text}` : ""}`,
                                  children: nt ? [tx, n.jsx("sup", { children: nt.mark }, "n")] : tx,
                                },
                                u.id,
                              );
                            }),
                          ],
                        },
                        l.id,
                      ),
                    ),
                  },
                  r || "_",
                ),
              ),
            }),
          ],
        }),
      }),
      sn === !1
        ? null
        : n.jsxs("div", {
            className: "heat-scale",
            children: [
              lg0 ? n.jsx("span", { className: "heat-scale-legend", children: lg0 }) : null,
              /* worse, the ramp and better stay on one line */
              n.jsxs("span", {
                className: "heat-scale-key",
                children: [
                  n.jsx("span", { children: "worse" }),
                  n.jsx("span", {
                    className: "heat-scale-ramp",
                    "aria-hidden": "true",
                    children: i.map((r) => n.jsx("span", { style: { background: r } }, r)),
                  }),
                  n.jsx("span", { children: "better" }),
                ],
              }),
              sn ? n.jsx("span", { className: "heat-scale-note", children: sn }) : null,
            ],
          }),
    ],
  });
}
function ie({ label: e, span: t, children: s }) {
  return n.jsxs(n.Fragment, {
    children: [
      e
        ? n.jsx("tr", {
            className: "heat-group",
            children: n.jsx("th", { colSpan: t, scope: "colgroup", children: n.jsx("span", { children: e }) }),
          })
        : null,
      s,
    ],
  });
}

/* Legend chips. Hover highlights a series; a click hides or shows it when `onToggle` is given.
   items: [{ id, label, color, shape?: "square" | "line" | "dash" | "dot", note? }] */
function Legend({ items: e, active: t, onHover: s, onToggle: a, hidden: i, label: o = "Legend", children: d }) {
  return n.jsxs("ul", {
    className: "rlegend",
    "aria-label": o,
    children: [
      e.map((c) => {
        const j = i != null && i.has(c.id),
          k = [
            n.jsx(
              "span",
              { className: `swatch rlegend-key is-${c.shape ?? "square"}`, style: { "--key": c.color } },
              "k",
            ),
            n.jsx("span", { children: c.label }, "l"),
            c.note ? n.jsx("span", { className: "rlegend-note", children: c.note }, "n") : null,
          ];
        return n.jsx(
          "li",
          {
            children:
              s || a
                ? n.jsx("button", {
                    type: "button",
                    className: `legend-item ${t === c.id ? "is-active" : ""} ${j ? "is-hidden" : ""}`,
                    onMouseEnter: () => (s == null ? void 0 : s(c.id)),
                    onMouseLeave: () => (s == null ? void 0 : s(null)),
                    onFocus: () => (s == null ? void 0 : s(c.id)),
                    onBlur: () => (s == null ? void 0 : s(null)),
                    onClick: a ? () => a(c.id) : void 0,
                    "aria-pressed": a ? !j : void 0,
                    title: a ? (j ? `Show ${c.label}` : `Hide ${c.label}`) : void 0,
                    children: k,
                  })
                : n.jsx("span", { className: "legend-item is-static", children: k }),
          },
          c.id,
        );
      }),
      d,
    ],
  });
}
/* Family legend (the same chips, keyed by family slug). */
function ve({ slugs: e, active: t, onHover: s, onToggle: a, hidden: i, shape: o, children: d }) {
  const c = U(),
    j = [...new Set(e)].sort((k, $) => O(k) - O($));
  return n.jsx(Legend, {
    items: j.map((k) => ({ id: k, label: te(k), color: G(c, k), shape: o })),
    active: t,
    onHover: s,
    onToggle: a,
    hidden: i,
    label: "Families",
    children: d,
  });
}
/* A wide plot keeps a readable minimum width and scrolls inside its own box on narrow screens. */
function Scroll({ children: e, label: t = "Chart, scrolls sideways on narrow screens" }) {
  return n.jsx("div", {
    className: "res-scroll",
    tabIndex: 0,
    role: "region",
    "aria-label": t,
    children: n.jsx("div", { className: "res-scroll-inner", children: e }),
  });
}
/* Live result of a media query (false where matchMedia is missing). */
function useMedia(e) {
  const [t, s] = R.useState(() => typeof window < "u" && !!window.matchMedia && window.matchMedia(e).matches);
  return (
    R.useEffect(() => {
      if (!window.matchMedia) return;
      const a = window.matchMedia(e),
        i = () => s(a.matches);
      return (i(), a.addEventListener("change", i), () => a.removeEventListener("change", i));
    }, [e]),
    t
  );
}
/* Returns find(element): the live ECharts instance drawn inside that element, or null while it loads. */
function useChartFinder() {
  const e = R.useRef(null);
  return (
    R.useEffect(() => {
      let t = !0;
      return (
        loadECharts().then((s) => {
          t && (e.current = s);
        }),
        () => {
          t = !1;
        }
      );
    }, []),
    R.useCallback((t) => {
      const s = t && e.current ? t.querySelector("[_echarts_instance_]") : null;
      return s ? (e.current.getInstanceByDom(s) ?? null) : null;
    }, [])
  );
}
/* ECharts `labelLayout` callback for the few labelled points of a scatter. Every call lays out all labels
   of the chart together and returns the place of its own: right of the point when nothing is in the way,
   otherwise left, above, below or on a diagonal. Labels with the fewest free places are set first; one
   with none is moved off the canvas (its name stays in the tooltip). `getChart` returns the live chart
   (null keeps the default placement); `points` are [x, y, label text] of every labelled point of that
   chart. One placer per chart, shared by its series. */
let measureCtx = null;
function labelWidth(e) {
  try {
    return (
      measureCtx || (measureCtx = document.createElement("canvas").getContext("2d")),
      (measureCtx.font = '11px "Lora Num", Lora, serif'),
      measureCtx.measureText(e).width + 1
    );
  } catch {
    return e.length * 6.2;
  }
}
function labelPlacer(e, t) {
  return (a) => {
    const i = { hideOverlap: !0, moveOverlap: "shiftY" };
    try {
      const o = e();
      if (!o || !a.rect || !a.labelRect) return i;
      const d = a.rect,
        j = a.labelRect.height,
        k = d.x + d.width / 2,
        $ = d.y + d.height / 2,
        M = d.width / 2 + 5,
        G = M + 4,
        p = o.getWidth() - 2,
        N = [];
      let v = { x: 56, y: 0, width: o.getWidth() - 56, height: o.getHeight() };
      try {
        v = o.getModel().getComponent("grid").coordinateSystem.getRect();
      } catch {}
      for (const z of t) {
        const b = o.convertToPixel({ xAxisIndex: 0, yAxisIndex: 0 }, [z[0], z[1]]);
        b &&
          isFinite(b[0]) &&
          isFinite(b[1]) &&
          N.push({ x: b[0], y: b[1], text: String(z[2] ?? ""), w: labelWidth(String(z[2] ?? "")) });
      }
      for (const z of N) {
        const c = z.w;
        z.c = [
          { x: z.x + M, y: z.y, align: "left", verticalAlign: "middle", bx: z.x + M, by: z.y - j / 2 },
          { x: z.x - M, y: z.y, align: "right", verticalAlign: "middle", bx: z.x - M - c, by: z.y - j / 2 },
          { x: z.x, y: z.y - M, align: "center", verticalAlign: "bottom", bx: z.x - c / 2, by: z.y - M - j },
          { x: z.x, y: z.y + M, align: "center", verticalAlign: "top", bx: z.x - c / 2, by: z.y + M },
          { x: z.x + 3, y: z.y - G, align: "left", verticalAlign: "bottom", bx: z.x + 3, by: z.y - G - j, far: 13 },
          { x: z.x + 3, y: z.y + G, align: "left", verticalAlign: "top", bx: z.x + 3, by: z.y + G, far: 13 },
          { x: z.x - 3, y: z.y - G, align: "right", verticalAlign: "bottom", bx: z.x - 3 - c, by: z.y - G - j, far: 13 },
          { x: z.x - 3, y: z.y + G, align: "right", verticalAlign: "top", bx: z.x - 3 - c, by: z.y + G, far: 13 },
        ].filter((b) => {
          const u = b.far ?? 8;
          return (
            b.bx >= v.x + 2 &&
            b.bx + c <= p &&
            b.by >= v.y - 2 &&
            b.by + j <= v.y + v.height + 2 &&
            !N.some((Y) => Y !== z && Y.x > b.bx - u && Y.x < b.bx + c + u && Y.y > b.by - u && Y.y < b.by + j + u)
          );
        });
      }
      const f = [],
        q = new Set(N),
        W = (z, b) =>
          !f.some((Y) => Y.x < b.bx + z.w + 4 && Y.x + Y.w > b.bx - 4 && Y.y < b.by + j + 1 && Y.y + Y.h > b.by - 1);
      for (; q.size; ) {
        let z = null,
          b = null;
        for (const Y of q) {
          const x = Y.c.filter((c) => W(Y, c));
          (!z || x.length < b.length) && ((z = Y), (b = x));
        }
        (q.delete(z), (z.pick = b[0] ?? null), z.pick && f.push({ x: z.pick.bx, y: z.pick.by, w: z.w, h: j }));
      }
      const c = N.filter((z) => Math.abs(z.x - k) <= 1.5 && Math.abs(z.y - $) <= 1.5),
        s = c.find((z) => z.text === a.text) ?? c[0];
      if (!s) return i;
      const x = s.pick;
      return x
        ? {
            hideOverlap: !0,
            x: x.x,
            /* ECharts sets bottom- and top-aligned label boxes 2px toward the anchor */
            y: x.verticalAlign === "bottom" ? x.y - 2 : x.verticalAlign === "top" ? x.y + 2 : x.y,
            align: x.align,
            verticalAlign: x.verticalAlign,
          }
        : { x: -999, y: -999 };
    } catch {
      return i;
    }
  };
}
/* Names for the Table 2 rows where no Token column sits next to them (points of a chart): the token
   duration is added only where two rows share a name ("Conv-VAE (0.1 s)" and "Conv-VAE (1 s)"). */
function variantLabels(e) {
  const t = new Map();
  for (const a of e) t.set(a.label, (t.get(a.label) ?? 0) + 1);
  return (a) => (t.get(a.label) > 1 && a.token ? `${a.label} (${a.token})` : a.label);
}
/* Set toggle helper for legends: returns [hiddenSet, toggle(id)]. */
function useHidden() {
  const [e, t] = R.useState(() => new Set());
  return [
    e,
    R.useCallback(
      (s) =>
        t((a) => {
          const i = new Set(a);
          return (i.has(s) ? i.delete(s) : i.add(s), i);
        }),
      [],
    ),
  ];
}

export {
  ve as F,
  ke as H,
  ye as L,
  ae as P,
  je as S,
  G as a,
  Ne as b,
  B as c,
  de as d,
  O as e,
  te as f,
  le as h,
  g as i,
  be as j,
  xe as k,
  pe as l,
  me as m,
  he as n,
  ge as t,
  ue as u,
  Next,
  AllModels,
  PaperLink,
  PaperFigure,
  Legend,
  Scroll,
  useHidden,
  useChartFinder,
  useMedia,
  labelPlacer,
  variantLabels,
  cleanLabel,
  T as PARTS,
  PART_IDS,
  useChartInk,
  useRetentionPoints,
  HELD_OUT_TIERS,
  RETENTION_CAP,
};
