import {
  d as je,
  r as f,
  h as F,
  u as q,
  j as e,
  C as B,
  T as Y,
  i as te,
  a as ye,
  b as ae,
  R as we,
  g as ve,
  N as A,
} from "./index-Ci_kntPc.js";
import { T as I } from "./Term-DRTKHrHY.js";
import { E as X, r as tk } from "./EChart-BOop5Y2T.js";
const Ne = {
  ibl_brainwide_2023: "ibl",
  allen_visual_behaviour_neuropixels: "allen-visual-behavior",
  allen_visual_coding_neuropixels: "allen-visual-coding",
  c4_dataset_cerebellum_2025: "c4",
  churchland_shenoy_neural_2012: "churchland-2012",
  flint_slutzky_accurate_2012: "flint-2012",
  odoherty_sabes_nonhuman_2017: "odoherty-2017",
  perich_miller_population_2018: "perich-2018",
  cowley_v4_compact_2024: "cowley-2023",
  wingert_auditory_cortex_2026: "wingert-2026",
};
function ke(s) {
  return Ne[s] ?? "ibl";
}
/* the colour of a dataset: always from the palette module (usePalette().datasets) */
function V(s, t) {
  return s.datasets[ke(t)];
}
function P(s) {
  return s.held_out_role === "xsource";
}
const C = ["xT", "xS", "xSub", "xSrc"],
  le = {
    xT: {
      short: "held-out time",
      verbatim: "xT: held-out time within a session",
      plain: "Held-out time windows within a training session.",
    },
    xS: {
      short: "held-out session",
      verbatim: "xS: held-out sessions, same subject",
      plain: "Held-out sessions from subjects present in training.",
    },
    xSub: {
      short: "held-out subject",
      verbatim: "xSub: held-out subjects, same dataset",
      plain: "All sessions of a subject held out; other subjects from the same dataset stay in training.",
    },
    xSrc: {
      short: "held-out source",
      verbatim: "xSrc: held-out datasets, which can also withhold whole species or brain regions",
      plain: "Entire dataset held out, testing transfer to unseen probes, brain regions, or species.",
    },
  };
function me(s) {
  return s.replace(/\s*\(.*?\)\s*/g, "").trim();
}
function J(s) {
  return Array.from(new Set(s.species.map(me))).join(" + ");
}
function ee(s) {
  return s.brain_regions.join(" + ");
}
function ie(s) {
  return s
    .replace(/\s*\([^)]*\blabs?\b[^)]*\)/gi, "")
    .replace(/\s{2,}/g, " ")
    .trim();
}
/* O: SI with a fixed number of decimals (axis ticks). si: SI with three significant figures, which is
   how Table 1 prints spike counts (2.32 B, 507 M, 7.88 M). */
const O = (s, t) => (s == null ? "—" : je(s, { format: "si", digits: t })),
  si = (s) => (s == null ? "—" : je(s, { format: "si" })),
  ce = (s) => (s == null ? "—" : s.toLocaleString("en-US")),
  Q = (s, t = 0) => (s == null ? "—" : `${(s * 100).toLocaleString("en-US", { maximumFractionDigits: t })}%`);
/* "#rrggbb" + alpha -> rgba(), for canvas marks drawn from a theme token */
function al(s, t) {
  const x = /^#([0-9a-f]{6})$/i.exec(s);
  if (!x) return s;
  const h = parseInt(x[1], 16);
  return `rgba(${h >> 16}, ${(h >> 8) & 255}, ${h & 255}, ${t})`;
}
function lum(s) {
  const t = /^#([0-9a-f]{6})$/i.exec(s);
  if (!t) return 0.5;
  const x = parseInt(t[1], 16),
    h = [x >> 16, (x >> 8) & 255, x & 255].map((a) => {
      const d = a / 255;
      return d <= 0.03928 ? d / 12.92 : ((d + 0.055) / 1.055) ** 2.4;
    });
  return 0.2126 * h[0] + 0.7152 * h[1] + 0.0722 * h[2];
}
/* the text token (ink or surface) with the higher contrast on a filled mark */
function onFill(s, t) {
  const x = (d, l) => (Math.max(d, l) + 0.05) / (Math.min(d, l) + 0.05),
    h = lum(s);
  return x(h, lum(t.ink)) >= x(h, lum(t.surface)) ? t.ink : t.surface;
}
function esc(s) {
  return String(s).replace(/[&<>"]/g, (t) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[t]);
}
const sub = (s) => `<span class="ds-tip-sub">${s}</span>`;
/* Status of a figure that is fed by one data file: the file's own _provenance.status. Only "final" and
   "partial" are taken over; a file without a status counts as synthetic, so nothing is promoted by accident. */
function fs(s, t) {
  var h;
  if (t) return "pending";
  const x = (h = s == null ? void 0 : s._provenance) == null ? void 0 : h.status;
  return x === "final" || x === "partial" ? x : "synthetic";
}
/* "a, b and c" */
function list(s) {
  return s.length < 2 ? s.join("") : `${s.slice(0, -1).join(", ")} and ${s[s.length - 1]}`;
}
/* one sentence pair per dataset, built from the registry fields: technology, species, region, paradigm */
function describe(s) {
  const t = J(s).replace(/ \+ /g, " and "),
    x = s.brain_regions,
    h = x.length === 1 && x[0] === "brainwide" ? `across the ${t} brain` : `in ${t} ${list(x)}`,
    a = (s.recording === "Linear arrays" ? "linear arrays" : s.recording).replace(/ arrays$/, " array");
  return `Sorted single units from ${a} recordings ${h}. Paradigm: ${ie(s.paradigm)}.`;
}
/* the corpus table: one row per dataset, the name links to its page */
function Ae({ datasets: s }) {
  return e.jsx("div", {
    className: "table-scroll",
    children: e.jsxs("table", {
      className: "tv-table ds-table",
      children: [
        e.jsx("thead", {
          children: e.jsxs("tr", {
            children: [
              e.jsx("th", { scope: "col", children: "Dataset" }),
              e.jsx("th", { scope: "col", className: "num", children: "Sessions" }),
              e.jsx("th", { scope: "col", className: "num", children: "Units" }),
              e.jsx("th", { scope: "col", className: "num", children: "Spikes" }),
              e.jsx("th", { scope: "col", className: "num", children: "Hours" }),
              e.jsx("th", { scope: "col", className: "ds-role", children: "Role" }),
            ],
          }),
        }),
        e.jsx("tbody", {
          children: s.map((o) =>
            e.jsxs(
              "tr",
              {
                children: [
                  e.jsxs("th", {
                    scope: "row",
                    children: [
                      e.jsx("a", { className: "ds-name", href: F("datasets", o.id), children: o.display_name }),
                      e.jsxs("span", { className: "ds-sub", children: [J(o), " · ", ee(o), " · ", o.recording] }),
                    ],
                  }),
                  e.jsx("td", { className: "num", children: ce(o.sessions) }),
                  e.jsx("td", { className: "num", children: ce(o.units) }),
                  e.jsx("td", { className: "num", children: si(o.spikes) }),
                  e.jsx("td", {
                    className: "num",
                    children:
                      o.hours === null
                        ? "—"
                        : o.hours.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
                  }),
                  e.jsx("td", { className: "ds-role", children: P(o) ? "Held-out source" : "Training" }),
                ],
              },
              o.id,
            ),
          ),
        }),
      ],
    }),
  });
}
function Ee(s, t) {
  return t === "dataset" ? s.short_label : t === "species" ? J(s) : t === "recording" ? s.recording : ee(s);
}
/* spikes and recording hours, per dataset or summed by species, recording technology or region */
function He({ datasets: s }) {
  const d = q(),
    [h, a] = f.useState("dataset"),
    l = te(),
    w = f.useMemo(() => {
      /* grouped bars have no dataset identity: the data blue */
      const i = d.reference.recording,
        b = new Map();
      for (const g of s) {
        const n = Ee(g, h),
          r = b.get(n) ?? {
            label: n,
            spikes: 0,
            hours: 0,
            n: 0,
            color: h === "dataset" ? V(d, g.id) : i,
            xsrc: h === "dataset" && P(g),
            ids: [],
          };
        ((r.spikes += g.spikes), (r.hours += g.hours ?? 0), (r.n += 1), r.ids.push(g.id), b.set(n, r));
      }
      const c = [...b.values()];
      return (h !== "dataset" && c.sort((g, n) => n.spikes - g.spikes), c);
    }, [s, h, d, l]),
    $ = (i) => {
      const c = tk(),
        n = (r) => (i === "spikes" ? si(r) : `${r.toLocaleString("en-US", { maximumFractionDigits: 0 })} h`);
      return {
        grid: { left: 4, right: 60, top: 4, bottom: 4, containLabel: !0 },
        xAxis: {
          type: "value",
          splitNumber: 4,
          axisLabel: { formatter: (r) => (i === "spikes" ? O(r, 0) : String(r)) },
        },
        yAxis: {
          type: "category",
          inverse: !0,
          data: w.map((r) => r.label),
          axisLabel: { width: 118, overflow: "truncate" },
        },
        /* the whole row is the hit target: the smallest bars are one pixel wide */
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "shadow" },
          formatter: (r) => {
            const v = Array.isArray(r) ? r[0] : r,
              u = w[v.dataIndex];
            return `<strong>${n(v.value)}</strong> ${esc(v.name)}${u && u.n > 1 ? `<br/>${sub(`${u.n} datasets`)}` : ""}${u != null && u.xsrc ? `<br/>${sub("held-out source")}` : ""}`;
          },
        },
        series: [
          {
            type: "bar",
            barMaxWidth: 14,
            data: w.map((r) => ({
              value: r[i],
              itemStyle: {
                color: r.color,
                decal: r.xsrc
                  ? {
                      symbol: "rect",
                      symbolSize: 1,
                      dashArrayX: [1, 0],
                      dashArrayY: [2, 4],
                      rotation: Math.PI / 4,
                      color: al(c.surface, 0.5),
                    }
                  : void 0,
              },
            })),
            label: { show: !0, position: "right", formatter: (r) => n(r.value) },
            emphasis: { focus: "self" },
          },
        ],
      };
    },
    j = Math.max(150, w.length * 26 + 40);
  return e.jsx(B, {
    title: "Spikes and recording hours",
    caption:
      h === "dataset"
        ? "Spike counts span nearly three orders of magnitude. Hatched bars mark held-out sources (xSrc)."
        : "Totals per group. Multi-species or multi-region datasets form separate groups.",
    controls: e.jsx("div", {
      className: "seg",
      role: "group",
      "aria-label": "Group bars by",
      children: [
        ["dataset", "Dataset"],
        ["species", "Species"],
        ["recording", "Recording"],
        ["region", "Region"],
      ].map(([i, b]) =>
        e.jsx(
          "button",
          { type: "button", className: "seg-btn", "aria-pressed": h === i, onClick: () => a(i), children: b },
          i,
        ),
      ),
    }),
    children: e.jsxs("div", {
      className: "ds-charts-2",
      children: [
        e.jsxs("div", {
          children: [
            e.jsxs("div", { className: "ds-panel-title", children: ["Spikes per ", h] }),
            e.jsx(X, { option: $("spikes"), height: j, ariaLabel: `Spikes per ${h}` }),
          ],
        }),
        e.jsxs("div", {
          children: [
            e.jsxs("div", { className: "ds-panel-title", children: ["Hours of recording per ", h] }),
            e.jsx(X, { option: $("hours"), height: j, ariaLabel: `Recording hours per ${h}` }),
          ],
        }),
      ],
    }),
  });
}
const Ie = 2800;
function Fe({ tier: s }) {
  /* The drawing is measured. A box under 455px gets a 350-unit drawing without the second, plain
     dataset box, and the label size is set in drawing units so that it is 11px on screen. */
  const ref = f.useRef(null),
    [W, setW] = f.useState(0);
  f.useEffect(() => {
    const d = ref.current;
    if (!d || typeof ResizeObserver == "undefined") return;
    const l = () => setW(Math.round(d.getBoundingClientRect().width)),
      y = new ResizeObserver(l);
    return (y.observe(d), l(), () => y.disconnect());
  }, []);
  const nar = W > 0 && W < 455,
    vbw = nar ? 350 : 460,
    fs = W > 0 ? Math.max(9.5, Math.min(nar ? 11.5 : 11, (11.1 * vbw) / W)) : 10.8,
    dx = nar ? -90 : 0,
    t = q(),
    theme = te(),
    tok = f.useMemo(() => tk(), [theme]),
    x = t.tiers[s],
    ink = onFill(x, tok),
    h = (d) => (s === d ? { fill: x, stroke: x, fillOpacity: 0.92 } : void 0),
    a = ({ x: d, y: l, children: y, strong: w, on: $ }) =>
      e.jsx("text", {
        x: d,
        y: l,
        className: `lbl ${w ? "lbl-strong" : ""}`,
        style: w && $ ? { fill: ink } : void 0,
        children: y,
      });
  return e.jsxs("svg", {
    ref,
    viewBox: `0 0 ${vbw} 252`,
    className: `tiers-svg ${nar ? "is-narrow" : ""}`,
    style: { "--tier-fs": `${fs.toFixed(2)}px` },
    role: "img",
    "aria-label": `Diagram of the ${Y[s]} tier: ${le[s].plain}`,
    children: [
      e.jsx(a, { x: 8, y: 12, children: "Corpus · ten datasets" }),
      e.jsx("rect", { x: 8, y: 20, width: 262, height: 224, rx: 6, className: "box" }),
      e.jsx(a, { x: 16, y: 34, children: "dataset" }),
      nar ? null : e.jsx("rect", { x: 280, y: 20, width: 80, height: 224, rx: 6, className: "box" }),
      nar ? null : e.jsx(a, { x: 288, y: 34, children: "dataset" }),
      nar
        ? null
        : [0, 1, 2].map((d) =>
            e.jsx("rect", { x: 290, y: 64 + d * 56, width: 60, height: 36, rx: 3, className: "box is-dim" }, d),
          ),
      e.jsx("rect", {
        x: 370 + dx,
        y: 20,
        width: nar ? 62 : 82,
        height: 224,
        rx: 6,
        className: "box held",
        style: h("xSrc"),
        strokeDasharray: s === "xSrc" ? void 0 : "5 4",
      }),
      e.jsx(a, {
        x: 378 + dx,
        y: 34,
        strong: s === "xSrc",
        on: !0,
        children: s === "xSrc" ? "held out" : "dataset",
      }),
      [0, 1, 2].map((d) =>
        e.jsx(
          "rect",
          {
            x: 380 + dx,
            y: 64 + d * 56,
            width: nar ? 42 : 62,
            height: 36,
            rx: 3,
            className: `box is-dim ${s === "xSrc" ? "on-held" : ""}`,
          },
          d,
        ),
      ),
      e.jsx("rect", { x: 18, y: 44, width: 168, height: 192, rx: 5, className: "box" }),
      e.jsx(a, { x: 26, y: 58, children: "subject" }),
      e.jsx("rect", {
        x: 196,
        y: 44,
        width: 64,
        height: 192,
        rx: 5,
        className: "box held",
        style: h("xSub"),
      }),
      e.jsx(a, {
        x: 202,
        y: 58,
        strong: s === "xSub",
        on: !0,
        children: s === "xSub" ? "held out" : "subject",
      }),
      [0, 1, 2].map((d) =>
        e.jsx(
          "rect",
          {
            x: 206,
            y: 70 + d * 54,
            width: 44,
            height: 38,
            rx: 3,
            className: `box is-dim ${s === "xSub" ? "on-held" : ""}`,
          },
          d,
        ),
      ),
      e.jsx("rect", { x: 28, y: 68, width: 148, height: 48, rx: 3, className: "box" }),
      e.jsx(a, { x: 36, y: 80, children: "session" }),
      e.jsx("rect", { x: 28, y: 124, width: 148, height: 48, rx: 3, className: "box is-dim" }),
      e.jsx(a, { x: 36, y: 136, children: "session" }),
      e.jsx("rect", { x: 28, y: 180, width: 148, height: 48, rx: 3, className: "box held", style: h("xS") }),
      e.jsx(a, {
        x: 36,
        y: 192,
        strong: s === "xS",
        on: !0,
        children: s === "xS" ? "held out" : "session",
      }),
      e.jsx("rect", { x: 36, y: 88, width: 132, height: 20, rx: 2, className: "timebar" }),
      [0, 1, 2].map((d) =>
        e.jsx(
          "rect",
          { x: 38 + d * 44, y: 90, width: d === 2 ? 20 : 40, height: 16, rx: 2, className: "train" },
          d,
        ),
      ),
      e.jsx("rect", {
        x: 128,
        y: 90,
        width: 38,
        height: 16,
        rx: 2,
        className: `held ${s === "xT" ? "" : "is-off"}`,
        style: s === "xT" ? { fill: x } : void 0,
      }),
      e.jsx("text", {
        x: 168,
        y: 80,
        textAnchor: "end",
        className: `lbl ${s === "xT" ? "lbl-strong" : ""}`,
        children: s === "xT" ? "held-out time" : "time",
      }),
      e.jsx("rect", { x: 36, y: 144, width: 132, height: 20, rx: 2, className: "timebar" }),
      e.jsx("rect", {
        x: 36,
        y: 200,
        width: 132,
        height: 20,
        rx: 2,
        className: `timebar ${s === "xS" ? "on-held" : ""}`,
      }),
    ],
  });
}
/* the four tiers: selector, nesting diagram, definition and the share each dataset withholds */
function Pe({ datasets: s }) {
  const t = q(),
    h = ye(),
    [a, d] = f.useState("xT"),
    [l, y] = f.useState(!h);
  f.useEffect(() => {
    if (!l) return;
    const i = window.setInterval(() => d((b) => C[(C.indexOf(b) + 1) % C.length]), Ie);
    return () => window.clearInterval(i);
  }, [l]);
  const w = (i) => {
      (d(i), y(!1));
    },
    j = le[a];
  return e.jsxs(B, {
    title: "Split hierarchy",
    caption:
      "Left: nested split structure. Right: fraction of recording time held out per dataset.",
    controls: e.jsx("button", {
      type: "button",
      className: "btn btn-sm",
      "aria-pressed": l,
      onClick: () => y((i) => !i),
      children: l ? "Pause" : "Step through",
    }),
    children: [
      e.jsx("div", {
        className: "seg tiers-steps",
        role: "tablist",
        "aria-label": "Generalization tier",
        children: C.map((i) =>
          e.jsxs(
            "button",
            {
              type: "button",
              role: "tab",
              "aria-selected": a === i,
              className: "seg-btn tier-btn",
              onClick: () => w(i),
              children: [
                e.jsx("span", { className: "swatch", style: { background: t.tiers[i] } }),
                i,
                e.jsx("span", { className: "tier-btn-name", children: le[i].short }),
              ],
            },
            i,
          ),
        ),
      }),
      e.jsxs("div", {
        className: "tiers",
        children: [
          e.jsx("div", { children: e.jsx(Fe, { tier: a }) }),
          e.jsxs("div", {
            children: [
              e.jsxs("div", {
                className: "tiers-def",
                "aria-live": "polite",
                children: [
                  e.jsx("p", { className: "tiers-def-name", children: j.verbatim }),
                  e.jsx("p", { className: "tiers-def-plain", children: j.plain }),
                ],
              }),
              e.jsx("ul", {
                className: "tier-list",
                "aria-label": `Share of recording time withheld as ${a}`,
                children: s.map((i) => {
                  const b = i.tier_fractions[a],
                    c = b === null ? (P(i) ? "whole dataset" : "n/a") : Q(b, 0);
                  return e.jsxs(
                    "li",
                    {
                      children: [
                        e.jsx("span", { className: "tier-name", title: i.display_name, children: i.short_label }),
                        e.jsx("span", {
                          className: "tier-track",
                          "aria-hidden": "true",
                          children: e.jsx("i", {
                            style: { width: `${(b ?? 0) * 100}%`, background: t.tiers[a] },
                          }),
                        }),
                        e.jsx("span", { className: "tier-val", children: c }),
                      ],
                    },
                    i.id,
                  );
                }),
              }),
            ],
          }),
        ],
      }),
    ],
  });
}
const se = 320,
  Oe = 22,
  Ge = 5e3; // every example shows the same 5 s
/* example raster of one dataset: titled "Example data", 5 s of spikes, per-unit mean rate at the right */
function Be({ datasets: s, fixedId: t }) {
  var G;
  const h = q(),
    [a, d] = f.useState(t ?? ((G = s[0]) == null ? void 0 : G.id) ?? "");
  f.useEffect(() => {
    t ? d(t) : !a && s[0] && d(s[0].id);
  }, [t, s, a]);
  const { data: l, loading: y, error: w } = ae(a ? `examples/rasters/${a}.json` : null),
    [b, c] = f.useState(null),
    [g, n] = f.useState(null),
    r = Math.min(Ge, (l == null ? void 0 : l.duration_ms) ?? Ge);
  f.useEffect(() => {
    (c(null), n(null));
  }, [a]);
  const u = f.useMemo(() => {
      if (!l) return null;
      const m = l.unit_ids
          .map((R, H) => H)
          .sort((R, H) => (l.mean_rate_hz[H] ?? 0) - (l.mean_rate_hz[R] ?? 0)),
        k = { unitIds: m.map((R) => l.unit_ids[R]), times: m.map((R) => l.times[R] ?? []) },
        E = m.map((R) => l.mean_rate_hz[R] ?? 0);
      return { spikes: k, rates: E };
    }, [l]),
    M = s.find((m) => m.id === a),
    S = M ? V(h, M.id) : void 0,
    T = (u == null ? void 0 : u.spikes.unitIds.length) ?? 0,
    L = se - Oe,
    D = T ? L / T : L,
    Z = u ? Math.max(1, ...u.rates) : 1,
    p = [0, r],
    z = b && u ? u.spikes.unitIds.indexOf(b) : -1,
    U =
      z >= 0 && u
        ? `${b} · ${(u.rates[z] ?? 0).toFixed(1)} Hz`
        : g !== null
          ? `t = ${Math.round(g)} ms`
          : `${T} units`,
    syn = fs(l, w) === "synthetic";
  /* the example can show more units than a typical session has (C4: about 5), so the caption gives both counts */
  const typ = l ? `${l.typical_units_per_session.toLocaleString("en-US")} units` : "";
  return e.jsx(B, {
    className: "rg",
    title: "Example data",
    controls: w
      ? void 0
      : e.jsx("span", { className: "rg-readout", "aria-live": "polite", children: U }),
    caption: l
      ? syn
        ? `Synthetic raster: ${l.n_units_shown} units matched to typical session firing rates (mean ${l.target_mean_rate_hz} Hz; typical session has ${typ}), sorted by rate.`
        : `${r / 1e3} s of one recorded session, units sorted by firing rate.`
      : void 0,
    children: w
      ? e.jsx("div", { className: "cf-pending", children: "No example raster is available for this dataset." })
      : e.jsxs(e.Fragment, {
          children: [
            e.jsxs("div", {
              className: "rg-wrap",
              children: [
                y || !u
                  ? e.jsx("div", { className: "chart-skeleton", style: { height: se }, "aria-busy": "true" })
                  : e.jsx(we, {
                      spikes: u.spikes,
                      window: p,
                      height: se,
                      highlightUnit: b,
                      cursor: g,
                      showAxis: !0,
                      onHoverUnit: (m) => c(m),
                      onHoverTime: (m) => n(m),
                      ariaLabel: `${syn ? "Synthetic spike" : "Spike"} raster of ${T} units from ${(M == null ? void 0 : M.display_name) ?? a}, ${p[0]} to ${p[1]} ms`,
                    }),
                u
                  ? e.jsxs("svg", {
                      className: "rg-hist",
                      width: 92,
                      height: se,
                      "aria-label": "Mean firing rate per unit",
                      role: "img",
                      children: [
                        u.rates.map((m, k) =>
                          e.jsxs(
                            "g",
                            {
                              children: [
                                e.jsx("rect", {
                                  className: "bar",
                                  x: 0,
                                  y: k * D + 0.5,
                                  width: Math.max(1, (m / Z) * 60),
                                  height: Math.max(1, D - 1),
                                  fill: S,
                                  opacity: z === -1 || z === k ? 0.9 : 0.3,
                                }),
                                e.jsx("rect", {
                                  className: "row-hit",
                                  x: 0,
                                  y: k * D,
                                  width: 92,
                                  height: D,
                                  onMouseEnter: () => c(u.spikes.unitIds[k] ?? null),
                                  onMouseLeave: () => c(null),
                                }),
                              ],
                            },
                            k,
                          ),
                        ),
                        e.jsx("line", { className: "axis-line", x1: 0, y1: L + 0.5, x2: 60, y2: L + 0.5 }),
                        e.jsx("text", { x: 0, y: L + 15, children: "0" }),
                        e.jsxs("text", {
                          x: 60,
                          y: L + 15,
                          textAnchor: "end",
                          children: [Z.toFixed(0), " Hz"],
                        }),
                      ],
                    })
                  : null,
              ],
            }),
          ],
        }),
  });
}
const _ = {
  title: "Datasets",
  lede: "Ten public spike-sorted datasets: seven for training, three held out entirely for cross-source testing.",
};
function be() {
  const { data: s, loading: t, error: x } = ae("datasets.json");
  return {
    datasets: f.useMemo(() => {
      if (!s) return [];
      const a = new Map(s.datasets.map((l) => [l.id, l])),
        d = (s.order ?? []).map((l) => a.get(l)).filter((l) => !!l);
      for (const l of s.datasets) d.includes(l) || d.push(l);
      return d;
    }, [s]),
    file: s,
    loading: t,
    error: x,
  };
}
function Ze() {
  const { datasets: s, loading: x, error: h } = be();
  return e.jsxs("article", {
    className: "ds-page",
    children: [
      e.jsxs("header", {
        children: [
          e.jsx("h1", { children: _.title }),
          e.jsx("p", { className: "lede", children: _.lede }),
        ],
      }),
      h
        ? e.jsx(ve, {
            kind: "pending",
            title: "The dataset list failed to load",
            children: e.jsx("p", { children: "Reload the page to try again." }),
          })
        : null,
      e.jsxs("section", {
        "aria-labelledby": "corpus",
        children: [
          e.jsx("h2", { id: "corpus", children: "Corpus" }),
          e.jsxs("p", {
            children: [
              "The datasets hold ",
              e.jsx(A, { id: "corpus.public_spikes", format: "si", digits: 1 }),
              " spikes from ",
              e.jsx(A, { id: "corpus.units" }),
              " units in ",
              e.jsx(A, { id: "corpus.sessions" }),
              " sessions across ",
              e.jsx(A, { id: "corpus.hours" }),
              " of recordings from mice, macaques, and ferrets. All datasets are converted via ",
              e.jsx(I, { id: "brainsets", children: "brainsets" }),
              " into one format so a single tokenizer can train and evaluate across every session. Only spike-sorted single units are included.",
            ],
          }),
          x
            ? e.jsx("div", { className: "chart-skeleton", style: { height: 420 }, "aria-busy": "true" })
            : s.length
              ? e.jsx(B, {
                  caption: "Counts include the training, validation and test splits.",
                  children: e.jsx(Ae, { datasets: s }),
                })
              : null,
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "differences",
        children: [
          e.jsx("h2", { id: "differences", children: "Corpus breakdown" }),
          e.jsxs("p", {
            children: [
              "Two mouse Neuropixels datasets supply most spikes. Macaque array recordings add motor reaching tasks, while the three held-out datasets contribute cerebellum, V4, and ferret auditory cortex. Median session duration spans ",
              e.jsx(A, { id: "corpus.median_duration_range_min" }),
              ", median population size ",
              e.jsx(A, { id: "corpus.median_population_range" }),
              ", and median firing rate ",
              e.jsx(A, { id: "corpus.median_rate_range_hz" }),
              ".",
            ],
          }),
          s.length ? e.jsx(He, { datasets: s }) : null,
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "tiers",
        children: [
          e.jsx("h2", { id: "tiers", children: "Generalization tiers" }),
          e.jsxs("p", {
            children: [
              "Generalization is tested across four nested tiers: time (",
              e.jsx(I, { id: "xt", children: "xT" }),
              "), session (",
              e.jsx(I, { id: "xs", children: "xS" }),
              "), subject (",
              e.jsx(I, { id: "xsub", children: "xSub" }),
              "), and source (",
              e.jsx(I, { id: "xsrc", children: "xSrc" }),
              "). Held-out sources never enter training, testing transfer to unseen probes, regions, and species. The ",
              e.jsx("a", { href: F("evaluation", "generalization"), children: "generalization axis" }),
              " measures ",
              e.jsx(I, { id: "retention-ratio", children: "retention" }),
              " relative to xT.",
            ],
          }),
          s.length ? e.jsx(Pe, { datasets: s }) : null,
        ],
      }),
    ],
  });
}
const ss = Object.freeze(
  Object.defineProperty({ __proto__: null, default: Ze, useDatasets: be }, Symbol.toStringTag, {
    value: "Module",
  }),
);
export { ss as D, Be as R, C as T, describe as a, Q as f, P as i, si as m, ce as n, be as u };
