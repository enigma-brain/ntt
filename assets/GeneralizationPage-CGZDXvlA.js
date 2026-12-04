/* Generalization, a part of the Results page (#results-generalization opens it): retention per held-out tier
   and per tokenizer of the zoo. In the code a "run" is one trained tokenizer of the result export. */
import { b as P, j as e, h as V, r as z, u as N, T as R, C as A, N as Num } from "./index-Ci_kntPc.js";
import { E as Z } from "./EChart-BOop5Y2T.js";
import {
  h as B,
  i as y,
  j as J,
  k as q,
  t as M,
  c as j,
  L as C,
  b as E,
  S as U,
  a as $,
  u as X,
  l as O,
  H as D,
  m as Y,
  Next,
  PaperLink,
  HELD_OUT_TIERS,
} from "./results-D8Eewq7m.js";
const h = HELD_OUT_TIERS,
  SCOPES = [
    { id: "single_neuron", label: "Single-neuron", group: "Single-neuron tokenizers, 100 ms tokens" },
    { id: "population", label: "Population", group: "Population tokenizers" },
    { id: "one_second", label: "1 s tokens", group: "Single-neuron tokenizers, 1 s tokens (separate cohort)" },
  ],
  Y_MIN = 0.6,
  ACRONYMS = { acg: "ACG", ccg: "CCG", isi: "ISI", cv: "CV", cv2: "CV2", f1: "F1" };
/* "acg_correlation_10ms" -> "ACG correlation (10 ms)" */
function metricLabel(id) {
  const m = id.match(/^(.*)_(\d+)ms$/),
    words = (m ? m[1] : id).split("_").map((w) => ACRONYMS[w] ?? w),
    name = words.join(" ");
  return `${name.charAt(0).toUpperCase()}${name.slice(1)}${m ? ` (${m[2]} ms)` : ""}`;
}
/* Box and strip plot: one dot per tokenizer and tier. */
function ie({ runs: o, loading: s, error: l }) {
  const c = N(),
    [u, f] = z.useState("single_neuron"),
    x = z.useMemo(() => o.filter((r) => r.scope === u), [o, u]),
    b = z.useMemo(() => {
      const r = h.map((i) => J(x.map((a) => a.tiers[i]).filter(y))),
        g = h.flatMap((i) =>
          x
            .filter((a) => y(a.tiers[i]))
            .map((a) => ({
              value: [h.indexOf(i) + q(a.run) * 0.22, Math.max(Y_MIN, a.tiers[i])],
              name: a.title,
              tier: i,
              raw: a.tiers[i],
            })),
        );
      return {
        tooltip: { trigger: "item", confine: !0 },
        xAxis: [
          {
            type: "category",
            data: h.map((i) => i),
            name: "held-out tier",
            nameLocation: "middle",
          },
          { type: "value", min: -0.5, max: 2.5, show: !1 },
        ],
        yAxis: {
          type: "value",
          name: "retention",
          nameLocation: "middle",
          min: Y_MIN,
          max: 1,
        },
        series: [
          {
            type: "boxplot",
            name: "Distribution",
            data: r.map((i, a) => ({
              value: i ?? [],
              itemStyle: { borderColor: c.tiers[h[a]], borderWidth: 1.5 },
            })),
            boxWidth: ["35%", "45%"],
            tooltip: {
              formatter: (i) => {
                const a = i,
                  p = h[a.dataIndex];
                return M(
                  R[p],
                  [
                    ["min", j(a.value[1] ?? null, 2)],
                    ["Q1", j(a.value[2] ?? null, 2)],
                    ["median", j(a.value[3] ?? null, 2)],
                    ["Q3", j(a.value[4] ?? null, 2)],
                    ["max", j(a.value[5] ?? null, 2)],
                    ["tokenizers", String(x.filter((t) => y(t.tiers[p])).length)],
                  ],
                  c.tiers[p],
                );
              },
            },
          },
          ...h.map((i) => ({
            type: "scatter",
            name: R[i],
            xAxisIndex: 1,
            symbolSize: 8,
            itemStyle: { color: c.tiers[i], opacity: 0.75 },
            data: g.filter((a) => a.tier === i),
            tooltip: {
              formatter: (a) => M(a.name, [[`retention, ${i}`, j(a.data.raw, 3)]], c.tiers[i]),
            },
          })),
          {
            type: "line",
            name: "ref",
            xAxisIndex: 1,
            data: [],
            markLine: {
              silent: !0,
              symbol: "none",
              data: [{ yAxis: 1 }],
              label: { formatter: "no loss", position: "insideEndBottom" },
              lineStyle: { type: "dashed", width: 1 },
            },
          },
        ],
      };
    }, [x, c]);
  return e.jsx(A, {
    caption:
      "Reconstruction retention by tier (one dot per tokenizer; geometric mean across shared metrics). Dashed line = 1.0 (no loss).",
    controls: e.jsx(U, {
      label: "Tokenizers",
      value: u,
      onChange: f,
      options: SCOPES.map((r) => ({ id: r.id, label: r.label })),
    }),
    children: l
      ? e.jsx(C, { error: l })
      : s
        ? e.jsx(E, { height: 340 })
        : e.jsx(Z, { option: b, height: 340, ariaLabel: "Box and strip plot of retention per tier" }),
  });
}
/* Heat table: one row per tokenizer; a click opens the retention of each reconstruction metric. */
function ae({ runs: o, loading: s, error: l }) {
  const c = N(),
    [f, x] = z.useState(null),
    g = [
      ...h.map((t) => ({ id: t, label: R[t], sub: t })),
      { id: "G", label: "Score", title: "Generalization score" },
    ],
    i = SCOPES.flatMap((sc) =>
      o
        .filter((t) => t.scope === sc.id)
        .map((t) => ({
          id: t.run,
          label: t.title,
          group: sc.group,
          swatch: $(c, t.family_slug),
          values: { ...t.tiers, G: t.score },
          direction: "higher",
        })),
    ),
    a = z.useMemo(() => {
      const t = f ? o.find((d) => d.run === f) : null;
      return t
        ? {
            label: t.title,
            rows: t.metrics.map(([d, , xs, xsub, xsrc]) => ({
              id: d,
              label: metricLabel(d),
              direction: "higher",
              values: { xS: xs, xSub: xsub, xSrc: xsrc },
            })),
          }
        : null;
    }, [f, o]);
  return e.jsx(A, {
    caption:
      "Per-tokenizer retention across held-out tiers (geometric mean over shared reconstruction metrics) and overall generalization score.",
    children: l
      ? e.jsx(C, { error: l })
      : s
        ? e.jsx(E, { height: 320 })
        : e.jsxs(e.Fragment, {
            children: [
              e.jsx(D, {
                cols: g,
                rows: i,
                normalize: "fixed",
                fixedRange: [0.7, 1],
                ramp: c.sequential,
                digits: 3,
                sortable: !0,
                rowHeader: "Tokenizer",
                groupLabels: Object.fromEntries(SCOPES.map((t) => [t.group, t.group])),
                onRowClick: (t) => x((m) => (m === t ? null : t)),
                selectedRow: f,
                ariaLabel: "Retention by tokenizer and tier",
              }),
              a
                ? e.jsxs("div", {
                    style: { marginTop: 10 },
                    children: [
                      e.jsxs("div", {
                        className: "res-panel-title is-row",
                        children: [
                          e.jsxs("span", { children: ["Retention per metric: ", a.label] }),
                          e.jsx("button", {
                            type: "button",
                            className: "btn btn-ghost btn-sm",
                            onClick: () => x(null),
                            children: "Close",
                          }),
                        ],
                      }),
                      e.jsx(D, {
                        cols: h.map((t) => ({ id: t, label: t, title: R[t] })),
                        rows: a.rows,
                        normalize: "fixed",
                        fixedRange: [0.5, 1],
                        ramp: c.sequential,
                        digits: 3,
                        rowHeader: "Metric",
                        compact: !0,
                        ariaLabel: `Per-metric retention for ${a.label}`,
                      }),
                    ],
                  })
                : e.jsx("p", { className: "heat-note", children: "Select a row for per-metric retention." }),
            ],
          }),
  });
}
function ce() {
  const o = P("generalization_runs.json"),
    l = z.useMemo(() => (o.data ? o.data.runs : []), [o.data]),
    c = o.loading,
    u = o.error,
    sn = l.filter((t) => t.scope === "single_neuron"),
    lowest = sn.filter((t) => t.tiers.xSrc < Math.min(t.tiers.xS, t.tiers.xSub)).length;
  return e.jsxs("div", {
    className: "res-part",
    children: [
      e.jsx(B, { topic: "generalization" }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "generalization-tiers", children: "Retention per held-out tier" }),
          e.jsxs("p", {
            children: [
              "Retention compares each held-out tier (xS session, xSub subject, xSrc dataset) to the in-session held-out-time (xT) baseline. Across all ",
              e.jsx(Num, { id: "zoo.n_runs_viewer" }),
              " tokenizers, median retention is ",
              e.jsx(Num, { id: "generalization.median_retention.xS" }),
              " on held-out sessions (xS) and ",
              e.jsx(Num, { id: "generalization.median_retention.xSub" }),
              " on held-out subjects (xSub), dropping to ",
              e.jsx(Num, { id: "generalization.median_retention.xSrc" }),
              " on unseen datasets (xSrc; mean cross-source generalization ",
              e.jsx(Num, { id: "generalization.mean_xsrc" }),
              " ± ",
              e.jsx(Num, { id: "generalization.sd_xsrc" }),
              ", n = 47). Scaling training data closes most of the cross-source gap by the medium corpus size (",
              e.jsx(PaperLink, { file: "tokenizer/fig3.png", children: "Figure 3 of the paper" }),
              ").",
            ],
          }),
          e.jsx(ie, { runs: l, loading: c, error: u }),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "generalization-tokenizers", children: "Retention by tokenizer" }),
          sn.length
            ? e.jsx("p", {
                children: `Held-out sources (xSrc) give the lowest retention for ${lowest} of ${sn.length} single-neuron 100 ms tokenizers. For population tokenizers, held-out sessions and subjects drop about as much as unseen sources.`,
              })
            : null,
          e.jsx(ae, { runs: l, loading: c, error: u }),
        ],
      }),
      e.jsxs(Next, {
        children: [
          "Metric definition: ",
          e.jsx("a", { href: V("metrics", "generalization"), children: "generalization" }),
          " · Split details: ",
          e.jsx("a", { href: V("datasets"), children: "Datasets" }),
        ],
      }),
    ],
  });
}
export { ce as default };
