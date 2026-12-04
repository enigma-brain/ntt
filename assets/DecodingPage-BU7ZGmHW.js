/* Decoding, a part of the Results page (#results-decoding opens it): the temporal decoder on frozen tokens,
   and linear probes. */
import { j as e, N as m, h as S, b as f, u as k, r as c, C as x } from "./index-Ci_kntPc.js";
import { E as v } from "./EChart-BOop5Y2T.js";
import {
  h as L,
  c as _,
  L as y,
  b as j,
  u as M,
  n as R,
  H as T,
  S as F,
  a as C,
  Next,
  AllModels,
  PaperLink,
  Legend,
  Scroll,
  useHidden,
} from "./results-D8Eewq7m.js";
function Y() {
  const l = f("poyo_means.json"),
    i = k(),
    r = l.data,
    [hid, toggle] = useHidden(),
    [hov, setHov] = c.useState(null),
    p = (o) => C(i, o),
    u = c.useMemo(
      () =>
        r
          ? r.panels.map((o) => {
              const n = o.conditions.length > 2,
                d = o.conditions.map((a) =>
                  typeof a.x == "number"
                    ? String(a.x)
                    : a.x === "half"
                      ? "Half data"
                      : a.x === "full"
                        ? "Full data"
                        : "Four sessions",
                ),
                b = o.conditions.flatMap((a) => Object.values(a.values)),
                h = (a) => Math.round(a * 100) / 100,
                /* same zoom as before, with both ends of the axis on a tick (no 0.92 above 0.9, no 0.35 under 0.4) */
                g0 = Math.floor(Math.min(...b) * 10) / 10 - 0.05,
                t0 = Math.min(1, Math.ceil(Math.max(...b) * 10) / 10),
                step = t0 - g0 > 0.4 ? 0.1 : 0.05,
                g = h(Math.floor(g0 / step + 1e-9) * step),
                t1 = h(Math.ceil(t0 / step - 1e-9) * step),
                t = t1 - Math.max(...b) < step * 0.2 && t1 < 1 ? h(t1 + step) : t1;
              return {
                tooltip: { trigger: "axis", confine: !0, valueFormatter: (a) => _(Number(a), 3) },
                xAxis: {
                  type: "category",
                  data: d,
                  name: o.x_label,
                  nameLocation: "middle",
                  boundaryGap: !0,
                },
                yAxis: {
                  type: "value",
                  name: o.y_label,
                  nameLocation: "middle",
                  min: g,
                  max: t,
                  interval: step,
                },
                series: r.methods.filter((a) => !hid.has(a.id)).map((a) => ({
                  type: n ? "line" : "scatter",
                  name: a.label,
                  symbolSize: n ? 8 : 12,
                  showSymbol: !0,
                  lineStyle: { color: p(a.color_key), opacity: hov && hov !== a.id ? 0.25 : 1 },
                  itemStyle: { color: p(a.color_key), opacity: hov && hov !== a.id ? 0.25 : 1 },
                  data: o.conditions.map((z) => z.values[a.id] ?? null),
                  emphasis: { focus: "series" },
                })),
              };
            })
          : [],
      [r, i, hid, hov],
    );
  return e.jsx(x, {
    caption: e.jsxs(e.Fragment, {
      children: [
        "Cursor-velocity R² (mean across runs). A: 8 sessions × 2 seeds; B: base-target pairs × 2 seeds; C: 4-session model × 2 seeds; D: 4 held-out sessions × 2 seeds. See ",
        e.jsx(PaperLink, { file: "tokenizer/fig4_poyo_evals.png", children: "Figure 4" }),
        " for protocol. Y-axes are zoomed to the data range.",
      ],
    }),
    children: l.error
      ? e.jsx(y, { error: l.error })
      : r
        ? e.jsxs(e.Fragment, {
            children: [
              e.jsx("div", {
                className: "res-grid-2",
                children: r.panels.map((o, n) => {
                  return e.jsxs(
                    "div",
                    {
                      className: "res-panel",
                      children: [
                        e.jsx("div", {
                          className: "res-panel-title",
                          children: e.jsxs("span", {
                            children: [e.jsx("span", { className: "res-panel-id", children: o.id.toUpperCase() }), o.title],
                          }),
                        }),
                        e.jsx(v, { option: u[n], height: 230, ariaLabel: `Panel ${o.id.toUpperCase()}: ${o.title}` }),
                      ],
                    },
                    o.id,
                  );
                }),
              }),
              e.jsx(Legend, {
                label: "Methods",
                active: hov,
                onHover: setHov,
                hidden: hid,
                onToggle: toggle,
                items: r.methods.map((o) => ({
                  id: o.id,
                  label: o.label,
                  color: p(o.color_key),
                  shape: "dot",
                })),
              }),
            ],
          })
        : e.jsx(j, { height: 520 }),
  });
}
function D() {
  const l = f("table_s4_decoding.json"),
    i = M(),
    r = k(),
    [p, u] = c.useState("heat"),
    [hid, toggle] = useHidden(),
    s = l.data,
    o = c.useMemo(() => ((s == null ? void 0 : s.columns) ?? []).map((t) => t.tokenizer_id), [s]),
    n = R(o, i),
    d = c.useMemo(
      () =>
        ((s == null ? void 0 : s.columns) ?? []).map((t) => ({
          id: t.tokenizer_id,
          label: t.label,
          swatch: n[t.tokenizer_id],
        })),
      [s, n],
    ),
    b = c.useMemo(
      () =>
        ((s == null ? void 0 : s.rows) ?? []).map((t) => ({
          id: `${t.group}-${t.metric_id}`,
          label: t.label,
          sub: t.score,
          group: t.group,
          direction: t.direction,
          values: t.values,
        })),
      [s],
    ),
    h = c.useMemo(
      () =>
        s
          ? {
              tooltip: { trigger: "axis", confine: !0, valueFormatter: (t) => _(Number(t), 2) },
              xAxis: {
                type: "category",
                data: s.rows.map((t) => `${t.label} (${t.score}${t.group === "poyo" ? ", POYO" : ""})`),
                axisLabel: { interval: 0 },
              },
              yAxis: {
                type: "value",
                name: "R² or accuracy",
                nameLocation: "middle",
                min: 0,
                max: 1,
                interval: 0.25,
              },
              series: s.columns.filter((t) => !hid.has(t.tokenizer_id)).map((t) => ({
                type: "bar",
                name: t.label,
                barMaxWidth: 14,
                barGap: "15%",
                itemStyle: { color: n[t.tokenizer_id] },
                data: s.rows.map((a) => a.values[t.tokenizer_id] ?? null),
                markLine: {
                  silent: !0,
                  symbol: "none",
                  data: [{ yAxis: 0 }],
                  lineStyle: { type: "solid", width: 1 },
                  label: { show: !1 },
                },
              })),
            }
          : null,
      [s, n, hid],
    );
  return e.jsx(x, {
    caption:
      "Downstream behavior decoding (R² for regression, accuracy for classification; shaded per row). POYO values are 12-session means from Table 2, not the 8-session Figure 4 split.",
    controls: e.jsx(F, {
      label: "View",
      value: p,
      onChange: u,
      options: [
        { id: "heat", label: "Table" },
        { id: "bars", label: "Bars" },
      ],
    }),
    children: l.error
      ? e.jsx(y, { error: l.error })
      : !s || !h
        ? e.jsx(j, { height: 300 })
        : p === "heat"
          ? e.jsx(T, {
              cols: d,
              rows: b,
              normalize: "row",
              ramp: r.sequential,
              digits: 2,
              rowHeader: "Target",
              /* the paper marks no best value in this table */
              bestInRow: !1,
              groupLabels: s.groups,
              ariaLabel: "Downstream behavior decoding",
            })
          : e.jsxs(e.Fragment, {
              children: [
                e.jsx(Scroll, {
                  children: e.jsx(v, { option: h, height: 340, ariaLabel: "Downstream behavior decoding as grouped bars" }),
                }),
                e.jsx(Legend, {
                  label: "Tokenizers",
                  hidden: hid,
                  onToggle: toggle,
                  items: s.columns.map((t) => ({ id: t.tokenizer_id, label: t.label, color: n[t.tokenizer_id] })),
                }),
              ],
            }),
  });
}
function I() {
  return e.jsxs("div", {
    className: "res-part",
    children: [
      e.jsx(L, { topic: "decoding" }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "decoding-temporal", children: "Temporal decoding from frozen tokens" }),
          e.jsxs("p", {
            children: [
              "A POYO-style decoder trained on reaching sessions (Perich et al., 2018) reaches ",
              e.jsx(m, { id: "poyo.a.full.baseline", digits: 2 }),
              " held-out cursor-velocity R² from raw spike times and ",
              e.jsx(m, { id: "poyo.a.full.single_unit", digits: 2 }),
              " from frozen single-unit tokens (single-session, full data). With multi-session training, single-unit tokens slightly outperform raw spikes.",
            ],
          }),
          e.jsx(Y, {}),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "decoding-probes", children: "Linear probes" }),
          e.jsxs("p", {
            children: [
              "Linear probes on 200 ms frozen token windows decode cursor position and velocity poorly across all tokenizers. Compressed sensing scores lowest on linear velocity decoding (",
              e.jsx(m, { id: "decoding.behavioral_regression_cursor_vel.compressed_sensing_100" }),
              " R²), even though the temporal POYO decoder reaches ",
              e.jsx(m, { id: "decoding.poyo_r2.compressed_sensing_100" }),
              " R² on the same tokens.",
            ],
          }),
          e.jsx(D, {}),
        ],
      }),
      e.jsxs(Next, {
        children: [
          "Metric definition: ",
          e.jsx("a", { href: S("metrics", "downstream_decoding"), children: "decoding" }),
          " · ",
          e.jsx(AllModels, {}),
        ],
      }),
    ],
  });
}
export { I as default };
