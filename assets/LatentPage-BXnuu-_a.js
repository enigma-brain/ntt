/* Latent space, a part of the Results page (#results-latent opens it): structure and robustness metrics, and
   robustness to input corruption. */
import { j as e, h as V, b as Z, r as v, C as $, u as B } from "./index-Ci_kntPc.js";
import { E as N, l as U } from "./EChart-BOop5Y2T.js";
import {
  h as Y,
  u as Q,
  n as X,
  i as R,
  t as C,
  c as x,
  L as D,
  b as H,
  d as ee,
  e as O,
  a as L,
  f as z,
  F as te,
  S as se,
  Next,
  AllModels,
  useHidden,
  useMedia,
  cleanLabel,
} from "./results-D8Eewq7m.js";
function ne() {
  const c = Z("table_s2_latent.json"),
    m = Q(),
    s = c.data,
    w = v.useMemo(() => ((s == null ? void 0 : s.rows) ?? []).map((a) => a.tokenizer_id), [s]),
    d = X(w, m),
    /* at full width the four panels share one column of tokenizer names (the first panel carries it) */
    shared = useMedia("(min-width: 1101px)"),
    k = v.useMemo(() => {
      if (!s) return [];
      const a = [...s.rows].reverse(),
        r = s.rows.find((n) => n.tokenizer_id === "poisson_100ms");
      return s.columns.map((n, panelIndex) => {
        const i = r == null ? void 0 : r.values[n.id];
        return {
          tooltip: { trigger: "item", confine: !0 },
          grid: { right: 30, top: 22 },
          xAxis: {
            type: "value",
            min: 0,
            max: 1,
            interval: 0.25,
            axisLabel: { formatter: (p) => (Math.round(p * 4) % 2 === 0 ? String(p) : "") },
          },
          yAxis: {
            type: "category",
            data: a.map((p) => p.label),
            axisLabel: { show: !shared || panelIndex === 0 },
          },
          series: [
            {
              type: "bar",
              name: n.label,
              barMaxWidth: 12,
              data: a.map((p) => ({
                value: p.values[n.id],
                name: p.label,
                itemStyle: { color: d[p.tokenizer_id], borderRadius: [0, 3, 3, 0] },
              })),
              tooltip: {
                formatter: (p) => {
                  const b = p;
                  return C(b.name, [
                    [n.label, x(b.value)],
                    ["Poisson (100 ms)", x(R(i) ? i : null)],
                  ]);
                },
              },
              ...(R(i)
                ? {
                    markLine: {
                      silent: !0,
                      symbol: "none",
                      data: [{ xAxis: i }],
                      lineStyle: { type: "dashed", width: 1.5 },
                      label: { formatter: "Poisson", position: "end" },
                    },
                  }
                : {}),
            },
          ],
        };
      });
    }, [s, d, shared]);
  return e.jsx($, {
    caption:
      "Latent structure and robustness metrics (higher is better). Dashed line: 100 ms Poisson reference; missing bars were not evaluated.",
    children: c.error
      ? e.jsx(D, { error: c.error })
      : s
        ? e.jsx("div", {
            className: `res-grid-4 ${shared ? "is-shared-y" : ""}`,
            children: s.columns.map((a, r) =>
              e.jsxs(
                "div",
                {
                  className: "res-panel",
                  children: [
                    e.jsx("div", { className: "res-panel-title", children: e.jsx("span", { children: a.label }) }),
                    e.jsx(N, { option: k[r], height: 270, ariaLabel: `${a.label} per tokenizer` }),
                  ],
                },
                a.id,
              ),
            ),
          })
        : e.jsx(H, { height: 300 }),
  });
}
const f = {
    drop_and_add: { label: "Drop and add spikes", x: "fraction of spikes", unit: "" },
    drop_neurons: { label: "Remove neurons (not scored)", x: "fraction of neurons", unit: "" },
    jitter: { label: "Jitter 20% of spikes", x: "max jitter", unit: " ms" },
    window_shift: { label: "Shift the window", x: "max shift", unit: " ms" },
  },
  A = "latent-corruption";
function F(c) {
  if (!c) return null;
  const m = c.fraction ?? c.max_shift_ms ?? c.k_ms;
  if (m === void 0) return null;
  const s = typeof m == "number" ? m : parseFloat(String(m));
  return Number.isFinite(s) ? s : null;
}
function re() {
  const c = ee(),
    m = B(),
    [s, w] = v.useState("eps"),
    [d, k] = v.useState(null),
    [hid, toggle] = useHidden();
  v.useEffect(() => {
    U().then((r) => r.connect(A));
  }, []);
  const u = v.useMemo(() => {
      const r = c.data;
      if (!r) return null;
      const n = Object.values(r.columns).filter(
          (t) =>
            t.block === "robustness" &&
            t.base_metric === "robustness_input" &&
            t.corruption_type &&
            t.corruption_type !== "permute_neurons",
        ),
        i = new Map();
      for (const t of n) {
        const l = F(t.corruption_params);
        if (l === null) continue;
        const o = t.corruption_type;
        (i.has(o) || i.set(o, []), i.get(o).push({ id: t.id, sev: l }));
      }
      for (const t of i.values()) t.sort((l, o) => l.sev - o.sev);
      const p = r.rows.filter((t) => n.some((l) => t.metrics[l.id])),
        b = [...new Set(p.map((t) => t.family_slug))].sort((t, l) => O(t) - O(l)),
        q = (t) => (s === "eps" ? t : 1 / (1 + t)),
        T = Object.keys(f).filter((t) => i.has(t)),
        G = T.map((t) => {
          const l = i.get(t);
          return {
            tooltip: { trigger: "item", confine: !0 },
            xAxis: {
              type: "value",
              name: `${f[t].x}${f[t].unit}`,
              nameLocation: "middle",
              min: 0,
              /* ticks at the tested severities instead of automatic ones that get thinned unevenly */
              axisLabel: { customValues: [0, ...l.map((g) => g.sev)].filter((g, S, P) => P.indexOf(g) === S) },
              axisTick: { customValues: [0, ...l.map((g) => g.sev)].filter((g, S, P) => P.indexOf(g) === S) },
              splitLine: { show: !1 },
            },
            yAxis: {
              type: "value",
              name: s === "eps" ? "ε (latent MSE)" : "s = 1 / (1 + ε)",
              nameLocation: "middle",
              ...(s === "soft" ? { min: 0, max: 1 } : {}),
            },
            series: p.filter((o) => !hid.has(o.family_slug)).map((o) => {
              const M = d && d !== o.family_slug,
                _ = L(m, o.family_slug);
              return {
                type: "line",
                name: o.title ? cleanLabel(o.title) : "Tokenizer",
                symbolSize: 6,
                symbol: "circle",
                data: l.map((g) => {
                  const S = o.metrics[g.id];
                  return [g.sev, S ? q(S.mean) : null];
                }),
                lineStyle: { width: d === o.family_slug ? 2.5 : 1.5, color: _, opacity: M ? 0.08 : 0.6 },
                itemStyle: { color: _, opacity: M ? 0.08 : 0.8 },
                emphasis: { focus: "series", lineStyle: { width: 3, opacity: 1 } },
                tooltip: {
                  formatter: (g) => {
                    var E;
                    const P = g.value[0],
                      h = o.metrics[((E = l.find((W) => W.sev === P)) == null ? void 0 : E.id) ?? ""];
                    return C(
                      o.title ? cleanLabel(o.title) : "Tokenizer",
                      [
                        [z(o.family_slug), o.regime_short],
                        [`${f[t].x}`, `${P}${f[t].unit}`],
                        ["ε (latent MSE)", x((h == null ? void 0 : h.mean) ?? null)],
                        ["soft retention", x(h ? 1 / (1 + h.mean) : null)],
                      ],
                      _,
                    );
                  },
                },
              };
            }),
          };
        });
      return { options: G, types: T, fams: b };
    }, [c.data, s, d, m, hid]);
  return e.jsx($, {
    caption:
      "One curve per tokenizer, colored by family. ε is the mean squared latent shift normalized by clean token variance (pooled across tokens and dimensions). Soft retention is 1 / (1 + ε).",
    controls: e.jsx(se, {
      label: "Y axis",
      value: s,
      onChange: w,
      options: [
        { id: "eps", label: "ε" },
        { id: "soft", label: "1 / (1 + ε)" },
      ],
    }),
    children: c.error
      ? e.jsx(D, { error: c.error })
      : u
        ? e.jsxs(e.Fragment, {
            children: [
              e.jsx("div", {
                className: "res-grid-4",
                children: u.types.map((r, n) =>
                  e.jsxs(
                    "div",
                    {
                      className: "res-panel",
                      children: [
                        e.jsx("div", {
                          className: "res-panel-title",
                          children: e.jsx("span", { children: f[r].label }),
                        }),
                        e.jsx(N, {
                          option: u.options[n],
                          height: 230,
                          group: A,
                          ariaLabel: `${f[r].label}: latent displacement versus severity`,
                        }),
                      ],
                    },
                    r,
                  ),
                ),
              }),
              e.jsx(te, { slugs: u.fams, shape: "line", active: d, onHover: k, hidden: hid, onToggle: toggle }),
            ],
          })
        : e.jsx(H, { height: 420 }),
  });
}
function ue() {
  return e.jsxs("div", {
    className: "res-part",
    children: [
      e.jsx(Y, { topic: "latent" }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "latent-structure", children: "Latent structure and robustness" }),
          e.jsx("p", {
            children:
              "Four metrics evaluate token geometry directly: population RSA, repeat-trial SNR, window-shift robustness, and spike-jitter robustness. The 100 ms Poisson reference leads population RSA and repeat SNR; PCA (1 s tokens) matches or exceeds it on both robustness metrics. Among learned models, LDNS-Perceiver scores closest on RSA and robustness but has the lowest repeat SNR.",
          }),
          e.jsx(ne, {}),
        ],
      }),
      e.jsxs("section", {
        children: [
          e.jsx("h4", { id: "latent-robustness", children: "Robustness to input corruption" }),
          e.jsx("p", {
            children:
              "Corruption robustness measures normalized latent displacement ε under three perturbations: window shifts up to 3 ms, 1 ms jitter on 20% of spikes, and 2% spike drop/add. Additional severities and neuron dropout are shown for reference and excluded from the composite. Across tokenizers, a few-millisecond window shift perturbs tokens more than 5% spike drop/add.",
          }),
          e.jsx(re, {}),
        ],
      }),
      e.jsxs(Next, {
        children: [
          "Metric definition: ",
          e.jsx("a", { href: V("metrics", "latent_robustness"), children: "latent robustness" }),
          " · ",
          e.jsx(AllModels, {}),
        ],
      }),
    ],
  });
}
export { ue as default };
