/* Desiderata map: the figure that links the four desiderata to the seven evaluation axes and their metrics.
   Shown on the Evaluation page (it came from the retired Overview page). Styles: evaluation-Q32rsxm9.css, ".dmap".
   Compiled-JSX style; the import letters mean: T React · e jsx runtime · Y ChartFrame · z href · X useData. */
import { r as T, j as e, C as Y, h as z, b as X } from "./index-Ci_kntPc.js";
const V = {
    single_neuron_recon: "Single-neuron reconstruction",
    population_stats: "Population statistics",
    downstream_decoding: "Downstream decoding",
    downstream_encoding: "Downstream encoding",
    latent_robustness: "Latent structure and robustness",
    generalization: "Generalization",
    compression: "Compression",
  },
  te = {
    single_neuron_recon: "SN recon",
    population_stats: "Pop. stats",
    downstream_decoding: "Decoding",
    downstream_encoding: "Encoding",
    latent_robustness: "Latent rob.",
    generalization: "Generalization",
    compression: "Compression",
  },
  P = 12,
  U = 24,
  ie = 23,
  fe = 14,
  I = 21,
  F = 34;
/* Column geometry of the desiderata map in real pixels, so text keeps its size at every figure width. */
function ge(i) {
  /* minimum widths keep the longest label of each column clear of its box edge, annotation and arrow */
  const b = Math.round(Math.max(210, Math.min(236, i * 0.235))),
    m = Math.round(Math.max(230, Math.min(262, i * 0.26))),
    k = Math.round(Math.max(214, Math.min(240, i * 0.24))),
    p = i - k - 1;
  return { d: { x: 0, w: b }, a: { x: Math.round((b + p - m) / 2), w: m }, m: { x: p, w: k } };
}
function be(i) {
  const [b, m] = T.useState(900);
  return (
    T.useEffect(() => {
      const k = i.current;
      if (!k) return;
      const p = new ResizeObserver((u) => {
        var x;
        const f = Math.floor(((x = u[0]) == null ? void 0 : x.contentRect.width) ?? k.clientWidth);
        f > 0 && m(f);
      });
      return (p.observe(k), m(Math.floor(k.clientWidth) || 900), () => p.disconnect());
    }, [i]),
    b
  );
}
function DesiderataMap() {
  const i = T.useRef(null),
    b = be(i),
    { data: m, loading: k, error: p } = X("metrics.json"),
    [u, f] = T.useState(null),
    [x, M] = T.useState(null),
    d = u ?? x,
    a = T.useMemo(() => {
      if (!m) return null;
      const s = m.axes,
        t = Object.entries(m.desiderata).map(([S, L]) => ({ id: S, label: L })),
        r = m.metrics.filter((S) => S.has_demo),
        y = m.metrics.filter((S) => S.code_category !== "composite"),
        g = new Map();
      for (const S of s) g.set(S, []);
      for (const S of r) (g.get(S.axis) ?? g.set(S.axis, []).get(S.axis)).push(S);
      const C = new Map();
      for (const S of s)
        C.set(S, new Set(y.filter((L) => L.axis === S).flatMap((L) => L.desiderata.map(String))));
      let E = P + U;
      const G = new Map(),
        O = new Map();
      /* every axis gets a block at least as tall as its own node, so neighbouring axis nodes never touch */
      for (const S of s) {
        const L = g.get(S) ?? [],
          re = Math.max(L.length * ie, F),
          de = (re - L.length * ie) / 2;
        (L.forEach((q, oe) => G.set(q.id, E + de + oe * ie + (ie - I) / 2)),
          O.set(S, E + re / 2),
          (E += re + fe));
      }
      const D = E - fe + P,
        ae = D - 2 * P - U,
        oe = new Map(t.map((S, L) => [S.id, P + U + ((L + 0.5) / t.length) * ae - F / 2]));
      return {
        axes: s,
        desiderata: t,
        metrics: r,
        byAxis: g,
        dOfAxis: C,
        mPos: G,
        aPos: O,
        dPos: oe,
        H: D,
        genAxis: "generalization",
      };
    }, [m]),
    o = T.useMemo(() => {
      var y;
      if (!a || !d) return null;
      const s = new Set(),
        t = new Set(),
        r = new Set();
      if (d.kind === "d") {
        s.add(d.id);
        for (const g of a.axes) (y = a.dOfAxis.get(g)) != null && y.has(d.id) && t.add(g);
        for (const g of a.metrics) g.desiderata.map(String).includes(d.id) && r.add(g.id);
      }
      if (d.kind === "a") {
        t.add(d.id);
        for (const g of a.dOfAxis.get(d.id) ?? []) s.add(g);
        for (const g of a.metrics) (g.axis === d.id || d.id === a.genAxis) && r.add(g.id);
      }
      if (d.kind === "m") {
        const g = a.metrics.find((C) => C.id === d.id);
        if (g) {
          (r.add(g.id), t.add(g.axis), t.add(a.genAxis));
          for (const C of g.desiderata) s.add(String(C));
        }
      }
      return { d: s, a: t, m: r };
    }, [a, d]),
    H = b < 820,
    WD = Math.max(820, Math.min(b, 1100)),
    $ = T.useMemo(() => ge(WD), [WD]),
    n = (s, t, r, y) => {
      const g = (s + r) / 2;
      return `M${s},${t} C${g},${t} ${g},${y} ${r},${y}`;
    },
    l = (s, t) => {
      const r = d && d.kind === s && d.id === t ? " is-origin" : "",
        y = x && x.kind === s && x.id === t ? " is-pinned" : "";
      return (o ? ((s === "d" ? o.d : s === "a" ? o.a : o.m).has(t) ? "is-hot" : "is-dim") : "") + r + y;
    },
    w = (s, t = !1) => `dmap-link ${t ? "is-all" : ""} ${o ? (s ? "is-hot" : "is-dim") : ""}`,
    _ = (s, t) => f({ kind: s, id: t }),
    v = () => f(null),
    N = (s, t) => M((r) => (r && r.kind === s && r.id === t ? null : { kind: s, id: t }));
  return e.jsx(Y, {
    title: "Desiderata, axes and metrics",
    caption:
      "Mapping from desiderata to axes and metrics. Generalization applies across all reconstruction metrics.",
    children: e.jsxs("div", {
      className: "dmap",
      ref: i,
      children: [
        p
          ? e.jsx("div", { className: "cf-pending", children: "The metric list could not be loaded." })
          : k || !a
            ? e.jsx("div", { className: "chart-skeleton", style: { height: 800 }, "aria-busy": "true" })
            : H
              ? e.jsx("div", {
                  className: "dmap-list",
                  children: a.axes.map((s) =>
                    e.jsxs(
                      "div",
                      {
                        className: "dmap-list-axis",
                        children: [
                          e.jsx("h5", { children: V[s] }),
                          e.jsxs("div", {
                            className: "serves",
                            children: [
                              "Serves: ",
                              [...(a.dOfAxis.get(s) ?? [])]
                                .sort()
                                .map((t) => `${t} ${(m == null ? void 0 : m.desiderata[t]) ?? ""}`)
                                .join("; ") || "—",
                              s === a.genAxis ? " · applies to every metric" : "",
                            ],
                          }),
                          (a.byAxis.get(s) ?? []).length
                            ? e.jsx("ul", {
                                children: (a.byAxis.get(s) ?? []).map((t) =>
                                  e.jsx(
                                    "li",
                                    {
                                      children: e.jsx("a", {
                                        href: z("metrics", t.id),
                                        children: t.display_name,
                                      }),
                                    },
                                    t.id,
                                  ),
                                ),
                              })
                            : e.jsx("p", {
                                className: "xs muted",
                                style: { margin: 0 },
                                children:
                                  "Evaluated with task-specific metrics (R², accuracy).",
                              }),
                        ],
                      },
                      s,
                    ),
                  ),
                })
              : e.jsx("svg", {
                  viewBox: `0 0 ${WD} ${a.H}`,
                  role: "group",
                  "aria-label":
                    "Map linking four desiderata to seven evaluation axes and their metrics",
                  children: e.jsxs("g", {
                    transform: "translate(0.5,0.5)",
                    children: [
                      e.jsx("text", {
                        x: $.d.x,
                        y: P + 8,
                        className: "dmap-col-title",
                        children: "Desiderata",
                      }),
                      e.jsx("text", {
                        x: $.a.x,
                        y: P + 8,
                        className: "dmap-col-title",
                        children: "Evaluation axes",
                      }),
                      e.jsx("text", {
                        x: $.m.x,
                        y: P + 8,
                        className: "dmap-col-title",
                        children: "Paper metrics",
                      }),
                      a.axes.flatMap((s) =>
                        [...(a.dOfAxis.get(s) ?? [])].map((t) => {
                          var C;
                          const r = (a.dPos.get(t) ?? 0) + F / 2,
                            y = a.aPos.get(s) ?? 0,
                            g =
                              !!o &&
                              o.d.has(t) &&
                              o.a.has(s) &&
                              ((d == null ? void 0 : d.kind) !== "m" ||
                                s !== a.genAxis ||
                                (((C = a.metrics.find((E) => E.id === (d == null ? void 0 : d.id))) == null
                                  ? void 0
                                  : C.desiderata.map(String).includes(t)) ??
                                  !1));
                          return e.jsx(
                            "path",
                            { d: n($.d.x + $.d.w, r, $.a.x, y), className: w(g) },
                            `${t}-${s}`,
                          );
                        }),
                      ),
                      a.metrics
                        .filter((s) => s.axis !== a.genAxis)
                        .map((s) => {
                          const t = a.aPos.get(a.genAxis) ?? 0,
                            r = (a.mPos.get(s.id) ?? 0) + I / 2,
                            y =
                              !!o &&
                              o.a.has(a.genAxis) &&
                              o.m.has(s.id) &&
                              (d == null ? void 0 : d.kind) !== "d";
                          return e.jsx(
                            "path",
                            { d: n($.a.x + $.a.w, t, $.m.x + 5, r), className: w(y, !0) },
                            `gen-${s.id}`,
                          );
                        }),
                      a.metrics.map((s) => {
                        const t = a.aPos.get(s.axis) ?? 0,
                          r = (a.mPos.get(s.id) ?? 0) + I / 2,
                          y =
                            !!o &&
                            o.m.has(s.id) &&
                            o.a.has(s.axis) &&
                            !(
                              (d == null ? void 0 : d.kind) === "a" &&
                              d.id === a.genAxis &&
                              s.axis !== a.genAxis
                            );
                        return e.jsx(
                          "path",
                          { d: n($.a.x + $.a.w, t, $.m.x + 5, r), className: w(y) },
                          `${s.axis}-${s.id}`,
                        );
                      }),
                      a.desiderata.map((s) => {
                        const t = a.dPos.get(s.id) ?? 0;
                        return e.jsxs(
                          "g",
                          {
                            className: `dmap-node kind-d ${l("d", s.id)}`,
                            transform: `translate(${$.d.x},${Math.round(t)})`,
                            tabIndex: 0,
                            role: "button",
                            "aria-pressed": (x == null ? void 0 : x.kind) === "d" && x.id === s.id,
                            "aria-label": `Desideratum ${s.id}: ${s.label}`,
                            onMouseEnter: () => _("d", s.id),
                            onMouseLeave: v,
                            onFocus: () => _("d", s.id),
                            onBlur: v,
                            onClick: () => N("d", s.id),
                            onKeyDown: (r) => {
                              (r.key === "Enter" || r.key === " ") && (r.preventDefault(), N("d", s.id));
                            },
                            children: [
                              e.jsx("rect", {
                                className: "ring",
                                x: -3,
                                y: -3,
                                width: $.d.w + 6,
                                height: F + 6,
                                rx: 9,
                              }),
                              e.jsx("rect", { className: "bg", width: $.d.w, height: F, rx: 6 }),
                              e.jsxs("text", {
                                x: 12,
                                y: F / 2 + 4,
                                children: [
                                  e.jsx("tspan", { className: "idx", children: s.id }),
                                  e.jsx("tspan", { dx: 9, children: s.label }),
                                ],
                              }),
                            ],
                          },
                          s.id,
                        );
                      }),
                      a.axes.map((s) => {
                        const t = (a.aPos.get(s) ?? 0) - F / 2;
                        return e.jsxs(
                          "g",
                          {
                            className: `dmap-node kind-a ${l("a", s)}`,
                            "data-axis": s,
                            transform: `translate(${$.a.x},${Math.round(t)})`,
                            tabIndex: 0,
                            role: "button",
                            "aria-pressed": (x == null ? void 0 : x.kind) === "a" && x.id === s,
                            "aria-label": `Axis: ${V[s]}`,
                            onMouseEnter: () => _("a", s),
                            onMouseLeave: v,
                            onFocus: () => _("a", s),
                            onBlur: v,
                            onClick: () => N("a", s),
                            onKeyDown: (r) => {
                              (r.key === "Enter" || r.key === " ") && (r.preventDefault(), N("a", s));
                            },
                            children: [
                              e.jsx("rect", {
                                className: "ring",
                                x: -3,
                                y: -3,
                                width: $.a.w + 6,
                                height: F + 6,
                                rx: 9,
                              }),
                              e.jsx("rect", { className: "bg", width: $.a.w, height: F, rx: 6 }),
                              e.jsx("text", { x: 12, y: F / 2 + 4, children: V[s] }),
                              s === a.genAxis
                                ? e.jsx("text", {
                                    x: $.a.w - 12,
                                    y: F / 2 + 4,
                                    textAnchor: "end",
                                    className: "idx",
                                    children: "all metrics",
                                  })
                                : (a.byAxis.get(s) ?? []).length
                                  ? null
                                  : e.jsx("text", {
                                      x: $.a.w - 12,
                                      y: F / 2 + 4,
                                      textAnchor: "end",
                                      className: "idx",
                                      children: "task metrics",
                                    }),
                            ],
                          },
                          s,
                        );
                      }),
                      a.metrics.map((s) => {
                        const t = a.mPos.get(s.id) ?? 0;
                        return e.jsx(
                          "g",
                          {
                            transform: `translate(${$.m.x},${t})`,
                            className: `dmap-node kind-m ${l("m", s.id)}`,
                            children: e.jsxs("a", {
                              href: z("metrics", s.id),
                              "aria-label": `${s.display_name}, open metric page`,
                              onMouseEnter: () => _("m", s.id),
                              onMouseLeave: v,
                              onFocus: () => _("m", s.id),
                              onBlur: v,
                              children: [
                                e.jsx("rect", { className: "bg", width: $.m.w, height: I, rx: 4 }),
                                e.jsx("circle", { cx: 5, cy: I / 2, r: 2.5 }),
                                e.jsx("text", { x: 16, y: I / 2 + 4, children: s.display_name }),
                                e.jsx("text", {
                                  className: "go",
                                  x: $.m.w - 8,
                                  y: I / 2 + 4,
                                  textAnchor: "end",
                                  "aria-hidden": "true",
                                  children: "→",
                                }),
                              ],
                            }),
                          },
                          s.id,
                        );
                      }),
                    ],
                  }),
                }),
        a && (x || !H)
          ? e.jsx("div", {
              className: "dmap-foot",
              children: x
                ? e.jsx("button", {
                    type: "button",
                    className: "btn btn-ghost btn-sm",
                    onClick: () => M(null),
                    children: "Clear highlight",
                  })
                : e.jsx("span", { children: "Click to pin." }),
            })
          : null,
      ],
    }),
  });
}
export { DesiderataMap };
