import { r as $, j as a, w as R } from "./index-Ci_kntPc.js";
import { l as A, a as B, c as O } from "./d3-BAmWK87L.js";
/* Composite radar. Looks live in ntt-viz.css (.radar-*). The radar draws at the measured width of its box, so
   axis names keep their size and are never clipped; the radius shrinks until every axis name fits.
   A series is { id, label, color, values, shown? }: `values` are drawn; `shown`, when given, holds the text the
   tooltip prints for each axis (for a series whose drawn value is not the value to read, e.g. a log-scaled axis). */
const W = [
    "single_neuron_recon",
    "population_stats",
    "downstream_decoding",
    "downstream_encoding",
    "latent_robustness",
    "generalization",
    "compression",
  ],
  F = {
    single_neuron_recon: "SN recon",
    population_stats: "Pop. stats",
    downstream_decoding: "Decoding",
    downstream_encoding: "Encoding",
    latent_robustness: "Latent",
    generalization: "Generalization",
    compression: "Compression",
  },
  T = W.map((e) => ({ key: e, label: F[e] })),
  TAU = Math.PI * 2;
function useBoxWidth(e, n = 220) {
  const r = $.useRef(null),
    [c, t] = $.useState(e);
  $.useLayoutEffect(() => {
    const h = r.current;
    if (!h) return;
    const o = () => {
      const m = Math.floor(h.getBoundingClientRect().width);
      m > 0 && t((v) => (v === m ? v : m));
    };
    o();
    if (typeof ResizeObserver > "u") return;
    const m = new ResizeObserver(o);
    return (m.observe(h), () => m.disconnect());
  }, []);
  return [r, Math.max(n, Math.min(c, e))];
}
let measureCtx = null,
  measureFont = "";
function textW(e, n = 11.5) {
  const r = String(e);
  try {
    measureCtx ||
      ((measureCtx = document.createElement("canvas").getContext("2d")),
      (measureFont =
        getComputedStyle(document.documentElement).getPropertyValue("--font-body").trim() || "sans-serif"));
    measureCtx.font = `${n}px ${measureFont}`;
    return measureCtx.measureText(r).width;
  } catch {
    return r.length * n * 0.56;
  }
}
function shorten(e, n, r = 11) {
  if (textW(e, r) <= n) return e;
  let c = String(e);
  for (; c.length > 1 && textW(c + "…", r) > n; ) c = c.slice(0, -1);
  return c.trimEnd() + "…";
}
function g(e, n, r, c, t) {
  const h = c[0],
    o = c[1];
  return $.useMemo(() => {
    const m = A().domain([h, o]).range([0, r]).clamp(!0);
    return { r: (v) => m(v), angle: (v) => (v / t) * TAU, R: r, cx: e / 2, cy: n / 2, w: e, h: n };
  }, [e, n, r, h, o, t]);
}
/* the largest radius at which every axis name still fits inside a box of width e; G is the distance of a
   name from the outer ring, m the margin kept at the box edge */
function fitRadius(e, n, r, G = 16, m = 4) {
  let c = r;
  return (
    n.forEach((t, h) => {
      const o = Math.abs(Math.sin((h / n.length) * TAU));
      o >= 0.2 && (c = Math.min(c, (e / 2 - textW(t.label) - m) / o - G));
    }),
    Math.max(56, c)
  );
}
/* one direct label per series, in the gap between two spokes where that series stands out most and the
   label has room; a leader line ties it to its outline */
function placeLabels(e, n, r, c) {
  const t = TAU / n,
    h = (i) => {
      const j = r.r(i);
      return Number.isFinite(j) ? j : 0;
    },
    o = (i, j) => {
      const d = h(i.values[j]),
        b = h(i.values[(j + 1) % n]);
      return d + b > 0 ? (2 * d * b * Math.cos(t / 2)) / (d + b) : 0;
    },
    m = [];
  e.forEach((i, j) => {
    const d = textW(i.label, 11);
    for (let b = 0; b < n; b++) {
      const N = (b + 0.5) * t,
        l = Math.abs(Math.sin(N)),
        u = l < 0.2 ? c - 16 : c / 2 - l * (r.R + 12) - 6,
        p = o(i, b),
        x = Math.max(0, ...e.filter((_, f) => f !== j).map((_) => o(_, b)));
      m.push({ i: j, j: b, angle: N, room: u, r: p, score: p - x - (d > u ? 400 * (1 - u / d) : 0) });
    }
  });
  m.sort((i, j) => j.score - i.score);
  const v = {},
    S = new Set(),
    I = new Set();
  for (const i of m)
    S.has(i.i) ||
      I.has(i.j) ||
      (S.add(i.i), I.add(i.j), i.room >= 48 && (v[e[i.i].id] = { angle: i.angle, r: i.r, room: i.room }));
  return v;
}
function I({ g: e, axes: n, floor: r, ceiling: c, range: t, compact: m, off: G = 16 }) {
  const v = [...new Set([t[1], c, r, ...(t[0] < r ? [(t[0] + r) / 2] : [])])];
  return a.jsxs("g", {
    className: "radar-frame",
    children: [
      v.map((i) =>
        a.jsx(
          "circle",
          {
            cx: e.cx,
            cy: e.cy,
            r: e.r(i),
            className: `radar-ring ${i === r ? "radar-ring-floor" : i === c ? "radar-ring-ceiling" : i === t[1] ? "radar-ring-outer" : ""}`,
          },
          i,
        ),
      ),
      n.map((i, j) => {
        const d = e.angle(j) - Math.PI / 2,
          b = e.cx + Math.cos(d) * e.R,
          N = e.cy + Math.sin(d) * e.R,
          l = e.cx + Math.cos(d) * (e.R + G),
          u = e.cy + Math.sin(d) * (e.R + G),
          p = Math.abs(Math.cos(d)) < 0.2 ? "middle" : Math.cos(d) > 0 ? "start" : "end";
        return a.jsxs(
          "g",
          {
            children: [
              a.jsx("line", { x1: e.cx, y1: e.cy, x2: b, y2: N, className: "radar-spoke" }),
              m
                ? null
                : a.jsx("text", {
                    x: l,
                    y: u,
                    textAnchor: p,
                    dominantBaseline: "middle",
                    className: "radar-axis-label",
                    children: i.label,
                  }),
            ],
          },
          i.key,
        );
      }),
    ],
  });
}
/* ring names, drawn above the series so a fill never hides them */
function K({ g: e, floor: n, ceiling: r, floorLabel: c, ceilingLabel: t }) {
  return a.jsxs("g", {
    className: "radar-ring-labels",
    children: [
      a.jsxs("text", {
        x: e.cx + 5,
        y: e.cy - e.r(n) - 4,
        className: "radar-ring-label",
        children: [c, " (", n, ")"],
      }),
      a.jsxs("text", {
        x: e.cx + 5,
        y: e.cy - e.r(r) - 4,
        className: "radar-ring-label",
        children: [t, " (", r, ")"],
      }),
    ],
  });
}
function S({ g: e, s: n, dim: r, active: c, onEnter: t, onLeave: h, n: o, label: m, front: v }) {
  const i = $.useMemo(
      () =>
        B()
          .angle((l, u) => e.angle(u))
          .radius((l) => e.r(l))
          .curve(O)(n.values.slice(0, o)) ?? "",
      [e, n.values, o],
    ),
    j = n.values.slice(0, o).map((l, u) => {
      const p = e.angle(u) - Math.PI / 2,
        x = e.r(l);
      return a.jsx(
        "circle",
        { cx: Math.cos(p) * x, cy: Math.sin(p) * x, r: c ? 4 : 3, fill: n.color, className: "radar-dot" },
        u,
      );
    });
  if (v)
    return a.jsxs("g", {
      className: "radar-series is-front",
      transform: `translate(${e.cx},${e.cy})`,
      "aria-hidden": !0,
      children: [
        a.jsx("path", { d: i, fill: "none", stroke: n.color, strokeWidth: 2.5, className: "radar-poly" }),
        j,
      ],
    });
  let d = null;
  if (m) {
    const l = m.angle - Math.PI / 2,
      u = Math.cos(l),
      p = Math.sin(l),
      x = Math.min(m.r + 4, e.R + 4),
      _ = e.R + 7,
      f = e.R + 11,
      C = Math.abs(u) < 0.2;
    d = a.jsxs("g", {
      className: "radar-direct-label",
      children: [
        _ > x
          ? a.jsx("line", {
              x1: u * x,
              y1: p * x,
              x2: u * _,
              y2: p * _,
              stroke: n.color,
              className: "radar-leader",
            })
          : null,
        a.jsx("circle", { cx: u * m.r, cy: p * m.r, r: 2.25, fill: n.color, className: "radar-leader-dot" }),
        a.jsx("text", {
          x: u * f,
          y: p * f + (C ? (p < 0 ? -2 : 2) : 0),
          textAnchor: C ? "middle" : u > 0 ? "start" : "end",
          dominantBaseline: C ? (p < 0 ? "auto" : "hanging") : "middle",
          children: shorten(n.label, m.room),
        }),
      ],
    });
  }
  return a.jsxs("g", {
    className: `radar-series ${r ? "is-dim" : ""} ${c ? "is-active" : ""}`,
    transform: `translate(${e.cx},${e.cy})`,
    onMouseEnter: t,
    onMouseMove: t,
    onMouseLeave: h,
    onFocus: t,
    onBlur: h,
    tabIndex: 0,
    role: "img",
    "aria-label": `${n.label}: ${(n.shown ?? n.values.map((l) => l.toFixed(2))).join(", ")}`,
    children: [
      a.jsx("path", { d: i, fill: R(n.color, c ? 0.16 : 0.09), stroke: "none", className: "radar-fill" }),
      a.jsx("path", {
        d: i,
        fill: "none",
        stroke: n.color,
        strokeWidth: c ? 2.5 : 1.75,
        className: "radar-poly",
      }),
      a.jsx("path", { d: i, fill: "none", stroke: "transparent", strokeWidth: 16, className: "radar-hit" }),
      j,
      d,
    ],
  });
}
/* read-out in the shared .viz-tip look, never past the edge of the window. Where it goes depends on how the
   series was reached: beside the pointer, beside the series' largest value (keyboard focus), under its legend
   chip (legend hover or pin), or beside its cell (small multiples). */
function Tip({ s: e, axes: n, digits: r, host: c, svg: t, ptr: h, vertex: o, unit: m, mode: v, chip: K0 }) {
  const i = $.useRef(null);
  $.useLayoutEffect(() => {
    const j = i.current,
      d = c.current;
    if (!j || !d) return;
    const b = d.getBoundingClientRect(),
      N = document.documentElement.clientWidth,
      l = j.offsetWidth,
      u = j.offsetHeight,
      put = (y, M) => {
        ((j.style.left = `${Math.round(Math.max(8, Math.min(N - 8 - l, y)) - b.left)}px`),
          (j.style.top = `${Math.round(M - b.top)}px`));
      },
      beside = (y, M, E, P, s) => {
        /* y..M: horizontal extent of the anchor, E: its vertical centre, P: gap, s: prefer the right side */
        const k = M + P,
          z = y - P - l,
          q = (D) => D >= 8 && D + l <= N - 8;
        return (s ? [k, z] : [z, k]).find(q);
      };
    if (v === "chip") {
      const y = d.parentElement ? d.parentElement.querySelector(`.radar-legend [data-k="${K0}"]`) : null;
      if (y) {
        const M = y.getBoundingClientRect();
        return put(M.left + M.width / 2 - l / 2, M.bottom + 6);
      }
    }
    if (v === "cell") {
      const y = d.querySelector(".radar-cell.is-active");
      if (!y) return;
      const M = y.getBoundingClientRect(),
        E = beside(M.left, M.right, 0, 6, !0);
      return E == null ? put(M.left, M.bottom + 6) : put(E, M.top);
    }
    if (!t || !t.current) return;
    const x = t.current.getBoundingClientRect(),
      _ = x.width / m,
      f = v === "ptr" && h ? b.left + h.x : x.left + o.x * _,
      C = v === "ptr" && h ? b.top + h.y : x.top + o.y * _,
      w = f >= x.left + x.width / 2,
      E = beside(f, f, C, 14, w) ?? (w ? f + 14 : f - 14 - l);
    put(E, Math.max(b.top, Math.min(Math.max(b.top, b.bottom - u), C - u / 2)));
  });
  return a.jsxs("div", {
    ref: i,
    className: "viz-tip radar-tip",
    role: "status",
    children: [
      a.jsxs("div", {
        className: "radar-tip-head",
        children: [
          a.jsx("span", { className: "swatch", style: { background: e.color } }),
          a.jsx("strong", { children: e.label }),
        ],
      }),
      a.jsx("dl", {
        children: n.map((j, d) =>
          a.jsxs(
            "div",
            {
              children: [
                a.jsx("dt", { children: j.label }),
                a.jsx("dd", {
                  className: "num",
                  children: e.shown
                    ? (e.shown[d] ?? "—")
                    : e.values[d] === void 0 || e.values[d] === null
                      ? "—"
                      : e.values[d].toFixed(r),
                }),
              ],
            },
            j.key,
          ),
        ),
      }),
    ],
  });
}
function L({
  axes: e = T,
  series: n,
  floor: r = 0,
  ceiling: c = 1,
  range: t = [-1.25, 1.25],
  floorLabel: h = "Poisson floor",
  ceilingLabel: o = "ceiling",
  size: m = 420,
  smallMultiplesAbove: v = 4,
  showLegend: i = !0,
  digits: j = 2,
  className: d,
  ariaLabel: b,
  /* optional, for a page that has its own list of the series: `highlight` is the id of a series to bring
     forward from outside (hover and pin inside the radar still win), `onHighlight` hears the id the radar
     itself has in hand (hovered, focused or pinned; null when none), `caption: false` drops the line under
     the small multiples that names the axes and rings */
  highlight: hl,
  onHighlight: onHl,
  caption: cap = !0,
}) {
  const [N, l] = $.useState(null),
    [u, p] = $.useState(null),
    [ptr, setPtr] = $.useState(null),
    [kbd, setKbd] = $.useState(!1),
    host = $.useRef(null),
    svg = $.useRef(null),
    [box, bw] = useBoxWidth(m + 240),
    x = n.slice(0, 9),
    _ = e.length,
    C = x.length > v,
    /* a narrow box (phones): the names move closer to the ring and to the box edge, the radar gets the room */
    tight = bw < 420,
    off = tight ? 9 : 16,
    rad = fitRadius(bw, e, m / 2 - 40, off, tight ? 2 : 4),
    f = g(bw, 2 * rad + 68, rad, t, _),
    w = 220,
    E = g(w, w, w / 2 - 16, t, _),
    y = N ?? u ?? hl ?? null,
    M = x.find((s) => s.id === y) ?? null,
    heard = $.useRef(onHl),
    labels = !C && x.length <= 4 ? placeLabels(x, _, f, bw) : {},
    enter = (s) => (k) => {
      l(s.id);
      setKbd(!!k && k.type === "focus");
      const z = host.current;
      if (k && k.type !== "focus" && typeof k.clientX == "number" && z) {
        const q = z.getBoundingClientRect(),
          D = { x: k.clientX - q.left, y: k.clientY - q.top };
        setPtr((G) => (G && Math.abs(G.x - D.x) < 4 && Math.abs(G.y - D.y) < 4 ? G : D));
      } else setPtr(null);
    },
    leave = () => {
      (l(null), setPtr(null));
    };
  heard.current = onHl;
  $.useEffect(() => {
    heard.current && heard.current(N ?? u ?? null);
  }, [N, u]);
  let vertex = { x: f.cx, y: f.cy };
  if (M) {
    const s = M.values.slice(0, _).reduce((z, q, D, G) => (q > (G[z] ?? -1 / 0) ? D : z), 0),
      k = f.angle(s) - Math.PI / 2,
      z = f.r(M.values[s] ?? t[0]);
    vertex = { x: f.cx + Math.cos(k) * z, y: f.cy + Math.sin(k) * z };
  }
  return C
    ? a.jsxs("div", {
        className: `radar radar-small ${d ?? ""}`,
        role: "group",
        "aria-label": b ?? "Composite scores, one radar per tokenizer",
        ref: host,
        children: [
          a.jsx("div", {
            className: "radar-grid",
            children: x.map((s) =>
              a.jsxs(
                "figure",
                {
                  className: `radar-cell ${y === s.id ? "is-active" : ""}`,
                  onMouseEnter: () => l(s.id),
                  onMouseLeave: () => l(null),
                  children: [
                    a.jsxs("svg", {
                      viewBox: `0 0 ${w} ${w}`,
                      width: "100%",
                      style: { maxWidth: w },
                      children: [
                        a.jsx(I, { g: E, axes: e, floor: r, ceiling: c, range: t, compact: !0 }),
                        a.jsx(S, {
                          g: E,
                          s,
                          dim: !1,
                          active: y === s.id,
                          onEnter: () => l(s.id),
                          onLeave: () => l(null),
                          n: _,
                          label: !1,
                        }),
                      ],
                    }),
                    a.jsxs("figcaption", {
                      children: [
                        a.jsx("span", { className: "swatch", style: { background: s.color } }),
                        s.label,
                      ],
                    }),
                  ],
                },
                s.id,
              ),
            ),
          }),
          cap && a.jsxs("div", {
            className: "radar-axes-key xs muted",
            children: [
              "Axes, clockwise from top: ",
              e.map((s) => s.label).join(" · "),
              ". Dashed ring: ",
              h,
              " (",
              r,
              "); solid ring: ",
              o,
              " (",
              c,
              ").",
            ],
          }),
          M ? a.jsx(Tip, { s: M, axes: e, digits: j, host, mode: "cell" }) : null,
        ],
      })
    : a.jsxs("div", {
        className: `radar ${d ?? ""}`,
        role: "group",
        "aria-label": b ?? "Composite scores radar",
        children: [
          a.jsxs("div", {
            className: "radar-stage",
            ref: host,
            children: [
              a.jsx("div", {
                className: "radar-plot",
                ref: box,
                style: { maxWidth: m + 240 },
                children: a.jsxs("svg", {
                  ref: svg,
                  viewBox: `0 0 ${f.w} ${f.h}`,
                  width: "100%",
                  style: { display: "block" },
                  children: [
                    a.jsx(I, { g: f, axes: e, floor: r, ceiling: c, range: t, off }),
                    x.map((s) =>
                      a.jsx(
                        S,
                        {
                          g: f,
                          s,
                          dim: !!y && y !== s.id,
                          active: y === s.id,
                          onEnter: enter(s),
                          onLeave: leave,
                          n: _,
                          label: labels[s.id] ?? !1,
                        },
                        s.id,
                      ),
                    ),
                    M ? a.jsx(S, { g: f, s: M, n: _, active: !0, front: !0 }) : null,
                    a.jsx(K, { g: f, floor: r, ceiling: c, floorLabel: h, ceilingLabel: o }),
                  ],
                }),
              }),
              M
                ? a.jsx(Tip, {
                    s: M,
                    axes: e,
                    digits: j,
                    host,
                    svg,
                    ptr,
                    vertex,
                    unit: f.w,
                    mode: N && ptr ? "ptr" : (N && kbd) || !(i && x.length >= 2) ? "vertex" : "chip",
                    chip: x.indexOf(M),
                  })
                : null,
            ],
          }),
          i && x.length >= 2
            ? a.jsx("ul", {
                className: "radar-legend",
                "aria-label": "Series",
                children: x.map((s) =>
                  a.jsx(
                    "li",
                    {
                      children: a.jsxs("button", {
                        type: "button",
                        className: `legend-item ${y === s.id ? "is-active" : ""}`,
                        "aria-pressed": u === s.id,
                        "data-k": x.indexOf(s),
                        onClick: () => p((k) => (k === s.id ? null : s.id)),
                        onMouseEnter: () => {
                          (l(s.id), setPtr(null), setKbd(!1));
                        },
                        onMouseLeave: leave,
                        children: [
                          a.jsx("span", { className: "swatch", style: { background: s.color } }),
                          s.label,
                        ],
                      }),
                    },
                    s.id,
                  ),
                ),
              })
            : null,
        ],
      });
}
export { L as C, W as a, F as b, T as c };
