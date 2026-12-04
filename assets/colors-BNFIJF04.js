import { j as t, r as U, i as V, Z as G, a2 as E } from "./index-Ci_kntPc.js";
import { l as W } from "./d3-BAmWK87L.js";
/* Shared SVG plot primitives for the evaluation demos: line plot (L), bars (B), histogram (H), spike rows (S),
   heatmap (a), legend (P), read-outs (R). Looks live in ntt-viz.css (.plot-*) and the evaluation stylesheet.
   Every plot measures the box it sits in and draws at that width, so one viewBox unit is one CSS pixel and
   tick text keeps its size in a half-width panel or on a phone. */
const L = { top: 10, right: 12, bottom: 34, left: 48 };
function Z(e, a) {
  let r = 1 / 0,
    c = -1 / 0;
  for (const h of e) {
    const y = h[a];
    for (let p = 0; p < y.length; p++) {
      const b = y[p];
      Number.isFinite(b) && ((r = Math.min(r, b)), (c = Math.max(c, b)));
    }
  }
  return Number.isFinite(r) ? (r === c ? [r - 1, c + 1] : [r, c]) : [0, 1];
}
function B(e) {
  return Math.abs(e) >= 1e3
    ? `${Math.round(e / 100) / 10}k`
    : Number.isInteger(e)
      ? String(e)
      : e.toFixed(Math.abs(e) < 0.1 ? 3 : 2).replace(/\.?0+$/, "");
}
/* ---------- shared helpers ---------- */
function useBoxWidth(max, min = 120) {
  const ref = U.useRef(null),
    [w, setW] = U.useState(max);
  U.useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const read = () => {
      const cw = Math.floor(el.getBoundingClientRect().width);
      cw > 0 && setW((q) => (q === cw ? q : cw));
    };
    read();
    if (typeof ResizeObserver > "u") return;
    const ro = new ResizeObserver(read);
    return (ro.observe(el), () => ro.disconnect());
  }, []);
  return [ref, Math.max(min, Math.min(w, max))];
}
let measureCtx = null,
  measureFont = "";
function textW(e, a = 11) {
  const r = String(e);
  try {
    measureCtx ||
      ((measureCtx = document.createElement("canvas").getContext("2d")),
      (measureFont =
        getComputedStyle(document.documentElement).getPropertyValue("--font-body").trim() || "sans-serif"));
    measureCtx.font = `${a}px ${measureFont}`;
    return measureCtx.measureText(r).width;
  } catch {
    return r.length * a * 0.56;
  }
}
/* indices of the tick labels that fit side by side */
function fitTicks(pos, labels, gap = 8) {
  const keep = new Set();
  let right = -1 / 0;
  pos.forEach((x, k) => {
    const half = textW(labels[k]) / 2;
    x - half >= right + gap && (keep.add(k), (right = x + half));
  });
  return keep;
}
/* a category label on one line, on two (split at a space or after a hyphen), or shortened */
function splitLabel(e, a = 11) {
  let best = null;
  for (let k = 1; k < e.length - 1; k++) {
    if (e[k] !== " " && e[k - 1] !== "-") continue;
    const l = e.slice(0, k).trim(),
      r = e.slice(k).trim(),
      w = Math.max(textW(l, a), textW(r, a));
    l && r && (!best || w < best.w) && (best = { w, lines: [l, r] });
  }
  return best;
}
function fitLabel(e, a) {
  if (textW(e) <= a) return [e];
  const best = splitLabel(e);
  if (best && best.w <= a) return best.lines;
  const cut = (s) => {
    if (textW(s) <= a) return s;
    let q = s;
    for (; q.length > 1 && textW(q + "…") > a; ) q = q.slice(0, -1);
    return q + "…";
  };
  return best ? best.lines.map(cut) : [cut(e)];
}
function normColor(e) {
  try {
    const s = document.createElement("span").style;
    return ((s.color = e), s.color || String(e));
  } catch {
    return String(e);
  }
}
/* series names for the hover read-out: the page draws the legend, so read it from the nearest one */
function readLegend(e) {
  const items = [];
  let node = e ? e.parentElement : null;
  for (let k = 0; node && k < 10 && !items.length; k++, node = node.parentElement) {
    node.querySelectorAll(".plot-legend li").forEach((li) => {
      const sw = li.querySelector(".legend-swatch");
      sw &&
        items.push({
          c: normColor(sw.style.borderColor || sw.style.borderTopColor),
          dashed: (sw.style.borderStyle || sw.style.borderTopStyle) === "dashed",
          label: li.textContent.trim(),
        });
    });
    if (node.classList.contains("cf")) break;
  }
  return items;
}
function legendName(items, color, dashed) {
  if (!items || !items.length) return;
  const c = normColor(color),
    m = items.filter((q) => q.c === c),
    hit = m.find((q) => q.dashed === !!dashed) ?? m[0];
  return hit ? hit.label : void 0;
}
function nearestIndex(e, a) {
  let k = 0,
    best = 1 / 0;
  for (let q = 0; q < e.length; q++) {
    const dd = Math.abs(e[q] - a);
    dd < best && ((best = dd), (k = q));
  }
  return k;
}
/* hover / keyboard read-out in the shared .viz-tip look, placed inside the plot's own box */
function Tip({ tip: e, width: a, id: r }) {
  const el = U.useRef(null);
  /* beside the mark, on the side with room, and never past the edge of the window */
  U.useLayoutEffect(() => {
    const c = el.current;
    if (!c || !e) return;
    const h = c.parentElement.getBoundingClientRect(),
      y = c.offsetWidth,
      p = 8 - h.left,
      b = document.documentElement.clientWidth - 8 - h.left - y,
      u = e.x + 12,
      A = e.x - 12 - y,
      j = (e.flip ?? e.x > a * 0.55) ? [A, u] : [u, A],
      N = j.find((f) => f >= p && f <= b) ?? Math.max(p, Math.min(b, j[0]));
    c.style.left = `${Math.round(N)}px`;
  });
  if (!e) return t.jsx("div", { id: r, className: "plot-tip-live", role: "status", "aria-live": "polite" });
  return t.jsxs("div", {
    id: r,
    ref: el,
    className: "viz-tip plot-tip",
    role: "status",
    "aria-live": e.kbd ? "polite" : "off",
    style: { top: e.y, transform: "translateY(-50%)" },
    children: [
      e.head
        ? t.jsxs("div", {
            className: "plot-tip-head",
            children: [
              e.head[0] ? t.jsx("span", { children: e.head[0] }) : null,
              e.head[1] != null ? t.jsx("b", { children: e.head[1] }) : null,
            ],
          })
        : null,
      e.rows.map((c, h) =>
        t.jsxs(
          "div",
          {
            className: "plot-tip-row",
            children: [
              c.color
                ? t.jsx("span", {
                    className: `plot-tip-key${c.dashed ? " is-dashed" : ""}${c.block ? " is-block" : ""}`,
                    style: c.block ? { background: c.color } : { borderTopColor: c.color },
                    "aria-hidden": !0,
                  })
                : null,
              c.name ? t.jsx("span", { className: "plot-tip-name", children: c.name }) : null,
              t.jsx("b", { children: c.value }),
            ],
          },
          h,
        ),
      ),
    ],
  });
}
function stepKey(e, a, r) {
  const big = e.shiftKey ? 10 : 1;
  return e.key === "ArrowRight" || e.key === "ArrowUp"
    ? Math.min(r - 1, a + big)
    : e.key === "ArrowLeft" || e.key === "ArrowDown"
      ? Math.max(0, (a < 0 ? r : a) - big)
      : e.key === "Home"
        ? 0
        : e.key === "End"
          ? r - 1
          : null;
}
/* a bar whose data end is rounded and whose base sits square on the baseline */
function barPath(e, a, r, c, h, y = 3) {
  const p = Math.max(0, Math.min(y, a / 2, c - r)),
    f = (b) => b.toFixed(1);
  return h
    ? `M${f(e)},${f(c)}V${f(r + p)}Q${f(e)},${f(r)} ${f(e + p)},${f(r)}H${f(e + a - p)}Q${f(e + a)},${f(r)} ${f(e + a)},${f(r + p)}V${f(c)}Z`
    : `M${f(e)},${f(r)}V${f(c - p)}Q${f(e)},${f(c)} ${f(e + p)},${f(c)}H${f(e + a - p)}Q${f(e + a)},${f(c)} ${f(e + a)},${f(c - p)}V${f(r)}Z`;
}
/* ---------- line plot ---------- */
function X({
  series: e,
  xDomain: a,
  yDomain: r,
  hlines: c = [],
  vlines: h = [],
  width: y = 560,
  height: p = 220,
  xLabel: b,
  yLabel: u,
  ariaLabel: A,
  margin: j,
  xTicks: N = 6,
  yTicks: f = 5,
  xTickValues: d,
  xTickFormat: M,
  children: F,
}) {
  const [box, bw] = useBoxWidth(y),
    [hov, setHov] = U.useState(null),
    names = U.useRef(null),
    n = { ...L, ...j },
    m = Math.max(40, bw - n.left - n.right),
    o = p - n.top - n.bottom,
    x = a ?? Z(e, "x"),
    P = r ?? Z(e, "y"),
    i = W().domain(x).range([0, m]),
    g = W().domain(P).range([o, 0]),
    s = U.useId(),
    tipId = U.useId(),
    fx = (l) => (M ? M(l) : B(l)),
    k = (l) => {
      let $ = "";
      const R = Math.min(l.x.length, l.y.length);
      let S = !1;
      for (let v = 0; v < R; v++) {
        const _ = l.x[v],
          q = l.y[v];
        if (!Number.isFinite(q)) {
          S = !1;
          continue;
        }
        const I = i(_),
          D = g(q);
        if (!S) (($ += `M${I.toFixed(1)},${D.toFixed(1)}`), (S = !0));
        else if (l.step) {
          const T = i(l.x[v - 1]);
          $ += `H${((I + T) / 2).toFixed(1)}V${D.toFixed(1)}H${I.toFixed(1)}`;
        } else $ += `L${I.toFixed(1)},${D.toFixed(1)}`;
      }
      return $;
    },
    C = (l) => {
      const $ = k(l);
      if (!$) return "";
      const R = Math.min(l.x.length, l.y.length);
      return `${$}L${i(l.x[R - 1]).toFixed(1)},${g(Math.max(P[0], 0)).toFixed(1)}L${i(l.x[0]).toFixed(1)},${g(Math.max(P[0], 0)).toFixed(1)}Z`;
    },
    xt = d ?? i.ticks(Math.max(2, Math.min(N, Math.floor(m / 56)))),
    xl = xt.map(fx),
    xKeep = fitTicks(
      xt.map((l) => i(l)),
      xl,
    ),
    inside = (l, $) => l >= -0.5 && l <= m + 0.5 && $ >= -0.5 && $ <= o + 0.5,
    lead = e.reduce((l, $) => ($ && $.x && $.x.length && (!l || $.x.length > l.x.length) ? $ : l), null),
    /* a reference label goes to the end of its line (right or left, above or below) that covers the least data */
    trace = [],
    taken = [],
    hits = (l, $) => l[0] < $[2] && l[2] > $[0] && l[1] < $[3] && l[3] > $[1];
  c.some((l) => l.label) &&
    e.forEach((l) => {
      const $ = Math.min(l.x.length, l.y.length);
      let R = null,
        S = 0;
      for (let v = 0; v < $; v++) {
        if (!Number.isFinite(l.y[v])) {
          R = null;
          continue;
        }
        const _ = i(l.x[v]),
          q = g(l.y[v]);
        if (R != null) {
          const I = Math.min(24, Math.ceil(Math.hypot(_ - R, q - S) / 8));
          for (let D = 1; D < I; D++) trace.push([R + ((_ - R) * D) / I, S + ((q - S) * D) / I]);
        }
        trace.push([_, q]);
        R = _;
        S = q;
      }
    });
  const hl = c.map((l) => {
      const $ = g(l.at);
      if (!l.label) return { ...l, py: $ };
      const R = textW(l.label, 11) + 4;
      let S = null;
      return (
        [
          { end: !0, ly: $ - 5 },
          { end: !1, ly: $ - 5 },
          { end: !0, ly: $ + 12 },
          { end: !1, ly: $ + 12 },
        ].forEach((v, _) => {
          const q = v.end ? m - 3 - R : 3,
            I = [q - 2, v.ly - 11, q + R + 2, v.ly + 4],
            D =
              trace.filter((T) => T[0] > I[0] && T[0] < I[2] && T[1] > I[1] && T[1] < I[3]).length +
              40 * taken.filter((T) => hits(I, T)).length +
              (I[1] < -n.top ? 40 : 0) +
              (I[3] > o ? 40 : 0) +
              _ * 0.01;
          (!S || D < S.cost) && (S = { ...v, cost: D, box: I });
        }),
        taken.push(S.box),
        { ...l, py: $, ly: S.ly, end: S.end }
      );
    }),
    loadNames = () => {
      names.current = readLegend(box.current);
    },
    onMove = (l) => {
      if (!lead) return;
      names.current || loadNames();
      const $ = l.currentTarget.getBoundingClientRect(),
        R = $.width ? m / $.width : 1,
        S = nearestIndex(lead.x, i.invert((l.clientX - $.left) * R)),
        v = (l.clientY - $.top) * R;
      setHov((_) => (_ && !_.kbd && _.k === S && Math.abs(_.py - v) < 6 ? _ : { k: S, py: v, kbd: !1 }));
    },
    onKey = (l) => {
      if (!lead) return;
      if (l.key === "Escape") return setHov(null);
      const $ = stepKey(l, hov ? hov.k : -1, lead.x.length);
      $ != null && (l.preventDefault(), names.current || loadNames(), setHov({ k: $, kbd: !0 }));
    };
  let hv = null;
  if (hov && lead && hov.k < lead.x.length) {
    const l = lead.x[hov.k],
      $ = i(l),
      R = [];
    e.forEach((S) => {
      const v = Math.min(S.x.length, S.y.length);
      if (!v) return;
      const _ = S.x === lead.x ? Math.min(hov.k, v - 1) : nearestIndex(S.x, l),
        q = S.y[_];
      !Number.isFinite(q) ||
        Math.abs(i(S.x[_]) - $) > 12 ||
        R.push({
          color: S.color,
          dashed: !!S.dashed,
          name: S.label ?? S.name ?? legendName(names.current, S.color, S.dashed),
          value: J(q, 3),
          cx: i(S.x[_]),
          cy: g(q),
        });
    });
    hv = {
      px: $,
      rows: R,
      tip: {
        x: n.left + $,
        y: n.top + (hov.kbd ? o / 2 : Math.max(18, Math.min(o - 18, hov.py))),
        kbd: hov.kbd,
        head: [b ?? "x", fx(l)],
        rows: R,
      },
    };
  }
  return t.jsxs("div", {
    className: "plot-wrap",
    ref: box,
    style: { maxWidth: y },
    children: [
      t.jsxs("svg", {
        viewBox: `0 0 ${bw} ${p}`,
        width: "100%",
        className: "plot",
        role: "img",
        "aria-label": A,
        "aria-describedby": tipId,
        tabIndex: lead ? 0 : void 0,
        onKeyDown: onKey,
        onFocus: loadNames,
        onBlur: () => setHov(null),
        onPointerLeave: (l) => {
          l.pointerType !== "touch" && setHov(null);
        },
        children: [
          t.jsx("defs", {
            children: t.jsx("clipPath", { id: s, children: t.jsx("rect", { x: 0, y: 0, width: m, height: o }) }),
          }),
          t.jsxs("g", {
            transform: `translate(${n.left},${n.top})`,
            children: [
              g
                .ticks(f)
                .map((l) =>
                  t.jsxs(
                    "g",
                    {
                      transform: `translate(0,${g(l)})`,
                      children: [
                        t.jsx("line", { x1: 0, x2: m, className: "plot-grid" }),
                        t.jsx("text", {
                          x: -8,
                          y: 0,
                          dy: "0.32em",
                          textAnchor: "end",
                          className: "plot-tick",
                          children: B(l),
                        }),
                      ],
                    },
                    `y${l}`,
                  ),
                ),
              xt.map((l, $) =>
                xKeep.has($)
                  ? t.jsx(
                      "text",
                      { x: i(l), y: o + 16, textAnchor: "middle", className: "plot-tick", children: xl[$] },
                      `x${l}`,
                    )
                  : null,
              ),
              t.jsx("line", { x1: 0, x2: m, y1: o, y2: o, className: "plot-axis" }),
              t.jsx("line", { x1: 0, x2: 0, y1: 0, y2: o, className: "plot-axis" }),
              hl.map((l, $) =>
                t.jsx(
                  "line",
                  {
                    x1: 0,
                    x2: m,
                    y1: l.py,
                    y2: l.py,
                    className: `plot-ref ${l.dashed === !1 ? "" : "is-dashed"}`,
                    style: l.color ? { stroke: l.color } : void 0,
                  },
                  `h${$}`,
                ),
              ),
              h.map((l, $) =>
                t.jsx(
                  "line",
                  {
                    y1: 0,
                    y2: o,
                    x1: i(l.at),
                    x2: i(l.at),
                    className: `plot-ref ${l.dashed === !1 ? "" : "is-dashed"}`,
                    style: l.color ? { stroke: l.color } : void 0,
                  },
                  `v${$}`,
                ),
              ),
              t.jsxs("g", {
                clipPath: `url(#${s})`,
                children: [
                  e.map((l, $) =>
                    t.jsxs(
                      "g",
                      {
                        children: [
                          l.area ? t.jsx("path", { d: C(l), fill: l.color, opacity: 0.12 }) : null,
                          t.jsx("path", {
                            d: k(l),
                            fill: "none",
                            stroke: l.color,
                            strokeWidth: l.width ?? 1.75,
                            strokeDasharray: l.dashed ? "5 4" : void 0,
                            strokeLinejoin: "round",
                            strokeLinecap: "round",
                          }),
                        ],
                      },
                      $,
                    ),
                  ),
                  F,
                ],
              }),
              e.map((l, $) =>
                l.points
                  ? t.jsx(
                      "g",
                      {
                        children: Array.from({ length: Math.min(l.x.length, l.y.length) }, (R, S) =>
                          Number.isFinite(l.y[S]) && inside(i(l.x[S]), g(l.y[S]))
                            ? t.jsx(
                                "circle",
                                { cx: i(l.x[S]), cy: g(l.y[S]), r: 3.5, fill: l.color, className: "plot-dot" },
                                S,
                              )
                            : null,
                        ),
                      },
                      `p${$}`,
                    )
                  : null,
              ),
              hl.map((l, $) =>
                l.label
                  ? t.jsx(
                      "text",
                      {
                        x: l.end ? m - 3 : 3,
                        y: l.ly,
                        textAnchor: l.end ? "end" : "start",
                        className: "plot-ref-label",
                        children: l.label,
                      },
                      `hl${$}`,
                    )
                  : null,
              ),
              h.map((l, $) => {
                if (!l.label) return null;
                const R = i(l.at),
                  S = R + 5 + textW(l.label, 11) > m;
                return t.jsx(
                  "text",
                  {
                    x: S ? R - 5 : R + 5,
                    y: 10,
                    textAnchor: S ? "end" : "start",
                    className: "plot-ref-label",
                    children: l.label,
                  },
                  `vl${$}`,
                );
              }),
              hv
                ? t.jsxs("g", {
                    className: "plot-hover",
                    children: [
                      t.jsx("line", { x1: hv.px, x2: hv.px, y1: 0, y2: o, className: "plot-cross" }),
                      hv.rows.map((l, $) =>
                        inside(l.cx, l.cy)
                          ? t.jsx(
                              "circle",
                              { cx: l.cx, cy: l.cy, r: 4.5, fill: l.color, className: "plot-dot is-on" },
                              $,
                            )
                          : null,
                      ),
                    ],
                  })
                : null,
              lead
                ? t.jsx("rect", {
                    className: "plot-hit",
                    x: 0,
                    y: 0,
                    width: m,
                    height: o,
                    onPointerMove: onMove,
                    onPointerDown: onMove,
                  })
                : null,
              b
                ? t.jsx("text", {
                    x: m / 2,
                    y: o + 30,
                    textAnchor: "middle",
                    className: "plot-label",
                    children: b,
                  })
                : null,
              u
                ? t.jsx("text", {
                    transform: `translate(${-n.left + 12},${o / 2}) rotate(-90)`,
                    textAnchor: "middle",
                    className: "plot-label",
                    children: u,
                  })
                : null,
            ],
          }),
        ],
      }),
      t.jsx(Tip, { tip: hv ? hv.tip : null, width: bw, id: tipId }),
    ],
  });
}
/* ---------- bars ---------- */
function Y({
  values: e,
  labels: a,
  colors: r,
  width: c = 560,
  height: h = 220,
  yDomain: y,
  yLabel: p,
  xLabel: b,
  hlines: u = [],
  ariaLabel: A,
  margin: j,
  valueLabels: N,
}) {
  const [box, bw] = useBoxWidth(c),
    [hov, setHov] = U.useState(null),
    tipId = U.useId(),
    f0 = { ...L, ...j },
    d = Math.max(40, bw - f0.left - f0.right),
    P = e.length,
    i = d / Math.max(1, P),
    cat = a ? a.map((s) => fitLabel(String(s), Math.max(12, i - 6))) : null,
    two = !!cat && cat.some((s) => s.length > 1),
    f = two ? { ...f0, bottom: f0.bottom + 13 } : f0,
    M = h - f.top - f.bottom,
    F = e.filter((s) => Number.isFinite(s)),
    n = Math.min(0, ...F, ...u.map((s) => s.at)),
    m = Math.max(0, ...F, ...u.map((s) => s.at)),
    o = y ?? [n, m === n ? n + 1 : m * 1.08],
    x = W().domain(o).range([M, 0]),
    lo = Math.min(o[0], o[1]),
    hi = Math.max(o[0], o[1]),
    base = x(Math.min(hi, Math.max(lo, 0))),
    wBar = Math.max(1, Math.min(i - 2, 48, i * 0.64)),
    bars = e.map((s, k) => {
      if (!Number.isFinite(s)) return null;
      const C = x(Math.min(hi, Math.max(lo, s))),
        l = s >= 0;
      let $ = Math.min(C, base),
        R = Math.max(C, base);
      R - $ < 1 && (l ? ($ = R - 1) : (R = $ + 1));
      /* baseline of the value label: 5px clear of the bar end, and clear of a reference line it would
         otherwise sit on (a line through the digits reads as a strike-through): it moves to the far side */
      let ty = l ? $ - 5 : R + 13;
      for (const v of [...u].sort((_, q) => (l ? _.at - q.at : q.at - _.at))) {
        const _ = x(v.at);
        if (!(_ > ty - 12 && _ < ty + 4)) continue;
        const q = l ? _ - 5 : _ + 13;
        q - 10 >= -f.top && q + 2 <= M + f.bottom && (ty = q);
      }
      return {
        x: k * i + (i - wBar) / 2,
        top: $,
        bottom: R,
        up: l,
        ty,
        text: N ? B(Math.round(s * 1e3) / 1e3) : null,
      };
    }),
    /* obstacles a reference label should stay clear of: bars and their value labels */
    blocks = [];
  bars.forEach((s) => {
    if (!s) return;
    blocks.push([s.x, s.top, s.x + wBar, s.bottom, 1]);
    if (s.text) {
      const k = textW(s.text) / 2 + 2,
        C = s.x + wBar / 2,
        l = s.ty;
      blocks.push([C - k, l - 10, C + k, l + 2, 3]);
    }
  });
  /* a reference label sits at one end of its line, above or below, on one line or two: whichever covers
     the least of the bars, their value labels and the labels already placed */
  const taken = [],
    refs = u.map((s) => {
      const k = x(s.at);
      if (!s.label) return { ...s, py: k };
      const C = String(s.label),
        l = splitLabel(C, 11);
      let $ = null;
      return (
        (l ? [[C], l.lines] : [[C]]).forEach((R, S) => {
          const v = Math.max(...R.map((_) => textW(_, 11))) + 4,
            _ = R.length * 12;
          [
            [!0, !0],
            [!1, !0],
            [!0, !1],
            [!1, !1],
          ].forEach(([q, I], D) => {
            const T = q ? d - 3 - v : 3,
              O = I ? k - 4 - _ : k + 3,
              Q = [T, O, T + v, O + _],
              ee = (ae) =>
                Math.max(0, Math.min(Q[2], ae[2]) - Math.max(Q[0], ae[0])) *
                Math.max(0, Math.min(Q[3], ae[3]) - Math.max(Q[1], ae[1])),
              te =
                blocks.reduce((ae, re) => ae + ee(re) * re[4], 0) +
                10 * taken.reduce((ae, re) => ae + ee(re), 0) +
                (Q[1] < -f.top ? 1e4 : 0) +
                (Q[3] > M ? 1e4 : 0) +
                S * 40 +
                D;
            (!$ || te < $.cost) && ($ = { cost: te, box: Q, end: q, above: I, lines: R });
          });
        }),
        taken.push($.box),
        { ...s, py: k, end: $.end, lines: $.lines, ly: $.above ? k - 5 - ($.lines.length - 1) * 12 : k + 12 }
      );
    }),
    onKey = (s) => {
      if (s.key === "Escape") return setHov(null);
      const k = stepKey(s, hov ? hov.k : -1, P);
      k != null && (s.preventDefault(), setHov({ k, kbd: !0 }));
    };
  let tip = null;
  if (hov && hov.k < P) {
    const s = e[hov.k],
      k = bars[hov.k],
      C = Array.isArray(r) ? (r[hov.k] ?? r[0] ?? "currentColor") : r,
      l = f.left + hov.k * i + i / 2,
      $ = l > bw * 0.55;
    tip = {
      x: l + ($ ? -wBar / 2 : wBar / 2),
      flip: $,
      y: f.top + Math.max(16, Math.min(M - 16, k ? (k.up ? k.top : k.bottom) : M / 2)),
      kbd: hov.kbd,
      head: [a ? String(a[hov.k]) : `bar ${hov.k + 1}`, null],
      rows: [{ color: C, block: !0, name: p, value: Number.isFinite(s) ? J(s, 3) : "n/a" }],
    };
  }
  return t.jsxs("div", {
    className: "plot-wrap",
    ref: box,
    style: { maxWidth: c },
    children: [
      t.jsx("svg", {
        viewBox: `0 0 ${bw} ${h}`,
        width: "100%",
        className: "plot",
        role: "img",
        "aria-label": A,
        "aria-describedby": tipId,
        tabIndex: P ? 0 : void 0,
        onKeyDown: onKey,
        onBlur: () => setHov(null),
        onPointerLeave: (s) => {
          s.pointerType !== "touch" && setHov(null);
        },
        children: t.jsxs("g", {
          transform: `translate(${f.left},${f.top})`,
          children: [
            x
              .ticks(5)
              .map((s) =>
                t.jsxs(
                  "g",
                  {
                    transform: `translate(0,${x(s)})`,
                    children: [
                      t.jsx("line", { x1: 0, x2: d, className: "plot-grid" }),
                      t.jsx("text", {
                        x: -8,
                        dy: "0.32em",
                        textAnchor: "end",
                        className: "plot-tick",
                        children: B(s),
                      }),
                    ],
                  },
                  s,
                ),
              ),
            e.map((s, k) => {
              const C = Array.isArray(r) ? (r[k] ?? r[0] ?? "currentColor") : r,
                l = bars[k];
              return l
                ? t.jsx(
                    "path",
                    {
                      d: barPath(l.x, wBar, l.top, l.bottom, l.up),
                      fill: C,
                      className: `plot-mark${hov && hov.k !== k ? " is-dim" : ""}`,
                    },
                    k,
                  )
                : t.jsx(
                    "text",
                    { x: k * i + i / 2, y: M - 6, textAnchor: "middle", className: "plot-tick", children: "n/a" },
                    k,
                  );
            }),
            refs.map((s, k) =>
              t.jsx(
                "line",
                {
                  x1: 0,
                  x2: d,
                  y1: s.py,
                  y2: s.py,
                  className: `plot-ref ${s.dashed === !1 ? "" : "is-dashed"}`,
                  style: s.color ? { stroke: s.color } : void 0,
                },
                `h${k}`,
              ),
            ),
            t.jsx("line", { x1: 0, x2: d, y1: base, y2: base, className: "plot-axis" }),
            bars.map((s, k) =>
              s && s.text
                ? t.jsx(
                    "text",
                    {
                      x: s.x + wBar / 2,
                      y: s.ty,
                      textAnchor: "middle",
                      className: "plot-value",
                      children: s.text,
                    },
                    `v${k}`,
                  )
                : null,
            ),
            refs.map((s, k) =>
              s.label
                ? t.jsx(
                    "text",
                    {
                      y: s.ly,
                      textAnchor: s.end ? "end" : "start",
                      className: "plot-ref-label",
                      children: s.lines.map((C, l) =>
                        t.jsx("tspan", { x: s.end ? d - 3 : 3, dy: l ? 12 : 0, children: C }, l),
                      ),
                    },
                    `hl${k}`,
                  )
                : null,
            ),
            cat
              ? cat.map((s, k) =>
                  t.jsx(
                    "text",
                    {
                      y: M + 16,
                      textAnchor: "middle",
                      className: "plot-tick",
                      children: s.map((C, l) =>
                        t.jsx("tspan", { x: k * i + i / 2, dy: l ? 13 : 0, children: C }, l),
                      ),
                    },
                    `c${k}`,
                  ),
                )
              : null,
            e.map((s, k) =>
              t.jsx(
                "rect",
                {
                  className: "plot-hit",
                  x: k * i,
                  y: 0,
                  width: i,
                  height: M,
                  onPointerMove: () => setHov((C) => (C && C.k === k && !C.kbd ? C : { k, kbd: !1 })),
                  onPointerDown: () => setHov({ k, kbd: !1 }),
                },
                `t${k}`,
              ),
            ),
            b
              ? t.jsx("text", {
                  x: d / 2,
                  y: M + 30 + (two ? 13 : 0),
                  textAnchor: "middle",
                  className: "plot-label",
                  children: b,
                })
              : null,
            p
              ? t.jsx("text", {
                  transform: `translate(${-f.left + 12},${M / 2}) rotate(-90)`,
                  textAnchor: "middle",
                  className: "plot-label",
                  children: p,
                })
              : null,
          ],
        }),
      }),
      t.jsx(Tip, { tip, width: bw, id: tipId }),
    ],
  });
}
/* ---------- histogram ---------- */
function H({
  edges: e,
  series: a,
  width: r = 560,
  height: c = 200,
  xLabel: h,
  yLabel: y,
  ariaLabel: p,
  normalize: b,
}) {
  const [box, bw] = useBoxWidth(r),
    [hov, setHov] = U.useState(null),
    names = U.useRef(null),
    tipId = U.useId(),
    u = L,
    A = Math.max(40, bw - u.left - u.right),
    j = c - u.top - u.bottom,
    N = W()
      .domain([e[0], e[e.length - 1]])
      .range([0, A]),
    f = (n) => {
      const m = n.reduce((o, x) => o + x, 0);
      return b && m > 0 ? n.map((o) => o / m) : n;
    },
    d = a.map((n) => ({ ...n, values: f(n.values) })),
    M = Math.max(1e-9, ...d.flatMap((n) => n.values)),
    F = W()
      .domain([0, M * 1.05])
      .range([j, 0]),
    bins = e.length - 1,
    many = d.length > 1,
    /* outline of one distribution as stairs from the baseline and back */
    stairs = (n) => {
      let m = `M${N(e[0]).toFixed(1)},${j}`;
      for (let o = 0; o < Math.min(bins, n.length); o++) m += `V${F(n[o]).toFixed(1)}H${N(e[o + 1]).toFixed(1)}`;
      return `${m}V${j}`;
    },
    xt = N.ticks(Math.max(2, Math.min(6, Math.floor(A / 56)))),
    xl = xt.map(B),
    xKeep = fitTicks(
      xt.map((n) => N(n)),
      xl,
    ),
    loadNames = () => {
      names.current = readLegend(box.current);
    },
    binAt = (n) => {
      const m = n.currentTarget.getBoundingClientRect(),
        o = N.invert((n.clientX - m.left) * (m.width ? A / m.width : 1));
      let x = 0;
      for (; x < bins - 1 && o >= e[x + 1]; ) x++;
      return x;
    },
    onMove = (n) => {
      names.current || loadNames();
      const m = binAt(n);
      setHov((o) => (o && o.k === m && !o.kbd ? o : { k: m, kbd: !1 }));
    },
    onKey = (n) => {
      if (n.key === "Escape") return setHov(null);
      const m = stepKey(n, hov ? hov.k : -1, bins);
      m != null && (n.preventDefault(), names.current || loadNames(), setHov({ k: m, kbd: !0 }));
    };
  let tip = null;
  if (hov && hov.k < bins) {
    const n = N(e[hov.k]),
      m = N(e[hov.k + 1]),
      o = Math.min(...d.map((x) => F(x.values[hov.k] ?? 0))),
      x = u.left + (n + m) / 2 > bw * 0.55;
    tip = {
      x: u.left + (x ? n : m),
      flip: x,
      y: u.top + Math.max(18, Math.min(j - 18, o + 10)),
      kbd: hov.kbd,
      head: [h ?? "bin", `${B(e[hov.k])}–${B(e[hov.k + 1])}`],
      rows: d.map((x) => ({
        color: x.color,
        block: !many,
        name: x.label ?? x.name ?? legendName(names.current, x.color, !1),
        value: J(x.values[hov.k], 3),
      })),
    };
  }
  return t.jsxs("div", {
    className: "plot-wrap",
    ref: box,
    style: { maxWidth: r },
    children: [
      t.jsx("svg", {
        viewBox: `0 0 ${bw} ${c}`,
        width: "100%",
        className: "plot",
        role: "img",
        "aria-label": p,
        "aria-describedby": tipId,
        tabIndex: bins > 0 ? 0 : void 0,
        onKeyDown: onKey,
        onFocus: loadNames,
        onBlur: () => setHov(null),
        onPointerLeave: (n) => {
          n.pointerType !== "touch" && setHov(null);
        },
        children: t.jsxs("g", {
          transform: `translate(${u.left},${u.top})`,
          children: [
            F.ticks(4).map((n) =>
              t.jsxs(
                "g",
                {
                  transform: `translate(0,${F(n)})`,
                  children: [
                    t.jsx("line", { x1: 0, x2: A, className: "plot-grid" }),
                    t.jsx("text", {
                      x: -8,
                      dy: "0.32em",
                      textAnchor: "end",
                      className: "plot-tick",
                      children: B(n),
                    }),
                  ],
                },
                n,
              ),
            ),
            xt.map((n, m) =>
              xKeep.has(m)
                ? t.jsx(
                    "text",
                    { x: N(n), y: j + 16, textAnchor: "middle", className: "plot-tick", children: xl[m] },
                    n,
                  )
                : null,
            ),
            hov && hov.k < bins
              ? t.jsx("rect", {
                  className: "plot-band",
                  x: N(e[hov.k]),
                  y: 0,
                  width: Math.max(1, N(e[hov.k + 1]) - N(e[hov.k])),
                  height: j,
                })
              : null,
            many
              ? d.map((n, m) =>
                  t.jsxs(
                    "g",
                    {
                      children: [
                        t.jsx("path", { d: `${stairs(n.values)}Z`, fill: n.color, opacity: 0.12 }),
                        t.jsx("path", {
                          d: stairs(n.values),
                          fill: "none",
                          stroke: n.color,
                          strokeWidth: 1.5,
                          strokeLinejoin: "round",
                        }),
                      ],
                    },
                    m,
                  ),
                )
              : d.map((n, m) =>
                  n.values.map((o, x) => {
                    if (x >= bins) return null;
                    const P = N(e[x]),
                      i = N(e[x + 1]) - P,
                      g = i >= 7 ? 2 : i >= 3 ? 1 : 0,
                      s = F(o);
                    return j - s <= 0
                      ? null
                      : t.jsx(
                          "path",
                          {
                            d: barPath(P + g / 2, Math.max(0.5, i - g), s, j, !0, 2),
                            fill: n.color,
                            className: `plot-mark${hov && hov.k !== x ? " is-dim" : ""}`,
                          },
                          `${m}-${x}`,
                        );
                  }),
                ),
            t.jsx("line", { x1: 0, x2: A, y1: j, y2: j, className: "plot-axis" }),
            t.jsx("rect", {
              className: "plot-hit",
              x: 0,
              y: 0,
              width: A,
              height: j,
              onPointerMove: onMove,
              onPointerDown: onMove,
            }),
            h
              ? t.jsx("text", { x: A / 2, y: j + 30, textAnchor: "middle", className: "plot-label", children: h })
              : null,
            y
              ? t.jsx("text", {
                  transform: `translate(${-u.left + 12},${j / 2}) rotate(-90)`,
                  textAnchor: "middle",
                  className: "plot-label",
                  children: y,
                })
              : null,
          ],
        }),
      }),
      t.jsx(Tip, { tip, width: bw, id: tipId }),
    ],
  });
}
/* ---------- spike rows with matches ---------- */
function z({
  rows: e,
  window: a,
  matches: r,
  width: c = 560,
  rowHeight: h = 34,
  ariaLabel: y,
  unmatchedColor: p,
}) {
  const [box, bw] = useBoxWidth(c),
    N = Math.max(40, bw - 86 - 10),
    f = 6 + e.length * h + 24,
    d = W().domain(a).range([0, N]),
    M = new Set(r == null ? void 0 : r.map((n) => n.a)),
    F = new Set(r == null ? void 0 : r.map((n) => n.b)),
    xt = d.ticks(Math.max(2, Math.min(6, Math.floor(N / 56))));
  return t.jsx("div", {
    className: "plot-wrap",
    ref: box,
    style: { maxWidth: c },
    children: t.jsx("svg", {
      viewBox: `0 0 ${bw} ${f}`,
      width: "100%",
      className: "plot",
      role: "img",
      "aria-label": y,
      children: t.jsxs("g", {
        transform: "translate(86,6)",
        children: [
          e.map((n, m) => {
            const o = m * h + 6,
              x = (m + 1) * h - 6;
            return t.jsxs(
              "g",
              {
                children: [
                  t.jsx("text", {
                    x: -8,
                    y: (o + x) / 2,
                    dy: "0.32em",
                    textAnchor: "end",
                    className: "plot-tick",
                    children: n.label,
                  }),
                  t.jsx("line", { x1: 0, x2: N, y1: x, y2: x, className: "plot-grid" }),
                  Array.from({ length: n.times.length }, (P, i) => {
                    const g = n.times[i];
                    if (g < a[0] || g > a[1]) return null;
                    const s = r && ((m === 0 && !M.has(i)) || (m === 1 && !F.has(i)));
                    return t.jsx(
                      "line",
                      {
                        x1: d(g),
                        x2: d(g),
                        y1: o,
                        y2: x,
                        stroke: s ? (p ?? "var(--bad)") : n.color,
                        strokeWidth: s ? 2 : 1.5,
                      },
                      i,
                    );
                  }),
                ],
              },
              m,
            );
          }),
          r && e.length >= 2
            ? r.map((n, m) => {
                const o = e[0].times[n.a],
                  x = e[1].times[n.b];
                return o < a[0] || o > a[1]
                  ? null
                  : t.jsx("line", { x1: d(o), x2: d(x), y1: h - 6, y2: h + 6, className: "plot-match" }, m);
              })
            : null,
          xt.map((n) =>
            t.jsx(
              "text",
              { x: d(n), y: e.length * h + 14, textAnchor: "middle", className: "plot-tick", children: B(n) },
              n,
            ),
          ),
        ],
      }),
    }),
  });
}
/* ---------- heatmap ---------- */
function w({ matrix: e, domain: a, ramp: r, size: c = 240, ariaLabel: h, labels: y, title: p }) {
  const [box, bw] = useBoxWidth(c, 60),
    [hov, setHov] = U.useState(null),
    tipId = U.useId(),
    b = e.length,
    cols = b ? e[0].length : 0,
    u = bw / Math.max(1, b),
    top = p ? 18 : 0,
    A = (j) => (j - a[0]) / (a[1] - a[0]),
    paint = (j) => (Number.isFinite(j) ? r(Math.min(1, Math.max(0, A(j)))) : "var(--surface-2)"),
    onMove = (j) => {
      const N = j.currentTarget.getBoundingClientRect();
      if (!N.width) return;
      const f = Math.max(0, Math.min(b - 1, Math.floor(((j.clientY - N.top) / N.height) * b))),
        d = Math.max(0, Math.min(cols - 1, Math.floor(((j.clientX - N.left) / N.width) * cols)));
      setHov((M) => (M && M.i === f && M.j === d && !M.kbd ? M : { i: f, j: d, kbd: !1 }));
    },
    onKey = (j) => {
      if (j.key === "Escape") return setHov(null);
      const N = hov ?? { i: 0, j: -1 },
        f = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[j.key];
      f &&
        (j.preventDefault(),
        setHov({
          i: Math.max(0, Math.min(b - 1, N.i + f[0])),
          j: Math.max(0, Math.min(cols - 1, N.j + f[1])),
          kbd: !0,
        }));
    };
  let tip = null;
  if (hov && hov.i < b && hov.j < cols) {
    const j = e[hov.i][hov.j],
      N = (hov.j + 0.5) * u > bw * 0.55;
    tip = {
      x: (hov.j + (N ? 0 : 1)) * u,
      flip: N,
      y: top + (hov.i + 0.5) * u,
      kbd: hov.kbd,
      head: [y ? `${y[hov.i]} × ${y[hov.j]}` : `row ${hov.i + 1}, column ${hov.j + 1}`, null],
      rows: [{ color: paint(j), block: !0, name: p, value: Number.isFinite(j) ? j.toFixed(3) : "n/a" }],
    };
  }
  return t.jsxs("div", {
    className: "plot-wrap",
    ref: box,
    style: { maxWidth: c },
    children: [
      t.jsxs("svg", {
        viewBox: `0 0 ${bw} ${bw + top}`,
        width: "100%",
        className: "plot plot-heat",
        role: "img",
        "aria-label": h,
        "aria-describedby": tipId,
        tabIndex: b ? 0 : void 0,
        onKeyDown: onKey,
        onBlur: () => setHov(null),
        onPointerLeave: (j) => {
          j.pointerType !== "touch" && setHov(null);
        },
        children: [
          p ? t.jsx("text", { x: bw / 2, y: 12, textAnchor: "middle", className: "plot-label", children: p }) : null,
          t.jsxs("g", {
            transform: `translate(0,${top})`,
            children: [
              e.map((j, N) =>
                j.map((f, d) =>
                  t.jsx(
                    "rect",
                    { x: d * u, y: N * u, width: u + 0.3, height: u + 0.3, fill: paint(f) },
                    `${N}-${d}`,
                  ),
                ),
              ),
              hov && hov.i < b && hov.j < cols
                ? t.jsxs("g", {
                    children: [
                      t.jsx("rect", {
                        className: "plot-cell-ring is-under",
                        x: hov.j * u,
                        y: hov.i * u,
                        width: u,
                        height: u,
                      }),
                      t.jsx("rect", {
                        className: "plot-cell-ring",
                        x: hov.j * u,
                        y: hov.i * u,
                        width: u,
                        height: u,
                      }),
                    ],
                  })
                : null,
              t.jsx("rect", {
                className: "plot-hit",
                x: 0,
                y: 0,
                width: bw,
                height: b * u,
                onPointerMove: onMove,
                onPointerDown: onMove,
              }),
            ],
          }),
        ],
      }),
      t.jsx(Tip, { tip, width: bw, id: tipId }),
    ],
  });
}
function tt({ items: e }) {
  return t.jsx("ul", {
    className: "plot-legend",
    "aria-label": "Legend",
    children: e.map((a) =>
      t.jsxs(
        "li",
        {
          children: [
            t.jsx("span", {
              className: "legend-swatch",
              style: {
                background: a.dashed ? "transparent" : a.color,
                borderColor: a.color,
                borderStyle: a.dashed ? "dashed" : "solid",
              },
            }),
            a.label,
          ],
        },
        a.label,
      ),
    ),
  });
}
function J(e, a = 3) {
  return e == null
    ? "—"
    : typeof e == "string"
      ? e
      : Number.isFinite(e)
        ? e.toLocaleString("en-US", {
            minimumFractionDigits: Number.isInteger(e) ? 0 : a,
            maximumFractionDigits: a,
          })
        : "NaN";
}
function et({ items: e }) {
  return t.jsx("dl", {
    className: "readout",
    children: e.map((a) =>
      t.jsxs(
        "div",
        {
          className: `readout-item ${a.emphasis ? "is-emph" : ""}`,
          title: a.hint,
          children: [
            t.jsx("dt", { children: a.label }),
            t.jsxs("dd", {
              className: "num",
              children: [
                J(a.value, a.digits),
                a.unit ? t.jsxs("span", { className: "readout-unit", children: [" ", a.unit] }) : null,
              ],
            }),
          ],
        },
        a.label,
      ),
    ),
  });
}
/* Demo colors. Original spikes wear the data blue and the reconstruction the accent (token green), as CSS
   variables, so they follow the theme without a re-render. Everything else comes from the chart palette. */
function K(e) {
  return {
    original: "var(--data)",
    recon: "var(--accent)",
    poisson: e.tokenizerFamilies["poisson-baseline"],
    teal: e.diverging[6],
    magenta: e.diverging[0],
    tealSoft: e.diverging[5],
    magentaSoft: e.diverging[1],
    ramp: (a) => E(e.diverging, a),
    seqRamp: (a) => E(e.sequential, a),
    pal: e,
  };
}
function lt() {
  const e = V();
  return K(G(e));
}
export { Y as B, H, X as L, tt as P, et as R, z as S, w as a, J as f, lt as u };
