import { ae as _, af as S, Z as A, r as n, a as P, j as C, _ as W } from "./index-Ci_kntPc.js";
/* ECharts wrapper and the one site chart theme (see docs/VIZ_GUIDE.md).
   Three layers, weakest first:
     1. the theme `N()`: component and series defaults built from the CSS tokens of the resolved theme;
     2. `G()`: per-option defaults a theme cannot express (bar orientation, sparse lines, axis-name position);
     3. the page option, which always wins where it sets something explicitly.
   Exports stay as they were: E (component), l (lazy loader of the echarts chunk), r (token reader). */
/* ECharts creates its tooltip element with the chart and fills it on the first hover. Until then it is empty
   but already wears the .viz-tip box: keep it out of the page (the first show rewrites the inline style). */
function K0(r) {
  const e = r ? r.querySelector(".echart-tip") : null;
  e && !e.firstChild && (e.style.display = "none");
}
function o(r, e) {
  return typeof document > "u"
    ? e
    : getComputedStyle(document.documentElement).getPropertyValue(r).trim() || e;
}
/* Token reader. Only primitive tokens (plain colours) are read here: derived tokens are color-mix()
   expressions, which a canvas can paint but ECharts cannot interpolate. */
function j() {
  const r = o("--font-body", '"Lora", Georgia, serif');
  return {
    bg: o("--bg", "#ffffff"),
    surface: o("--surface", "#ffffff"),
    surface2: o("--surface-2", "#f5f6fb"),
    surface3: o("--surface-3", "#eceef7"),
    ink: o("--ink", "#0c1230"),
    ink2: o("--ink-2", "#39415f"),
    inkMuted: o("--ink-muted", "#6a7190"),
    grid: o("--grid", "#e7e9f2"),
    line: o("--line", "#d0d4e3"),
    accent: o("--accent", "#2d7968"),
    accent2: o("--accent-2", "#2b4872"),
    gold: o("--gold", "#a45631"),
    good: o("--good", "#17755a"),
    warn: o("--warn", "#8f6412"),
    bad: o("--bad", "#9c2338"),
    fontBody: r,
    fontMono: o("--font-mono", '"Geist Mono", ui-monospace, monospace'),
    fontDisplay: o("--font-display", '"Inter", "Helvetica Neue", Arial, sans-serif'),
    /* canvas text: "Lora Num" is Lora with tabular figures switched on (declared in ntt-viz.css),
       because a canvas cannot take font-variant-numeric */
    fontNum: `"Lora Num", ${r}`,
  };
}
/* "#rrggbb" + alpha -> rgba(); anything else falls back to a neutral grey of that alpha */
function Q(r, e) {
  const a = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(r || "");
  if (!a) return `rgba(127,127,127,${e})`;
  const t = a[1].length === 3 ? a[1].replace(/./g, "$&$&") : a[1],
    i = parseInt(t, 16);
  return `rgba(${(i >> 16) & 255},${(i >> 8) & 255},${i & 255},${e})`;
}
/* The site theme for the resolved colour theme `r` ("light" | "dark"). */
function N(r = S()) {
  const e = j(),
    a = A(r),
    t = a.tokenizerFamilies,
    f = e.fontNum,
    hair = (s) => ({ color: s, width: 1, type: "solid" }),
    tick = { color: e.inkMuted, fontFamily: f, fontSize: 11 },
    axisName = { color: e.ink2, fontFamily: f, fontSize: 11.5 },
    dataLabel = { color: e.ink2, fontFamily: f, fontSize: 11 },
    flat = { shadowBlur: 0, shadowColor: "transparent" },
    i = {
      axisLine: { show: !0, lineStyle: hair(e.line) },
      axisTick: { show: !1, length: 3, lineStyle: hair(e.line) },
      minorTick: { show: !1, length: 2, lineStyle: hair(e.line) },
      axisLabel: { ...tick, margin: 8, hideOverlap: !0 },
      nameTextStyle: axisName,
      nameGap: 10,
      splitLine: { show: !0, lineStyle: hair(e.grid) },
      minorSplitLine: { show: !1, lineStyle: hair(e.grid) },
      splitArea: { show: !1 },
    },
    /* value-like axes sit on the plot edge (an L frame), never on the other axis' zero */
    num = { ...i, axisLine: { show: !0, onZero: !1, lineStyle: hair(e.line) } },
    pointer = {
      lineStyle: { color: e.inkMuted, width: 1, type: "dashed" },
      crossStyle: { color: e.inkMuted, width: 1, type: "dashed" },
      shadowStyle: { color: Q(e.ink, r === "dark" ? 0.1 : 0.05) },
      label: {
        show: !1,
        backgroundColor: e.ink,
        color: e.surface,
        fontFamily: f,
        fontSize: 11,
        padding: [3, 6],
        borderRadius: 3,
        ...flat,
      },
    },
    blurMark = { itemStyle: { opacity: 0.3 }, label: { opacity: 0.3 } };
  return {
    darkMode: r === "dark",
    color: [
      t["conv-vae"],
      t["conv-discrete"],
      t["transformer-vq"],
      t["perceiver-ldns"],
      t["wavelet-fsq"],
      t.ldns,
      t.pca,
      t["compressed-sensing"],
    ],
    backgroundColor: "transparent",
    textStyle: { color: e.ink, fontFamily: f, fontSize: 12 },
    animationDuration: 450,
    animationEasing: "cubicOut",
    animationDurationUpdate: 250,
    animationEasingUpdate: "cubicOut",
    stateAnimation: { duration: 160, easing: "cubicOut" },
    /* the figure frame carries the title; a title inside the canvas is discouraged and kept quiet */
    title: {
      textStyle: { color: e.ink2, fontFamily: f, fontWeight: 600, fontSize: 12 },
      subtextStyle: { color: e.inkMuted, fontFamily: f, fontSize: 11 },
    },
    legend: {
      textStyle: { color: e.ink2, fontFamily: f, fontSize: 12 },
      icon: "circle",
      itemWidth: 10,
      itemHeight: 10,
      itemGap: 16,
      itemStyle: { borderWidth: 0 },
      inactiveColor: e.line,
      inactiveBorderColor: e.line,
      inactiveBorderWidth: 0,
      pageIconColor: e.ink2,
      pageIconInactiveColor: e.line,
      pageIconSize: 9,
      pageButtonItemGap: 6,
      pageTextStyle: { color: e.inkMuted, fontFamily: f, fontSize: 11 },
    },
    tooltip: {
      className: "viz-tip echart-tip",
      confine: !0,
      backgroundColor: e.surface,
      borderColor: e.line,
      borderWidth: 1,
      borderRadius: 6,
      padding: [8, 10],
      transitionDuration: 0.12,
      textStyle: { color: e.ink, fontFamily: e.fontBody, fontSize: 12, fontWeight: 400 },
      extraCssText:
        "box-shadow: var(--shadow-2); border-radius: var(--radius-2, 6px); font-variant-numeric: tabular-nums; line-height: 1.45;",
      axisPointer: { type: "line", ...pointer },
    },
    axisPointer: pointer,
    /* small paddings; the grid then shrinks by itself until tick labels and axis names fit inside
       `outerBounds` (ECharts 6), so labels never clip and an explicit page padding is never doubled */
    grid: {
      left: 10,
      right: 16,
      top: 18,
      bottom: 10,
      outerBoundsMode: "auto",
      outerBoundsContain: "all",
      outerBounds: { left: 2, right: 6, top: 6, bottom: 2 },
    },
    categoryAxis: {
      ...i,
      splitLine: { show: !1, lineStyle: hair(e.grid) },
      axisLabel: { ...i.axisLabel, interval: 0 },
    },
    valueAxis: num,
    logAxis: num,
    timeAxis: num,
    line: {
      symbol: "circle",
      symbolSize: 7,
      showSymbol: !1,
      smooth: !1,
      lineStyle: { width: 2, join: "round", cap: "round" },
      itemStyle: { borderColor: e.surface, borderWidth: 1.5 },
      label: dataLabel,
      emphasis: { focus: "series", scale: 1.15 },
      blur: { lineStyle: { opacity: 0.3 }, areaStyle: { opacity: 0.04 }, ...blurMark },
    },
    bar: {
      barMaxWidth: 22,
      barGap: "10%",
      barCategoryGap: "32%",
      itemStyle: { borderRadius: [3, 3, 0, 0] },
      emphasis: { focus: "series" },
      blur: blurMark,
    },
    scatter: {
      symbol: "circle",
      symbolSize: 8,
      itemStyle: { borderColor: e.surface, borderWidth: 1.5, opacity: 0.9 },
      /* the label of a labelled point wears a surface halo, so it stays legible across other points */
      label: { ...dataLabel, textBorderColor: e.surface, textBorderWidth: 3 },
      emphasis: { focus: "series", scale: 1.25, itemStyle: { opacity: 1 } },
      blur: blurMark,
    },
    boxplot: {
      itemStyle: { color: e.surface, borderWidth: 1.5 },
      emphasis: { itemStyle: { borderWidth: 2, ...flat } },
    },
    heatmap: {
      itemStyle: { borderColor: e.surface, borderWidth: 1 },
      label: { color: e.ink, fontFamily: f, fontSize: 11 },
      emphasis: { itemStyle: { borderColor: e.ink, borderWidth: 1, ...flat } },
    },
    /* `radar` and `parallel` name both a component and a series type; ECharts merges the entry into both */
    radar: {
      axisName: { color: e.ink2, fontFamily: f, fontSize: 11.5 },
      splitLine: { lineStyle: hair(e.grid) },
      splitArea: { show: !1 },
      axisLine: { lineStyle: hair(e.grid) },
      symbol: "circle",
      symbolSize: 5,
      lineStyle: { width: 1.75, join: "round" },
      itemStyle: { borderColor: e.surface, borderWidth: 1.5 },
      areaStyle: { opacity: 0.09 },
      emphasis: { focus: "series", lineStyle: { width: 2.5 }, areaStyle: { opacity: 0.16 } },
      blur: { lineStyle: { opacity: 0.3 }, areaStyle: { opacity: 0.03 }, itemStyle: { opacity: 0.3 } },
    },
    parallel: {
      left: 44,
      right: 44,
      top: 44,
      bottom: 28,
      parallelAxisDefault: {
        nameGap: 14,
        nameTextStyle: axisName,
        axisLine: { show: !0, lineStyle: hair(e.line) },
        axisTick: { show: !1 },
        axisLabel: { ...tick, margin: 6 },
        splitLine: { show: !1 },
      },
      lineStyle: { width: 1.75, opacity: 0.85, cap: "round", join: "round" },
      emphasis: { lineStyle: { width: 3, opacity: 1 } },
      inactiveOpacity: 0.12,
      activeOpacity: 1,
    },
    graph: { lineStyle: { color: e.line, width: 1 }, label: { color: e.ink, fontFamily: f, fontSize: 11 } },
    visualMap: {
      textStyle: { color: e.ink2, fontFamily: f, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 110,
      inRange: { color: a.sequential },
      handleStyle: { color: e.surface, borderColor: e.inkMuted, borderWidth: 1, ...flat },
      indicatorStyle: { color: e.surface, borderColor: e.ink, borderWidth: 1, ...flat },
      emphasis: { handleStyle: { borderColor: e.accent, ...flat } },
    },
    dataZoom: {
      textStyle: tick,
      borderColor: e.grid,
      borderRadius: 3,
      backgroundColor: "transparent",
      fillerColor: Q(e.accent, 0.08),
      handleSize: "80%",
      handleStyle: { color: e.surface, borderColor: e.inkMuted, borderWidth: 1, ...flat },
      moveHandleSize: 5,
      moveHandleStyle: { color: e.line, opacity: 1 },
      dataBackground: { lineStyle: { color: e.line, width: 1 }, areaStyle: { color: e.surface2, opacity: 1 } },
      selectedDataBackground: {
        lineStyle: { color: e.accent, width: 1 },
        areaStyle: { color: e.accent, opacity: 0.1 },
      },
      brushStyle: { color: Q(e.accent, 0.1) },
      emphasis: {
        handleStyle: { borderColor: e.accent, ...flat },
        moveHandleStyle: { color: e.inkMuted, opacity: 1 },
      },
    },
    toolbox: {
      itemSize: 13,
      itemGap: 10,
      iconStyle: { borderColor: e.inkMuted, borderWidth: 1.25 },
      emphasis: { iconStyle: { borderColor: e.accent, textFill: e.ink2 } },
    },
    /* reference lines: dashed hairline in muted ink, no arrowheads, a quiet label */
    markLine: {
      symbol: "none",
      lineStyle: { color: e.inkMuted, type: "dashed", width: 1 },
      label: { color: e.ink2, fontFamily: f, fontSize: 11, distance: 5 },
      emphasis: { lineStyle: { width: 1 } },
    },
    markArea: {
      itemStyle: { color: Q(e.ink, r === "dark" ? 0.08 : 0.04) },
      label: { color: e.inkMuted, fontFamily: f, fontSize: 11 },
    },
    markPoint: { label: { color: e.ink, fontFamily: f, fontSize: 11 } },
  };
}
/* themes are built once per colour theme and rebuilt when the theme (hence the tokens) changes */
let h = {},
  E = null;
const b = new Set();
function z(r = S()) {
  return (
    !E &&
      typeof document < "u" &&
      (E = _((e) => {
        ((h = {}), b.forEach((a) => a(e)));
      })),
    h[r] || (h[r] = N(r))
  );
}
function O(r) {
  return (
    b.add(r),
    () => {
      b.delete(r);
    }
  );
}
const L = (r) => (r == null ? [] : Array.isArray(r) ? r : [r]),
  V = (r, e) => (Array.isArray(r) ? r.map(e) : r && typeof r == "object" ? e(r) : r);
/* the number a bar encodes: plain number, [x, y] pair or { value } item */
function H(r, e) {
  return typeof r == "number"
    ? r
    : Array.isArray(r)
      ? Number(r[e ? 0 : 1])
      : r && typeof r == "object" && "value" in r
        ? H(r.value, e)
        : NaN;
}
/* per-series defaults that depend on the option itself; never overrides what the page set */
function U(r, e, a) {
  if (!r || typeof r != "object") return r;
  if (r.type === "bar") {
    const t = r.itemStyle || {};
    if (t.borderRadius !== void 0) return r;
    /* stacked segments: square, separated by a 2px gap in the surface colour */
    if (r.stack != null)
      return { ...r, itemStyle: { borderColor: a.surface, borderWidth: 1, ...t, borderRadius: 0 } };
    /* the rounded end is the data end: right for horizontal bars, away from zero for negative values */
    const i = e[r.yAxisIndex || 0],
      s = !!i && i.type === "category",
      l = s ? [3, 0, 0, 3] : [0, 0, 3, 3],
      d = { ...r, itemStyle: { ...t, borderRadius: s ? [0, 3, 3, 0] : [3, 3, 0, 0] } };
    if (Array.isArray(r.data) && r.data.some((c) => H(c, s) < 0))
      d.data = r.data.map((c) =>
        H(c, s) < 0
          ? c && typeof c == "object" && !Array.isArray(c)
            ? { ...c, itemStyle: { borderRadius: l, ...c.itemStyle } }
            : { value: c, itemStyle: { borderRadius: l } }
          : c,
      );
    return d;
  }
  if (r.type === "line") {
    let t = r;
    /* a line coloured through lineStyle only: its symbols, legend swatch and tooltip marker follow the line */
    const lc = r.lineStyle && r.lineStyle.color;
    typeof lc == "string" &&
      r.color === void 0 &&
      !(r.itemStyle && r.itemStyle.color !== void 0) &&
      (t = { ...t, itemStyle: { ...r.itemStyle, color: lc } });
    /* a line through a handful of measurements shows them; dense lines keep symbols for hover only */
    r.showSymbol === void 0 &&
      r.symbol !== "none" &&
      Array.isArray(r.data) &&
      r.data.length <= 12 &&
      (t = { ...t, showSymbol: !0, symbolSize: r.symbolSize ?? 8 });
    const i = r.areaStyle;
    return (
      i &&
        typeof i == "object" &&
        i.opacity === void 0 &&
        i.color === void 0 &&
        (t = { ...t, areaStyle: { ...i, opacity: 0.12 } }),
      t
    );
  }
  return r;
}
const Y = new WeakMap();
/* the one explicit colour of a series, if it has one */
function seriesColor(r) {
  if (!r || typeof r != "object") return;
  const e = (r.itemStyle && r.itemStyle.color) ?? r.color ?? (r.lineStyle && r.lineStyle.color);
  return typeof e == "string" ? e : void 0;
}
/* Series that share a name are one legend entry, hence one entity. Where exactly one colour is set among
   them, the uncoloured ones (e.g. the invisible stack base under an interquartile band) take it, so the
   legend swatch never falls back to an unrelated palette colour. */
function shareColorByName(r) {
  if (!Array.isArray(r)) return r;
  const e = new Map();
  for (const t of r) {
    const i = t && t.name != null ? seriesColor(t) : void 0;
    if (i === void 0) continue;
    const s = e.get(t.name);
    e.set(t.name, s === void 0 || s === i ? i : null);
  }
  if (!e.size) return r;
  return r.map((t) => {
    const i = t && t.name != null ? e.get(t.name) : void 0;
    return i &&
      seriesColor(t) === void 0 &&
      !(t.itemStyle && t.itemStyle.color !== void 0) &&
      t.color === void 0 &&
      !(t.lineStyle && t.lineStyle.color !== void 0)
      ? { ...t, itemStyle: { ...t.itemStyle, color: i } }
      : t;
  });
}
/* axis titles sit centred along their axis unless the page places them: an explicit nameLocation or
   nameRotate, or a name aligned/padded by hand (a small unit caption at the axis end), is left alone */
function placeAxisName(r) {
  if (!r || r.name == null || r.name === "" || r.nameLocation !== void 0 || r.nameRotate !== void 0) return r;
  const e = r.nameTextStyle;
  return e && (e.align !== void 0 || e.verticalAlign !== void 0 || e.padding !== void 0)
    ? r
    : { ...r, nameLocation: "middle" };
}
/* `containLabel: true` is the pre-6 way to keep tick labels inside the grid box. Its ECharts 6 form also
   keeps axis names inside the box, measures labels along both directions (a last x label can no longer
   run off the canvas) and lets a centred axis name step clear of the tick labels. */
function modernGrid(r) {
  return r && r.containLabel === !0 && r.outerBoundsMode === void 0
    ? { ...r, containLabel: !1, outerBoundsMode: "same", outerBoundsContain: r.outerBoundsContain ?? "all" }
    : r;
}
/* page option -> option handed to ECharts (the page object is never mutated; results are cached) */
function G(r, e, a) {
  if (!r || typeof r != "object") return r;
  const t = `${e}:${a ? 1 : 0}`,
    i = Y.get(r);
  if (i && i.key === t) return i.out;
  const s = j(),
    l = L(r.yAxis),
    u = { animation: !a, ...r };
  return (
    a && (u.animation = !1),
    r.grid && (u.grid = V(r.grid, modernGrid)),
    r.xAxis && (u.xAxis = V(r.xAxis, placeAxisName)),
    r.yAxis && (u.yAxis = V(r.yAxis, placeAxisName)),
    r.series && (u.series = shareColorByName(V(r.series, (c) => U(c, l, s)))),
    Y.set(r, { key: t, out: u }),
    u
  );
}
/* interactive state that would otherwise be lost when the theme is swapped on a live chart */
function $(r) {
  let e;
  try {
    e = r.getOption();
  } catch {
    return null;
  }
  if (!e) return null;
  const a = {},
    t = L(e.legend).map((l) => (l && l.selected && Object.keys(l.selected).length ? { selected: l.selected } : {})),
    i = L(e.dataZoom).map((l) => (l && l.start != null ? { start: l.start, end: l.end } : {})),
    s = L(e.visualMap).map((l) =>
      l && (l.range || l.selected) ? { ...(l.range ? { range: l.range } : {}), ...(l.selected ? { selected: l.selected } : {}) } : {},
    ),
    d = (l) => l.some((u) => Object.keys(u).length);
  return (d(t) && (a.legend = t), d(i) && (a.dataZoom = i), d(s) && (a.visualMap = s), Object.keys(a).length ? a : null);
}
function ee(r, e) {
  if (e)
    try {
      r.setOption(e, { lazyUpdate: !0 });
    } catch {}
}
/* canvas text is measured once: wait (briefly) for the chart font so first paint uses the real metrics */
let X = null;
function J() {
  if (X) return X;
  const r = typeof document < "u" ? document.fonts : null;
  if (!r || !r.load) return (X = Promise.resolve());
  const e = ['400 11px "Lora Num"', '600 11px "Lora Num"', "400 11px Lora"].map((a) =>
    r.load(a).catch(() => null),
  );
  return (X = Promise.race([Promise.all(e), new Promise((a) => setTimeout(a, 1500))]));
}
let q = null;
function D() {
  return q ?? (q = W(() => import("./echarts-DgQRkS4v.js"), [], import.meta.url));
}
function K({
  option: r,
  height: e = 360,
  onReady: a,
  onEvents: t,
  notMerge: i = !0,
  group: y,
  className: M,
  ariaLabel: R,
}) {
  const d = n.useRef(null),
    f = n.useRef(null),
    [c, T] = n.useState(null),
    [p, B] = n.useState(() => S()),
    u = P(),
    g = n.useRef(r);
  g.current = r;
  const k = n.useRef(t);
  k.current = t;
  const m = n.useRef(a);
  m.current = a;
  /* what the live chart currently shows: colour theme, page option, and state to re-apply after a swap */
  const x = n.useRef({ theme: p, option: null, reduced: u, keep: null, until: 0 });
  return (
    n.useEffect(() => {
      let s = !0;
      return (
        Promise.all([D(), J()]).then(([l]) => {
          s && T(l);
        }),
        () => {
          s = !1;
        }
      );
    }, []),
    n.useEffect(() => O((s) => B(s)), []),
    n.useEffect(() => {
      var w;
      if (!c || !d.current) return;
      const s = S(),
        l = c.init(d.current, z(s), { renderer: "canvas" });
      ((f.current = l),
        y && (l.group = y),
        (x.current = { theme: s, option: g.current, reduced: u, keep: null, until: 0 }),
        l.setOption(G(g.current, s, u), { notMerge: !0 }),
        K0(d.current));
      const v = k.current;
      if (v) for (const [Z, F] of Object.entries(v)) l.on(Z, F);
      (w = m.current) == null || w.call(m, l);
      let I = 0;
      const te = new ResizeObserver(() => {
        (cancelAnimationFrame(I),
          (I = requestAnimationFrame(() => {
            f.current === l && l.resize();
          })));
      });
      return (
        te.observe(d.current),
        () => {
          (cancelAnimationFrame(I), te.disconnect(), l.dispose(), f.current === l && (f.current = null));
        }
      );
    }, [c, y]),
    n.useEffect(() => {
      /* colour theme changed: keep the instance (handlers, group, page references), swap the theme,
         then put back what the reader had set (legend selection, zoom window, visual-map range) */
      const s = f.current,
        l = x.current;
      if (!s || l.theme === p) return;
      const v = $(s);
      (s.setTheme(z(p)),
        s.setOption(G(g.current, p, u), { notMerge: !0 }),
        K0(d.current),
        ee(s, v),
        (x.current = { theme: p, option: g.current, reduced: u, keep: v, until: Date.now() + 600 }));
    }, [p]),
    n.useEffect(() => {
      const s = f.current,
        l = x.current;
      if (!s) return;
      if (l.option === r && l.reduced === u) return;
      (s.setOption(G(r, l.theme, u), { notMerge: i, lazyUpdate: !0 }),
        (l.option = r),
        (l.reduced = u),
        /* a page that recolours its option right after a theme change must not reset the reader's state */
        l.keep && Date.now() < l.until && ee(s, l.keep));
    }, [r, i, u]),
    C.jsx("div", {
      ref: d,
      className: `echart ${M ?? ""}`,
      style: { width: "100%", height: e },
      role: "img",
      "aria-label": R,
      children: c
        ? null
        : C.jsx("div", { className: "chart-skeleton", style: { height: e }, "aria-hidden": "true" }),
    })
  );
}
export { K as E, D as l, j as r };
