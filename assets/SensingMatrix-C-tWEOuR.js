import { u as W, r as A, j as s, C as X, X as Y, a2 as Z, Y as E } from "./index-Ci_kntPc.js";
const o = 100;
function J(l, i, h) {
  const t = [];
  if (l === "gaussian") {
    const c = E(h);
    for (let d = 0; d < i; d++) {
      const u = [];
      for (let x = 0; x < o; x++) u.push(Y(c) / Math.sqrt(i));
      t.push(u);
    }
    return t;
  }
  const m = 1e4,
    r = 1 / Math.sqrt(i);
  for (let c = 0; c < Math.ceil(i / 2); c++) {
    const d = m ** (-(2 * c) / i),
      u = [],
      x = [];
    for (let k = 0; k < o; k++) (u.push(r * Math.sin(d * k)), x.push(r * Math.cos(d * k)));
    (t.push(u), t.length < i && t.push(x));
  }
  return t.slice(0, i);
}
function O(l, i) {
  const h = E(l * 7919 + 13),
    t = new Array(o).fill(0);
  let m = 0,
    r = 0;
  for (; m < i && r++ < 1e3;) {
    const c = Math.floor(h() * o);
    t[c] === 0 && (c === 0 || t[c - 1] === 0) && (c === o - 1 || t[c + 1] === 0) && ((t[c] = 1), m++);
  }
  return t;
}
function q(l, i) {
  return l.map((h) => h.reduce((t, m, r) => t + m * i[r], 0));
}
function z(l, i) {
  const h = new Array(o).fill(0);
  return (
    l.forEach((t, m) =>
      t.forEach((r, c) => {
        h[c] += r * i[m];
      }),
    ),
    h
  );
}
function Q(l, i, h, t) {
  let m = new Array(o).fill(1 / Math.sqrt(o)),
    r = 1;
  for (let p = 0; p < 40; p++) {
    const b = z(l, q(l, m)),
      j = Math.hypot(...b) || 1;
    ((r = j), (m = b.map((M) => M / j)));
  }
  const c = 1 / r,
    d = t * Math.max(...z(l, i).map(Math.abs));
  let u = new Array(o).fill(0),
    x = u.slice(),
    k = 1;
  for (let p = 0; p < h; p++) {
    const b = z(
        l,
        q(l, x).map((N, v) => N - i[v]),
      ),
      j = x.map((N, v) => Math.max(N - c * b[v] - c * d, 0)),
      M = 0.5 * (1 + Math.sqrt(1 + 4 * k * k));
    ((x = j.map((N, v) => N + ((k - 1) / M) * (N - u[v]))), (u = j), (k = M));
  }
  return { xhat: u, lambda: d, L: r };
}
function ts() {
  const l = W(),
    [i, h] = A.useState("gaussian"),
    [t, m] = A.useState(10),
    [r, c] = A.useState(4),
    [d, u] = A.useState(1),
    [x, k] = A.useState(500),
    /* hover read-out: one styled tip for matrix cells, measurement bars and reconstruction bins */
    [tip, setTip] = A.useState(null),
    onTip = (e) => {
      const a = e.target && e.target.getAttribute ? e.target.getAttribute("data-tip") : null;
      if (!a) return setTip(null);
      const S = e.currentTarget.getBoundingClientRect(),
        $ = e.target.getBoundingClientRect();
      setTip((_) =>
        _ && _.t === a
          ? _
          : { t: a, x: $.left + $.width / 2 - S.left, y: $.bottom - S.top, flip: $.left + $.width / 2 - S.left > S.width * 0.6 },
      );
    },
    p = A.useMemo(() => J(i, t, d), [i, t, d]),
    b = A.useMemo(() => O(d, r), [d, r]),
    j = A.useMemo(() => q(p, b), [p, b]),
    M = A.useMemo(() => Q(p, j, x, 0.01), [p, j, x]),
    N = M.xhat.map((e) => Math.max(0, Math.round(e))),
    v = b.reduce((e, a, S) => e + (a === 1 && N[S] >= 1 ? 1 : 0), 0),
    F = N.reduce((e, a) => e + (a >= 1 ? 1 : 0), 0),
    y = 8,
    n = 10,
    f = 44,
    w = 18,
    g = 18,
    R = f + o * y + 124,
    I = w + n + g + t * n + g + n + 26,
    V = Math.max(...p.flat().map(Math.abs)) || 1,
    B = Math.max(...j.map(Math.abs)) || 1,
    H = (e) => Z(l.diverging, 0.5 + 0.5 * (e / V)),
    /* the matrix type sits in the figure head; the row above the plot holds the parameters */
    segCtl = s.jsxs("div", {
      className: "tk-field tk-field-inline",
      children: [
        s.jsx("span", { className: "tk-label", id: "cs-type-label", children: "Sensing matrix" }),
        s.jsxs("div", {
          className: "seg",
          role: "group",
          "aria-labelledby": "cs-type-label",
          children: [
            s.jsx("button", {
              type: "button",
              className: "seg-btn",
              "aria-pressed": i === "gaussian",
              onClick: () => h("gaussian"),
              children: "Gaussian",
            }),
            s.jsx("button", {
              type: "button",
              className: "seg-btn",
              "aria-pressed": i === "sinusoidal",
              onClick: () => h("sinusoidal"),
              children: "Sinusoidal",
            }),
          ],
        }),
      ],
    }),
    P = s.jsxs("div", {
      className: "tk-toolbar",
      children: [
        s.jsxs("label", {
          className: "tk-field tk-slider",
          children: [
            s.jsxs("span", {
              className: "tk-field-head",
              children: [
                s.jsxs("span", { className: "tk-label", children: [s.jsx("i", { children: "m" }), " · measurements"] }),
                s.jsx("output", { className: "tk-value", children: t }),
              ],
            }),
            s.jsx("input", {
              type: "range",
              min: 2,
              max: 40,
              value: t,
              onChange: (e) => m(Number(e.target.value)),
            }),
          ],
        }),
        s.jsxs("label", {
          className: "tk-field tk-slider",
          children: [
            s.jsxs("span", {
              className: "tk-field-head",
              children: [
                s.jsx("span", { className: "tk-label", children: "Spikes in 100 ms" }),
                s.jsx("output", { className: "tk-value", children: r }),
              ],
            }),
            s.jsx("input", {
              type: "range",
              min: 0,
              max: 15,
              value: r,
              onChange: (e) => c(Number(e.target.value)),
            }),
          ],
        }),
        s.jsxs("label", {
          className: "tk-field",
          children: [
            s.jsx("span", { className: "tk-label", children: "FISTA iterations" }),
            s.jsx("select", {
              value: x,
              onChange: (e) => k(Number(e.target.value)),
              children: [20, 100, 500].map((e) => s.jsx("option", { value: e, children: e }, e)),
            }),
          ],
        }),
        s.jsx("button", {
          type: "button",
          className: "btn btn-sm",
          onClick: () => u((e) => e + 1),
          children: "New window / matrix",
        }),
      ],
    });
  return s.jsx(X, {
    caption:
      "Simulated data. A 100 ms spike window multiplied by a fixed m × 100 matrix gives m numbers. With Gaussian rows the decoder recovers a sparse window from far fewer measurements than bins; sinusoidal rows measure the window in the frequency domain.",
    controls: segCtl,
    children: s.jsxs("div", {
      className: "tk-cs",
      children: [
        P,
        s.jsxs("div", { className: "tk-cs-hover", onMouseMove: onTip, onMouseLeave: () => setTip(null), children: [
        s.jsx("div", { className: "tk-cs-scroll", children:
        s.jsxs("svg", {
          viewBox: `0 0 ${R} ${I}`,
          role: "img",
          "aria-label": `Sensing matrix with ${t} rows and 100 columns, the spike window above and its reconstruction below`,
          children: [
            s.jsx("text", {
              x: f - 6,
              y: w + n - 2,
              textAnchor: "end",
              className: "tk-cs-sym",
              children: "x",
            }),
            b.map((e, a) =>
              s.jsx(
                "rect",
                {
                  x: f + a * y,
                  y: w,
                  width: y - 1,
                  height: n,
                  className: e ? "tk-svg-ink" : "",
                  fill: e ? void 0 : "var(--surface-2)",
                },
                `x${a}`,
              ),
            ),
            s.jsxs("text", {
              x: f + o * y + 8,
              y: w + n - 2,
              className: "tk-svg-label",
              children: [r, " spikes, 1 ms bins"],
            }),
            s.jsx("text", {
              x: f - 6,
              y: w + n + g + (t * n) / 2 + 4,
              textAnchor: "end",
              className: "tk-cs-sym",
              children: "A",
            }),
            p.map((e, a) =>
              e.map((S, $) =>
                s.jsx(
                  "rect",
                  {
                    x: f + $ * y,
                    y: w + n + g + a * n,
                    width: y,
                    height: n,
                    fill: H(S),
                    "data-tip": `A[${a + 1}, ${$ + 1}] = ${S.toFixed(3)}`,
                  },
                  `a${a}-${$}`,
                ),
              ),
            ),
            j.map((e, a) => {
              const S = (Math.abs(e) / B) * 80;
              return s.jsx(
                "g",
                {
                  children: s.jsx("rect", {
                    x: f + o * y + 10,
                    y: w + n + g + a * n + 1,
                    width: Math.max(1, S),
                    height: n - 2,
                    fill: e >= 0 ? l.diverging[6] : l.diverging[0],
                    "data-tip": `y[${a + 1}] = ${e.toFixed(3)}`,
                  }),
                },
                `y${a}`,
              );
            }),
            s.jsx("text", {
              x: f + o * y + 10,
              y: w + n + g - 3,
              className: "tk-svg-label",
              children: "y = A x",
            }),
            s.jsx("text", {
              x: f - 6,
              y: w + n + g + t * n + g + n - 2,
              textAnchor: "end",
              className: "tk-cs-sym",
              children: "x̂",
            }),
            N.map((e, a) => {
              const S = e >= 1 && b[a] === 1,
                $ = e >= 1 && b[a] === 0;
              return s.jsx(
                "rect",
                {
                  x: f + a * y,
                  y: w + n + g + t * n + g,
                  width: y - 1,
                  height: n,
                  className: !S && !$ && b[a] === 1 ? "tk-cs-missed" : void 0,
                  rx: $ ? 3.5 : 0,
                  fill: S
                    ? l.status.good
                    : $
                      ? l.status.bad
                      : b[a] === 1
                        ? void 0
                        : "var(--surface-2)",
                  "data-tip": `bin ${a + 1}: x̂ = ${M.xhat[a].toFixed(2)} → ${e}`,
                },
                `r${a}`,
              );
            }),
            s.jsx("text", {
              x: f + o * y + 8,
              y: w + n + g + t * n + g + n - 2,
              className: "tk-svg-label",
              children: "FISTA, rounded",
            }),
            s.jsx("text", { x: f, y: I - 8, className: "tk-svg-label", children: "time → 100 ms" }),
          ],
        }) }),
        tip
          ? s.jsx("div", {
              className: "viz-tip",
              style: {
                left: tip.x,
                top: tip.y,
                transform: `translate(${tip.flip ? "calc(-100% - 8px)" : "8px"}, 8px)`,
              },
              children: tip.t,
            })
          : null,
        ] }),
        s.jsxs("p", {
          className: "tk-readline",
          "aria-live": "polite",
          children: [v, " of ", r, " spikes recovered in the right bin, ", F - v, " spurious."],
        }),
        s.jsxs("div", {
          className: "tk-legend",
          style: { paddingTop: 10 },
          "aria-label": "Color key",
          children: [
            s.jsxs("span", {
              className: "tk-key",
              children: [
                "A: negative",
                s.jsx("span", {
                  className: "tk-ramp",
                  style: { background: `linear-gradient(to right, ${l.diverging.join(", ")})` },
                  "aria-hidden": "true",
                }),
                "positive, zero at the middle",
              ],
            }),
            s.jsxs("span", {
              className: "tk-key",
              children: [
                s.jsx("span", { className: "tk-glyph tk-glyph-square", style: { "--tk-c": l.status.good }, "aria-hidden": "true" }),
                "x̂: spike recovered in its bin",
              ],
            }),
            s.jsxs("span", {
              className: "tk-key",
              children: [
                s.jsx("span", { className: "tk-glyph tk-glyph-square", style: { "--tk-c": l.status.bad }, "aria-hidden": "true" }),
                "spurious spike",
              ],
            }),
            s.jsxs("span", {
              className: "tk-key",
              children: [
                s.jsx("span", {
                  className: "tk-glyph tk-glyph-square",
                  style: { "--tk-c": "transparent", boxShadow: "inset 0 0 0 1px var(--ink-muted)" },
                  "aria-hidden": "true",
                }),
                "missed spike (outline)",
              ],
            }),
          ],
        }),
      ],
    }),
  });
}
export { ts as SensingMatrix };
