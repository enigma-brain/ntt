/* The bottleneck playground, shown inside its disclosure at the bottom of the Tokenizers page
   (#tokenizers-bottlenecks, also #tokenizers-playground): a toy latent to quantize, the five bottlenecks,
   and the compression calculator. No h1 and no lede here: the section on the page carries them.
   Headings are h4 (h5 for the bottleneck names). */
import {
  u as ne,
  r as Q,
  X as P,
  j as e,
  C as ie,
  w as oe,
  Y as G,
  i as useTheme,
} from "./index-Ci_kntPc.js";
import { T as y } from "./Term-DRTKHrHY.js";
import { M as A } from "./Math-BUuwxK60.js";
/* empty css                   */ import "./katex-Dg_knMyg.js";
const Y = [
    { id: "vae", label: "VAE noise (β)" },
    { id: "fsq", label: "FSQ (L levels)" },
    { id: "vq", label: "VQ (K codes)" },
    { id: "rvq", label: "RVQ (stages)" },
    { id: "lfq", label: "LFQ (sign bits)" },
  ],
  K = 3.2;
function ce(h, n) {
  const q = G(h * 31 + 5),
    p = [
      [-1.4, -0.9],
      [1.3, 0.8],
      [0.2, -1.8],
      [-0.4, 1.7],
    ],
    g = [];
  for (let d = 0; d < n; d++) {
    const f = p[d % p.length],
      u = P(q),
      b = P(q),
      o = 0.35 + 0.25 * (d % 2),
      x = 0.6,
      i = (d % p.length) * 0.7;
    g.push([
      f[0] + o * u * Math.cos(i) - x * b * Math.sin(i) * 0.5,
      f[1] + o * u * Math.sin(i) + x * b * Math.cos(i) * 0.5,
    ]);
  }
  return g;
}
function Z(h, n, q, p = 15) {
  const g = G(q * 97 + n),
    first = h[Math.floor(g() * h.length)],
    d = [[first[0], first[1]]]; /* copies: the Lloyd updates below must not move the input points */
  for (; d.length < n;) {
    const u = h.map((i) => Math.min(...d.map((N) => (i[0] - N[0]) ** 2 + (i[1] - N[1]) ** 2))),
      b = u.reduce((i, N) => i + N, 0);
    let o = g() * b,
      x = 0;
    for (; x < h.length - 1 && ((o -= u[x]), !(o <= 0)); x++);
    d.push([h[x][0], h[x][1]]);
  }
  let f = new Array(h.length).fill(0);
  for (let u = 0; u < p; u++) {
    f = h.map((x) => {
      let i = 0,
        N = 1 / 0;
      return (
        d.forEach((k, I) => {
          const m = (x[0] - k[0]) ** 2 + (x[1] - k[1]) ** 2;
          m < N && ((N = m), (i = I));
        }),
        i
      );
    });
    const b = d.map(() => [0, 0]),
      o = d.map(() => 0);
    (h.forEach((x, i) => {
      ((b[f[i]][0] += x[0]), (b[f[i]][1] += x[1]), o[f[i]]++);
    }),
      d.forEach((x, i) => {
        o[i] > 0 && ((x[0] = b[i][0] / o[i]), (x[1] = b[i][1] / o[i]));
      }));
  }
  return { codes: d.map((u) => [u[0], u[1]]), assign: f };
}
function R(h, n, q) {
  const p = Math.tanh(h / q),
    g = (n - 1) / 2,
    d = n % 2 === 0 ? 0.5 : 0,
    f = Math.round(p * g - d) + d,
    u = Math.max(-g, Math.min(g, f)),
    b = Math.max(-0.995, Math.min(0.995, u / g));
  return { q: q * Math.atanh(b), idx: Math.round(u + g) };
}
function he() {
  const h = ne(),
    [n, q] = Q.useState("fsq"),
    [p, g] = Q.useState(300),
    [d, f] = Q.useState(1),
    [u, b] = Q.useState(0.2),
    [o, x] = Q.useState(5),
    [i, N] = Q.useState(8),
    [k, I] = Q.useState(2),
    m = Q.useMemo(() => ce(d, p), [d, p]),
    l = Q.useMemo(() => {
      const s = G(d * 3 + 11);
      let a = [],
        $ = [],
        z = null,
        M = 0,
        _ = 0,
        C = "";
      if (n === "vae") {
        const t = Math.sqrt(u),
          r = 1 / (1 + u);
        ((a = m.map((c) => [c[0] * r + t * P(s), c[1] * r + t * P(s)])),
          (_ = 2 * 16),
          (C = "continuous: 2 values × 16 bits"));
      } else if (n === "fsq") {
        ((a = m.map((t) => {
          const r = R(t[0], o, 2.2),
            c = R(t[1], o, 2.2);
          return ($.push(r.idx * o + c.idx), [r.q, c.q]);
        })),
          (M = o * o),
          (_ = Math.log2(M)),
          (C = `${o} × ${o} = ${M} implicit codes`),
          (z = []));
        for (let t = 0; t < o; t++)
          for (let r = 0; r < o; r++)
            z.push([
              R(
                2.2 * Math.atanh(Math.max(-0.995, Math.min(0.995, (t - (o - 1) / 2) / ((o - 1) / 2)))),
                o,
                2.2,
              ).q,
              R(
                2.2 * Math.atanh(Math.max(-0.995, Math.min(0.995, (r - (o - 1) / 2) / ((o - 1) / 2)))),
                o,
                2.2,
              ).q,
            ]);
      } else if (n === "vq") {
        const t = Z(m, i, d);
        ((a = m.map((r, c) => t.codes[t.assign[c]])),
          ($ = t.assign),
          (z = t.codes),
          (M = i),
          (_ = Math.log2(i)),
          (C = `${i} learned codes (k-means)`));
      } else if (n === "rvq") {
        let t = m.map((c) => [c[0], c[1]]);
        a = m.map(() => [0, 0]);
        const r = [];
        for (let c = 0; c < k; c++) {
          const v = Z(t, i, d + c);
          (c === 0 && r.push(...v.assign),
            (t = t.map((E, V) => [E[0] - v.codes[v.assign[V]][0], E[1] - v.codes[v.assign[V]][1]])),
            (a = a.map((E, V) => [E[0] + v.codes[v.assign[V]][0], E[1] + v.codes[v.assign[V]][1]])),
            c === 0 && (z = v.codes));
        }
        (($ = r),
          (M = i),
          (_ = k * Math.log2(i)),
          (C = `${k} stages × ${i} codes = ${k * Math.log2(i)} bits`));
      } else {
        const t = m.reduce((r, c) => r + Math.abs(c[0]) + Math.abs(c[1]), 0) / (2 * m.length);
        ((a = m.map((r) => {
          const c = (r[0] >= 0 ? 1 : 0) * 2 + (r[1] >= 0 ? 1 : 0);
          return ($.push(c), [Math.sign(r[0] || 1) * t, Math.sign(r[1] || 1) * t]);
        })),
          (z = [
            [-t, -t],
            [-t, t],
            [t, -t],
            [t, t],
          ]),
          (M = 4),
          (_ = 2),
          (C = "2 sign bits → 4 codes"));
      }
      const se = m.reduce((t, r, c) => t + (r[0] - a[c][0]) ** 2 + (r[1] - a[c][1]) ** 2, 0) / m.length,
        T = new Array(M).fill(0);
      $.forEach((t) => {
        t >= 0 && t < M && T[t]++;
      });
      const te = T.filter((t) => t > 0).length,
        U = T.filter((t) => t > 0).map((t) => t / m.length),
        ae = U.length ? Math.exp(-U.reduce((t, r) => t + r * Math.log(r), 0)) : 0;
      return {
        q: a,
        codeIdx: $,
        codebook: z,
        nCodes: M,
        bits: _,
        label: C,
        mse: se,
        usage: T,
        used: te,
        perplexity: ae,
      };
    }, [m, n, u, o, i, k, d]),
    w = 420,
    j = 16,
    S = (s) => j + ((s + K) / (2 * K)) * (w - 2 * j),
    F = (s) => w - j - ((s + K) / (2 * K)) * (w - 2 * j),
    B = n === "vae" ? h.bottleneck.continuous : h.bottleneck.discrete,
    /* error lines are fainter on the dark ground at the same alpha */
    errA = useTheme() === "dark" ? 0.5 : 0.28,
    [hov, setHov] = Q.useState(null),
    clipId = Q.useId().replace(/:/g, ""),
    isCode = n !== "vae",
    /* slider with an italic symbol, a caps label and a live numeric read-out */
    slider = (sym, label, value, props, title) =>
      e.jsxs("label", {
        className: "tk-field tk-slider",
        title,
        children: [
          e.jsxs("span", {
            className: "tk-field-head",
            children: [
              e.jsxs("span", { className: "tk-label", children: [e.jsx("i", { children: sym }), " · ", label] }),
              e.jsx("output", { className: "tk-value", children: value }),
            ],
          }),
          e.jsx("input", { type: "range", ...props }),
        ],
      }),
    /* the bottleneck switch sits in the figure head; the row above the plot holds that bottleneck's parameters */
    segCtl = e.jsxs("div", {
      className: "tk-field tk-field-inline",
      children: [
        e.jsx("span", { className: "tk-label", id: "pg-bn-label", children: "Bottleneck" }),
        e.jsx("div", {
          className: "seg",
          role: "group",
          "aria-labelledby": "pg-bn-label",
          children: Y.map((s) =>
            e.jsx(
              "button",
              {
                type: "button",
                className: "seg-btn",
                "aria-pressed": n === s.id,
                title: s.label,
                onClick: () => {
                  (q(s.id), setHov(null));
                },
                children: s.label.replace(/ \(.*\)/, ""),
              },
              s.id,
            ),
          ),
        }),
      ],
    }),
    ee = e.jsxs("div", {
      className: "tk-toolbar",
      children: [
        n === "vae"
          ? slider(
              "β",
              "noise level",
              u.toFixed(2),
              { min: 0, max: 1, step: 0.01, value: u, onChange: (s) => b(Number(s.target.value)) },
              "noise σ = √β, means shrunk by 1/(1 + β)",
            )
          : null,
        n === "fsq"
          ? slider("L", "levels per dimension", o, {
              min: 2,
              max: 16,
              value: o,
              onChange: (s) => x(Number(s.target.value)),
            })
          : null,
        n === "vq" || n === "rvq"
          ? slider("K", n === "rvq" ? "codes per stage" : "codes", i, {
              min: 2,
              max: 32,
              value: i,
              onChange: (s) => N(Number(s.target.value)),
            })
          : null,
        n === "rvq"
          ? slider("Q", `residual stage${k > 1 ? "s" : ""}`, k, {
              min: 1,
              max: 4,
              value: k,
              onChange: (s) => I(Number(s.target.value)),
            })
          : null,
        slider("N", "points", p, {
          min: 50,
          max: 600,
          step: 50,
          value: p,
          onChange: (s) => g(Number(s.target.value)),
        }),
        e.jsx("button", {
          type: "button",
          className: "btn btn-sm",
          onClick: () => f((s) => s + 1),
          children: "Redraw cloud",
        }),
      ],
    }),
    W = l.usage,
    H = Math.max(1, ...W),
    D = 320,
    L = 120,
    O = D / Math.max(1, W.length),
    barW = Math.max(1, Math.min(40, O - 2)),
    barR = Math.min(2.5, barW / 2),
    barPath = (x, h) =>
      h <= barR
        ? `M${x} ${L}v${-h}h${barW}v${h}z`
        : `M${x} ${L}v${-(h - barR)}q0 ${-barR} ${barR} ${-barR}h${barW - 2 * barR}q${barR} 0 ${barR} ${barR}v${h - barR}z`,
    wideBands = O >= 36,
    dim = (a) => hov !== null && l.codeIdx[a] !== hov,
    clampK = (s) => Math.max(-K, Math.min(K, s)),
    hovCode = hov !== null && l.codebook && l.codebook[hov] ? l.codebook[hov] : null;
  return e.jsx(ie, {
    caption:
      "Simulated data in two dimensions. VAE noise blurs every point, FSQ snaps to a fixed lattice that leaves codes unused where there is no data, and VQ places its codes on the data, so fewer bits give a smaller error.",
    controls: segCtl,
    children: e.jsxs(e.Fragment, {
      children: [
        ee,
        e.jsxs("div", {
          className: "tk-play",
          children: [
            e.jsxs("div", {
              children: [
                e.jsxs("div", {
                  className: "tk-plot",
                  onMouseLeave: () => setHov(null),
                  children: [
                    e.jsxs("svg", {
                      viewBox: `0 0 ${w} ${w}`,
                      role: "img",
                      "aria-label": `Toy latent cloud of ${p} points under the ${n.toUpperCase()} bottleneck`,
                      children: [
                        e.jsx("defs", {
                          children: e.jsx("clipPath", {
                            id: clipId,
                            children: e.jsx("rect", { x: j, y: j, width: w - 2 * j, height: w - 2 * j }),
                          }),
                        }),
                        [-3, -2, -1, 0, 1, 2, 3].map((s) =>
                          e.jsxs(
                            "g",
                            {
                              children: [
                                e.jsx("line", {
                                  x1: S(s),
                                  y1: j,
                                  x2: S(s),
                                  y2: w - j,
                                  className: s === 0 ? "tk-svg-zero" : "tk-svg-grid",
                                }),
                                e.jsx("line", {
                                  x1: j,
                                  y1: F(s),
                                  x2: w - j,
                                  y2: F(s),
                                  className: s === 0 ? "tk-svg-zero" : "tk-svg-grid",
                                }),
                              ],
                            },
                            s,
                          ),
                        ),
                        e.jsxs(
                          "g",
                          {
                            clipPath: `url(#${clipId})`,
                            className: "tk-fade",
                            children: [
                              n === "fsq" && l.codebook
                                ? l.codebook.map((s, a) =>
                                    e.jsx(
                                      "rect",
                                      {
                                        x: S(s[0]) - 2,
                                        y: F(s[1]) - 2,
                                        width: 4,
                                        height: 4,
                                        className: "tk-svg-lattice",
                                      },
                                      `l${a}`,
                                    ),
                                  )
                                : null,
                              m.map((s, a) =>
                                e.jsx(
                                  "line",
                                  {
                                    x1: S(s[0]),
                                    y1: F(s[1]),
                                    x2: S(l.q[a][0]),
                                    y2: F(l.q[a][1]),
                                    stroke: oe(B, errA),
                                    strokeWidth: 0.8,
                                    className: "tk-err",
                                    opacity: dim(a) ? 0.12 : 1,
                                  },
                                  `e${a}`,
                                ),
                              ),
                              m.map((s, a) =>
                                e.jsx(
                                  "circle",
                                  {
                                    cx: S(s[0]),
                                    cy: F(s[1]),
                                    r: 2.4,
                                    className: "tk-svg-muted tk-pt",
                                    opacity: hov === null ? 0.7 : dim(a) ? 0.18 : 1,
                                  },
                                  `p${a}`,
                                ),
                              ),
                              n === "vae"
                                ? l.q.map((s, a) =>
                                    e.jsx(
                                      "circle",
                                      { cx: S(s[0]), cy: F(s[1]), r: 2.4, fill: B, opacity: 0.75 },
                                      `q${a}`,
                                    ),
                                  )
                                : null,
                              isCode && l.codebook
                                ? l.codebook.map((s, a) =>
                                    (l.usage[a] ?? 0) > 0 || n !== "fsq"
                                      ? e.jsx(
                                          "rect",
                                          {
                                            x: S(s[0]) - 4.5,
                                            y: F(s[1]) - 4.5,
                                            width: 9,
                                            height: 9,
                                            rx: 1,
                                            fill: B,
                                            className: "tk-svg-ring tk-code-mark",
                                            opacity:
                                              hov !== null && hov !== a ? 0.3 : (l.usage[a] ?? 0) > 0 ? 1 : 0.35,
                                            onMouseEnter: () => setHov(a),
                                            children: e.jsx("title", {
                                              children: `code ${a}: used by ${l.usage[a] ?? 0} points`,
                                            }),
                                          },
                                          `c${a}`,
                                        )
                                      : null,
                                  )
                                : null,
                            ],
                          },
                          `${n}-${d}`,
                        ),
                        /* ticks and axis names are drawn after the marks, with a surface halo, so points cannot hide them */
                        [-2, 2].map((s) =>
                          e.jsxs(
                            "g",
                            {
                              children: [
                                e.jsx("text", { x: S(s), y: F(0) + 13, textAnchor: "middle", children: s }),
                                e.jsx("text", { x: S(0) - 6, y: F(s) + 4, textAnchor: "end", children: s }),
                              ],
                            },
                            `t${s}`,
                          ),
                        ),
                        e.jsx("text", {
                          x: w - j - 4,
                          y: F(0) - 6,
                          textAnchor: "end",
                          className: "tk-axis-name",
                          children: "z₁",
                        }),
                        e.jsx("text", { x: S(0) + 7, y: j + 12, className: "tk-axis-name", children: "z₂" }),
                      ],
                    }),
                    hovCode
                      ? e.jsxs("div", {
                          className: "viz-tip",
                          style: {
                            left: `${(S(clampK(hovCode[0])) / w) * 100}%`,
                            top: `${(F(clampK(hovCode[1])) / w) * 100}%`,
                            transform: `translate(${hovCode[0] > 1 ? "calc(-100% - 10px)" : "10px"}, 10px)`,
                          },
                          children: [
                            e.jsxs("b", { children: ["code ", hov] }),
                            " · ",
                            l.usage[hov] ?? 0,
                            " of ",
                            m.length,
                            " points",
                            n === "rvq" ? " (first stage)" : "",
                          ],
                        })
                      : null,
                  ],
                }),
                e.jsxs("div", {
                  className: "tk-legend",
                  style: { paddingTop: 8 },
                  children: [
                    e.jsxs("span", {
                      className: "tk-key",
                      children: [
                        e.jsx("span", { className: "tk-glyph", "aria-hidden": "true" }),
                        "original latent z",
                      ],
                    }),
                    e.jsxs("span", {
                      className: "tk-key",
                      children: [
                        e.jsx("span", {
                          className: `tk-glyph ${isCode ? "tk-glyph-square" : ""}`,
                          style: { "--tk-c": B },
                          "aria-hidden": "true",
                        }),
                        isCode ? "code (hover for its points)" : "noisy sample",
                      ],
                    }),
                    e.jsxs("span", {
                      className: "tk-key",
                      children: [
                        e.jsx("svg", {
                          width: "16",
                          height: "8",
                          viewBox: "0 0 16 8",
                          "aria-hidden": "true",
                          children: e.jsx("path", { d: "M0 4h16", stroke: B, strokeWidth: "1.25", opacity: "0.6" }),
                        }),
                        isCode ? "quantization error" : "displacement",
                      ],
                    }),
                    n === "fsq"
                      ? e.jsxs("span", {
                          className: "tk-key",
                          children: [
                            e.jsx("span", {
                              className: "tk-glyph tk-glyph-square",
                              style: { "--tk-c": "var(--line)", width: 5, height: 5 },
                              "aria-hidden": "true",
                            }),
                            "lattice point",
                          ],
                        })
                      : null,
                  ],
                }),
                n === "fsq"
                  ? e.jsx("p", {
                      className: "tk-caption",
                      children:
                        "The outermost level of each dimension inverts to a value outside the plotted range; error lines that leave the frame end there.",
                    })
                  : null,
              ],
            }),
            e.jsxs("div", {
              className: "tk-hist",
              children: [
                e.jsxs("p", {
                  className: "tk-readline",
                  "aria-live": "polite",
                  children: [
                    "Mean squared error ",
                    l.mse.toFixed(3),
                    ". ",
                    l.bits.toFixed(n === "fsq" ? 2 : 0),
                    " bits per token (",
                    l.label,
                    ").",
                    isCode ? ` ${l.used} of ${l.nCodes} codes used.` : "",
                  ],
                }),
                isCode
                  ? e.jsxs("div", {
                      className: "tk-hist-plot",
                      onMouseLeave: () => setHov(null),
                      children: [
                        e.jsxs("div", {
                          className: "tk-field-head",
                          style: { marginBottom: 6 },
                          children: [
                            e.jsxs("span", {
                              className: "tk-label",
                              children: ["Codebook usage", n === "rvq" ? " (first stage)" : ""],
                            }),
                            e.jsxs("span", {
                              className: "tk-value",
                              children: [
                                hov !== null ? `code ${hov}: ${W[hov] ?? 0} points` : `tallest bar ${H} points`,
                              ],
                            }),
                          ],
                        }),
                        e.jsxs("svg", {
                          viewBox: `0 0 ${D} ${L + 18}`,
                          role: "img",
                          "aria-label": `Codebook usage histogram over ${l.nCodes} codes`,
                          children: [
                            W.map((s, a) =>
                              e.jsxs(
                                "g",
                                {
                                  onMouseEnter: () => setHov(a),
                                  children: [
                                    e.jsx("rect", { x: a * O, y: 0, width: O, height: L, fill: "transparent" }),
                                    e.jsx("path", {
                                      d: barPath(a * O + (O - barW) / 2, Math.max(s > 0 ? 2 : 1, (s / H) * (L - 10))),
                                      fill: s > 0 ? B : "var(--line)",
                                      className: "tk-bar",
                                      opacity: hov !== null && hov !== a ? 0.3 : 1,
                                      children: e.jsx("title", { children: `code ${a}: ${s} points` }),
                                    }),
                                  ],
                                },
                                a,
                              ),
                            ),
                            e.jsx("line", { x1: 0, y1: L, x2: D, y2: L, className: "tk-svg-line" }),
                            e.jsx("text", {
                              x: wideBands ? O / 2 : 0,
                              y: L + 14,
                              textAnchor: wideBands ? "middle" : "start",
                              children: "code 0",
                            }),
                            e.jsxs("text", {
                              x: wideBands ? D - O / 2 : D,
                              y: L + 14,
                              textAnchor: wideBands ? "middle" : "end",
                              children: ["code ", Math.max(0, l.nCodes - 1)],
                            }),
                          ],
                        }),
                      ],
                    })
                  : e.jsx("p", {
                      className: "small muted",
                      children:
                        "The continuous case has no codebook; the error here is the noise the decoder must tolerate. Larger β pulls the posterior toward the prior and widens it.",
                    }),
                e.jsxs("div", {
                  className: "tk-formula small",
                  style: { marginTop: 0 },
                  children: [
                    n === "fsq"
                      ? e.jsx(A, {
                          display: !0,
                          tex: "\\hat z_d = \\tfrac{2}{L-1}\\,\\mathrm{round}\\!\\big(\\tfrac{L-1}{2}\\tanh(z_d)\\big),\\quad |\\mathcal C| = L^2",
                        })
                      : null,
                    n === "vq"
                      ? e.jsx(A, {
                          display: !0,
                          tex: "\\hat z = e_{k^*},\\quad k^* = \\arg\\min_k \\|z - e_k\\|_2,\\quad \\text{bits} = \\log_2 K",
                        })
                      : null,
                    n === "rvq"
                      ? e.jsx(A, {
                          display: !0,
                          /* same three statements, set on two lines: one line is wider than this column */
                          tex: "\\begin{gathered}\\hat z = \\sum_{s=1}^{Q} e^{(s)}_{k_s},\\quad k_s = \\arg\\min_k \\big\\|r_{s-1} - e^{(s)}_k\\big\\|_2,\\\\ \\text{bits} = Q\\log_2 K\\end{gathered}",
                        })
                      : null,
                    n === "lfq"
                      ? e.jsx(A, {
                          display: !0,
                          tex: "\\hat z_d = c\\cdot\\mathrm{sign}(z_d),\\quad \\text{index} = \\sum_d \\mathbb 1[z_d > 0]\\,2^d",
                        })
                      : null,
                    n === "vae"
                      ? e.jsx(A, {
                          display: !0,
                          tex: "\\tilde z = \\tfrac{1}{1+\\beta}\\,z + \\sqrt{\\beta}\\,\\epsilon,\\quad \\epsilon \\sim \\mathcal N(0, I)",
                        })
                      : null,
                  ],
                }),
              ],
            }),
          ],
        }),
      ],
    }),
  });
}
const Calculator = Q.lazy(() =>
  import("./CompressionCalculator-Yz7M4US3.js").then((m) => ({ default: m.CompressionCalculator })),
);
/* Small schematics, one per bottleneck: the same eight latents (grey) and what the bottleneck does to them. */
const DOTS = [
    [16, 22],
    [31, 14],
    [23, 35],
    [39, 28],
    [53, 58],
    [70, 50],
    [61, 75],
    [78, 66],
  ],
  CODES = [
    [27, 25],
    [66, 62],
  ];
function Sketch({ kind, color }) {
  const dots = DOTS.map(([x, y], k) => e.jsx("circle", { cx: x, cy: y, r: 2.2, className: "tk-sk-dot" }, k)),
    sq = (x, y, size = 6, key) =>
      e.jsx("rect", { x: x - size / 2, y: y - size / 2, width: size, height: size, rx: 1, fill: color }, key),
    marks = [];
  if (kind === "vae") DOTS.forEach(([x, y], k) => marks.push(e.jsx("circle", { cx: x, cy: y, r: 7.5, fill: color, opacity: 0.22 }, k)));
  else if (kind === "fsq")
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) marks.push(sq(13 + a * 22, 13 + b * 22, 5, `${a}-${b}`));
  else if (kind === "vq")
    CODES.forEach(([cx, cy], c) => {
      DOTS.slice(c * 4, c * 4 + 4).forEach(([x, y], k) =>
        marks.push(e.jsx("line", { x1: x, y1: y, x2: cx, y2: cy, stroke: color, strokeWidth: 1, opacity: 0.5 }, `l${c}${k}`)),
      );
      marks.push(sq(cx, cy, 7, `c${c}`));
    });
  else if (kind === "rvq")
    CODES.forEach(([cx, cy], c) => {
      marks.push(sq(cx, cy, 7, `c${c}`));
      [
        [-10, -7],
        [9, -9],
        [-7, 10],
        [11, 7],
      ].forEach(([dx, dy], k) => {
        marks.push(e.jsx("line", { x1: cx, y1: cy, x2: cx + dx, y2: cy + dy, stroke: color, strokeWidth: 1, opacity: 0.5 }, `l${c}${k}`));
        marks.push(sq(cx + dx, cy + dy, 3.5, `s${c}${k}`));
      });
    });
  else
    marks.push(
      e.jsx("path", { d: "M46 6v80M6 46h80", className: "tk-sk-axis" }, "ax"),
      sq(24, 24, 7, "a"),
      sq(68, 24, 7, "b"),
      sq(24, 68, 7, "c"),
      sq(68, 68, 7, "d"),
    );
  return e.jsxs("svg", {
    className: "tk-sketch",
    viewBox: "0 0 92 92",
    width: 92,
    height: 92,
    "aria-hidden": "true",
    children: [e.jsx("rect", { x: 0.5, y: 0.5, width: 91, height: 91, rx: 4, className: "tk-sk-frame" }), marks, dots],
  });
}
const KINDS = [
  {
    kind: "vae",
    name: e.jsx(y, { id: "vae-bottleneck", children: "VAE" }),
    text: "The posterior sample adds noise that the decoder must tolerate. The token stays continuous, so compression comes only from the latent width.",
  },
  {
    kind: "fsq",
    name: e.jsx(y, { id: "fsq", children: "FSQ" }),
    text: "FSQ bounds each dimension and rounds it to L levels. The codebook is the full lattice and needs no auxiliary loss, but codes stay unused where the data has no mass.",
  },
  {
    kind: "vq",
    name: e.jsx(y, { id: "vq", children: "VQ" }),
    text: "A learned codebook places its codes on the data, so the same bit budget gives a smaller error. The cost is a commitment loss and dead codes.",
  },
  {
    kind: "rvq",
    name: e.jsxs(e.Fragment, {
      children: [e.jsx(y, { id: "rvq", children: "RVQ" }), " and ", e.jsx(y, { id: "rfsq", children: "residual FSQ" })],
    }),
    text: "A further stage quantizes the residual of the previous one. Every stage adds precision and bits.",
  },
  {
    kind: "lfq",
    name: e.jsxs(e.Fragment, {
      children: [e.jsx(y, { id: "lfq", children: "LFQ" }), " and ", e.jsx(y, { id: "bsq", children: "BSQ" })],
    }),
    text: "One sign bit per dimension, so the code index is the binary word itself. Entropy losses keep the bits used; BSQ first projects onto the unit sphere.",
  },
];
function Playground() {
  const pal = ne();
  return e.jsxs("div", {
    className: "tk-detail",
    children: [
      e.jsxs("section", {
        "aria-labelledby": "pg-play",
        children: [
          e.jsx("h4", { id: "pg-play", className: "tk-h", children: "2D latent demo" }),
          e.jsx("p", {
            children: "Gray points show original 2D latents; colored points show quantized or noised outputs.",
          }),
          e.jsx(he, {}),
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "pg-kinds",
        children: [
          e.jsx("h4", { id: "pg-kinds", className: "tk-h", children: "Bottleneck types" }),
          e.jsx("ul", {
            className: "tk-kinds",
            children: KINDS.map((k) =>
              e.jsxs(
                "li",
                {
                  children: [
                    e.jsx(Sketch, {
                      kind: k.kind,
                      color: k.kind === "vae" ? pal.bottleneck.continuous : pal.bottleneck.discrete,
                    }),
                    e.jsxs("div", { children: [e.jsx("h5", { children: k.name }), e.jsx("p", { children: k.text })] }),
                  ],
                },
                k.kind,
              ),
            ),
          }),
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "pg-comp",
        children: [
          e.jsx("h4", { id: "pg-comp", className: "tk-h", children: "Bit-rate calculator" }),
          e.jsxs("p", {
            children: [
              "Input bits are U · T · log₂(Δ + 1) per patch; output bits are 16 per continuous latent dimension or log₂ V per discrete code. Their ratio is the ",
              e.jsx(y, { id: "compression-rate", children: "compression rate" }),
              ".",
            ],
          }),
          e.jsx(Q.Suspense, {
            fallback: e.jsx("div", { className: "chart-skeleton", style: { height: 320 }, "aria-busy": "true" }),
            children: e.jsx(Calculator, {}),
          }),
        ],
      }),
    ],
  });
}
export { Playground, Playground as default };
