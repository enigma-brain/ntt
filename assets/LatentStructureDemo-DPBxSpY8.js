import { r as R, j as e } from "./index-Ci_kntPc.js";
import {
  B as Q,
  C as U,
  h as T,
  S as Y,
  E as ee,
  F as te,
  G as k,
  J as RS,
  L as useC,
} from "./evaluation-Ca2g6OWf.js";
import { a as P, L as q, B as ne, P as re } from "./colors-BNFIJF04.js";
import { r as A, p as se, m as M } from "./rng-BW95R0eh.js";
import { u as E, r as B, g as oe, k as le } from "./linalg-D26bNsTG.js";
import { d as K, b as I, p as O, e as ie, y as ce, A as me, v as ue } from "./spikes-Dr-Ms6Pe.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const X = 24,
  G = 8,
  W = 4;
function pe(r, o, i) {
  const u = M(r * 131 + 7),
    v = Array.from({ length: 3 }, () => Array.from({ length: G }, () => 2.5 * A(u))),
    p = Array.from({ length: X }, (t, c) => v[c % 3].map((l) => l + A(u))),
    d = Array.from({ length: G }, () => Array.from({ length: W }, () => A(u) / Math.sqrt(G))),
    h = p.map((t) =>
      Array.from({ length: W }, (l, a) => t.reduce((n, s, x) => n + s * d[x][a], 0)).map(
        (l) => (1 - o) * l + o * 2 * A(u),
      ),
    ),
    _ = B(p, "correlation"),
    b = B(h, "euclidean"),
    g = oe(E(_), E(b)),
    j = [1, 2, 3, 4, 5, 6, 8, 10],
    y = j.map((t) => le(_, b, t));
  return { Dx: _, Dz: b, rsa: g, ks: j, knn: y, label: i === "population" ? "window" : "neuron" };
}
function de(r, o, i, u) {
  const v = M(r * 53 + 11),
    p = 10,
    d = 6,
    h = 4,
    b = Array.from({ length: p }, () => Array.from({ length: d * h }, () => i * A(v))).map((a) =>
      Array.from({ length: o }, () => a.map((n) => n + u * A(v))),
    ),
    g = (a) => a.reduce((n, s) => n + s, 0) / a.length,
    j = (a) => {
      const n = g(a);
      return a.reduce((s, x) => s + (x - n) ** 2, 0) / a.length;
    },
    y = b.map((a) => Array.from({ length: d * h }, (n, s) => g(a.map((x) => x[s])))),
    S = g(Array.from({ length: d * h }, (a, n) => j(y.map((s) => s[n])))),
    t = g(b.map((a) => g(Array.from({ length: d * h }, (n, s) => j(a.map((x) => x[s])))))),
    c = t * (1 / o),
    l = Math.max(0, S - c);
  return {
    sigRaw: S,
    noiseVar: t,
    bias: c,
    sig: l,
    snr: t > 0 ? l / t : NaN,
    snrRaw: t > 0 ? S / t : NaN,
    trueSnr: (i * i) / (u * u),
  };
}
const N = 1e3,
  D = 25,
  Z = 24;
function V(r, o) {
  const i = o > 0 ? ce(r, me(o)) : r,
    u = Math.floor(i.length / D),
    v = new Array(u).fill(0);
  for (let p = 0; p < u; p++) {
    let d = 0;
    for (let h = 0; h < D; h++) d += i[p * D + h];
    v[p] = d;
  }
  return v;
}
function he(r, o, i) {
  const u = M(r * 17 + 23),
    v = (t) => 15 + 10 * Math.sin((2 * Math.PI * t) / 400),
    p = Array.from({ length: Z }, () => K(u, v, N, 30, 1.5)),
    d = p.map((t) => V(I(t, 1, N), o)),
    h = d.flat(),
    _ = h.reduce((t, c) => t + c, 0) / h.length,
    b = h.reduce((t, c) => t + (c - _) ** 2, 0) / h.length,
    g = i === "jitter" ? [0, 1, 3, 5, 10] : i === "drop_add" ? [0, 0.02, 0.05, 0.1, 0.2] : [0, 1, 3, 5, 10],
    j = g.map((t) => {
      let c = 0,
        l = 0;
      return (
        p.forEach((a, n) => {
          let s;
          if (i === "jitter") s = O(u, a, N, { jitterMs: t, jitterFrac: 0.2 });
          else if (i === "drop_add") s = O(u, a, N, { dropFrac: t, addFrac: t });
          else {
            const w = (u() * 2 - 1) * t;
            s = a.map((L) => L + w).filter((L) => L >= 0 && L < N);
          }
          const x = V(I(s, 1, N), o),
            z = d[n];
          let F = 0;
          for (let w = 0; w < z.length; w++) F += (x[w] - z[w]) ** 2;
          ((c += F / z.length), l++);
        }),
        b > 0 ? c / l / b : NaN
      );
    }),
    y = j.map((t) => 1 / (1 + t)),
    S = y.slice(1);
  return {
    levels: g,
    eps: j,
    soft: y,
    meanSoft: S.reduce((t, c) => t + c, 0) / S.length,
    windows: p,
    clean: d,
    sigmaJoint: b,
  };
}
const $ = [0, 0.01, 0.03, 0.1, 0.3, 1];
function ge(r, o) {
  var S;
  const i = M(r * 29 + 31),
    u = (t) => 15 + 10 * Math.sin((2 * Math.PI * t) / 400),
    p = Array.from({ length: 16 }, () => K(i, u, N, 30, 1.5)).map((t) => V(I(t, 1, N), o)),
    d = ((S = p[0]) == null ? void 0 : S.length) ?? 0,
    h = Array.from({ length: d }, (t, c) => {
      const l = p.map((n) => n[c]),
        a = l.reduce((n, s) => n + s, 0) / l.length;
      return l.reduce((n, s) => n + (s - a) ** 2, 0) / l.length;
    }),
    _ = (t, c) => {
      const l = new Float64Array(N);
      for (let a = 0; a < t.length; a++) {
        const n = Math.max(0, t[a]) / D;
        for (let s = 0; s < D; s++) l[a * D + s] = se(c, n);
      }
      return l;
    },
    b = (t) => {
      const c = new Float64Array(201);
      for (const l of t) {
        const a = ue(l, l, 100, !0);
        for (let n = 0; n < 201; n++) c[n] = c[n] + a[n];
      }
      return c;
    },
    g = p.map((t) => _(t, M(r * 97 + 1))),
    j = b(g);
  return {
    curve: $.map((t) => {
      const c = p.map((l) =>
        _(
          /* paper: Gaussian noise with std ε × the per-dimension std (ε = 0.1) */
          l.map((a, n) => a + t * Math.sqrt(h[n]) * A(i)),
          M(r * 97 + 1),
        ),
      );
      return ie(j, b(c));
    }),
    acg0: j,
  };
}
/* one caption per metric: says the data are simulated and names the one thing the sliders show */
const CAPTION = {
  rsa: "Simulated data. At zero distortion the latent is a linear map of the input, so the two RDMs order pairs the same way. Distortion replaces the map with noise.",
  rsa_sn:
    "Simulated data. At zero distortion the latent is a linear map of the input, so the two RDMs order pairs the same way. Distortion replaces the map with noise.",
  knn: "Simulated data. Distortion replaces the linear map from input to latent with noise. Cluster identity survives longest, so the overlap at small k falls more slowly than RSA.",
  snr: "Simulated data. The mean over R repeats still contains noise variance σ²/R, which inflates the raw signal variance. With few repeats the uncorrected SNR can be much too high.",
  robust_in:
    "Simulated data. Smoothing makes tokens move less under jitter and shift. It does nothing for dropped spikes, whose displacement scales with the fraction removed.",
  robust_lat:
    "Simulated data. A smoother toy tokenizer spreads each token over more bins, so the same latent noise changes the fine timing of the reconstruction more.",
};
function we({ focus: r = "rsa" }) {
  const o = useC(),
    [i, u] = R.useState(4),
    [v, p] = R.useState(0.3),
    [d, h] = R.useState(6),
    [_, b] = R.useState(1),
    [g, j] = R.useState(1),
    [y, S] = R.useState(10),
    [t, c] = R.useState("jitter"),
    l = r === "rsa_sn" ? "single_neuron" : "population",
    geo = r === "rsa" || r === "rsa_sn" || r === "knn",
    a = R.useMemo(() => (geo ? pe(i, v, l) : null), [geo, i, v, l]),
    n = R.useMemo(() => (r === "snr" ? de(i, d, _, g) : null), [r, i, d, _, g]),
    s = R.useMemo(() => (r === "robust_in" ? he(i, y, t) : null), [r, i, y, t]),
    x = R.useMemo(() => (r === "robust_lat" ? ge(i, y) : null), [r, i, y]),
    w = a ? a.Dx.length : 0,
    xl = t === "drop_add" ? "fraction dropped and added" : "level (ms)";
  return e.jsxs(Q, {
    caption: CAPTION[r] ?? CAPTION.rsa,
    children: [
      e.jsxs(U, {
        children: [
          geo
            ? e.jsx(T, {
                label: "Latent distortion",
                value: v,
                min: 0,
                max: 1,
                step: 0.02,
                onChange: p,
                format: (m) => m.toFixed(2),
              })
            : null,
          n
            ? e.jsxs(e.Fragment, {
                children: [
                  e.jsx(T, { label: "Repeats per stimulus", value: d, min: 2, max: 12, step: 1, onChange: h }),
                  e.jsx(T, {
                    label: "Signal amplitude",
                    value: _,
                    min: 0,
                    max: 3,
                    step: 0.1,
                    onChange: b,
                    format: (m) => m.toFixed(1),
                  }),
                  e.jsx(T, {
                    label: "Noise amplitude",
                    value: g,
                    min: 0.2,
                    max: 3,
                    step: 0.1,
                    onChange: j,
                    format: (m) => m.toFixed(1),
                  }),
                ],
              })
            : null,
          s || x
            ? e.jsx(T, {
                label: "Toy tokenizer smoothing τ",
                value: y,
                min: 0,
                max: 40,
                step: 1,
                onChange: S,
                unit: "ms",
              })
            : null,
          s
            ? e.jsx(Y, {
                label: "Corruption",
                value: t,
                onChange: c,
                options: [
                  { value: "jitter", label: "jitter 20% of spikes" },
                  { value: "drop_add", label: "drop and add" },
                  { value: "shift", label: "window shift" },
                ],
              })
            : null,
          e.jsx(ee, { seed: i, onChange: u }),
        ],
      }),
      a && r !== "knn"
        ? e.jsx(RS, {
            label: `RSA (${l === "population" ? "population" : "single-neuron"}, Spearman)`,
            value: a.rsa,
          })
        : null,
      a && r === "knn"
        ? e.jsx(RS, {
            label: "k-NN overlap, k = 3",
            value: a.knn[2] ?? null,
            items: [
              { label: "k = 10", value: a.knn[7] ?? null },
              { label: "RSA", value: a.rsa },
            ],
          })
        : null,
      n
        ? e.jsx(RS, {
            label: "SNR, bias-corrected",
            value: n.snr,
            items: [
              { label: "uncorrected", value: n.snrRaw },
              { label: "generator SNR", value: n.trueSnr },
            ],
          })
        : null,
      s
        ? e.jsx(RS, {
            label: "Mean soft retention",
            value: s.meanSoft,
            items: [{ label: "ε at the largest level", value: s.eps[s.eps.length - 1] ?? null }],
          })
        : null,
      x
        ? e.jsx(RS, {
            label: "ACG correlation at ε = 0.1",
            value: x.curve[3] ?? null,
            items: [
              { label: "at ε = 0.3", value: x.curve[4] ?? null },
              { label: "at ε = 1.0", value: x.curve[5] ?? null },
            ],
          })
        : null,
      n
        ? e.jsx(re, {
            items: [
              { label: "signal, bias-corrected", color: o.recon },
              { label: "noise", color: o.second },
              { label: "raw signal and bias", color: o.neutral },
            ],
          })
        : null,
      e.jsxs(te, {
        children: [
          a && r !== "knn"
            ? e.jsxs(e.Fragment, {
                children: [
                  e.jsx(k, {
                    title: `Input RDM (${a.label}s, correlation distance)`,
                    children: e.jsx(P, {
                      ariaLabel: "Input representational dissimilarity matrix",
                      matrix: a.Dx,
                      domain: [0, Math.max(...E(a.Dx))],
                      ramp: o.seqRamp,
                      size: 240,
                      labels: Array.from({ length: w }, (m, f) => `${a.label} ${f}`),
                    }),
                  }),
                  e.jsx(k, {
                    title: "Latent RDM (Euclidean)",
                    children: e.jsx(P, {
                      ariaLabel: "Latent representational dissimilarity matrix",
                      matrix: a.Dz,
                      domain: [0, Math.max(...E(a.Dz))],
                      ramp: o.seqRamp,
                      size: 240,
                      labels: Array.from({ length: w }, (m, f) => `${a.label} ${f}`),
                    }),
                  }),
                ],
              })
            : null,
          a && r === "knn"
            ? e.jsx(k, {
                children: e.jsx(q, {
                  ariaLabel: "k-nearest-neighbor overlap between input and latent geometry as a function of k",
                  series: [{ x: a.ks, y: a.knn, color: o.recon, points: !0 }],
                  yDomain: [0, 1],
                  xLabel: "k",
                  yLabel: "shared neighbors",
                  height: 200,
                  xTickValues: a.ks,
                }),
              })
            : null,
          n
            ? e.jsx(k, {
                children: e.jsx(ne, {
                  ariaLabel: "Raw signal variance, bias, corrected signal variance and noise variance",
                  values: [n.sigRaw, n.bias, n.sig, n.noiseVar],
                  labels: ["signal (raw)", "bias", "signal (corr.)", "noise"],
                  colors: [o.neutral, o.neutral, o.recon, o.second],
                  yLabel: "variance in latent space",
                  height: 200,
                  valueLabels: !0,
                }),
              })
            : null,
          s
            ? e.jsxs(e.Fragment, {
                children: [
                  e.jsx(k, {
                    title: "Normalized token displacement ε",
                    children: e.jsx(q, {
                      ariaLabel: "Normalized squared token displacement against corruption level",
                      series: [{ x: s.levels, y: s.eps, color: o.second, points: !0 }],
                      xLabel: xl,
                      yLabel: "ε",
                      height: 180,
                      xTickValues: s.levels,
                    }),
                  }),
                  e.jsx(k, {
                    title: "Soft retention s = 1 / (1 + ε)",
                    children: e.jsx(q, {
                      ariaLabel: "Soft retention against corruption level",
                      series: [{ x: s.levels, y: s.soft, color: o.recon, points: !0 }],
                      yDomain: [0, 1.02],
                      xLabel: xl,
                      yLabel: "s",
                      height: 180,
                      xTickValues: s.levels,
                      hlines: [{ at: 1, label: "no change", dashed: !1 }],
                    }),
                  }),
                ],
              })
            : null,
          x
            ? e.jsx(k, {
                children: e.jsx(q, {
                  ariaLabel: "ACG correlation between clean and latent-perturbed reconstructions against latent noise fraction",
                  series: [
                    {
                      x: $.map((m) => Math.log10(Math.max(m, 0.003))),
                      y: x.curve,
                      color: o.recon,
                      points: !0,
                    },
                  ],
                  xTickValues: $.map((m) => Math.log10(Math.max(m, 0.003))),
                  xTickFormat: (m) => {
                    const f = Math.pow(10, m);
                    return f < 0.005 ? "0" : String(Math.round(f * 100) / 100);
                  },
                  yDomain: [-0.1, 1.02],
                  xLabel: "noise std fraction ε (σ_corr = ε σ_tok)",
                  yLabel: "ACG correlation",
                  height: 200,
                  vlines: [{ at: Math.log10(0.1), label: "ε = 0.1" }],
                }),
              })
            : null,
        ],
      }),
    ],
  });
}
export { we as default };
