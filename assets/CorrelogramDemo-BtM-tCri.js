import { r as x, j as e } from "./index-Ci_kntPc.js";
import {
  B as le,
  C as me,
  S as SG,
  h as A,
  E as ue,
  F as he,
  G as P,
  J as RS,
  L as useC,
} from "./evaluation-Ca2g6OWf.js";
import { P as fe, L as Q, a as X } from "./colors-BNFIJF04.js";
import { p as ge, m as de } from "./rng-BW95R0eh.js";
import { p as xe, b as K, v as f, e as R, a as Ce, x as be, z as ye, g as je, r as rb } from "./spikes-Dr-Ms6Pe.js";
import "./Term-DRTKHrHY.js";
import "./d3-BAmWK87L.js";
const g = 8e3,
  c = 100,
  /* paper: ACG/CCG at 1, 5 and 10 ms bins, lags out to ±100 bins (±100 × bin ms), scores averaged over bins */
  BINS = [1, 5, 10],
  l = 6,
  ve = [
    [0, 1],
    [2, 3],
    [1, 4],
  ];
function Ae(n, i, y, L) {
  const h = Array.from({ length: l }, () => je(n, i, g, y));
  for (const [O, C] of ve) {
    const _ = [];
    for (const u of h[O]) n() < L && _.push(u + 2 + n() * 3);
    h[C] = h[C].concat(_.filter((u) => u < g)).sort((u, S) => u - S);
  }
  return h;
}
function we({ focus: n = "acg" }) {
  const i = useC(),
    [y, L] = x.useState(5),
    [h, O] = x.useState(4),
    [C, _] = x.useState(0.3),
    [u, S] = x.useState(2),
    [z, W] = x.useState(0.1),
    [b, Y] = x.useState(3),
    [pb, PB] = x.useState(1),
    r = x.useMemo(() => {
      const s = de(y * 977 + 1),
        p = Ae(s, 12, h, C),
        oe = p.map((o) => xe(s, o, g, { jitterMs: u, jitterFrac: 1, dropFrac: z, addFrac: z })),
        v = p.map((o) => K(o, 1, g)),
        d = oe.map((o) => K(o, 1, g)),
        w = new Float64Array(g),
        F = v[0];
      for (let o = 0; o < g; o += 10) {
        let t = 0;
        for (let a = o; a < o + 10; a++) t += F[a];
        for (let a = o; a < o + 10; a++) w[a] = ge(s, t / 10);
      }
      const mean = (a) => a.reduce((o, t) => o + t, 0) / a.length,
        per = BINS.map((bw) => {
          const vb = v.map((o) => rb(o, bw)),
            db = d.map((o) => rb(o, bw)),
            wb = rb(w, bw),
            acgO = f(vb[0], vb[0], c, !0),
            acgR = f(db[0], db[0], c, !0),
            acgP = f(wb, wb, c, !0),
            ccgO = f(vb[0], vb[1], c),
            ccgR = f(db[0], db[1], c),
            pairs = [];
          for (let o = 0; o < l; o++)
            for (let t = o + 1; t < l; t++) pairs.push(R(f(vb[o], vb[t], c), f(db[o], db[t], c)));
          const fin = pairs.filter(Number.isFinite);
          return {
            bw,
            acgO,
            acgR,
            acgP,
            ccgO,
            ccgR,
            acg: R(acgO, acgR),
            acgP0: R(acgO, acgP),
            ccg: R(ccgO, ccgR),
            ccgMean: fin.length ? mean(fin) : NaN,
          };
        }),
        N = per[BINS.indexOf(pb)].acgO,
        q = per[BINS.indexOf(pb)].acgR,
        E = per[BINS.indexOf(pb)].acgP,
        I = per[BINS.indexOf(pb)].ccgO,
        U = per[BINS.indexOf(pb)].ccgR,
        ae = mean(per.map((o) => o.acg)),
        te = mean(per.map((o) => o.acgP0)),
        se = mean(per.map((o) => o.ccg)),
        Z = (o) => {
          const t = Array.from({ length: l }, () => new Array(l).fill(NaN));
          for (let a = 0; a < l; a++)
            for (let m = a + 1; m < l; m++) {
              const J = be(ye(f(o[a], o[m], c)));
              ((t[a][m] = J), (t[m][a] = J));
            }
          return t;
        },
        H = Z(v),
        V = Z(d),
        B = (o) => {
          const t = new Set();
          for (let a = 0; a < l; a++) for (let m = a + 1; m < l; m++) o[a][m] > b && t.add(`${a}-${m}`);
          return t;
        },
        M = B(H),
        k = B(V);
      let G = 0;
      for (const o of M) k.has(o) && G++;
      const ne = Ce(G, k.size - G, M.size - G),
        ie = mean(per.map((o) => o.ccgMean));
      return {
        acgO: N,
        acgR: q,
        acgP: E,
        ccgO: I,
        ccgR: U,
        acgCorr: ae,
        acgCorrP: te,
        ccgCorr: se,
        ccgMean: ie,
        zO: H,
        zR: V,
        cO: M,
        cR: k,
        fc: ne,
        per,
      };
    }, [y, h, C, u, z, b, pb]),
    j = Array.from({ length: 2 * c + 1 }, (s, p) => (p - c) * pb),
    T = Math.max(b * 1.5, ...r.zO.flat().filter(Number.isFinite), ...r.zR.flat().filter(Number.isFinite));
  return e.jsxs(le, {
    caption:
      n === "acg"
        ? "Simulated data: six units with a refractory dip and three directed couplings. Jitter blurs the ACG dip, and the Poisson floor has no dip."
        : "Simulated data: six units with a refractory dip and three directed couplings. Jitter blurs the CCG peak.",
    children: [
      e.jsxs(me, {
        children: [
          e.jsx(A, {
            label: "Refractory period",
            value: h,
            min: 0,
            max: 12,
            step: 0.5,
            onChange: O,
            unit: "ms",
            format: (s) => s.toFixed(1),
          }),
          e.jsx(A, {
            label: "Coupling probability",
            value: C,
            min: 0,
            max: 1,
            step: 0.05,
            onChange: _,
            format: (s) => s.toFixed(2),
          }),
          e.jsx(A, {
            label: "Reconstruction jitter",
            value: u,
            min: 0,
            max: 20,
            step: 0.5,
            onChange: S,
            unit: "ms",
            format: (s) => s.toFixed(1),
          }),
          e.jsx(A, {
            label: "Dropped and added spikes",
            value: z,
            min: 0,
            max: 0.4,
            step: 0.01,
            onChange: W,
            format: (s) => `${Math.round(s * 100)}%`,
          }),
          n === "fc"
            ? e.jsx(A, {
                label: "|z| threshold",
                value: b,
                min: 1,
                max: 6,
                step: 0.25,
                onChange: Y,
                format: (s) => s.toFixed(2),
              })
            : null,
          n === "fc"
            ? null
            : e.jsx(SG, {
                label: "Plotted bin",
                value: pb,
                onChange: PB,
                options: BINS.map((o) => ({ value: o, label: `${o} ms` })),
              }),
          e.jsx(ue, { seed: y, onChange: L }),
        ],
      }),
      e.jsx(RS, {
        label:
          n === "ccg"
            ? "CCG correlation (coupled pair 0–1, mean over 1, 5, 10 ms bins)"
            : n === "fc"
              ? `Functional-connectivity F1 (|z| > ${b})`
              : "ACG correlation (unit 0, mean over 1, 5, 10 ms bins)",
        value: n === "ccg" ? r.ccgCorr : n === "fc" ? r.fc.f1 : r.acgCorr,
        marks: n === "acg" ? [{ kind: "floor", label: "Poisson floor", at: r.acgCorrP }] : [],
        items:
          n === "ccg"
            ? [
                { label: "Mean over 15 pairs and 3 bins", value: r.ccgMean },
                ...r.per.map((o) => ({ label: `${o.bw} ms bins`, value: o.ccg })),
              ]
            : n === "fc"
              ? [
                  { label: "Precision", value: r.fc.precision },
                  { label: "Recall", value: r.fc.recall },
                  { label: "Connected pairs, original", value: r.cO.size },
                  { label: "Connected pairs, reconstruction", value: r.cR.size },
                ]
              : r.per.map((o) => ({ label: `${o.bw} ms bins`, value: o.acg })),
      }),
      n === "fc"
        ? null
        : e.jsx(fe, {
            items: [
              { label: "original", color: i.original },
              { label: "reconstruction", color: i.recon },
              ...(n === "acg" ? [{ label: "Poisson floor (10 ms)", color: i.poisson, dashed: !0 }] : []),
            ],
          }),
      e.jsxs(he, {
        children: [
          n !== "acg" ? null : e.jsxs(P, {
            title: `Autocorrelogram of unit 0 (±${100 * pb} ms, ${pb} ms bins)`,
            children: [
              e.jsx(Q, {
                ariaLabel: "Autocorrelograms of the original, reconstructed and Poisson-floor unit",
                series: [
                  { x: j, y: r.acgO, color: i.original, width: 1.5 },
                  { x: j, y: r.acgR, color: i.recon, width: 1.5 },
                  { x: j, y: r.acgP, color: i.poisson, dashed: !0, width: 1.25 },
                ],
                xLabel: "lag (ms)",
                yLabel: "coincidences",
                height: 190,
              }),
            ],
          }),
          n !== "ccg" ? null : e.jsxs(P, {
            title: `Cross-correlogram of the coupled pair 0 → 1 (±${100 * pb} ms, ${pb} ms bins)`,
            children: [
              e.jsx(Q, {
                ariaLabel: "Cross-correlograms of the coupled pair in the original and the reconstruction",
                series: [
                  { x: j, y: r.ccgO, color: i.original, width: 1.5 },
                  { x: j, y: r.ccgR, color: i.recon, width: 1.5 },
                ],
                xLabel: "lag (ms)",
                yLabel: "coincidences",
                height: 190,
                vlines: [{ at: 0 }],
              }),
            ],
          }),
          n === "fc"
            ? e.jsxs(e.Fragment, {
                children: [
                  e.jsxs(P, {
                    title: `Peak |z| of each pair's CCG (original, threshold ${b})`,
                    children: [
                      e.jsx(X, {
                        ariaLabel: "Peak z-scores of pairwise cross-correlograms in the original",
                        matrix: r.zO,
                        domain: [0, T],
                        ramp: i.seqRamp,
                        size: 200,
                        labels: Array.from({ length: l }, (s, p) => `unit ${p}`),
                      }),
                      e.jsxs("p", {
                        className: "xs muted",
                        children: ["Connected: ", Array.from(r.cO).join(", ") || "none"],
                      }),
                    ],
                  }),
                  e.jsxs(P, {
                    title: "Peak |z| in the reconstruction",
                    children: [
                      e.jsx(X, {
                        ariaLabel: "Peak z-scores of pairwise cross-correlograms in the reconstruction",
                        matrix: r.zR,
                        domain: [0, T],
                        ramp: i.seqRamp,
                        size: 200,
                        labels: Array.from({ length: l }, (s, p) => `unit ${p}`),
                      }),
                      e.jsxs("p", {
                        className: "xs muted",
                        children: ["Connected: ", Array.from(r.cR).join(", ") || "none"],
                      }),
                    ],
                  }),
                ],
              })
            : null,
        ],
      }),
    ],
  });
}
export { we as default };
