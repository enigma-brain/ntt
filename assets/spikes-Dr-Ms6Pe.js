import { p as k, g as q, e as p } from "./rng-BW95R0eh.js";
function Y(t, n, o, a = 0) {
  const e = [];
  if (n <= 0) return e;
  const r = 1e3 / n,
    s = Math.max(0.1, r - a);
  let c = p(t, s);
  for (; c < o;) (e.push(c), (c += a + p(t, s)));
  return e;
}
function L(t, n, o, a, e = 0) {
  const r = [];
  if (n <= 0) return r;
  const s = Math.max(0.5, 1e3 / n - e);
  let c = q(t, a, s / a);
  for (; c < o;) (r.push(c), (c += e + q(t, a, s / a)));
  return r;
}
function C(t, n, o, a, e = 0) {
  const r = [];
  let s = p(t, 1e3 / a),
    c = -1 / 0;
  for (; s < o;) (s - c >= e && t() < n(s) / a && (r.push(s), (c = s)), (s += p(t, 1e3 / a)));
  return r;
}
function D(t, n, o, a = 3, e = 4) {
  const r = Y(t, n / a, o, e * a),
    s = [];
  for (const c of r) {
    const l = 1 + k(t, a - 1);
    for (let f = 0; f < l; f++) {
      const h = c + f * e + (t() - 0.5) * 1.5;
      h < o && s.push(h);
    }
  }
  return s.sort((c, l) => c - l);
}
function G(t, n, o, a) {
  const { jitterMs: e = 0, jitterFrac: r = 1, dropFrac: s = 0, addFrac: c = 0, quantizeMs: l = 0 } = a,
    f = [];
  for (const u of n) {
    if (t() < s) continue;
    let g = u;
    (e > 0 && t() < r && (g += (t() * 2 - 1) * e), g >= 0 && g < o && f.push(g));
  }
  const h = k(t, c * n.length);
  for (let u = 0; u < h; u++) f.push(t() * o);
  return (l > 0 ? f.map((u) => Math.floor(u / l) * l + l / 2) : f).sort((u, g) => u - g);
}
function K(t, n, o) {
  const a = Math.max(1, Math.ceil(o / n)),
    e = new Float64Array(a);
  for (let r = 0; r < t.length; r++) {
    const s = Math.floor(t[r] / n);
    s >= 0 && s < a && (e[s] = e[s] + 1);
  }
  return e;
}
function P(t, n) {
  const o = Math.max(1, Math.round(n)),
    a = Math.floor(t.length / o),
    e = new Float64Array(a);
  for (let r = 0; r < a; r++) {
    let s = 0;
    for (let c = 0; c < o; c++) s += t[r * o + c];
    e[r] = s;
  }
  return e;
}
function b(t) {
  let n = 0;
  for (let o = 0; o < t.length; o++) n += t[o];
  return t.length ? n / t.length : NaN;
}
function j(t, n = 0) {
  if (t.length <= n) return NaN;
  const o = b(t);
  let a = 0;
  for (let e = 0; e < t.length; e++) {
    const r = t[e] - o;
    a += r * r;
  }
  return a / (t.length - n);
}
function I(t, n = 0) {
  return Math.sqrt(j(t, n));
}
function S(t) {
  if (!t.length) return NaN;
  const n = Array.from(t).sort((a, e) => a - e),
    o = n.length >> 1;
  return n.length % 2 ? n[o] : (n[o - 1] + n[o]) / 2;
}
function U(t, n) {
  const o = Math.min(t.length, n.length);
  if (o < 2) return NaN;
  let a = 0,
    e = 0;
  for (let l = 0; l < o; l++) ((a += t[l]), (e += n[l]));
  ((a /= o), (e /= o));
  let r = 0,
    s = 0,
    c = 0;
  for (let l = 0; l < o; l++) {
    const f = t[l] - a,
      h = n[l] - e;
    ((r += f * h), (s += f * f), (c += h * h));
  }
  return s <= 0 || c <= 0 ? NaN : r / Math.sqrt(s * c);
}
function J(t, n) {
  return n > 0 ? (t.length / n) * 1e3 : NaN;
}
function O(t) {
  const n = b(t);
  return n > 0 ? j(t) / n : NaN;
}
function Q(t, n, o) {
  const a = new Uint8Array(n.length),
    e = [],
    r = [];
  let s = 0;
  for (let l = 0; l < t.length; l++) {
    const f = t[l];
    for (; s < n.length && n[s] < f - o;) s++;
    let h = -1,
      M = 1 / 0;
    for (let u = s; u < n.length; u++) {
      const g = n[u];
      if (g > f + o) break;
      if (a[u]) continue;
      const x = Math.abs(g - f);
      x < M && ((M = x), (h = u));
    }
    h >= 0 && ((a[h] = 1), e.push([l, h]), r.push(M));
  }
  const c = e.length;
  return { tp: c, fp: n.length - c, fn: t.length - c, deltas: r, pairs: e };
}
function R(t, n, o) {
  const a = t + n > 0 ? t / (t + n) : NaN,
    e = t + o > 0 ? t / (t + o) : NaN,
    r = 2 * t + n + o > 0 ? (2 * t) / (2 * t + n + o) : NaN;
  return { precision: a, recall: e, f1: r };
}
function _(t) {
  const n = Math.max(1, Math.ceil(4 * t)),
    o = new Float64Array(2 * n + 1);
  let a = 0;
  for (let r = -n; r <= n; r++) {
    const s = Math.exp(-(r * r) / (2 * t * t));
    ((o[r + n] = s), (a += s * s));
  }
  const e = Math.sqrt(a);
  for (let r = 0; r < o.length; r++) o[r] = o[r] / e;
  return o;
}
function v(t, n) {
  const o = t.length,
    a = (n.length - 1) >> 1,
    e = new Float64Array(o);
  for (let r = 0; r < o; r++) {
    const s = t[r];
    if (s !== 0)
      for (let c = 0; c < n.length; c++) {
        const l = r + c - a;
        l >= 0 && l < o && (e[l] = e[l] + s * n[c]);
      }
  }
  return e;
}
function W(t, n, o) {
  const a = _(o),
    e = v(t, a),
    r = v(n, a);
  let s = 0,
    c = 0;
  for (let l = 0; l < e.length; l++) {
    const f = e[l] - r[l];
    ((s += f * f), (c += t[l]));
  }
  return { value: c > 0 ? s / c : NaN, gx: e, gy: r };
}
function Z(t) {
  const n = [];
  for (let o = 1; o < t.length; o++) n.push(t[o] - t[o - 1]);
  return n;
}
function $(t) {
  const n = b(t);
  return t.length > 1 && n > 0 ? I(t, 1) / n : NaN;
}
function z(t) {
  if (t.length < 2) return NaN;
  let n = 0;
  for (let o = 0; o < t.length - 1; o++) {
    const a = t[o],
      e = t[o + 1];
    a + e > 0 && (n += (2 * Math.abs(e - a)) / (a + e));
  }
  return n / (t.length - 1);
}
function B(t, n) {
  if (!t.length || !n.length) return NaN;
  const o = Array.from(t).sort((l, f) => l - f),
    a = Array.from(n).sort((l, f) => l - f),
    e = o.concat(a).sort((l, f) => l - f);
  let r = 0,
    s = 0,
    c = 0;
  for (let l = 0; l < e.length - 1; l++) {
    const f = e[l],
      h = e[l + 1];
    for (; r < o.length && o[r] <= f;) r++;
    for (; s < a.length && a[s] <= f;) s++;
    c += Math.abs(r / o.length - s / a.length) * (h - f);
  }
  return c;
}
function H(t, n) {
  const o = new Array(n.length - 1).fill(0);
  for (let a = 0; a < t.length; a++) {
    const e = t[a];
    for (let r = 0; r < n.length - 1; r++)
      if (e >= n[r] && e < n[r + 1]) {
        o[r] = o[r] + 1;
        break;
      }
  }
  return o;
}
function tt(t, n, o) {
  return Array.from({ length: o }, (a, e) => t + ((n - t) * e) / (o - 1));
}
function nt(t, n, o, a = !1) {
  const e = Math.min(t.length, n.length),
    r = o,
    s = new Float64Array(2 * r + 1);
  for (let c = 0; c < e; c++) {
    const l = t[c];
    if (l !== 0)
      for (let f = -r; f <= r; f++) {
        const h = c + f;
        h >= 0 && h < e && (s[f + r] = s[f + r] + l * n[h]);
      }
  }
  return (a && (s[r] = 0), s);
}
function ot(t) {
  const n = b(t),
    o = I(t),
    a = new Float64Array(t.length);
  for (let e = 0; e < t.length; e++) a[e] = o > 0 ? (t[e] - n) / o : 0;
  return a;
}
function et(t) {
  let n = 0;
  for (let o = 0; o < t.length; o++) n = Math.max(n, Math.abs(t[o]));
  return n;
}
function rt(t, n, o = 50, a = 5) {
  const e = Math.min(t.length, n.length),
    r = {
      mi: NaN,
      hX: NaN,
      hY: NaN,
      nmi: NaN,
      bias: NaN,
      reliable: !1,
      n: e,
      occupied: 0,
      table: [],
      xVals: [],
      yVals: [],
      ratio: NaN,
    };
  if (e < o) return r;
  let s = 0,
    c = 0;
  for (let i = 0; i < e; i++) ((s = Math.max(s, Math.round(t[i]))), (c = Math.max(c, Math.round(n[i]))));
  const l = Array.from({ length: s + 1 }, () => new Array(c + 1).fill(0));
  for (let i = 0; i < e; i++) {
    const m = l[Math.round(t[i])],
      N = Math.round(n[i]);
    m[N] = m[N] + 1;
  }
  const f = l.map((i) => i.reduce((m, N) => m + N, 0)),
    h = new Array(c + 1).fill(0);
  for (const i of l)
    i.forEach((m, N) => {
      h[N] = h[N] + m;
    });
  const M = (i) => {
      let m = 0;
      for (const N of i)
        if (N > 0) {
          const F = N / e;
          m -= F * Math.log2(F);
        }
      return m;
    },
    u = M(f),
    g = M(h),
    x = M(l.flat()),
    y = l.flat().filter((i) => i > 0).length,
    T = f.filter((i) => i > 0).length,
    V = h.filter((i) => i > 0).length,
    d = (y - T - V + 1) / (2 * e * Math.LN2),
    w = Math.max(0, u + g - x - d),
    A = y > 0 ? e / y : NaN,
    X = u > 1e-10 && !(y > 0 && A < a);
  return {
    mi: w,
    hX: u,
    hY: g,
    nmi: u > 1e-10 ? w / u : NaN,
    bias: d,
    reliable: X,
    n: e,
    occupied: y,
    table: l,
    xVals: f.map((i, m) => m),
    yVals: h.map((i, m) => m),
    ratio: A,
  };
}
function at(t, n, o) {
  const a = Math.max(1, Math.ceil(n / o)),
    e = new Float64Array(a);
  for (const s of t)
    for (const c of s) {
      const l = Math.floor(c / o);
      l >= 0 && l < a && (e[l] = e[l] + 1);
    }
  const r = 1e3 / (o * Math.max(1, t.length));
  for (let s = 0; s < a; s++) e[s] = e[s] * r;
  return e;
}
/* Rate-matched Poisson floor of a 1 ms count train: the rate is estimated in windows of `bin` ms and
   spikes are redrawn (same construction as the floor in the rate/count and ISI demos). */
function poissonFloor(t, n, o = 10) {
  const a = new Float64Array(n.length),
    e = [];
  for (let r = 0; r < n.length; r += o) {
    let s = 0;
    const c = Math.min(n.length, r + o);
    for (let l = r; l < c; l++) s += n[l];
    const f = s / (c - r);
    for (let l = r; l < c; l++) {
      const h = k(t, f);
      a[l] = h;
      for (let M = 0; M < h; M++) e.push(l + t());
    }
  }
  return (e.sort((r, s) => r - s), { counts: a, times: e });
}
export {
  poissonFloor as B,
  _ as A,
  R as a,
  K as b,
  S as c,
  C as d,
  U as e,
  rt as f,
  Y as g,
  J as h,
  at as i,
  L as j,
  D as k,
  Z as l,
  Q as m,
  tt as n,
  H as o,
  G as p,
  $ as q,
  P as r,
  W as s,
  z as t,
  O as u,
  nt as v,
  B as w,
  et as x,
  v as y,
  ot as z,
};
