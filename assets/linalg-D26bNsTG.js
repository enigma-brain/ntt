function M(l, a) {
  return Array.from({ length: l }, () => new Array(a).fill(0));
}
function N(l) {
  var e;
  const a = l.length,
    n = ((e = l[0]) == null ? void 0 : e.length) ?? 0,
    t = M(n, a);
  for (let r = 0; r < a; r++) for (let f = 0; f < n; f++) t[f][r] = l[r][f];
  return t;
}
function y(l, a) {
  var f;
  const n = l.length,
    t = a.length,
    e = ((f = a[0]) == null ? void 0 : f.length) ?? 0,
    r = M(n, e);
  for (let s = 0; s < n; s++)
    for (let o = 0; o < t; o++) {
      const c = l[s][o];
      if (c === 0) continue;
      const i = a[o],
        u = r[s];
      for (let g = 0; g < e; g++) u[g] = u[g] + c * i[g];
    }
  return r;
}
function b(l) {
  var f;
  const a = l.length,
    n = ((f = l[0]) == null ? void 0 : f.length) ?? 0,
    t = new Array(n).fill(0);
  for (const s of l) for (let o = 0; o < n; o++) t[o] = t[o] + s[o];
  for (let s = 0; s < n; s++) t[s] = t[s] / a;
  const e = M(n, n);
  for (const s of l)
    for (let o = 0; o < n; o++) {
      const c = s[o] - t[o];
      if (c === 0) continue;
      const i = e[o];
      for (let u = o; u < n; u++) i[u] = i[u] + c * (s[u] - t[u]);
    }
  const r = Math.max(1, a - 1);
  for (let s = 0; s < n; s++)
    for (let o = s; o < n; o++) {
      const c = e[s][o] / r;
      ((e[s][o] = c), (e[o][s] = c));
    }
  return e;
}
function C(l) {
  const a = l.length,
    n = M(a, a);
  for (let t = 0; t < a; t++)
    for (let e = 0; e < a; e++) {
      const r = Math.sqrt(l[t][t] * l[e][e]);
      n[t][e] = r > 0 ? l[t][e] / r : 0;
    }
  return n;
}
function w(l, a = 60) {
  const n = l.length,
    t = l.map((o) => o.slice()),
    e = M(n, n);
  for (let o = 0; o < n; o++) e[o][o] = 1;
  for (let o = 0; o < a; o++) {
    let c = 0;
    for (let i = 0; i < n; i++) for (let u = i + 1; u < n; u++) c += t[i][u] ** 2;
    if (c < 1e-18) break;
    for (let i = 0; i < n; i++)
      for (let u = i + 1; u < n; u++) {
        const g = t[i][u];
        if (Math.abs(g) < 1e-15) continue;
        const A = t[i][i],
          q = (t[u][u] - A) / (2 * g),
          v = Math.sign(q || 1) / (Math.abs(q) + Math.sqrt(q * q + 1)),
          d = 1 / Math.sqrt(v * v + 1),
          k = v * d;
        for (let h = 0; h < n; h++) {
          const p = t[h][i],
            m = t[h][u];
          ((t[h][i] = d * p - k * m), (t[h][u] = k * p + d * m));
        }
        for (let h = 0; h < n; h++) {
          const p = t[i][h],
            m = t[u][h];
          ((t[i][h] = d * p - k * m), (t[u][h] = k * p + d * m));
        }
        for (let h = 0; h < n; h++) {
          const p = e[h][i],
            m = e[h][u];
          ((e[h][i] = d * p - k * m), (e[h][u] = k * p + d * m));
        }
      }
  }
  const r = Array.from({ length: n }, (o, c) => c).sort((o, c) => t[c][c] - t[o][o]),
    f = r.map((o) => t[o][o]),
    s = M(n, n);
  for (let o = 0; o < n; o++) for (let c = 0; c < n; c++) s[o][c] = e[o][r[c]];
  return { values: f, vectors: s };
}
function R(l) {
  const a = l.filter((e) => e > 0);
  if (!a.length) return NaN;
  const n = a.reduce((e, r) => e + r, 0),
    t = a.reduce((e, r) => e + r * r, 0);
  return (n * n) / t;
}
function F(l, a) {
  const { vectors: n } = w(l),
    t = l.length,
    e = Math.min(a, t);
  return Array.from({ length: e }, (r, f) => Array.from({ length: t }, (s, o) => n[o][f]));
}
function O(l, a) {
  const n = y(l, N(a)),
    t = y(N(n), n),
    { values: e } = w(t),
    f = e.map((c) => Math.min(1, Math.max(0, Math.sqrt(Math.max(0, c))))).map((c) => Math.acos(c)),
    s = f.reduce((c, i) => c + Math.cos(i), 0) / f.length,
    o = 1 - Math.sqrt(f.reduce((c, i) => c + Math.sin(i) ** 2, 0) / f.length);
  return { angles: f, meanCos: s, chordal: o };
}
function S(l) {
  const a = l.length,
    n = l.map((e) => e.reduce((r, f) => r + f, 0)),
    t = n.reduce((e, r) => e + r, 0);
  return Array.from({ length: a }, (e, r) => {
    const f = l[r][r],
      s = n[r] - f,
      o = t - 2 * n[r] + f;
    return f > 0 && o > 0 ? s / Math.sqrt(f * o) : NaN;
  });
}
function T(l, a) {
  const n = Math.min(l.length, a.length);
  if (n < 2) return NaN;
  const t = l.reduce((c, i) => c + i, 0) / n,
    e = a.reduce((c, i) => c + i, 0) / n;
  let r = 0,
    f = 0,
    s = 0;
  for (let c = 0; c < n; c++) {
    const i = l[c] - t,
      u = a[c] - e;
    ((r += i * i), (f += u * u), (s += i * u));
  }
  ((r /= n), (f /= n), (s /= n));
  const o = r + f + (t - e) ** 2;
  return o > 0 ? (2 * s) / o : NaN;
}
function x(l, a) {
  const n = Math.min(l.length, a.length);
  if (n < 2) return NaN;
  const t = l.reduce((o, c) => o + c, 0) / n,
    e = a.reduce((o, c) => o + c, 0) / n;
  let r = 0,
    f = 0,
    s = 0;
  for (let o = 0; o < n; o++) {
    const c = l[o] - t,
      i = a[o] - e;
    ((r += c * i), (f += c * c), (s += i * i));
  }
  return f > 0 && s > 0 ? r / Math.sqrt(f * s) : NaN;
}
function j(l) {
  const a = l.map((e, r) => [e, r]).sort((e, r) => e[0] - r[0]),
    n = new Array(l.length).fill(0);
  let t = 0;
  for (; t < a.length;) {
    let e = t;
    for (; e + 1 < a.length && a[e + 1][0] === a[t][0];) e++;
    const r = (t + e) / 2 + 1;
    for (let f = t; f <= e; f++) n[a[f][1]] = r;
    t = e + 1;
  }
  return n;
}
function V(l, a) {
  return x(j(l), j(a));
}
function z(l, a) {
  const n = l.length,
    t = M(n, n);
  for (let e = 0; e < n; e++)
    for (let r = e + 1; r < n; r++) {
      const f = l[e],
        s = l[r];
      let o;
      if (a === "euclidean") {
        let c = 0;
        for (let i = 0; i < f.length; i++) c += (f[i] - s[i]) ** 2;
        o = Math.sqrt(c);
      } else {
        const c = x(f, s);
        o = Number.isFinite(c) ? 1 - c : 1;
      }
      ((t[e][r] = o), (t[r][e] = o));
    }
  return t;
}
function E(l) {
  const a = [];
  for (let n = 0; n < l.length; n++) for (let t = n + 1; t < l.length; t++) a.push(l[n][t]);
  return a;
}
function K(l, a, n) {
  const t = l.length;
  if (t < 3) return NaN;
  const e = Math.min(n, t - 1),
    r = (s, o) =>
      Array.from({ length: t }, (c, i) => i)
        .filter((c) => c !== o)
        .sort((c, i) => s[o][c] - s[o][i])
        .slice(0, e);
  let f = 0;
  for (let s = 0; s < t; s++) {
    const o = new Set(r(l, s)),
      c = r(a, s);
    f += c.filter((i) => o.has(i)).length / e;
  }
  return f / t;
}
function G(l) {
  const a = [];
  for (const n of l) {
    const t = n.slice();
    for (const r of a) {
      let f = 0;
      for (let s = 0; s < t.length; s++) f += t[s] * r[s];
      for (let s = 0; s < t.length; s++) t[s] = t[s] - f * r[s];
    }
    const e = Math.sqrt(t.reduce((r, f) => r + f * f, 0));
    e > 1e-12 && a.push(t.map((r) => r / e));
  }
  return a;
}
export {
  O as a,
  S as b,
  b as c,
  C as d,
  T as e,
  x as f,
  V as g,
  K as k,
  G as o,
  R as p,
  z as r,
  w as s,
  F as t,
  E as u,
};
