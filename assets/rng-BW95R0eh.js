function f(r) {
  let n = r >>> 0;
  return () => {
    n = (n + 1831565813) >>> 0;
    let t = n;
    return (
      (t = Math.imul(t ^ (t >>> 15), t | 1)),
      (t ^= t + Math.imul(t ^ (t >>> 7), t | 61)),
      ((t ^ (t >>> 14)) >>> 0) / 4294967296
    );
  };
}
function M(r) {
  let n = 0,
    t = 0;
  for (; n === 0;) n = r();
  for (; t === 0;) t = r();
  return Math.sqrt(-2 * Math.log(n)) * Math.cos(2 * Math.PI * t);
}
function l(r, n) {
  if (n <= 0) return 0;
  if (n > 60) return Math.max(0, Math.round(n + Math.sqrt(n) * M(r)));
  const t = Math.exp(-n);
  let e = 0,
    i = 1;
  do ((e += 1), (i *= r()));
  while (i > t);
  return e - 1;
}
function a(r, n, t = 1) {
  if (n < 1) {
    const o = r();
    return a(r, n + 1, t) * Math.pow(o, 1 / n);
  }
  const e = n - 1 / 3,
    i = 1 / Math.sqrt(9 * e);
  for (;;) {
    let o, u;
    do ((o = M(r)), (u = 1 + i * o));
    while (u <= 0);
    u = u * u * u;
    const h = r();
    if (h < 1 - 0.0331 * o * o * o * o || Math.log(h) < 0.5 * o * o + e * (1 - u + Math.log(u)))
      return e * u * t;
  }
}
function s(r, n) {
  return -Math.log(1 - r()) * n;
}
export { s as e, a as g, f as m, l as p, M as r };
