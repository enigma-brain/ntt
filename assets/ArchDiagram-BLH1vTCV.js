import { r as N, j as t } from "./index-Ci_kntPc.js";
/* Architecture diagram. Looks live in ntt-viz.css (.arch-*). The diagram measures its box and draws at real
   size (text is never scaled down). A long pipeline that would be a tall, narrow column in a wide box is set
   left to right in up to three rows, like lines of text; in a narrow box it stays top to bottom. A node text
   wider than its node goes onto two lines and the node grows; edge labels sit beside their edge. */
function I(r, o) {
  const l = new Map(),
    j = new Map();
  for (const m of r) (l.set(m.id, 0), j.set(m.id, []));
  for (const m of o) j.has(m.to) && l.has(m.from) && j.get(m.to).push(m.from);
  for (let m = 0; m < r.length + 1; m++) {
    let c = !1;
    for (const g of r) {
      const w = Math.max(0, ...(j.get(g.id) ?? []).map((y) => (l.get(y) ?? 0) + 1));
      w !== l.get(g.id) && (l.set(g.id, w), (c = !0));
    }
    if (!c) break;
  }
  return l;
}
function K(r) {
  return r
    ? Array.isArray(r)
      ? r.map((o) => ({ name: o.name, value: String(o.value) }))
      : Object.entries(r).map(([o, l]) => ({ name: o, value: String(l) }))
    : [];
}
function useBoxWidth(r) {
  const [o, l] = N.useState(0);
  return (
    N.useLayoutEffect(() => {
      const j = r.current;
      if (!j) return;
      const m = () => {
        const g = Math.floor(j.getBoundingClientRect().width);
        g > 0 && l((w) => (w === g ? w : g));
      };
      m();
      if (typeof ResizeObserver > "u") return;
      const c = new ResizeObserver(m);
      return (c.observe(j), () => c.disconnect());
    }, [r]),
    o
  );
}
let measureCtx = null,
  measureFonts = null;
/* width of a node label (o = !1: 12.5px semibold body face) or of a mono sublabel / edge label (o = !0) */
function textW(r, o) {
  const l = String(r);
  try {
    if (!measureCtx) {
      const j = getComputedStyle(document.documentElement);
      measureCtx = document.createElement("canvas").getContext("2d");
      measureFonts = [
        `600 12.5px ${j.getPropertyValue("--font-body").trim() || "sans-serif"}`,
        `11px ${j.getPropertyValue("--font-mono").trim() || "monospace"}`,
      ];
    }
    measureCtx.font = measureFonts[o ? 1 : 0];
    return measureCtx.measureText(l).width;
  } catch {
    return l.length * (o ? 6.7 : 7);
  }
}
/* straight segments joined by small rounded corners */
function elbow(r, o = 7) {
  const l = r.filter((m, c) => c === 0 || Math.hypot(m[0] - r[c - 1][0], m[1] - r[c - 1][1]) > 0.5);
  let j = `M${l[0][0]},${l[0][1]}`;
  for (let m = 1; m < l.length - 1; m++) {
    const [c, g] = l[m - 1],
      [w, y] = l[m],
      [D, P] = l[m + 1],
      d = Math.hypot(w - c, y - g),
      B = Math.hypot(D - w, P - y),
      M = Math.min(o, d / 2, B / 2);
    j += `L${w - ((w - c) / d) * M},${y - ((y - g) / d) * M}Q${w},${y} ${w + ((D - w) / B) * M},${y + ((P - y) / B) * M}`;
  }
  const m = l[l.length - 1];
  return `${j}L${m[0]},${m[1]}`;
}
/* A node text on at most two lines of at most `max` px. Breaks at a space: one that fits, after a comma or
   before a bracket if that leaves no stub, and the most even of those; after a hyphen only if no space will do.
   Never between a number and its unit or next to an operator ("1.3 M", "d = 64"). */
function fitLines(r, o, max) {
  const l = String(r);
  if (textW(l, o) <= max) return [l];
  let best = null;
  for (let j = 1; j < l.length - 1; j++) {
    const hy = l[j] === "-" && /[A-Za-z]/.test(l[j - 1]) && /[A-Za-z]/.test(l[j + 1]);
    if (l[j] !== " " && !hy) continue;
    const m = l.slice(0, hy ? j + 1 : j),
      c = l.slice(j + 1);
    if ((/\d$/.test(m) && /^[A-Za-zµ]{1,2}(?![A-Za-z])/.test(c)) || /(^| )[=×→+·−<>≤≥]$/.test(m) || /^[=×→+·−<>≤≥]( |$)/.test(c))
      continue;
    const y = textW(m, o),
      D = textW(c, o),
      g = Math.max(y, D),
      /* inside a bracket ("[B, T," / "1]") only as a last resort */
      P = (m.match(/[([{]/g) ?? []).length > (m.match(/[)\]}]/g) ?? []).length,
      /* a break at punctuation counts only if it does not leave a stub of a line */
      w =
        (g <= max ? 0 : 1e5) +
        (P ? 5e4 : (/[,;:]$/.test(m) || /^[([]/.test(c)) && Math.min(y, D) >= 0.3 * g ? 0 : hy ? 2e4 : 1e4) +
        g;
    (!best || w < best.w) && (best = { w, l: [m, c] });
  }
  return best ? best.l : [l];
}
/* points along a polyline / a cubic, close enough together to test a label box against */
function samplePoly(r) {
  const o = [r[0]];
  for (let l = 1; l < r.length; l++) {
    const [j, m] = r[l - 1],
      [c, g] = r[l],
      w = Math.max(1, Math.ceil(Math.hypot(c - j, g - m) / 3));
    for (let y = 1; y <= w; y++) o.push([j + ((c - j) * y) / w, m + ((g - m) * y) / w]);
  }
  return o;
}
function sampleCubic(r, o, l, j) {
  const m = [];
  for (let c = 0; c <= 60; c++) {
    const g = c / 60,
      w = 1 - g;
    m.push([
      w * w * w * r[0] + 3 * w * w * g * o[0] + 3 * w * g * g * l[0] + g * g * g * j[0],
      w * w * w * r[1] + 3 * w * w * g * o[1] + 3 * w * g * g * l[1] + g * g * g * j[1],
    ]);
  }
  return m;
}
function layout(r, o, l, W) {
  const s = I(r.nodes, r.edges),
    layers = [];
  for (const f of r.nodes) {
    const p = s.get(f.id) ?? 0;
    (layers[p] ?? (layers[p] = [])).push(f);
  }
  for (let f = 0; f < layers.length; f++) layers[f] ?? (layers[f] = []);
  const n = layers.length,
    stack = Math.max(1, ...layers.map((f) => f.length)),
    labelW = Math.max(0, ...r.edges.map((f) => (f.label ? textW(f.label, !0) : 0))),
    /* the width a node needs so that neither of its two lines touches its border */
    need = (f) =>
      Math.ceil(Math.max(textW(f.label, !1), f.sublabel || f.shape ? textW(f.sublabel ?? f.shape, !0) : 0)) + 22,
    /* the lines of a node that is p wide, and the height they need: a text wider than the node goes onto two
       lines and the node grows (the page's nodeHeight holds one line over one line) */
    dress = (f, p) => {
      const v = fitLines(f.label, !1, p - 14),
        E = f.sublabel || f.shape ? fitLines(f.sublabel ?? f.shape, !0, p - 14) : [],
        A = (v.length - 1) * 16 + (E.length ? 18 + (E.length - 1) * 14 : 0);
      return { lab: v, sub: E, span: A, h: Math.max(l, A + 38) };
    },
    grouped = !!(r.groups && r.groups.length),
    avail = W > 0 ? W : 1 / 0,
    pad = 16,
    /* top to bottom */
    gapY = labelW ? 48 : 40,
    gapSide = 20,
    tbW = stack * o + (stack - 1) * gapSide + pad * 2,
    tbH = n * l + (n - 1) * gapY + pad * 2 + (grouped ? 18 : 0),
    /* left to right, in rows: each level is as wide as the page asked, or as its longest text needs */
    gapX = Math.max(44, Math.ceil(labelW) + 22),
    gapStack = 14,
    lw = layers.map((f) => Math.max(o, Math.min(232, Math.max(0, ...f.map(need))))),
    span = (f, p) => {
      let v = 72 + (p - f - 1) * gapX;
      for (let E = f; E < p; E++) v += lw[E];
      return v;
    },
    fits = (f, p) => p > f && span(f, p) <= avail,
    want = r.layout === "lr" || (tbH > 1.25 * tbW && avail >= 1.4 * tbW);
  let starts = null;
  if (want && n > 1)
    if (avail === 1 / 0 || span(0, n) - 32 <= avail) starts = [0];
    else {
      /* fewest rows that hold every level, then the most even split that still fits */
      const f = [0];
      let p = !0;
      for (let v = 0; v < n; v++) {
        const E = f[f.length - 1];
        fits(E, v + 1) || (v === E ? (p = !1) : (f.push(v), fits(v, v + 1) || (p = !1)));
      }
      if (p && f.length <= 3 && n / f.length >= 2) {
        const v = f.map((E, A) => Math.round((A * n) / f.length));
        starts = v.every((E, A) => fits(E, A + 1 < v.length ? v[A + 1] : n)) ? v : f;
      }
    }
  const rows = starts ? starts.length : 0,
    pos = new Map(),
    wrap = new Map();
  let width,
    height,
    rowBox = [],
    pitch = 8;
  if (rows) {
    const padX = rows > 1 ? 36 : 20;
    if (grouped)
      for (let f = 1; f < rows; f++) {
        /* break between rows where no group is cut in two, if a neighbouring break allows it */
        const p = (L) =>
            r.groups.filter((_) => {
              const z = _.nodes.map((F) => s.get(F)).filter((F) => F != null);
              return z.some((F) => F < L) && z.some((F) => F >= L);
            }).length,
          v = starts[f - 1],
          E = f + 1 < rows ? starts[f + 1] : n;
        let A = starts[f],
          x = p(A);
        for (const L of [starts[f] + 1, starts[f] - 1]) {
          if (!fits(v, L) || !fits(L, E)) continue;
          const _ = p(L);
          _ < x && ((A = L), (x = _));
        }
        starts[f] = A;
      }
    let top = pad + (grouped ? 14 : 0);
    width = 0;
    for (let f = 0; f < rows; f++) {
      const p = starts[f],
        v = f + 1 < rows ? starts[f + 1] : n,
        dr = new Map();
      /* one node height for the whole row, so that neighbours stay level and their edges straight */
      let hr = l;
      for (let x = p; x < v; x++)
        for (const _ of layers[x]) {
          const z = dress(_, lw[x]);
          (dr.set(_.id, z), (hr = Math.max(hr, z.h)));
        }
      const E = Math.max(hr, ...layers.slice(p, v).map((A) => A.length * hr + (A.length - 1) * gapStack));
      let A = padX;
      for (let x = p; x < v; x++) {
        const L = A;
        layers[x].forEach((_, z) => {
          pos.set(_.id, {
            ...dr.get(_.id),
            x: L,
            y: top + z * (hr + gapStack),
            w: lw[x],
            h: hr,
            layer: x,
            row: f,
            col: x - p,
            last: z === layers[x].length - 1,
            node: _,
          });
        });
        A += lw[x] + gapX;
      }
      rowBox.push({ top, bottom: top + E });
      width = Math.max(width, A - gapX + padX);
      top += E + (grouped ? 70 : 54);
    }
    height = rowBox[rows - 1].bottom + pad + (grouped ? 12 : 0);
    /* Edges that run on to a later row go down into the gutter under their row, back along it to the left
       margin, down the margin and into their node from the left. Each gets its own track in the gutter, its
       own lane in the margin (no two edges of the drawing share one) and its own point on the node, nested so
       that they cross as little as possible: the edge into the lowest node, then the one from the earliest
       row, then the one that starts furthest left, takes the outer lane, the upper track and the lower entry
       point. */
    const wr = [];
    r.edges.forEach((f, p) => {
      const v = pos.get(f.from),
        E = pos.get(f.to);
      !v || !E || v.row === E.row || wr.push({ i: p, a: v, h: E });
    });
    wr.sort((f, p) => p.h.y - f.h.y || f.a.row - p.a.row || f.a.x - p.a.x || f.i - p.i);
    wr.forEach((f, p) => {
      ((f.k = wr.length - 1 - p), (f.t = wr.slice(0, p).filter((v) => v.a.row === f.a.row).length));
    });
    for (const f of wr) {
      const p = wr.filter((E) => E.a === f.a),
        v = wr.filter((E) => E.h === f.h).sort((E, A) => E.k - A.k);
      ((f.si = p.indexOf(f)), (f.sm = p.length), (f.di = v.indexOf(f)), (f.dm = v.length), wrap.set(f.i, f));
    }
    let padL = Math.max(padX, 28 + (wr.length - 1) * pitch);
    width - padX + padL > avail && ((pitch = 6), (padL = Math.max(padX, 28 + (wr.length - 1) * pitch)));
    padL > padX && (pos.forEach((f) => (f.x += padL - padX)), (width += padL - padX));
  } else {
    /* a box narrower than the page's node width asks for: with no group frame to hold, the nodes use the margin */
    const tight = !grouped && tbW > avail,
      /* an edge that skips a level may need the margin to go round the nodes in between */
      padS = tight ? (r.edges.some((E) => (s.get(E.to) ?? 0) - (s.get(E.from) ?? 0) > 1) ? 14 : 6) : pad,
      gs = tight ? 14 : gapSide,
      f = Math.max(84, Math.min(o, Math.floor((avail - padS * 2 - (stack - 1) * gs) / stack))),
      /* a node alone on its level may grow to hold its text; nodes side by side keep the common width */
      v = layers.map((E) => (E.length === 1 ? Math.max(f, Math.min(need(E[0]), avail - padS * 2, 232)) : f)),
      p = Math.max(stack * f + (stack - 1) * gs, ...v);
    let top = pad + (grouped ? 10 : 0);
    layers.forEach((E, A) => {
      const x = v[A],
        L = E.length * x + (E.length - 1) * gs,
        _ = (p - L) / 2,
        dr = E.map((z) => dress(z, x)),
        hr = Math.max(l, ...dr.map((z) => z.h));
      E.forEach((z, F) => {
        pos.set(z.id, {
          ...dr[F],
          x: padS + _ + F * (x + gs),
          y: top,
          w: x,
          h: hr,
          layer: A,
          row: 0,
          col: F,
          last: !0,
          node: z,
        });
      });
      top += hr + gapY;
    });
    width = p + padS * 2;
    height = top - gapY + pad + (grouped ? 10 : 0);
  }
  const groups = [];
  (r.groups ?? []).forEach((f) => {
    const p = new Map();
    f.nodes.forEach((v) => {
      const E = pos.get(v);
      E && (p.has(E.row) || p.set(E.row, []), p.get(E.row).push(E));
    });
    const first = Math.min(...p.keys());
    p.forEach((v, E) => {
      const A = Math.min(...v.map((_) => _.x)) - 12,
        x = Math.min(...v.map((_) => _.y)) - 18,
        L = Math.max(...v.map((_) => _.x + _.w)) + 12,
        _ = Math.max(...v.map((z) => z.y + z.h)) + 12;
      /* a group that runs on to the next row says so, instead of looking like a second group of that name */
      groups.push({
        key: `${f.id}-${E}`,
        label: E === first ? f.label : `${f.label} (continued)`,
        x: A,
        y: x,
        w: L - A,
        h: _ - x,
      });
    });
  });
  /* Edge paths, with the places their label may take: [x, baseline, anchor (0 start, 1 middle, 2 end)],
     best first. A label sits beside its edge, never on it. */
  const route = (f, p) => {
      const a = pos.get(f.from),
        h = pos.get(f.to);
      if (!a || !h) return null;
      if (rows) {
        const A = a.x + a.w,
          v = a.y + a.h / 2,
          x = h.x,
          y = h.y + h.h / 2;
        if (a.row === h.row) {
          if (h.col - a.col > 1 && Math.abs(v - y) < 0.5) {
            /* skips a column on the same line: go over the nodes in between */
            const _ = a.x + a.w * 0.72,
              z = h.x + h.w * 0.28,
              F = Math.min(a.y, h.y) - 15,
              q = [
                [_, a.y],
                [_, F],
                [z, F],
                [z, h.y],
              ];
            return { d: elbow(q), pts: samplePoly(q), c: [[(_ + z) / 2, F - 6, 1]] };
          }
          if (Math.abs(v - y) < 0.5)
            return {
              d: `M${A},${v}L${x},${y}`,
              pts: samplePoly([
                [A, v],
                [x, y],
              ]),
              c: [
                [(A + x) / 2, v - 7, 1],
                [(A + x) / 2, v + 16, 1],
              ],
            };
          const L = (A + x) / 2;
          return {
            d: `M${A},${v} C${L},${v} ${L},${y} ${x},${y}`,
            pts: sampleCubic([A, v], [L, v], [L, y], [x, y]),
            c:
              y > v
                ? [
                    [A + 6, v - 7, 0],
                    [x - 11, y + 16, 2],
                    [L, (v + y) / 2 - 7, 1],
                  ]
                : [
                    [A + 6, v + 16, 0],
                    [x - 11, y - 7, 2],
                    [L, (v + y) / 2 - 7, 1],
                  ],
          };
        }
        /* on to a later row */
        const k = wrap.get(p),
          $ = rowBox[a.row].bottom + (grouped ? 23 : 15) + k.t * 7,
          nx = h.x - 20 - k.k * pitch,
          ey = y + (k.di - (k.dm - 1) / 2) * 12,
          X = a.last ? a.x + a.w / 2 + (k.si - (k.sm - 1) / 2) * 12 : A + 14 + k.si * 6,
          q = (
            a.last
              ? [
                  [X, a.y + a.h],
                  [X, $],
                ]
              : [
                  [A, v],
                  [X, v],
                  [X, $],
                ]
          ).concat([
            [nx, $],
            [nx, ey],
            [x, ey],
          ]);
        return {
          d: elbow(q),
          pts: samplePoly(q),
          c: [
            [(X + nx) / 2, $ - 6, 1],
            [(X + nx) / 2, $ + 15, 1],
            [X + 8, $ - 7, 0],
            [X - 8, $ - 6, 2],
          ],
        };
      }
      const A = a.x + a.w / 2,
        v = a.y + a.h,
        x = h.x + h.w / 2,
        y = h.y,
        L = (v + y) / 2,
        M = (A + x) / 2,
        R = x > A;
      if (h.layer - a.layer > 1) {
        /* skips a level: if a node of the levels in between is in the way, go round it, down the nearest free
           channel (a margin or the gap between two columns) */
        const F = [...pos.values()].filter((_) => _.layer > a.layer && _.layer < h.layer),
          q = (_, z) => F.some(($) => z > $.x - 5 && _ < $.x + $.w + 5);
        if (q(Math.min(A, x), Math.max(A, x))) {
          /* [x, cost]: a margin is cheaper than a gap between two columns, where other edges cross */
          const _ = [];
          for (let z = a.layer + 1; z < h.layer; z++) {
            const $ = F.filter((k) => k.layer === z).sort((k, X) => k.x - X.x);
            if (!$.length) continue;
            /* clear of the nodes, and of their group frames if there are any */
            for (const k of [$[0].x - (grouped ? 20 : 10), $[$.length - 1].x + $[$.length - 1].w + (grouped ? 20 : 10)])
              _.push([k, 0.6 * Math.abs(k - M)]);
            for (let k = 1; k < $.length; k++) {
              const X = ($[k - 1].x + $[k - 1].w + $[k].x) / 2;
              _.push([X, Math.abs(X - M)]);
            }
          }
          const z = (_.filter(($) => $[0] >= 3 && $[0] <= width - 3 && !q($[0], $[0])).sort(($, k) => $[1] - k[1])[0] ?? [])[0];
          if (z != null) {
            /* leaves and arrives beside the centre, where the other edges are; the two cross runs keep to the
               middle of the corridor between two group frames; a channel that passes over the node itself
               needs no cross run */
            const T = (_) => z > _.x + 10 && z < _.x + _.w - 10 && Math.abs(z - (_.x + _.w / 2)) > 10,
              $ = T(a) ? z : A + Math.sign(z - A) * Math.min(a.w / 4, 28),
              k = T(h) ? z : x + Math.sign(z - x) * Math.min(h.w / 4, 28),
              O = grouped ? (gapY - 6) / 2 : 13,
              X = [
                [$, v],
                [$, v + O],
                [z, v + O],
                [z, y - (grouped ? gapY - O : 13)],
                [k, y - (grouped ? gapY - O : 13)],
                [k, y],
              ];
            return {
              d: elbow(X),
              pts: samplePoly(X),
              c: [
                [z + 8, L + 4, 0],
                [z - 8, L + 4, 2],
              ],
            };
          }
        }
      }
      return Math.abs(A - x) < 0.5
        ? {
            d: `M${A},${v}L${x},${y}`,
            pts: samplePoly([
              [A, v],
              [x, y],
            ]),
            c: [
              [A + 8, L + 4, 0],
              [A - 8, L + 4, 2],
            ],
          }
        : {
            /* an S: its label goes into the hollow above the middle, on the side the edge falls away to */
            d: `M${A},${v} C${A},${L} ${x},${L} ${x},${y}`,
            pts: sampleCubic([A, v], [A, L], [x, L], [x, y]),
            c: [
              R ? [M + 5, L - 7, 0] : [M - 5, L - 7, 2],
              R ? [M - 5, L + 15, 2] : [M + 5, L + 15, 0],
              R ? [x + 8, y - 9, 0] : [x - 8, y - 9, 2],
              R ? [A - 8, v + 15, 2] : [A + 8, v + 15, 0],
            ],
          };
    },
    edges = r.edges.map(route),
    taken = [...pos.values()]
      .map((f) => [f.x - 2, f.y - 2, f.x + f.w + 2, f.y + f.h + 2])
      .concat(groups.map((f) => [f.x + 6, f.y - 8, f.x + 22 + f.label.length * 8.6, f.y + 8]));
  edges.forEach((f, p) => {
    const v = r.edges[p].label;
    if (!f || !v) return;
    const E = textW(v, !0);
    let A = null;
    for (const x of f.c) {
      const L = x[0] - (x[2] * E) / 2,
        _ = [L - 3, x[1] - 11, L + E + 3, x[1] + 4];
      let z =
        (_[0] < 0 || _[2] > width || _[1] < 0 || _[3] > height ? 40 : 0) +
        60 * taken.filter((F) => _[0] < F[2] && _[2] > F[0] && _[1] < F[3] && _[3] > F[1]).length;
      for (const F of edges) if (F) for (const q of F.pts) q[0] > _[0] && q[0] < _[2] && q[1] > _[1] && q[1] < _[3] && z++;
      if ((!A || z < A.z) && (A = { z, x: x[0], y: x[1], anchor: x[2], box: _ }), !z) break;
    }
    ((f.at = A), taken.push(A.box));
  });
  return { pos, width, height, rows, rowBox, wrap, groups, grouped, edges };
}
function X({ spec: r, nodeWidth: o = 164, nodeHeight: l = 56, className: j, ariaLabel: m, onSelect: c }) {
  /* several diagrams can be on the page at once (one per open family): each one names its own markers and hatch */
  const uid = N.useId().replace(/:/g, ""),
    ID = { arrow: `arch-arrow-${uid}`, on: `arch-arrow-on-${uid}`, hatch: `arch-hatch-${uid}` },
    [g, w] = N.useState(null),
    [y, D] = N.useState(null),
    P = N.useRef(null),
    pop = N.useRef(null),
    W = useBoxWidth(P),
    i = N.useMemo(() => layout(r, o, l, W), [r, o, l, W]),
    d = i.rows > 0,
    scale = W > 0 ? Math.min(1, W / i.width) : 1,
    offX = W > 0 ? Math.max(0, (W - i.width * scale) / 2) : 0;
  N.useEffect(() => {
    if (!y) return;
    const s = (a) => {
        a.key === "Escape" && (D(null), c == null || c(null));
      },
      e = (a) => {
        P.current && !P.current.contains(a.target) && (D(null), c == null || c(null));
      };
    return (
      document.addEventListener("keydown", s),
      document.addEventListener("mousedown", e),
      () => {
        (document.removeEventListener("keydown", s), document.removeEventListener("mousedown", e));
      }
    );
  }, [y, c]);
  /* keep the parameter popover inside the window: centred under its node where there is room */
  N.useLayoutEffect(() => {
    const s = pop.current,
      e = P.current,
      a = y ? i.pos.get(y) : null;
    if (!s || !e || !a) return;
    const h = e.getBoundingClientRect(),
      x = s.offsetWidth,
      $ = document.documentElement.clientWidth,
      n = h.left + offX + (a.x + a.w / 2) * scale - x / 2;
    s.style.left = `${Math.round(Math.max(8, Math.min($ - 8 - x, n)) - h.left)}px`;
  });
  const C = (s) => {
      const e = y === s ? null : s;
      (D(e), c == null || c(e ? (r.nodes.find((a) => a.id === e) ?? null) : null));
    },
    u = y ? i.pos.get(y) : void 0,
    b = g && g !== y ? i.pos.get(g) : void 0,
    lit = g ?? y,
    px = (s) => `${Math.round(offX + s * scale)}px`;
  return t.jsxs("div", {
    ref: P,
    className: `arch ${j ?? ""}`,
    "data-mode": d ? (i.rows > 1 ? "rows" : "lr") : "tb",
    children: [
      t.jsxs("svg", {
        viewBox: `0 0 ${i.width} ${i.height}`,
        width: "100%",
        style: { maxWidth: i.width, display: "block", margin: "0 auto", overflow: "visible" },
        role: "group",
        "aria-label": m ?? r.title ?? "Architecture diagram",
        children: [
          t.jsxs("defs", {
            children: [
              [ID.arrow, "arch-arrowhead"],
              [ID.on, "arch-arrowhead is-on"],
            ]
              .map(([s, e]) =>
                t.jsx(
                  "marker",
                  {
                    id: s,
                    viewBox: "0 0 8 8",
                    refX: "7.2",
                    refY: "4",
                    markerUnits: "userSpaceOnUse",
                    markerWidth: "7",
                    markerHeight: "7",
                    orient: "auto",
                    children: t.jsx("path", { d: "M0.5,1 L7.5,4 L0.5,7 z", className: e }),
                  },
                  s,
                ),
              )
              .concat(
                t.jsxs(
                  "pattern",
                  {
                    id: ID.hatch,
                    width: "6",
                    height: "6",
                    patternUnits: "userSpaceOnUse",
                    patternTransform: "rotate(45)",
                    children: [
                      t.jsx("rect", { width: "6", height: "6", fill: "none" }),
                      t.jsx("line", { x1: "0", y1: "0", x2: "0", y2: "6", className: "arch-hatch-line" }),
                    ],
                  },
                  "hatch",
                ),
              ),
          }),
          i.groups.map((s) =>
            t.jsx(
              "g",
              {
                className: "arch-group",
                children: t.jsx("rect", { x: s.x, y: s.y, width: s.w, height: s.h, rx: 8 }),
              },
              s.key,
            ),
          ),
          r.edges.map((s, e) => {
            const a = i.edges[e];
            if (!a) return null;
            const h = !!lit && (s.from === lit || s.to === lit);
            return t.jsxs(
              "g",
              {
                className: `arch-edge ${s.dashed ? "arch-edge-dashed" : ""} ${h ? "is-on" : ""}`,
                children: [
                  t.jsx("path", { d: a.d, markerEnd: `url(#${h ? ID.on : ID.arrow})` }),
                  s.label && a.at
                    ? t.jsx("text", {
                        x: a.at.x,
                        y: a.at.y,
                        textAnchor: ["start", "middle", "end"][a.at.anchor],
                        className: "arch-edge-label",
                        children: s.label,
                      })
                    : null,
                ],
              },
              `${s.from}-${s.to}-${e}`,
            );
          }),
          /* group names after the edges: an edge that has to cross one passes behind it */
          i.groups.map((s) =>
            t.jsx(
              "g",
              {
                className: "arch-group",
                children: t.jsx("text", { x: s.x + 12, y: s.y, dominantBaseline: "middle", children: s.label }),
              },
              `${s.key}-name`,
            ),
          ),
          [...i.pos.values()].map((s) => {
            const e = s.node,
              a = e.shape ? `${e.label}, ${e.shape}` : e.label,
              h = g === e.id || y === e.id,
              /* first text line: the block of lines is centred, a hair low when a sublabel follows */
              y0 = s.h / 2 + (s.sub.length ? 2 : 1) - s.span / 2;
            return t.jsxs(
              "g",
              {
                className: `arch-node arch-kind-${e.kind} ${h ? "is-active" : ""} ${y === e.id ? "is-selected" : ""}`,
                transform: `translate(${s.x},${s.y})`,
                tabIndex: 0,
                role: "button",
                "aria-label": `${a}${e.params ? ", press Enter for parameters" : ""}`,
                "aria-pressed": y === e.id,
                onMouseEnter: () => w(e.id),
                onMouseLeave: () => w(null),
                onFocus: () => w(e.id),
                onBlur: () => w(null),
                onClick: () => C(e.id),
                onKeyDown: (x) => {
                  (x.key === "Enter" || x.key === " ") && (x.preventDefault(), C(e.id));
                },
                children: [
                  t.jsx("rect", { width: s.w, height: s.h, rx: 6, className: "arch-node-bg" }),
                  e.kind === "frozen"
                    ? t.jsx("rect", {
                        width: s.w,
                        height: s.h,
                        rx: 6,
                        fill: `url(#${ID.hatch})`,
                        pointerEvents: "none",
                      })
                    : null,
                  s.lab.map((x, $) =>
                    t.jsx(
                      "text",
                      {
                        x: s.w / 2,
                        y: y0 + $ * 16,
                        textAnchor: "middle",
                        dominantBaseline: "middle",
                        className: "arch-label",
                        children: x,
                      },
                      `l${$}`,
                    ),
                  ),
                  s.sub.map((x, $) =>
                    t.jsx(
                      "text",
                      {
                        x: s.w / 2,
                        y: y0 + (s.lab.length - 1) * 16 + 18 + $ * 14,
                        textAnchor: "middle",
                        dominantBaseline: "middle",
                        className: "arch-sublabel",
                        children: x,
                      },
                      `s${$}`,
                    ),
                  ),
                ],
              },
              e.id,
            );
          }),
        ],
      }),
      b && b.node.shape
        ? t.jsx("div", {
            className: "viz-tip arch-tip",
            style: { left: px(b.x + b.w / 2), top: `${Math.round((b.y + b.h) * scale)}px` },
            role: "tooltip",
            children: t.jsx("span", { className: "mono", children: b.node.shape }),
          })
        : null,
      u
        ? t.jsxs("div", {
            ref: pop,
            className: "arch-pop",
            role: "dialog",
            "aria-label": `Parameters of ${u.node.label}`,
            style: { top: `${Math.round((u.y + u.h) * scale)}px` },
            children: [
              t.jsxs("div", {
                className: "arch-pop-head",
                children: [
                  t.jsx("strong", { children: u.node.label }),
                  t.jsx("button", {
                    type: "button",
                    className: "arch-pop-close",
                    onClick: () => C(u.node.id),
                    "aria-label": "Close",
                    children: t.jsx("span", { "aria-hidden": !0, children: "×" }),
                  }),
                ],
              }),
              u.node.shape ? t.jsx("div", { className: "arch-pop-shape mono", children: u.node.shape }) : null,
              K(u.node.params).length
                ? t.jsx("dl", {
                    className: "arch-params",
                    children: K(u.node.params).map((s) =>
                      t.jsxs(
                        "div",
                        {
                          children: [
                            t.jsx("dt", { children: s.name }),
                            t.jsx("dd", { className: "mono", children: s.value }),
                          ],
                        },
                        s.name,
                      ),
                    ),
                  })
                : t.jsx("p", { className: "arch-pop-empty", children: "No parameters listed." }),
            ],
          })
        : null,
    ],
  });
}
export { X as A };
