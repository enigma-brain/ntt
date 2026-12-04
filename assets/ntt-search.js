// GENERATED from src/ by tools/build.mjs. Edit the .jsx source, not this file.
import { React as __R } from "./ntt-react.js";
const __h = (...a) => __R.createElement(...a);
import { React, navigate, loadJson, NAV_MAIN, NAV_MORE } from "./ntt-react.js";
const { useState, useEffect, useLayoutEffect, useRef, useMemo } = React;
const MARKS = /[\u0300-\u036f]/g;
const WORD_CHAR = /[\p{L}\p{N}]/u;
function fold(s) {
  return String(s ?? "").normalize("NFKD").replace(MARKS, "").toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}
function foldMap(s) {
  const src = String(s ?? "");
  let f = "";
  const at = [];
  const len = [];
  for (let i = 0; i < src.length; ) {
    const ch = String.fromCodePoint(src.codePointAt(i));
    const x = ch.normalize("NFKD").replace(MARKS, "").toLowerCase();
    for (const c of x) {
      if (WORD_CHAR.test(c)) {
        f += c;
        for (let k = 0; k < c.length; k++) at.push(i), len.push(ch.length);
      } else if (f && f[f.length - 1] !== " ") {
        f += " ";
        at.push(i), len.push(ch.length);
      }
    }
    i += ch.length;
  }
  return { f, at, len };
}
function hitRanges(text, terms) {
  const { f, at, len } = foldMap(text);
  const out = [];
  for (const t of terms) {
    if (!t) continue;
    const found = [];
    const inner = [];
    for (let p = f.indexOf(t); p >= 0; p = f.indexOf(t, p + 1)) {
      const q = p + t.length - 1;
      (p === 0 || f[p - 1] === " " ? found : inner).push([at[p], at[q] + len[q]]);
    }
    out.push(...found.length || t.length < 3 ? found : inner);
  }
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged = [];
  for (const r of out) {
    const last = merged[merged.length - 1];
    if (last && r[0] <= last[1]) last[1] = Math.max(last[1], r[1]);
    else merged.push([r[0], r[1]]);
  }
  return merged;
}
function mark(text, terms) {
  const s = String(text ?? "");
  if (!terms || !terms.length) return s;
  const ranges = hitRanges(s, terms);
  if (!ranges.length) return s;
  const out = [];
  let pos = 0;
  ranges.forEach(([a, b], i) => {
    if (a > pos) out.push(s.slice(pos, a));
    out.push(
      /* @__PURE__ */ __h("b", { className: "sp-hit", key: i }, s.slice(a, b))
    );
    pos = b;
  });
  if (pos < s.length) out.push(s.slice(pos));
  return out;
}
function excerpt(text, terms) {
  const s = String(text ?? "");
  const ranges = hitRanges(s, terms);
  const first = ranges.length ? ranges[0][0] : 0;
  if (first < 56) return s.slice(0, 200);
  let start = s.indexOf(" ", first - 30) + 1;
  if (start <= 0 || start > first) start = first;
  return "…" + s.slice(start, start + 200);
}
const TYPES = {
  page: { label: "Pages", noun: "pages", prior: 1.18, describe: true },
  section: { label: "Sections", noun: "sections", prior: 1.06 },
  metric: { label: "Metrics", noun: "metrics", prior: 1, describe: true },
  dataset: { label: "Datasets", noun: "datasets", prior: 1, describe: true },
  tokenizer: { label: "Tokenizers", noun: "tokenizers", prior: 1, describe: true },
  figure: { label: "Figures", noun: "figures", prior: 0.9 }
};
function prepare(raw) {
  const vocab = /* @__PURE__ */ new Set();
  const pages = /* @__PURE__ */ new Map();
  const entries = [];
  const pad = (s) => {
    for (const w of s.split(" ")) if (w.length >= 4) vocab.add(w);
    return ` ${s} `;
  };
  for (const r of raw && raw.records || []) {
    if (r.route === "#explorer-browser") continue; // retired page, still listed in the index file
    if (!r || !TYPES[r.type] || typeof r.route !== "string" || !r.title) continue;
    const title = fold(r.title);
    const kws = (Array.isArray(r.keywords) ? r.keywords : []).map(fold).filter(Boolean);
    entries.push({
      r,
      i: entries.length,
      prior: TYPES[r.type].prior,
      t: pad(title),
      k: pad(kws.join(" ")),
      c: pad(fold((Array.isArray(r.crumbs) ? r.crumbs : []).join(" "))),
      x: pad(fold(r.text)),
      tw: Math.max(1, title.split(" ").length),
      kws
    });
    if (r.type === "page" && !pages.has(r.route)) pages.set(r.route, r);
  }
  return { entries, pages, vocab: Array.from(vocab), known: /* @__PURE__ */ new Map(), near: /* @__PURE__ */ new Map(), builtAt: raw && raw.built_at };
}
let INDEX = null;
let PENDING = null;
function getIndex() {
  if (INDEX) return Promise.resolve(INDEX);
  if (!PENDING) {
    PENDING = loadJson("search_index.json").catch(
      () => (
        // the shared loader remembers a failure: ask for the file directly once more
        fetch(new URL("../data/search_index.json", import.meta.url), { cache: "no-store" }).then((res) => {
          if (!res.ok) throw new Error(`${res.status}`);
          return res.json();
        })
      )
    ).then((raw) => {
      const index = prepare(raw);
      if (!index.entries.length) throw new Error("empty index");
      INDEX = index;
      return index;
    }).catch((err) => {
      PENDING = null;
      throw err;
    });
  }
  return PENDING;
}
const W_TITLE = [100, 78, 46];
const W_KEYS = [64, 50, 28];
const W_CRUMBS = [26, 20, 11];
const W_TEXT = [14, 10, 6];
const LOOSE = 0.6;
const STOP = new Set("a an the of in on at for to and or is are was be what which how why does do with by from it".split(" "));
function fieldScore(f, term, w, inner) {
  const p = f.indexOf(" " + term);
  if (p >= 0) return f.indexOf(" " + term + " ", p) >= 0 ? w[0] : w[1];
  return inner && f.indexOf(term) >= 0 ? w[2] : 0;
}
function oneEditApart(a, b) {
  const la = a.length;
  const lb = b.length;
  if (a === b || Math.abs(la - lb) > 1) return false;
  let i = 0;
  while (i < la && i < lb && a[i] === b[i]) i++;
  if (la === lb) {
    if (a.slice(i + 1) === b.slice(i + 1)) return true;
    return i + 1 < la && a[i] === b[i + 1] && a[i + 1] === b[i] && a.slice(i + 2) === b.slice(i + 2);
  }
  return la > lb ? a.slice(i + 1) === b.slice(i) : a.slice(i) === b.slice(i + 1);
}
function isKnown(index, term) {
  let v = index.known.get(term);
  if (v === void 0) {
    v = index.entries.some((e) => e.t.includes(term) || e.k.includes(term) || e.x.includes(term) || e.c.includes(term));
    index.known.set(term, v);
  }
  return v;
}
function nearWords(index, term) {
  let list = index.near.get(term);
  if (list) return list;
  const L = term.length;
  const first = term[0];
  const found = /* @__PURE__ */ new Set();
  for (const w of index.vocab) {
    if (w[0] !== first || w.length < L - 1) continue;
    if (w.length >= L && oneEditApart(term, w.slice(0, L))) found.add(w.slice(0, L));
    else if (w.length >= L + 1 && oneEditApart(term, w.slice(0, L + 1))) found.add(w.slice(0, L + 1));
    else if (w.length === L - 1 && oneEditApart(term, w)) found.add(w);
    if (found.size >= 12) break;
  }
  list = Array.from(found);
  index.near.set(term, list);
  return list;
}
function scoreEntry(e, terms, phrase, loose) {
  let total = 0;
  let inTitle = 0;
  let needText = false;
  let needKeys = false;
  for (const term of terms) {
    const inner = term.length >= 3;
    let st = fieldScore(e.t, term, W_TITLE, inner);
    let sk = fieldScore(e.k, term, W_KEYS, inner);
    let sc = fieldScore(e.c, term, W_CRUMBS, inner);
    let sx = fieldScore(e.x, term, W_TEXT, inner);
    if (!st && !sk && !sc && !sx) {
      const alts = loose && loose.get(term);
      if (!alts) return null;
      for (const alt of alts) {
        st = Math.max(st, LOOSE * fieldScore(e.t, alt, W_TITLE, false));
        sk = Math.max(sk, LOOSE * fieldScore(e.k, alt, W_KEYS, false));
        sc = Math.max(sc, LOOSE * fieldScore(e.c, alt, W_CRUMBS, false));
        sx = Math.max(sx, LOOSE * fieldScore(e.x, alt, W_TEXT, false));
      }
      if (!st && !sk && !sc && !sx) return null;
    }
    const best = Math.max(st, sk, sc, sx);
    total += best + 0.12 * (st + sk + sc + sx - best);
    if (st) inTitle++;
    else if (!sc) {
      if (sx) needText = true;
      else needKeys = true;
    }
  }
  if (e.t === ` ${phrase} `) total += 120;
  else if (e.t.startsWith(` ${phrase}`)) total += 45;
  else if (terms.length > 1 && e.t.includes(` ${phrase}`)) total += 30;
  if (e.kws.includes(phrase)) total += 70;
  else if (terms.length > 1 && e.k.includes(` ${phrase}`)) total += 20;
  if (terms.length > 1 && e.x.includes(` ${phrase}`)) total += 10;
  if (inTitle) total += 24 * Math.min(1, inTitle / e.tw);
  return { e, s: total * e.prior, needText, needKeys };
}
function pass(index, terms, phrase) {
  const loose = /* @__PURE__ */ new Map();
  for (const t of terms) {
    if (t.length < 5 || isKnown(index, t)) continue;
    const alts = nearWords(index, t);
    if (alts.length) loose.set(t, alts);
  }
  const hits = [];
  for (const e of index.entries) {
    const m = scoreEntry(e, terms, phrase, loose.size ? loose : null);
    if (m) hits.push(m);
  }
  hits.sort((a, b) => b.s - a.s || a.e.i - b.e.i);
  return { hits, terms, loose };
}
function search(index, query) {
  const phrase = fold(query);
  if (!phrase) return null;
  const all = Array.from(new Set(phrase.split(" ")));
  const kept = all.filter((t) => !STOP.has(t));
  const res = pass(index, (kept.length ? kept : all).slice(0, 8), phrase);
  const marks = res.terms.slice();
  const corrected = [];
  for (const [t, alts] of res.loose) {
    marks.push(...alts);
    corrected.push(t);
  }
  return { hits: res.hits, marks, corrected };
}
const prefersReducedMotion = () => {
  try {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
};
const routeKey = (hash) => String(hash || "").replace(/^#/, "").toLowerCase() || "home";
function findAnchor(anchor) {
  const main = document.querySelector("main") || document.body;
  let el = document.getElementById(anchor);
  if (!el) {
    try {
      el = document.querySelector(`[data-viz-id="${String(anchor).replace(/["\\]/g, "\\$&")}"]`);
    } catch {
      el = null;
    }
  }
  return el && main.contains(el) ? el : null;
}
function flash(el) {
  el.classList.remove("search-flash");
  void el.offsetWidth;
  el.classList.add("search-flash");
  window.setTimeout(() => el.classList.remove("search-flash"), 2e3);
}
let seekJob = 0;
function seek(anchor, routeChanged) {
  const job = ++seekJob;
  const t0 = performance.now();
  const need = routeChanged ? 2 : 0;
  let last = null;
  let steady = 0;
  const tick = () => {
    if (job !== seekJob) return;
    const el = findAnchor(anchor);
    const busy = !!document.querySelector('main [aria-busy="true"]');
    steady = el && el === last && !busy ? steady + 1 : 0;
    last = el;
    const waited = performance.now() - t0;
    if (el && (steady >= need || waited > 3e3)) return land(el, job, !routeChanged);
    if (waited <= 3e3) window.setTimeout(tick, 70);
  };
  window.setTimeout(tick, routeChanged ? 90 : 0);
}
function land(el, job, samePage) {
  const smooth = samePage && !prefersReducedMotion();
  const jump = (behavior) => {
    try {
      el.scrollIntoView({ block: "start", behavior });
    } catch {
      el.scrollIntoView();
    }
  };
  jump(smooth ? "smooth" : "instant");
  if (!el.hasAttribute("tabindex")) el.setAttribute("tabindex", "-1");
  if (el.tabIndex < 0) el.setAttribute("data-search-target", "");
  try {
    el.focus({ preventScroll: true });
  } catch {
  }
  flash(el);
  let taken = false;
  const take = () => {
    taken = true;
  };
  const events = ["wheel", "touchstart", "keydown", "mousedown"];
  events.forEach((n2) => window.addEventListener(n2, take, { passive: true }));
  let settled = smooth ? null : el.getBoundingClientRect().top;
  let n = 0;
  const follow = () => {
    if (taken || job !== seekJob || ++n > 8 || !el.isConnected) {
      events.forEach((name) => window.removeEventListener(name, take));
      return;
    }
    if (settled === null || Math.abs(el.getBoundingClientRect().top - settled) > 6) {
      jump("instant");
      settled = el.getBoundingClientRect().top;
    }
    window.setTimeout(follow, 220);
  };
  window.setTimeout(follow, smooth ? 800 : 220);
}
function openTarget(route, anchor) {
  const same = routeKey(location.hash) === routeKey(route);
  if (!same) navigate(route);
  else if (!anchor) window.scrollTo({ top: 0, left: 0, behavior: prefersReducedMotion() ? "instant" : "smooth" });
  if (anchor) seek(anchor, !same);
  else seekJob++;
}
const RECENT_KEY = "ntt.search.recent";
function readRecents() {
  try {
    const v = JSON.parse(window.localStorage.getItem(RECENT_KEY) || "[]");
    return Array.isArray(v) ? v.filter((s) => typeof s === "string" && s.trim()).slice(0, 5) : [];
  } catch {
    return [];
  }
}
function writeRecents(list) {
  try {
    window.localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 5)));
  } catch {
  }
}
const LIMIT_FIRST = 5;
const LIMIT_REST = 4;
const LIMIT_OPEN = 40;
const SECTIONS = [...NAV_MAIN || [], ...NAV_MORE || []].map((s) => ({ label: s.label, route: `#${s.section}` }));
function jumpRow(index, s) {
  const page = index && index.pages.get(s.route);
  let desc = "";
  if (page) desc = fold(page.title) !== fold(s.label) ? page.title : page.text || "";
  return { kind: "jump", key: `jump:${s.route}`, title: s.label, desc, route: s.route, anchor: null };
}
function buildView(index, status, query, opened, recents) {
  const rows = [];
  const groups = [];
  const group = (key, label, list, extra) => {
    if (!list.length) return;
    groups.push({ key, label, start: rows.length, end: rows.length + list.length, ...extra });
    rows.push(...list);
  };
  const blank = !fold(query);
  if (blank) {
    group(
      "recent",
      "Recent searches",
      recents.map((q) => ({ kind: "recent", key: `recent:${q}`, title: q }))
    );
    group(
      "jump",
      "Jump to",
      SECTIONS.map((s) => jumpRow(index, s))
    );
    return { mode: "blank", rows, groups, marks: [], total: 0, corrected: [] };
  }
  if (!index) {
    if (status === "error") group("jump", "Jump to", SECTIONS.map((s) => jumpRow(null, s)));
    return { mode: status === "error" ? "error" : "loading", rows, groups, marks: [], total: 0, corrected: [] };
  }
  const res = search(index, query);
  if (!res.hits.length) {
    const offer = SECTIONS.filter((s) => s.route === "#explorer");
    group(
      "offer",
      "Try instead",
      offer.map((s) => jumpRow(index, s))
    );
    return { mode: "none", rows, groups, marks: [], total: 0, corrected: [] };
  }
  const byType = /* @__PURE__ */ new Map();
  for (const h of res.hits) {
    const t = h.e.r.type;
    if (!byType.has(t)) byType.set(t, []);
    byType.get(t).push(h);
  }
  let first = true;
  for (const [type, list] of byType) {
    const limit = opened[type] ? LIMIT_OPEN : first ? LIMIT_FIRST : LIMIT_REST;
    const shown = list.length <= limit + 1 ? list : list.slice(0, limit);
    const items = shown.map((h) => ({
      kind: "rec",
      key: h.e.r.id || `${type}:${h.e.i}`,
      r: h.e.r,
      needText: h.needText,
      needKeys: h.needKeys,
      route: h.e.r.route,
      anchor: h.e.r.anchor || null
    }));
    const rest = list.length - shown.length;
    if (rest > 0 && !opened[type]) items.push({ kind: "more", key: `more:${type}`, group: type, n: rest, noun: TYPES[type].noun });
    group(type, TYPES[type].label, items, { count: list.length, capped: opened[type] && rest > 0 ? shown.length : 0 });
    first = false;
  }
  return { mode: "results", rows, groups, marks: res.marks, total: res.hits.length, corrected: res.corrected };
}
function describe(row, marks) {
  const r = row.r;
  if (row.needText && r.text) return excerpt(r.text, marks);
  if (row.needKeys) {
    const hit = (Array.isArray(r.keywords) ? r.keywords : []).filter((k) => hitRanges(k, marks).length);
    if (hit.length) return hit.slice(0, 4).join(" · ");
  }
  return TYPES[r.type].describe && r.text ? r.text.slice(0, 200) : "";
}
const Glass = () => /* @__PURE__ */ __h("svg", { className: "sp-glass", width: "18", height: "18", viewBox: "0 0 15 15", "aria-hidden": "true" }, /* @__PURE__ */ __h("circle", { cx: "6.5", cy: "6.5", r: "4.5", fill: "none", stroke: "currentColor", strokeWidth: "1.25" }), /* @__PURE__ */ __h("path", { d: "M10 10l3.5 3.5", stroke: "currentColor", strokeWidth: "1.25", strokeLinecap: "round" }));
const Clock = () => /* @__PURE__ */ __h("svg", { className: "sp-clock", width: "14", height: "14", viewBox: "0 0 14 14", "aria-hidden": "true" }, /* @__PURE__ */ __h("circle", { cx: "7", cy: "7", r: "5.25", fill: "none", stroke: "currentColor", strokeWidth: "1.2" }), /* @__PURE__ */ __h("path", { d: "M7 4.3V7l1.9 1.2", fill: "none", stroke: "currentColor", strokeWidth: "1.2", strokeLinecap: "round", strokeLinejoin: "round" }));
const Cross = () => /* @__PURE__ */ __h("svg", { width: "12", height: "12", viewBox: "0 0 12 12", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { d: "M2.5 2.5l7 7M9.5 2.5l-7 7", stroke: "currentColor", strokeWidth: "1.3", strokeLinecap: "round" }));
const keepFocus = (ev) => ev.preventDefault();
function SearchPalette({ open = true, onClose }) {
  const [query, setQuery] = useState("");
  const [load, setLoad] = useState(() => INDEX ? { status: "ready", index: INDEX } : { status: "loading", index: null });
  const [sel, setSel] = useState(0);
  const [opened, setOpened] = useState({});
  const [recents, setRecents] = useState(readRecents);
  const dialogRef = useRef(null);
  const inputRef = useRef(null);
  const bodyRef = useRef(null);
  const byKeys = useRef(false);
  const close = () => onClose && onClose();
  useEffect(() => {
    if (!open || INDEX) return void 0;
    let alive = true;
    getIndex().then(
      (index) => alive && setLoad({ status: "ready", index }),
      () => alive && setLoad({ status: "error", index: null })
    );
    return () => {
      alive = false;
    };
  }, [open]);
  useEffect(() => {
    if (!open) return void 0;
    const opener = document.activeElement;
    const root = document.documentElement;
    const body = document.body;
    const before = [root.style.overflow, body.style.paddingRight];
    const bar = window.innerWidth - root.clientWidth;
    root.style.overflow = "hidden";
    if (bar > 0) body.style.paddingRight = `${bar}px`;
    const focusInput = () => inputRef.current && inputRef.current.focus({ preventScroll: true });
    focusInput();
    const trap = (ev) => {
      if (dialogRef.current && !dialogRef.current.contains(ev.target)) focusInput();
    };
    document.addEventListener("focusin", trap);
    return () => {
      document.removeEventListener("focusin", trap);
      root.style.overflow = before[0];
      body.style.paddingRight = before[1];
      const trigger = document.querySelector(".search-trigger");
      const back = opener && opener !== body && opener.isConnected && typeof opener.focus === "function" ? opener : trigger;
      try {
        if (back) back.focus({ preventScroll: true });
      } catch {
      }
    };
  }, [open]);
  const view = useMemo(() => buildView(load.index, load.status, query, opened, recents), [load, query, opened, recents]);
  const { rows, groups, marks } = view;
  const cur = rows.length ? Math.min(sel, rows.length - 1) : -1;
  const retype = (value) => {
    setQuery(value);
    setSel(0);
    setOpened({});
    if (bodyRef.current) bodyRef.current.scrollTop = 0;
  };
  const move = (i) => {
    byKeys.current = true;
    setSel(i);
  };
  const choose = (row) => {
    if (!row) return;
    if (row.kind === "recent") {
      retype(row.title);
      if (inputRef.current) inputRef.current.focus({ preventScroll: true });
      return;
    }
    if (row.kind === "more") {
      setOpened((o) => ({ ...o, [row.group]: true }));
      return;
    }
    const q = query.trim().replace(/\s+/g, " ").slice(0, 60);
    if (row.kind === "rec" && q.length > 1) {
      const next = [q, ...recents.filter((x) => x.toLowerCase() !== q.toLowerCase())].slice(0, 5);
      writeRecents(next);
      setRecents(next);
    }
    const { route, anchor } = row;
    close();
    window.setTimeout(() => openTarget(route, anchor), 0);
  };
  const onKey = useRef(null);
  onKey.current = (ev) => {
    if (ev.isComposing || ev.keyCode === 229) return;
    const n = rows.length;
    if (ev.key === "Escape") {
      ev.preventDefault();
      close();
    } else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      if (n) move(ev.key === "ArrowDown" ? (cur + 1) % n : (cur - 1 + n) % n);
    } else if (ev.key === "PageDown" || ev.key === "PageUp") {
      ev.preventDefault();
      if (n) move(Math.max(0, Math.min(n - 1, cur + (ev.key === "PageDown" ? 6 : -6))));
    } else if (ev.key === "Tab") {
      ev.preventDefault();
      if (!groups.length) return;
      const g = Math.max(0, groups.findIndex((x) => cur >= x.start && cur < x.end));
      move(groups[(g + (ev.shiftKey ? groups.length - 1 : 1)) % groups.length].start);
    } else if (ev.key === "Enter") {
      if (ev.target && ev.target.closest && ev.target.closest("button")) return;
      ev.preventDefault();
      choose(rows[cur]);
    }
  };
  useEffect(() => {
    if (!open) return void 0;
    const handler = (ev) => onKey.current(ev);
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [open]);
  useLayoutEffect(() => {
    if (!byKeys.current) return;
    byKeys.current = false;
    const box = bodyRef.current;
    const el = cur >= 0 ? document.getElementById(`sp-opt-${cur}`) : null;
    if (!box || !el) return;
    if (cur === 0) {
      box.scrollTop = 0;
      return;
    }
    const b = box.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    const g = groups.find((x) => x.start === cur);
    const label = g ? document.getElementById(`sp-g-${g.key}`) : null;
    const top = label ? label.getBoundingClientRect().top : r.top;
    if (top < b.top) box.scrollTop -= b.top - top + 6;
    else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom + 6;
  }, [cur, view]);
  if (!open) return null;
  const renderRow = (row, i) => {
    const active = i === cur;
    const common = {
      key: row.key,
      id: `sp-opt-${i}`,
      role: "option",
      "aria-selected": active ? "true" : "false",
      onMouseMove: () => i !== cur && setSel(i),
      onMouseDown: keepFocus,
      onClick: () => choose(row)
    };
    const enter = /* @__PURE__ */ __h("span", { className: "kbd sp-enter", "aria-hidden": "true" }, "↵");
    if (row.kind === "recent")
      return /* @__PURE__ */ __h("div", { ...common, className: "sp-row sp-row-recent" }, /* @__PURE__ */ __h(Clock, null), /* @__PURE__ */ __h("span", { className: "sp-row-main sp-title" }, row.title), enter);
    if (row.kind === "more")
      return /* @__PURE__ */ __h("div", { ...common, className: "sp-row sp-row-more" }, /* @__PURE__ */ __h("span", { className: "sp-row-main" }, "Show ", row.n, " more ", row.noun), enter);
    if (row.kind === "jump")
      return /* @__PURE__ */ __h("div", { ...common, className: "sp-row sp-row-jump" }, /* @__PURE__ */ __h("span", { className: "sp-jump-label" }, row.title), /* @__PURE__ */ __h("span", { className: "sp-jump-desc" }, row.desc), enter);
    const r = row.r;
    const crumbs = Array.isArray(r.crumbs) ? r.crumbs : [];
    const line = describe(row, marks);
    const extras = r.type === "figure" ? [r.viz, r.status].filter(Boolean) : [];
    return /* @__PURE__ */ __h("div", { ...common, className: "sp-row" }, /* @__PURE__ */ __h("span", { className: "sp-row-main" }, /* @__PURE__ */ __h("span", { className: "sp-title" }, mark(r.title, marks)), crumbs.length || extras.length ? /* @__PURE__ */ __h("span", { className: "sp-crumbs" }, crumbs.map((c, k) => /* @__PURE__ */ __h(React.Fragment, { key: k }, k > 0 ? /* @__PURE__ */ __h("span", { className: "sp-sep", "aria-hidden": "true" }, "›") : null, c)), extras.map((x, k) => /* @__PURE__ */ __h(React.Fragment, { key: `x${k}` }, k > 0 || crumbs.length ? /* @__PURE__ */ __h("span", { className: "sp-dot", "aria-hidden": "true" }, "·") : null, /* @__PURE__ */ __h("span", { className: k === 0 && r.viz ? "sp-viz" : void 0 }, x)))) : null, line ? /* @__PURE__ */ __h("span", { className: "sp-snip" }, mark(line, marks)) : null), enter);
  };
  const typed = query.trim();
  let note = null;
  if (view.mode === "loading") note = "Loading the search index…";
  else if (view.mode === "error") note = "The search index could not be loaded. The main sections are listed below.";
  else if (view.mode === "results" && view.corrected.length)
    note = `No exact match for “${view.corrected.join("”, “")}”. Showing close matches.`;
  const spoken = view.mode === "results" ? `${view.total} result${view.total === 1 ? "" : "s"}` : view.mode === "none" ? "No results" : view.mode === "blank" || !note ? "" : note;
  return /* @__PURE__ */ __h("div", { className: "sp-scrim", onMouseDown: (ev) => ev.target === ev.currentTarget && close() }, /* @__PURE__ */ __h("div", { className: "sp", role: "dialog", "aria-modal": "true", "aria-label": "Search the site", ref: dialogRef }, /* @__PURE__ */ __h("div", { className: "sp-head" }, /* @__PURE__ */ __h(Glass, null), /* @__PURE__ */ __h(
    "input",
    {
      ref: inputRef,
      className: "sp-input",
      type: "text",
      role: "combobox",
      "aria-expanded": "true",
      "aria-controls": "sp-list",
      "aria-autocomplete": "list",
      "aria-activedescendant": cur >= 0 ? `sp-opt-${cur}` : void 0,
      "aria-label": "Search pages, metrics, datasets and terms",
      placeholder: "Search pages, metrics, datasets, terms…",
      autoComplete: "off",
      autoCorrect: "off",
      autoCapitalize: "off",
      spellCheck: false,
      enterKeyHint: "go",
      value: query,
      onChange: (ev) => retype(ev.target.value)
    }
  ), query ? /* @__PURE__ */ __h(
    "button",
    {
      type: "button",
      className: "sp-clear",
      tabIndex: -1,
      "aria-label": "Clear the search",
      onMouseDown: keepFocus,
      onClick: () => retype("")
    },
    /* @__PURE__ */ __h(Cross, null)
  ) : null, /* @__PURE__ */ __h("button", { type: "button", className: "sp-esc", tabIndex: -1, "aria-label": "Close search", onMouseDown: keepFocus, onClick: close }, /* @__PURE__ */ __h("span", { className: "kbd sp-esc-key", "aria-hidden": "true" }, "Esc"), /* @__PURE__ */ __h("span", { className: "sp-esc-word", "aria-hidden": "true" }, "Close"))), view.mode === "results" && groups.length > 1 ? /* @__PURE__ */ __h("div", { className: "sp-tabs", role: "group", "aria-label": "Result groups" }, groups.map((g) => /* @__PURE__ */ __h(
    "button",
    {
      type: "button",
      key: g.key,
      className: "sp-tab",
      tabIndex: -1,
      "aria-pressed": cur >= g.start && cur < g.end ? "true" : "false",
      onMouseDown: keepFocus,
      onClick: () => move(g.start)
    },
    /* @__PURE__ */ __h("span", { className: "sp-tab-name" }, g.label),
    /* @__PURE__ */ __h("span", { className: "sp-tab-n" }, g.count)
  ))) : null, /* @__PURE__ */ __h("div", { className: "sp-body", ref: bodyRef }, note ? /* @__PURE__ */ __h("p", { className: "sp-note" }, note) : null, view.mode === "none" ? /* @__PURE__ */ __h("div", { className: "sp-none" }, /* @__PURE__ */ __h("p", { className: "sp-none-title" }, "No results for “", typed, "”."), /* @__PURE__ */ __h("p", { className: "sp-none-hint" }, "Try a shorter or different word, or open the explorer.")) : null, /* @__PURE__ */ __h("div", { id: "sp-list", role: "listbox", "aria-label": "Search results" }, groups.map((g) => /* @__PURE__ */ __h("div", { className: "sp-group", role: "group", "aria-labelledby": `sp-g-${g.key}`, key: g.key }, /* @__PURE__ */ __h("div", { className: "sp-label" }, /* @__PURE__ */ __h("span", { id: `sp-g-${g.key}` }, g.label), g.key === "recent" ? /* @__PURE__ */ __h(
    "button",
    {
      type: "button",
      className: "sp-label-btn",
      tabIndex: -1,
      onMouseDown: keepFocus,
      onClick: () => {
        writeRecents([]);
        setRecents([]);
        setSel(0);
      }
    },
    "Clear"
  ) : g.count ? /* @__PURE__ */ __h("span", { className: "sp-label-n" }, g.capped ? `best ${g.capped} of ${g.count}` : g.count) : null), rows.slice(g.start, g.end).map((row, k) => renderRow(row, g.start + k))))), /* @__PURE__ */ __h("div", { className: "sr-only", role: "status", "aria-live": "polite" }, spoken)), /* @__PURE__ */ __h("div", { className: "sp-foot" }, /* @__PURE__ */ __h("span", { className: "sp-keys", "aria-hidden": "true" }, /* @__PURE__ */ __h("span", null, /* @__PURE__ */ __h("span", { className: "kbd" }, "↑"), /* @__PURE__ */ __h("span", { className: "kbd" }, "↓"), "move"), /* @__PURE__ */ __h("span", null, /* @__PURE__ */ __h("span", { className: "kbd" }, "↵"), "open"), /* @__PURE__ */ __h("span", null, /* @__PURE__ */ __h("span", { className: "kbd" }, "Tab"), "next group"), /* @__PURE__ */ __h("span", null, /* @__PURE__ */ __h("span", { className: "kbd" }, "Esc"), "close")), /* @__PURE__ */ __h("span", { className: "sp-foot-n" }, load.status === "ready" ? `${load.index.entries.length} entries indexed` : load.status === "loading" ? "Loading the index…" : "Index unavailable"))));
}
export {
  SearchPalette as default
};
