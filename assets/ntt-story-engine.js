// Built from src/story-engine.js. Edited in place on 2026-11-23 (the canvas leaves out a scene's empty margins).
// Scene runner for the Home page story stages ("The paper in five figures").
// Framework-free. One canvas per stage; a scene is a pure function of time, so scrubbing is exact.
// Factored out of the title animation (src/hero-engine.js), which keeps its own engine.
//
//   createStage(container, scene, options) -> { play, pause, toggle, seek(t01), destroy, onUpdate(cb),
//                                               resize, duration, chapters, still, model, playing, time }
//
// A scene is a plain object:
//   {
//     id, duration,                    seconds
//     chapters: [{ id, label, t }],    t = start in seconds; optional poster = time of the chapter's finished picture
//     still,                           optional: time of the closing still (default: duration)
//     aspect: { wide, tall },          optional: width / height (default 2.35 and 0.8)
//     margins: { w, top, bottom },     optional, wide composition only: the rows at the top and bottom of the
//                                      stage that stay empty for the whole animation, in px, measured at the
//                                      stage widths w[] (tools: scrub the scene, read the canvas alpha). The
//                                      canvas leaves these rows out, except for MARGIN_PAD px on each side.
//                                      Measure again after a change to the scene's layout or text sizes.
//     prepare(data) -> model,          optional: build the seeded scene once (data = options.data)
//     layout(w, h, model, theme) -> geom,   per size; w < 640 means the tall composition (geom.tall)
//     draw(ctx, t, geom, theme, model),     t in seconds; ctx is scaled to CSS pixels and cleared
//   }
// The last frame (t = duration) must be the complete closing picture: the stage rests on it when the
// scene ends, before the first play, and under prefers-reduced-motion.
// See docs/reports/home-story-1.md.
import { tokenizerFamilies, bottleneck, tiers } from "./ntt-palette.js";

/* ------------------------------------------------------------------ maths (same vocabulary as the hero) */
export const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
export const lerp = (a, b, u) => a + (b - a) * u;
export const ramp = (t, a, b) => (t <= a ? 0 : t >= b ? 1 : (t - a) / (b - a));
export const ss = (u) => u * u * (3 - 2 * u); //                 smoothstep
export const sq = (u) => u * u * u * (u * (6 * u - 15) + 10); // smootherstep, for large moves
export const E = (t, a, b) => ss(ramp(t, a, b)); //               eased 0 -> 1 between a and b
export const E5 = (t, a, b) => sq(ramp(t, a, b));
// present between a and d: eases in over [a, b], out over [c, d]
export const win = (t, a, b, c, d) => E(t, a, b) * (1 - E(t, c, d));
export function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const fmtInt = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");

/* ------------------------------------------------------------------ colour */
let probe = null;
export function parseColor(value, fallback) {
  if (!probe) probe = document.createElement("canvas").getContext("2d");
  probe.fillStyle = "#000000";
  probe.fillStyle = fallback;
  if (value) probe.fillStyle = value;
  const v = probe.fillStyle;
  if (v[0] === "#") return [parseInt(v.slice(1, 3), 16), parseInt(v.slice(3, 5), 16), parseInt(v.slice(5, 7), 16)];
  const m = v.match(/[\d.]+/g) || [0, 0, 0];
  return [+m[0], +m[1], +m[2]];
}
export const mixRgb = (a, b, u) => [lerp(a[0], b[0], u), lerp(a[1], b[1], u), lerp(a[2], b[2], u)];
export const css = (c) => `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`;

/* ------------------------------------------------------------------ drawing helpers (take the 2D context) */
// rounded rectangle path
export function rr(c, x, y, w, h, r) {
  const q = Math.max(0, Math.min(r, w / 2, h / 2));
  c.beginPath();
  c.moveTo(x + q, y);
  c.arcTo(x + w, y, x + w, y + h, q);
  c.arcTo(x + w, y + h, x, y + h, q);
  c.arcTo(x, y + h, x, y, q);
  c.arcTo(x, y, x + w, y, q);
  c.closePath();
}
export function text(c, str, x, y, font, color, a = 1, align = "left", base = "alphabetic") {
  if (a <= 0.004) return;
  c.globalAlpha = a > 1 ? 1 : a;
  c.font = font;
  c.fillStyle = color;
  c.textAlign = align;
  c.textBaseline = base;
  c.fillText(str, x, y);
}
// straight hairline, snapped to the pixel grid when it is horizontal or vertical
export function hair(c, x0, y0, x1, y1, color, a = 1, lw = 1) {
  if (a <= 0.004) return;
  c.globalAlpha = a > 1 ? 1 : a;
  c.strokeStyle = color;
  c.lineWidth = lw;
  if (lw === 1 && x0 === x1) { x0 = x1 = Math.round(x0) + 0.5; }
  if (lw === 1 && y0 === y1) { y0 = y1 = Math.round(y0) + 0.5; }
  c.beginPath();
  c.moveTo(x0, y0);
  c.lineTo(x1, y1);
  c.stroke();
}
export function dot(c, x, y, r, color, a = 1) {
  if (a <= 0.004 || r <= 0) return;
  c.globalAlpha = a > 1 ? 1 : a;
  c.fillStyle = color;
  c.beginPath();
  c.arc(x, y, r, 0, 6.2832);
  c.fill();
}
// point on a cubic Bezier; the result is written to out[0], out[1]
export function bez(out, x0, y0, x1, y1, x2, y2, x3, y3, u) {
  const v = 1 - u, a = v * v * v, b = 3 * v * v * u, d = 3 * v * u * u, e = u * u * u;
  out[0] = a * x0 + b * x1 + d * x2 + e * x3;
  out[1] = a * y0 + b * y1 + d * y2 + e * y3;
  return out;
}

/* ------------------------------------------------------------------ empty margins of a scene */
const MARGIN_PAD = 12;
function interpolate(xs, ys, x) {
  if (x <= xs[0]) return ys[0];
  const n = xs.length - 1;
  if (x >= xs[n]) return ys[n];
  let i = 1;
  while (xs[i] < x) i++;
  return lerp(ys[i - 1], ys[i], (x - xs[i - 1]) / (xs[i] - xs[i - 1]));
}
// px to leave out at the top and at the bottom of a stage of width W
function cropFor(scene, W) {
  const m = scene.margins;
  if (!m || W < 640 || !m.w || !m.w.length) return [0, 0];
  const px = (ys) => (ys && ys.length === m.w.length ? Math.max(0, Math.floor(interpolate(m.w, ys, W)) - MARGIN_PAD) : 0);
  return [px(m.top), px(m.bottom)];
}

/* ------------------------------------------------------------------ engine */
export function createStage(container, scene, options = {}) {
  const opt = Object.assign({ autoplay: true, loop: false, data: null, start: null }, options);
  const D = scene.duration;
  const STILL = scene.still != null ? scene.still : D;
  const CH = scene.chapters && scene.chapters.length ? scene.chapters : [{ id: "all", label: "", t: 0 }];
  const chapters = CH.map((ch, i) => {
    const end = i + 1 < CH.length ? CH[i + 1].t : D;
    return { id: ch.id, label: ch.label, time: ch.t, start: ch.t / D, poster: (ch.poster != null ? ch.poster : i + 1 < CH.length ? end - 0.02 : D) / D, span: end - ch.t };
  });
  const model = scene.prepare ? scene.prepare(opt.data || {}) : opt.data || {};

  const canvas = document.createElement("canvas");
  canvas.className = "story-canvas";
  canvas.setAttribute("aria-hidden", "true");
  canvas.style.cssText = "display:block;width:100%;height:auto;";
  container.appendChild(canvas);
  const c = canvas.getContext("2d");

  let W = 0, H = 0, dpr = 1, geom = null;
  let cropTop = 0, HC = 0; // rows left out at the top; height of the canvas (H minus both margins)
  let t = opt.start != null ? clamp01(opt.start) * D : STILL;
  // fresh: nobody has chosen a position yet, so the first autoplay starts the story from the top
  let want = !!opt.autoplay, fresh = opt.start == null, ended = false, rolling = false;
  let visible = false, ready = false, destroyed = false, failed = false, raf = 0, last = 0, rollTimer = 0;
  const subs = new Set();
  const state = { t01: t / D, time: t, playing: want, chapter: 0, duration: D, ended: false, fresh };

  /* ---- theme: colours and fonts from the CSS tokens, chart colours from the palette module */
  const fontCache = new Map();
  const theme = {
    dark: false, bg: "#fff", ink: "#000", ink2: "#333", muted: "#666", grid: "#eee", line: "#ccc", rule: "#ddd",
    royal: "#3e9a85", royalDeep: "#1f5e50", data: "#2b4872", violet: "#2b4872", gold: "#a45631", goldInk: "#7d4026",
    rgb: {}, pal: { families: {}, bottleneck: {}, tiers: {} }, tok: [],
    fDisplay: "serif", fBody: "sans-serif",
    // display italic (Inter) for object names, body face (Lora) for numbers and units
    display(px, weight = 500, italic = true) {
      const k = "d" + px + "|" + weight + "|" + italic;
      let f = fontCache.get(k);
      if (!f) { f = `${italic ? "italic " : ""}${weight} ${Math.round(px * 10) / 10}px ${theme.fDisplay}`; fontCache.set(k, f); }
      return f;
    },
    body(px, weight = 450) {
      const k = "b" + px + "|" + weight;
      let f = fontCache.get(k);
      if (!f) { f = `${weight} ${Math.round(px * 10) / 10}px ${theme.fBody}`; fontCache.set(k, f); }
      return f;
    },
    measure(str, font) { c.font = font; return c.measureText(str).width; },
    // token-green ramp on the stage ground: u = 0 is a light tint, u = 1 is deep teal
    shade(u) {
      const R = theme.rgb;
      return u < 0.86 ? css(mixRgb(R.bg, R.royal, 0.14 + 0.86 * (u / 0.86))) : css(mixRgb(R.royal, R.royalDeep, ((u - 0.86) / 0.14) * 0.72));
    },
    mix(a, b, u) { return css(mixRgb(a, b, u)); },
  };
  function readTheme() {
    const cs = getComputedStyle(container);
    const v = (name, fb) => parseColor(cs.getPropertyValue(name).trim(), fb);
    const R = theme.rgb;
    R.bg = v("--bg", "#ffffff"); R.ink = v("--ink", "#0c1230"); R.ink2 = v("--ink-2", "#39415f"); R.muted = v("--ink-muted", "#6a7190");
    R.grid = v("--grid", "#e7e9f2"); R.line = v("--line", "#d0d4e3"); R.royal = v("--royal", "#3e9a85"); R.violet = v("--violet", "#2b4872"); R.data = v("--data", "#2b4872");
    R.royalDeep = v("--royal-deep", "#1f5e50"); R.gold = v("--gold", "#a45631"); R.goldInk = v("--gold-ink", "#7d4026");
    theme.bg = css(R.bg); theme.ink = css(R.ink); theme.ink2 = css(R.ink2); theme.muted = css(R.muted);
    theme.grid = css(R.grid); theme.line = css(R.line); theme.rule = css(mixRgb(R.grid, R.line, 0.45));
    theme.royal = css(R.royal); theme.royalDeep = css(R.royalDeep); theme.data = css(R.data); theme.violet = css(R.violet); theme.gold = css(R.gold); theme.goldInk = css(R.goldInk);
    theme.dark = 0.2126 * R.bg[0] + 0.7152 * R.bg[1] + 0.0722 * R.bg[2] < 110;
    const mode = theme.dark ? "dark" : "light";
    const pick = (group) => { const out = {}; for (const k in group) out[k] = group[k][mode]; return out; };
    theme.pal.families = pick(tokenizerFamilies);
    theme.pal.bottleneck = pick(bottleneck);
    theme.pal.tiers = pick(tiers);
    // token ramp by level 1..6 (as in the title animation): light green tint -> green -> deep teal
    const stops = [0, 0.24, 0.44, 0.64, 0.83, 1];
    theme.tok.length = 0;
    theme.tok.push(null);
    for (let l = 1; l <= 6; l++) theme.tok.push(l < 6 ? css(mixRgb(R.bg, R.royal, stops[l])) : css(mixRgb(R.royal, R.royalDeep, 0.72)));
    theme.fDisplay = cs.getPropertyValue("--font-display").trim() || '"Inter", system-ui, sans-serif';
    theme.fBody = cs.getPropertyValue("--font-body").trim() || '"Lora", Georgia, serif';
    fontCache.clear();
  }

  /* ---- size */
  function layout() {
    geom = scene.layout(W, H, model, theme);
  }
  function resize() {
    const w = Math.round(container.clientWidth);
    if (!w) return;
    const d = Math.min(2, window.devicePixelRatio || 1);
    if (w === W && d === dpr && geom) return;
    W = w; dpr = d;
    const a = scene.aspect || {};
    const ratio = W < 640 ? a.tall || 0.8 : a.wide || 2.35;
    H = Math.round(W / ratio);
    const crop = cropFor(scene, W);
    cropTop = crop[0];
    HC = H - crop[0] - crop[1];
    container.style.aspectRatio = `${W} / ${HC}`;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(HC * dpr);
    layout();
    render();
  }

  /* ---- one frame */
  function render() {
    if (!geom || failed) return;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, HC);
    c.translate(0, -cropTop); // the scene draws in its full stage; the canvas shows the part between the margins
    c.globalAlpha = 1;
    c.lineCap = "round";
    c.lineJoin = "round";
    try {
      scene.draw(c, t, geom, theme, model);
    } catch (err) {
      failed = true;
      console.error(`Story scene "${scene.id}" failed to draw`, err);
      if (opt.onError) opt.onError(err);
    }
    c.globalAlpha = 1;
  }

  /* ---- clock */
  function chapterAt(time) {
    let i = 0;
    while (i + 1 < CH.length && CH[i + 1].t <= time) i++;
    return i;
  }
  function emit() {
    state.time = t;
    state.t01 = t / D;
    state.playing = want;
    state.ended = ended;
    state.fresh = fresh;
    state.chapter = chapterAt(t);
    subs.forEach((cb) => cb(state));
  }
  const running = () => want && visible && ready && !rolling && !destroyed && !failed && !document.hidden;
  function frame(now) {
    raf = 0;
    if (!running()) return;
    const dt = last ? Math.min(0.1, (now - last) / 1000) : 0;
    last = now;
    t += dt;
    if (t >= D) {
      if (opt.loop) t %= D;
      else { t = D; want = false; ended = true; }
    }
    render();
    emit();
    if (running()) raf = requestAnimationFrame(frame);
  }
  function sync() {
    if (running()) {
      if (!raf) { last = 0; raf = requestAnimationFrame(frame); }
    } else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }
  // The stage rests on its closing still until it is first seen; then that picture fades and the story
  // starts from the top. Presentation only: time does not run during the fade.
  function endRoll() {
    if (!rolling) return;
    rolling = false;
    clearTimeout(rollTimer);
    canvas.style.opacity = "1";
  }
  function autoStart() {
    if (!fresh || !want || !ready || !visible || rolling || destroyed) return;
    fresh = false;
    if (t <= 0.001) return;
    rolling = true;
    canvas.style.transition = "opacity 300ms ease";
    canvas.style.opacity = "0";
    rollTimer = setTimeout(() => {
      if (destroyed || !rolling) return;
      t = 0;
      ended = false;
      render();
      emit();
      endRoll();
      sync();
    }, 320);
  }

  /* ---- observers and listeners (all removed in destroy) */
  const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => resize()) : null;
  if (ro) ro.observe(container);
  let io = null;
  if (typeof IntersectionObserver !== "undefined") {
    io = new IntersectionObserver((entries) => {
      const e = entries[entries.length - 1];
      const rootH = e.rootBounds ? e.rootBounds.height : window.innerHeight;
      visible = e.isIntersecting && (e.intersectionRatio >= 0.5 || e.intersectionRect.height >= rootH * 0.5);
      autoStart();
      sync();
    }, { threshold: [0, 0.25, 0.5, 0.75, 1] });
    io.observe(container);
  } else visible = true;
  const onVis = () => sync();
  document.addEventListener("visibilitychange", onVis);
  const onTheme = () => { if (!destroyed) { readTheme(); if (W) layout(); render(); } };
  const mo = typeof MutationObserver !== "undefined" ? new MutationObserver(onTheme) : null;
  if (mo) mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class", "style"] });
  const mq = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  if (mq) mq.addEventListener ? mq.addEventListener("change", onTheme) : mq.addListener(onTheme);
  const onWinResize = () => resize(); // devicePixelRatio changes (zoom, moving between screens)
  window.addEventListener("resize", onWinResize);

  /* ---- first paint: wait for the fonts so canvas text is set in the real faces */
  let fontTimer = 0;
  function start() {
    if (destroyed || ready) return;
    ready = true;
    readTheme();
    if (W) layout();
    else resize();
    render();
    emit();
    autoStart();
    sync();
  }
  readTheme();
  resize();
  const fs = document.fonts;
  if (fs && fs.load) {
    const wanted = [`italic 500 24px ${theme.fDisplay}`, `450 12px ${theme.fBody}`, `600 12px ${theme.fBody}`];
    const timeout = new Promise((res) => { fontTimer = setTimeout(res, 1500); });
    Promise.race([Promise.all(wanted.map((f) => fs.load(f).catch(() => null))).then(() => fs.ready), timeout]).then(start, start);
    // if the timeout won, lay out and paint again once the faces do arrive
    fs.ready.then(() => { if (!destroyed && W) { layout(); render(); } });
  } else start();

  return {
    duration: D,
    chapters,
    still: STILL / D,
    model,
    scene,
    get playing() { return want; },
    get time() { return t; },
    get ended() { return ended; },
    play() {
      if (destroyed) return;
      endRoll();
      // a stage nobody has started yet rests on its closing still: play starts the story from the top
      if (ended || fresh || t >= D - 0.02) { t = 0; ended = false; }
      fresh = false;
      want = true;
      render();
      emit();
      sync();
    },
    pause() { if (destroyed) return; endRoll(); fresh = false; want = false; emit(); sync(); },
    toggle() { want ? this.pause() : this.play(); },
    seek(t01) {
      if (destroyed) return;
      endRoll();
      fresh = false;
      ended = false;
      t = Math.min(D, Math.max(0, t01 * D));
      last = 0;
      render();
      emit();
    },
    onUpdate(cb) { subs.add(cb); cb(state); return () => subs.delete(cb); },
    resize,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      clearTimeout(fontTimer);
      clearTimeout(rollTimer);
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      if (ro) ro.disconnect();
      if (io) io.disconnect();
      if (mo) mo.disconnect();
      if (mq) mq.removeEventListener ? mq.removeEventListener("change", onTheme) : mq.removeListener(onTheme);
      document.removeEventListener("visibilitychange", onVis);
      window.removeEventListener("resize", onWinResize);
      subs.clear();
      container.style.aspectRatio = "";
      if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
    },
  };
}
