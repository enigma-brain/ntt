// Built from src/hero.jsx. Edited in place on 2026-11-23 (description of the closing frame) and on 2026-12-03
// (the play and pause button sits in a row right above the timeline; the note at the right of it is gone,
// and so are the chapter names under the timeline, which still announces the current chapter to screen readers).
import { React as __R } from "./ntt-react.js";
const __h = (...a) => __R.createElement(...a);
import { React, useReducedMotion } from "./ntt-react.js";
import { createHeroAnimation, HERO_CHAPTERS, heroStats } from "./ntt-hero-engine.js";
const { useState, useEffect, useRef, useCallback } = React;
const LABEL = "Animation: spikes from many neurons become a short grid of tokens, and the tokens become spikes again.";
const IconPlay = () => /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { d: "M5 3.4v9.2a.5.5 0 0 0 .76.43l7.4-4.6a.5.5 0 0 0 0-.86l-7.4-4.6A.5.5 0 0 0 5 3.4Z", fill: "currentColor" }));
const IconPause = () => /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" }, /* @__PURE__ */ __h("rect", { x: "4", y: "3", width: "2.6", height: "10", rx: "0.8", fill: "currentColor" }), /* @__PURE__ */ __h("rect", { x: "9.4", y: "3", width: "2.6", height: "10", rx: "0.8", fill: "currentColor" }));
const IconReplay = () => /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { d: "M3.2 8a4.8 4.8 0 1 0 1.5-3.5" }), /* @__PURE__ */ __h("path", { d: "M3 2.6v2.6h2.6" }));
/* play and pause: one labeled button in the row right above the timeline
   (the same button as in ntt-story.js; the .anim-play styles are in ntt-story.css) */
function PlayButton({ playing, onClick }) {
  return /* @__PURE__ */ __h("button", { type: "button", className: "anim-play" + (playing ? " is-playing" : ""), onClick, "aria-label": playing ? "Pause the animation" : "Play the animation" }, /* @__PURE__ */ __h("span", { className: "anim-play-icon", "aria-hidden": "true" }, playing ? /* @__PURE__ */ __h(IconPause, null) : /* @__PURE__ */ __h(IconPlay, null)), /* @__PURE__ */ __h("span", { className: "anim-play-text", "aria-hidden": "true" }, playing ? "Pause" : "Play"));
}
/* autoplay: play when first in view. Home does not autoplay this figure: it rests on its last complete frame
   until somebody presses play. */
function HeroAnimation({ autoplay = false }) {
  const reduced = useReducedMotion();
  const stageRef = useRef(null);
  const scrubRef = useRef(null);
  const engineRef = useRef(null);
  const seen = useRef({ playing: null, chapter: null });
  const held = useRef(null);
  const started = useRef(false);
  const [playing, setPlaying] = useState(false);
  const [chapter, setChapter] = useState(HERO_CHAPTERS.length - 1);
  const stats = heroStats();
  useEffect(() => {
    const engine = createHeroAnimation(stageRef.current, { autoplay: autoplay && !reduced });
    engineRef.current = engine;
    started.current = autoplay && !reduced;
    const off = engine.onUpdate((s) => {
      const el = scrubRef.current;
      if (el) {
        const v = Math.round(s.t01 * 1e3);
        if (el.valueAsNumber !== v) el.value = String(v);
        el.style.setProperty("--fill", (s.t01 * 100).toFixed(2) + "%");
      }
      if (seen.current.playing !== s.playing) {
        seen.current.playing = s.playing;
        setPlaying(s.playing);
      }
      if (seen.current.chapter !== s.chapter) {
        seen.current.chapter = s.chapter;
        setChapter(s.chapter);
      }
    });
    return () => {
      off();
      engine.destroy();
      engineRef.current = null;
      seen.current = { playing: null, chapter: null };
    };
  }, [reduced, autoplay]);
  const toggle = useCallback(() => {
    const e = engineRef.current;
    if (!e) return;
    if (e.playing) e.pause();
    else {
      /* the animation holds on its last complete frame: play from there starts over */
      if (!started.current || e.time / e.duration >= e.still - 1e-3) {
        started.current = true;
        e.seek(0);
      }
      e.play();
    }
  }, []);
  const replay = useCallback(() => {
    const e = engineRef.current;
    if (!e) return;
    started.current = true;
    e.seek(0);
    e.play();
  }, []);
  const onScrub = useCallback((ev) => {
    const e = engineRef.current;
    if (!e) return;
    started.current = true;
    e.seek(Number(ev.currentTarget.value) / 1e3);
  }, []);
  const onHold = useCallback(() => {
    const e = engineRef.current;
    if (!e || held.current !== null) return;
    held.current = e.playing;
    e.pause();
  }, []);
  const onRelease = useCallback(() => {
    const e = engineRef.current;
    const was = held.current;
    held.current = null;
    if (e && was) e.play();
  }, []);
  const onStageKey = useCallback(
    (ev) => {
      const e = engineRef.current;
      if (!e || ev.altKey || ev.ctrlKey || ev.metaKey) return;
      if (ev.key === " " || ev.key === "Spacebar" || ev.key === "k") {
        ev.preventDefault();
        toggle();
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        started.current = true;
        e.seek(Math.min(0.999, e.time / e.duration + 0.02));
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        started.current = true;
        e.seek(Math.max(0, e.time / e.duration - 0.02));
      } else if (ev.key === "Home") {
        ev.preventDefault();
        replay();
      }
    },
    [toggle, replay]
  );
  return /* @__PURE__ */ __h("div", { className: "hero-anim" }, /* @__PURE__ */ __h(
    "div",
    {
      className: "hero-stage",
      ref: stageRef,
      role: "img",
      tabIndex: 0,
      "aria-label": LABEL,
      "aria-describedby": "hero-anim-desc",
      "aria-keyshortcuts": "Space",
      onClick: toggle,
      onKeyDown: onStageKey
    }
  ), /* @__PURE__ */ __h("p", { className: "sr-only", id: "hero-anim-desc" }, "A schematic built from synthetic spikes. A raster shows the spikes of ", stats.neurons, " neurons over", " ", (stats.durationMs / 1e3).toFixed(1), " seconds in 1 millisecond bins. Time is cut into ", stats.windowMs, " millisecond windows. An encoder, drawn as a trapezoid that narrows, turns the spikes of each window into one token, so ", fmtInt(stats.bins), " bins become a grid of", " ", stats.tokens, " tokens. A decoder, drawn as a trapezoid that widens, turns the tokens back into spikes. The original raster is then laid over the reconstruction and compared spike by spike. NTT evaluates both the reconstruction and the tokens. Press Space on the animation to play or pause it."), /* @__PURE__ */ __h("div", { className: "hero-controls" }, /* @__PURE__ */ __h("div", { className: "anim-transport" }, /* @__PURE__ */ __h(PlayButton, { playing, onClick: toggle }), /* @__PURE__ */ __h("button", { type: "button", className: "icon-btn hero-btn", onClick: replay, "aria-label": "Replay from the start" }, /* @__PURE__ */ __h(IconReplay, null))), /* @__PURE__ */ __h(
    "input",
    {
      ref: scrubRef,
      className: "hero-scrub",
      type: "range",
      min: "0",
      max: "1000",
      step: "1",
      defaultValue: "0",
      "aria-label": "Position in the animation",
      "aria-valuetext": HERO_CHAPTERS[chapter].label,
      onInput: onScrub,
      onChange: onScrub,
      onPointerDown: onHold,
      onPointerUp: onRelease,
      onPointerCancel: onRelease
    }
  )));
}
function fmtInt(n) {
  return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
export {
  HeroAnimation as default
};
