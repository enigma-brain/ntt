// Built from src/story.jsx; there is no src/ next to this build, so edit this file directly.
// Edited in place on 2026-12-03: the play and pause button sits in a row right above the timeline
// (it used to lie over the middle of the stage), and the note at the right of the timeline is gone.
// The chapter names under the timeline are gone as well; the timeline still announces the current chapter
// to screen readers (aria-valuetext).
import { React as __R } from "./ntt-react.js";
const __h = (...a) => __R.createElement(...a);
import { React, useReducedMotion, loadJson, FAMILY_LABELS } from "./ntt-react.js";
import { createStage } from "./ntt-story-engine.js";
const { useState, useEffect, useRef, useCallback } = React;
const SCENES = {
  fig1b: () => import("./ntt-story-fig1b.js"),
  fig2: () => import("./ntt-story-fig2.js"),
  fig3: () => import("./ntt-story-fig3.js"),
  fig4: () => import("./ntt-story-fig4.js"),
  fig5: () => import("./ntt-story-fig5.js"),
  outro: () => import("./ntt-story-outro.js")
};
const hasScene = (id) => Object.prototype.hasOwnProperty.call(SCENES, id);
const IconPlay = () => /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { d: "M5 3.4v9.2a.5.5 0 0 0 .76.43l7.4-4.6a.5.5 0 0 0 0-.86l-7.4-4.6A.5.5 0 0 0 5 3.4Z", fill: "currentColor" }));
const IconPause = () => /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" }, /* @__PURE__ */ __h("rect", { x: "4", y: "3", width: "2.6", height: "10", rx: "0.8", fill: "currentColor" }), /* @__PURE__ */ __h("rect", { x: "9.4", y: "3", width: "2.6", height: "10", rx: "0.8", fill: "currentColor" }));
const IconReplay = () => /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", fill: "none", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round", strokeLinejoin: "round", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { d: "M3.2 8a4.8 4.8 0 1 0 1.5-3.5" }), /* @__PURE__ */ __h("path", { d: "M3 2.6v2.6h2.6" }));
/* play and pause: one labeled button in the row right above the timeline
   (ntt-hero.js has the same button; the .anim-play styles are in ntt-story.css) */
function PlayButton({ playing, onClick, disabled }) {
  return /* @__PURE__ */ __h("button", { type: "button", className: "anim-play" + (playing ? " is-playing" : ""), onClick, disabled, "aria-label": playing ? "Pause the animation" : "Play the animation" }, /* @__PURE__ */ __h("span", { className: "anim-play-icon", "aria-hidden": "true" }, playing ? /* @__PURE__ */ __h(IconPause, null) : /* @__PURE__ */ __h(IconPlay, null)), /* @__PURE__ */ __h("span", { className: "anim-play-text", "aria-hidden": "true" }, playing ? "Pause" : "Play"));
}
function useScene(id) {
  const [state, setState] = useState({ id, scene: null, data: null, failed: !hasScene(id) });
  useEffect(() => {
    let alive = true;
    if (!hasScene(id)) {
      setState({ id, scene: null, data: null, failed: true });
      return void 0;
    }
    setState({ id, scene: null, data: null, failed: false });
    SCENES[id]().then(async (mod) => {
      const scene = mod.default;
      const files = {};
      await Promise.all(
        (scene.files || []).map(
          (f) => loadJson(f).then(
            (json) => {
              files[f] = json;
            },
            () => {
              files[f] = null;
            }
            // scenes carry a commented fallback for every file they read
          )
        )
      );
      if (alive) setState({ id, scene, data: { files, familyLabels: FAMILY_LABELS }, failed: false });
    }).catch((err) => {
      console.error(`Story scene "${id}" could not be loaded`, err);
      if (alive) setState({ id, scene: null, data: null, failed: true });
    });
    return () => {
      alive = false;
    };
  }, [id]);
  return state;
}
/* autoplay: start when first in view (Home autoplays only its overview figure). Otherwise the stage rests on
   its closing still until somebody presses play. */
function StoryStage({ scene: id, fallback = null, autoplay = false }) {
  const reduced = useReducedMotion();
  const loaded = useScene(id);
  const stageRef = useRef(null);
  const scrubRef = useRef(null);
  const engineRef = useRef(null);
  const seen = useRef({ playing: null, chapter: null });
  const held = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [chapter, setChapter] = useState(0);
  const [info, setInfo] = useState(null);
  const [broken, setBroken] = useState(false);
  const scene = loaded.id === id ? loaded.scene : null;
  useEffect(() => {
    if (!scene || !stageRef.current) return void 0;
    let engine;
    try {
      engine = createStage(stageRef.current, scene, { autoplay: autoplay && !reduced, data: loaded.data, onError: () => setBroken(true) });
    } catch (err) {
      console.error(`Story scene "${id}" failed to start`, err);
      setBroken(true);
      return void 0;
    }
    engineRef.current = engine;
    setInfo({ chapters: engine.chapters, description: scene.describe ? scene.describe(engine.model) : "" });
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
  }, [scene, reduced, autoplay]);
  const toggle = useCallback(() => {
    const e = engineRef.current;
    if (e) e.toggle();
  }, []);
  const replay = useCallback(() => {
    const e = engineRef.current;
    if (!e) return;
    e.seek(0);
    e.play();
  }, []);
  const onScrub = useCallback((ev) => {
    const e = engineRef.current;
    if (e) e.seek(Number(ev.currentTarget.value) / 1e3);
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
        e.seek(Math.min(1, e.time / e.duration + 0.02));
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        e.seek(Math.max(0, e.time / e.duration - 0.02));
      } else if (ev.key === "Home") {
        ev.preventDefault();
        replay();
      }
    },
    [toggle, replay]
  );
  if (loaded.failed || broken) return fallback;
  const chapters = info ? info.chapters : [];
  const descId = `story-${id}-desc`;
  // the scene's own note ("Schematic", …) is read out with the description; it is no longer drawn
  const note = scene && scene.caption ? `${scene.caption}. ` : "";
  return /* @__PURE__ */ __h("div", { className: "story-anim", "data-scene": id }, /* @__PURE__ */ __h(
    "div",
    {
      className: "story-stage",
      ref: stageRef,
      role: "img",
      tabIndex: 0,
      "aria-label": scene ? scene.label : "Animation",
      "aria-describedby": descId,
      "aria-keyshortcuts": "Space",
      "aria-busy": scene ? void 0 : "true",
      onClick: toggle,
      onKeyDown: onStageKey
    }
  ), /* @__PURE__ */ __h("p", { className: "sr-only", id: descId }, info ? `${note}${info.description} Press Space on the animation to play or pause it.` : ""), /* @__PURE__ */ __h("div", { className: "story-controls" }, /* @__PURE__ */ __h("div", { className: "anim-transport" }, /* @__PURE__ */ __h(PlayButton, { playing, onClick: toggle, disabled: !info }), /* @__PURE__ */ __h("button", { type: "button", className: "icon-btn story-btn", onClick: replay, disabled: !info, "aria-label": "Replay from the start" }, /* @__PURE__ */ __h(IconReplay, null))), /* @__PURE__ */ __h(
    "input",
    {
      ref: scrubRef,
      className: "story-scrub",
      type: "range",
      min: "0",
      max: "1000",
      step: "1",
      defaultValue: "1000",
      disabled: !info,
      "aria-label": "Position in the animation",
      "aria-valuetext": chapters[chapter] ? chapters[chapter].label : void 0,
      onInput: onScrub,
      onChange: onScrub,
      onPointerDown: onHold,
      onPointerUp: onRelease,
      onPointerCancel: onRelease
    }
  )));
}
export {
  StoryStage as default,
  hasScene
};
