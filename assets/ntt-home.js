// Home page. Built from src/home.jsx; edited in place on 2026-11-23 (compact title block with the mark,
// the byline moved in from the removed Authors page, shorter copy) and on 2026-12-01 (the overview figure first and
// the only one that autoplays, the figure chapters as a section, headings for the two stages of Figure 1)
// and for the editorial pass (shorter, direct copy).
// Second editorial pass on 2026-12-03: plain statements instead of "We ..." sentences.
// Also on 2026-12-03: the figures have no section heading ("Key results") and no "Figure N" line above their
// names; a figure name is an h2 like "Pipeline", and the two parts of Figure 1 are h3.
// Edited on 2026-12-03: no links under the figures and no button beside the lede; the page ends with
// one large link per page of the site.
// Also on 2026-12-03: the new NTT logo (ntt-logo.js) beside the title; the byline shows the names with their
// shared-authorship marks only, and a row of institution logos replaces the numbered affiliations; the venue
// logo sits at the left of the status line.
// There is no src/ next to this build: edit this file directly.
import { React as __R } from "./ntt-react.js";
const __h = (...a) => __R.createElement(...a);
import { React, href, useData, Num } from "./ntt-react.js";
import { VIEWBOX as LOGO_VIEWBOX, FAINT as LOGO_FAINT, SPIKES as LOGO_SPIKES, BOXES as LOGO_BOXES, TOKENS as LOGO_TOKENS } from "./ntt-logo.js";
const { useMemo, useState, useEffect, useRef } = React;
const Hero = React.lazy(() => import("./ntt-hero.js").catch(() => ({ default: ({ fallback }) => fallback })));
const StoryStage = React.lazy(() => import("./ntt-story.js").catch(() => ({ default: ({ fallback }) => fallback })));
class StageBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch(error) {
    console.error("Home stage failed to render", error);
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}
const FIG = (file) => `figures/tokenizer/${file}`;
const CHAPTERS = [
  {
    n: 1,
    id: "figure-1",
    title: "Spike tokenization",
    text: /* @__PURE__ */ __h(__R.Fragment, null, "An encoder compresses population spike trains into a shorter sequence of tokens; a decoder reconstructs spikes from those tokens."),
    stage: "hero",
    // one small heading per stage: the title animation, then the further stage
    heads: ["Encoding and decoding", "Seven evaluation axes"],
    more: ["fig1b"],
    // the seven evaluation axes (ntt-story-fig1b.js)
    // shown between the first stage and the further ones
    moreText: /* @__PURE__ */ __h(__R.Fragment, null, "Reconstruction fidelity does not guarantee downstream utility. NTT scores every tokenizer on", " ", /* @__PURE__ */ __h(Num, { id: "framework.n_axes", fallback: "seven" }), " axes separately."),
    file: "fig1.png",
    size: [2360, 714],
    alt: "Figure 1 of the paper: a tokenizer maps a spike raster to tokens and back, the desiderata for tokenizers, and a radar of the evaluation axes."
  },
  {
    n: 2,
    id: "figure-2",
    title: "Tokenizer design space",
    text: /* @__PURE__ */ __h(__R.Fragment, null, "Tokenizers vary along four design choices: input resolution (single spikes vs. binned counts), scope (single neuron vs. population), bottleneck (continuous vs. discrete), and window length. The benchmark covers ", /* @__PURE__ */ __h(Num, { id: "zoo.n_runs_viewer" }), " tokenizers across this space."),
    stage: "fig2",
    file: "fig2.png",
    size: [1500, 396],
    alt: "Figure 2 of the paper: the tokenizer design space, with latent type, neuron versus population, resolution and window length."
  },
  {
    n: 3,
    id: "figure-3",
    title: "Reconstruction holds across sessions and subjects, then drops on unseen datasets",
    text: /* @__PURE__ */ __h(__R.Fragment, null, "The top single-neuron tokenizer reproduces held-out spike timing over multi-second windows. More training data improves reconstruction and closes most of the unseen-dataset gap by the medium corpus size. Across all 47 tokenizers, reconstruction holds on held-out sessions and subjects, while retention on unseen datasets averages ", /* @__PURE__ */ __h(Num, { id: "generalization.mean_xsrc", digits: 2, fallback: "0.84" }), "."),
    stage: "fig3",
    file: "fig3.png",
    size: [2097, 1069],
    alt: "Figure 3 of the paper: a schematic of the reconstruction task, the autocorrelogram of an example neuron and its reconstruction, original and reconstructed rasters, reconstruction score against training corpus size, and reconstruction retention across the zoo on held-out sessions, subjects and datasets."
  },
  {
    n: 4,
    id: "figure-4",
    title: "Frozen tokens match spike-time behavior decoding",
    text: /* @__PURE__ */ __h(__R.Fragment, null, "On reaching sessions (Perich et al., 2018), a POYO-style decoder reaches", " ", /* @__PURE__ */ __h(Num, { id: "poyo.a.full.baseline", digits: 2, fallback: "0.85" }), " held-out cursor-velocity R² from raw spike times,", " ", /* @__PURE__ */ __h(Num, { id: "poyo.a.full.single_unit", digits: 2, fallback: "0.84" }), " from frozen single-unit tokens, and", " ", /* @__PURE__ */ __h(Num, { id: "poyo.a.full.pop_level", digits: 2, fallback: "0.83" }), " from frozen population tokens (single-session, full data)."),
    stage: "fig4",
    file: "fig4_poyo_evals.png",
    size: [2231, 767],
    alt: "Figure 4 of the paper: held-out decoding R² for native spike times, a frozen single-unit tokenizer and a frozen population tokenizer, from scratch and after calibration."
  },
  {
    n: 5,
    id: "figure-5",
    title: "Reconstruction is necessary but not sufficient",
    text: /* @__PURE__ */ __h(__R.Fragment, null, "Reconstruction quality does not predict behavioral decoding and relates only weakly to encoding (A, B, D omit the five 1 s tokenizers). The strongest single-neuron reconstructors rank poorly on latent structure, and top decoders span nearly the full encoding range."),
    stage: "fig5",
    file: "fig5.png",
    size: [2380, 539],
    alt: "Figure 5 of the paper: four scatter plots of tokenizers, colored by bottleneck type: reconstruction against decoding, reconstruction against encoding, reconstruction against latent structure, and decoding against encoding."
  }
];
// the overview figure: first after the title block, and the only animation that plays by itself
const OVERVIEW = {
  title: "Pipeline",
  text: /* @__PURE__ */ __h(__R.Fragment, null, "Public spike recordings standardized into one corpus, ", /* @__PURE__ */ __h(Num, { id: "zoo.n_runs_viewer", fallback: "47" }), " tokenizers evaluated on seven shared axes, and open checkpoints for downstream models.")
};
// the way on, at the end of the page: one large link per page of the site
const PAGES = [
  { label: "Datasets", to: href("datasets"), text: "Ten public spike-sorted datasets: seven for training, three held out." },
  { label: "Tokenizers", to: href("tokenizers"), text: "The tokenizer families and a bottleneck playground." },
  { label: "Evaluation", to: href("evaluation"), text: "The seven evaluation axes and metric definitions." },
  { label: "Results", to: href("results"), text: "Table 2 and per-axis breakdowns." },
  { label: "Explorer", to: href("explorer"), text: /* @__PURE__ */ __h(__R.Fragment, null, "Scatter plots, rankings, and radars for all ", /* @__PURE__ */ __h(Num, { id: "zoo.n_runs_viewer", fallback: "47" }), " tokenizers.") }
];

/* ---- byline: authors, their shared-authorship marks and the logo row from data/authors.json ---- */
const str = (v) => typeof v === "string" ? v.trim() : "";
const dim = (v) => typeof v === "number" && v > 0 ? v : null;
function readAuthors(data) {
  const d = data && typeof data === "object" ? data : {};
  const authors = (Array.isArray(d.authors) ? d.authors : []).map((a) => typeof a === "string" ? { name: a } : a).filter((a) => a && str(a.name)).map((a) => ({
    name: str(a.name),
    url: str(a.url),
    // footnote symbol, e.g. "*", "†", "‡"; explained in footnotes[]
    noteMark: str(a.mark)
  }));
  return {
    // publication status shown under the subtitle, e.g. "Oral, NeurIPS 2026 Evaluations & Datasets Track"
    status: str(d.status),
    // venue logo at the left of the status line (the status text names the venue, so the image has no alt text)
    statusLogo: d.status_logo && typeof d.status_logo === "object" && str(d.status_logo.file) ? { file: str(d.status_logo.file), width: dim(d.status_logo.width), height: dim(d.status_logo.height) } : null,
    // anonymous unless the file says otherwise AND lists somebody
    anonymous: d.anonymous !== false || authors.length === 0,
    authors,
    footnotes: (Array.isArray(d.footnotes) ? d.footnotes : []).map((f) => typeof f === "string" ? { mark: "", text: f.trim() } : f && typeof f === "object" ? { mark: str(f.mark), text: str(f.text) } : null).filter((f) => f && f.text),
    // logos under the names: image file, name (its alternative text), pixel size of the file, relative display height
    logos: (Array.isArray(d.logos) ? d.logos : []).filter((l) => l && str(l.file) && str(l.name)).map((l) => ({ name: str(l.name), file: str(l.file), width: dim(l.width), height: dim(l.height), scale: dim(l.scale) || 1 })),
    links: (Array.isArray(d.links) ? d.links : []).filter((l) => l && str(l.label) && str(l.url)).map((l) => ({ label: str(l.label), url: str(l.url), note: str(l.note), icon: str(l.icon) }))
  };
}
function useAuthors() {
  const { data, loading } = useData("authors.json");
  const model = useMemo(() => readAuthors(data), [data]);
  return { loading, model, anonymous: model.anonymous };
}
function HomeAuthors({ authors }) {
  if (authors.loading) return /* @__PURE__ */ __h("div", { className: "home-authors is-loading", "aria-hidden": "true" });
  if (authors.anonymous) return null;
  const m = authors.model;
  const ext = { target: "_blank", rel: "noopener noreferrer" };
  return /* @__PURE__ */ __h("div", { className: "home-authors" }, /* @__PURE__ */ __h("ol", { className: "home-au-names", "aria-label": "Authors" }, m.authors.map((a, i) => {
    const noteText = a.noteMark ? (m.footnotes.find((f) => f.mark === a.noteMark) || {}).text : "";
    return /* @__PURE__ */ __h("li", { key: `${a.name}-${i}` }, a.url ? /* @__PURE__ */ __h("a", { href: a.url, ...ext }, a.name) : a.name, a.noteMark ? /* @__PURE__ */ __h(React.Fragment, null, /* @__PURE__ */ __h("sup", { className: "home-au-mark", "aria-hidden": "true" }, a.noteMark), noteText ? /* @__PURE__ */ __h("span", { className: "sr-only" }, " (", noteText, ")") : null) : null, i < m.authors.length - 1 ? "," : null);
  })), m.footnotes.length ? /* @__PURE__ */ __h("ul", { className: "home-au-notes", "aria-label": "Author notes" }, m.footnotes.map((f) => /* @__PURE__ */ __h("li", { key: f.mark + f.text }, f.mark ? /* @__PURE__ */ __h("span", { className: "home-au-note-mark", "aria-hidden": "true" }, f.mark) : null, f.text))) : null, m.logos.length ? /* @__PURE__ */ __h("ul", { className: "home-au-logos", "aria-label": "Institutions" }, m.logos.map((l) => /* @__PURE__ */ __h("li", { key: l.file }, /* @__PURE__ */ __h("img", { src: l.file, alt: l.name, width: l.width || void 0, height: l.height || void 0, style: { "--s": l.scale }, decoding: "async" })))) : null);
}

/* ---- the NTT logo beside the title: a spike raster in which plain spikes spell N, spikes boxed into tokens the
   first T and solid tokens the second T (geometry in ntt-logo.js). Its letters arrive once, from left to right. ---- */
function HomeLogo() {
  const at = (x) => ({ "--d": Math.round((x - 50) / 424 * 100) / 100 }); // position across the logo, 0 to 1
  return /* @__PURE__ */ __h("svg", { className: "home-logo", viewBox: LOGO_VIEWBOX, role: "img", "aria-label": "NTT logo: a spike raster in which spikes and tokens spell NTT" }, /* @__PURE__ */ __h("g", { className: "home-logo-faint" }, LOGO_FAINT.map(([x, y], i) => /* @__PURE__ */ __h("rect", { key: i, x, y, width: "2.5", height: "38", rx: "0.6" }))), /* @__PURE__ */ __h("g", { className: "home-logo-ink" }, LOGO_SPIKES.map(([x, y], i) => /* @__PURE__ */ __h("rect", { key: i, className: "home-logo-spike", style: at(x), x, y, width: "2.6", height: "38", rx: "0.6" }))), LOGO_BOXES.map(([x, y, xs], i) => /* @__PURE__ */ __h("g", { key: `b${i}`, className: "home-logo-token", style: at(x) }, /* @__PURE__ */ __h("rect", { className: "home-logo-box", x, y, width: "19.5", height: "38", rx: "4" }), xs.map((sx) => /* @__PURE__ */ __h("rect", { key: sx, className: "home-logo-ink", x: sx, y: y + 3, width: "2.4", height: "32", rx: "0.6" })))), LOGO_TOKENS.map(([x, y, fill], i) => /* @__PURE__ */ __h("rect", { key: `t${i}`, className: "home-logo-token", style: at(x), x, y, width: "19.5", height: "38", rx: "4", fill })));
}

/* ---- link boxes under the publication status: paper, code, models (data/authors.json "links") ---- */
const LINK_ICONS = {
  // a sheet of paper with text lines
  paper: /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { d: "M4 1.75h5.5L12.5 4.75v9.5h-8.5z M9.25 1.75v3.25h3.25 M6 8h4.5 M6 10.5h4.5", fill: "none", stroke: "currentColor", strokeWidth: "1.3", strokeLinejoin: "round", strokeLinecap: "round" })),
  github: /* @__PURE__ */ __h("svg", { width: "16", height: "16", viewBox: "0 0 16 16", "aria-hidden": "true" }, /* @__PURE__ */ __h("path", { fill: "currentColor", d: "M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z" })),
  huggingface: /* @__PURE__ */ __h("span", { className: "quick-link-hf home-link-hf", "aria-hidden": "true" })
};
function HomeLinks({ links }) {
  if (!links.length) return null;
  return /* @__PURE__ */ __h("ul", { className: "home-links", "aria-label": "Paper, code and models" }, links.map((l) => /* @__PURE__ */ __h("li", { key: l.url }, /* @__PURE__ */ __h("a", { className: "home-link", href: l.url, target: "_blank", rel: "noopener noreferrer", title: l.note || void 0 }, LINK_ICONS[l.icon] || null, /* @__PURE__ */ __h("span", null, l.label)))));
}

function Arrow() {
  return /* @__PURE__ */ __h("span", { className: "home-arrow", "aria-hidden": "true" }, "→");
}
function findCaption(node, file) {
  if (!node || typeof node !== "object") return null;
  if (!Array.isArray(node) && node.file === file && typeof node.caption === "string") return node.caption;
  for (const v of Array.isArray(node) ? node : Object.values(node)) {
    const hit = findCaption(v, file);
    if (hit) return hit;
  }
  return null;
}
let figureIndex = null;
function useCaption(file) {
  const [caption, setCaption] = useState(null);
  useEffect(() => {
    let alive = true;
    if (!figureIndex) figureIndex = fetch("figures/index.json").then((r) => r.ok ? r.json() : null).catch(() => null);
    figureIndex.then((index) => {
      if (alive) setCaption(findCaption(index, `tokenizer/${file}`));
    });
    return () => {
      alive = false;
    };
  }, [file]);
  return caption;
}
function FigureDialog({ ch, onClose }) {
  const ref = useRef(null);
  const caption = useCaption(ch.file);
  useEffect(() => {
    const d = ref.current;
    if (d && !d.open && d.showModal) d.showModal();
  }, []);
  return /* @__PURE__ */ __h(
    "dialog",
    {
      ref,
      className: "home-figdialog",
      "aria-label": `Figure ${ch.n} of the paper`,
      onClose,
      onClick: (e) => {
        if (e.target === ref.current) ref.current.close();
      }
    },
    /* @__PURE__ */ __h("div", { className: "home-figdialog-body" }, /* @__PURE__ */ __h("div", { className: "home-figdialog-plate" }, /* @__PURE__ */ __h("img", { src: FIG(ch.file), alt: ch.alt, width: ch.size[0], height: ch.size[1] })), /* @__PURE__ */ __h("p", { className: "home-figdialog-cap" }, /* @__PURE__ */ __h("strong", null, "Figure ", ch.n, "."), " ", caption || ""), /* @__PURE__ */ __h("form", { method: "dialog", className: "home-figdialog-actions" }, /* @__PURE__ */ __h("button", { className: "btn btn-sm", autoFocus: true }, "Close")))
  );
}
function PaperPlate({ ch, onOpen }) {
  return /* @__PURE__ */ __h("figure", { className: "home-plate" }, /* @__PURE__ */ __h("a", { href: FIG(ch.file), onClick: onOpen, "aria-label": `Enlarge Figure ${ch.n} of the paper` }, /* @__PURE__ */ __h("img", { src: FIG(ch.file), alt: ch.alt, width: ch.size[0], height: ch.size[1], loading: "lazy", decoding: "async" })), /* @__PURE__ */ __h("figcaption", null, "Figure ", ch.n, " of the paper."));
}
function StageFallback({ wide }) {
  return /* @__PURE__ */ __h("div", { className: "home-stage-fallback" + (wide ? "" : " is-story"), "aria-hidden": "true" });
}
function Chapter({ ch }) {
  const [open, setOpen] = useState(false);
  const onFigure = (e) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button) return;
    e.preventDefault();
    setOpen(true);
  };
  const plate = /* @__PURE__ */ __h(PaperPlate, { ch, onOpen: onFigure });
  const heads = ch.heads || [];
  return /* @__PURE__ */ __h("article", { className: "home-chapter", "aria-labelledby": ch.id }, /* @__PURE__ */ __h("header", { className: "home-chapter-head" }, /* @__PURE__ */ __h("div", { className: "home-chapter-titles" }, /* @__PURE__ */ __h("h2", { id: ch.id }, ch.title)), heads[0] ? /* @__PURE__ */ __h("h3", { className: "home-chapter-sub" }, heads[0]) : null, /* @__PURE__ */ __h("p", { className: "home-chapter-text" }, ch.text)), /* @__PURE__ */ __h("div", { className: "home-chapter-stage" }, /* @__PURE__ */ __h(StageBoundary, { fallback: plate }, /* @__PURE__ */ __h(React.Suspense, { fallback: /* @__PURE__ */ __h(StageFallback, { wide: ch.stage === "hero" }) }, ch.stage === "hero" ? /* @__PURE__ */ __h(Hero, { fallback: plate }) : /* @__PURE__ */ __h(StoryStage, { scene: ch.stage, fallback: plate })))), ch.moreText ? /* @__PURE__ */ __h("div", { className: "home-chapter-head home-chapter-more" }, heads[1] ? /* @__PURE__ */ __h("h3", { className: "home-chapter-sub" }, heads[1]) : null, /* @__PURE__ */ __h("p", { className: "home-chapter-text" }, ch.moreText)) : null, (ch.more || []).map((id) => /* @__PURE__ */ __h("div", { className: "home-chapter-stage", key: id }, /* @__PURE__ */ __h(StageBoundary, { fallback: null }, /* @__PURE__ */ __h(React.Suspense, { fallback: null }, /* @__PURE__ */ __h(StoryStage, { scene: id, fallback: null }))))), open ? /* @__PURE__ */ __h(FigureDialog, { ch, onClose: () => setOpen(false) }) : null);
}
function Overview() {
  return /* @__PURE__ */ __h("section", { className: "home-overview", "aria-labelledby": "outro-title" }, /* @__PURE__ */ __h("header", { className: "home-chapter-head" }, /* @__PURE__ */ __h("div", { className: "home-chapter-titles" }, /* @__PURE__ */ __h("h2", { id: "outro-title" }, OVERVIEW.title)), /* @__PURE__ */ __h("p", { className: "home-chapter-text" }, OVERVIEW.text)), /* @__PURE__ */ __h("div", { className: "home-chapter-stage" }, /* @__PURE__ */ __h(StageBoundary, { fallback: null }, /* @__PURE__ */ __h(React.Suspense, { fallback: /* @__PURE__ */ __h("div", { className: "home-overview-fallback", "aria-hidden": "true" }) }, /* @__PURE__ */ __h(StoryStage, { scene: "outro", fallback: null, autoplay: true })))));
}
function HomePages() {
  return /* @__PURE__ */ __h("nav", { className: "home-pages", "aria-label": "Pages of this site" }, /* @__PURE__ */ __h("ul", null, PAGES.map((p) => /* @__PURE__ */ __h("li", { key: p.to }, /* @__PURE__ */ __h("a", { className: "home-page", href: p.to }, /* @__PURE__ */ __h("span", { className: "home-page-name" }, p.label, " ", /* @__PURE__ */ __h(Arrow, null)), /* @__PURE__ */ __h("span", { className: "home-page-text" }, p.text))))));
}
function HomePage() {
  const authors = useAuthors();
  const links = authors.anonymous ? [] : authors.model.links;
  return /* @__PURE__ */ __h("div", { className: "home" }, /* @__PURE__ */ __h("section", { className: "home-head", "aria-labelledby": "home-title" }, /* @__PURE__ */ __h("div", { className: "home-head-row" }, /* @__PURE__ */ __h(HomeLogo, null), /* @__PURE__ */ __h("div", { className: "home-head-titles" }, /* @__PURE__ */ __h("h1", { id: "home-title", className: "home-title" }, "Neurons to Tokens"), /* @__PURE__ */ __h("p", { className: "home-subtitle" }, "A framework for evaluating neural data tokenizers"), authors.model.status ? /* @__PURE__ */ __h("p", { className: "home-status" }, authors.model.statusLogo ? /* @__PURE__ */ __h("img", { className: "home-status-logo", src: authors.model.statusLogo.file, alt: "", width: authors.model.statusLogo.width || void 0, height: authors.model.statusLogo.height || void 0, decoding: "async" }) : null, /* @__PURE__ */ __h("span", null, authors.model.status)) : null, /* @__PURE__ */ __h(HomeLinks, { links }))), /* @__PURE__ */ __h(HomeAuthors, { authors }), /* @__PURE__ */ __h("div", { className: "home-intro" }, /* @__PURE__ */ __h("p", { className: "lede home-lede" }, "Benchmark and model zoo for neural spike tokenizers across", " ", /* @__PURE__ */ __h(Num, { id: "corpus.n_datasets", fallback: "ten" }), " public datasets."))), /* @__PURE__ */ __h(Overview, null), /* @__PURE__ */ __h("section", { className: "home-story", "aria-label": "Key results" }, CHAPTERS.map((ch) => /* @__PURE__ */ __h(Chapter, { key: ch.id, ch }))), /* @__PURE__ */ __h(HomePages, null));
}
export {
  HomePage as default
};
