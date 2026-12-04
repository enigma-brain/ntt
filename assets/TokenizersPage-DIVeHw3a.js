/* Tokenizers (#tokenizers), one page: the families, the checkpoints, the bottleneck playground.
   Every family and the playground are disclosures that open in place; "#tokenizers-<family>" and
   "#tokenizers-bottlenecks" open the disclosure with id "sec-<part>" (the shell scrolls to it).
   Local names spell out the minified exports of the main chunk (see ntt-react.js for the shared ones). */
import {
  b as useData, //            useData("models.json")
  u as usePalette,
  r as React,
  o as familyLabel,
  j as e,
  q as familyColor, //        (slug, palette) -> hex
  J as FAMILY_PAGES, //       ordered slugs of the families shown here
  P as PLAYGROUND, //         "bottlenecks"
  _ as preload, //            lazy import that also loads the stylesheets the module needs
} from "./index-Ci_kntPc.js";
import { T as Term } from "./Term-DRTKHrHY.js";
import { F as FAMILIES } from "./families-Fu7P5Snj.js";
import { Disclosure, useDisclosures } from "./ntt-disclosure.js";
/* empty css                   */
/* The content of a family and of the playground is loaded when its disclosure first opens. */
const FamilyDetail = React.lazy(() =>
    preload(() => import("./FamilyPage-xTLGp8g0.js"), ["./katex-DLVrwanO.css"], import.meta.url).then((m) => ({
      default: m.FamilyDetail,
    })),
  ),
  Playground = React.lazy(() =>
    preload(() => import("./PlaygroundPage-CR4Aot6c.js"), ["./katex-DLVrwanO.css"], import.meta.url).then((m) => ({
      default: m.Playground,
    })),
  );
function Skeleton({ h = 320 }) {
  return e.jsx("div", { className: "chart-skeleton", style: { height: h }, "aria-busy": "true" });
}
/* External-link mark (same drawing as on the Resources page). */
function ExtMark() {
  return e.jsx("svg", {
    className: "tk-ext",
    width: 9,
    height: 9,
    viewBox: "0 0 9 9",
    "aria-hidden": "true",
    children: e.jsx("path", { d: "M2.5 1.5h5v5M7.5 1.5 1.5 7.5", fill: "none", stroke: "currentColor", strokeWidth: 1.2 }),
  });
}
/* Copy button. The clipboard write happens inside the click; without a clipboard the text is selected instead. */
function CopyButton({ text, label, targetRef }) {
  const [state, setState] = React.useState("idle");
  React.useEffect(() => {
    if (state === "idle") return;
    const id = window.setTimeout(() => setState("idle"), state === "select" ? 4000 : 1600);
    return () => window.clearTimeout(id);
  }, [state]);
  const select = () => {
    try {
      const el = targetRef?.current,
        sel = window.getSelection?.();
      if (el && sel) {
        const range = document.createRange();
        range.selectNodeContents(el);
        sel.removeAllRanges();
        sel.addRange(range);
      }
    } catch {}
    setState("select");
  };
  return e.jsx("button", {
    type: "button",
    className: "btn btn-ghost btn-sm tk-copy",
    title: label,
    "aria-label": state === "idle" ? label : void 0,
    onClick: () => {
      const nav = typeof navigator < "u" ? navigator : null;
      nav?.clipboard?.writeText ? nav.clipboard.writeText(text).then(() => setState("copied"), select) : select();
    },
    children: state === "copied" ? "Copied" : state === "select" ? "Selected. Press Ctrl+C" : "Copy",
  });
}
/* The families: one disclosure per family. The row shows the family's color, its name and one sentence;
   opened, it shows the family's design choices, block diagram, demo and models. */
function FamilyList({ open, toggle }) {
  const pal = usePalette();
  return e.jsx("div", {
    className: "tk-discs",
    children: FAMILY_PAGES.map((slug) =>
      e.jsx(
        Disclosure,
        {
          id: `sec-${slug}`,
          title: familyLabel(slug),
          hint: FAMILIES[slug]?.lede,
          swatch: familyColor(slug, pal),
          open: open.has(slug),
          onToggle: () => toggle(slug),
          children: e.jsx(React.Suspense, {
            fallback: e.jsx(Skeleton, { h: 360 }),
            children: e.jsx(FamilyDetail, { slug }),
          }),
        },
        slug,
      ),
    ),
  });
}
/* "Checkpoints": repository, licence and the load snippet, all from models.json. */
function DownloadModels() {
  const { data } = useData("models.json"),
    ref = React.useRef(null);
  if (!data) return null;
  const snippet = (data.load_snippet ?? "").replace("{name}", "<name>");
  return e.jsxs("section", {
    "aria-labelledby": "h-models",
    children: [
      e.jsx("h2", { id: "h-models", children: "Checkpoints" }),
      e.jsxs("p", {
        children: [
          "All ",
          data.n_models,
          " checkpoints are hosted on Hugging Face (",
          e.jsxs("a", {
            href: data.repo,
            target: "_blank",
            rel: "noopener noreferrer",
            children: ["the-enigma-project/ntt-tokenizers", e.jsx(ExtMark, {})],
          }),
          ", ",
          data.license,
          " license) and load via the ",
          e.jsxs("a", {
            href: data.code,
            target: "_blank",
            rel: "noopener noreferrer",
            children: ["ntt package", e.jsx(ExtMark, {})],
          }),
          ".",
        ],
      }),
      snippet
        ? e.jsxs("div", {
            className: "tk-code",
            children: [
              e.jsx("pre", { className: "mono", children: e.jsx("code", { ref, children: snippet }) }),
              e.jsx(CopyButton, { text: snippet, label: "Copy the load snippet", targetRef: ref }),
            ],
          })
        : null,
    ],
  });
}
function TokenizersPage({ rest }) {
  const [open, toggle] = useDisclosures(rest);
  return e.jsxs("div", {
    className: "tk",
    children: [
      e.jsxs("header", {
        children: [
          e.jsx("h1", { children: "Tokenizers" }),
          e.jsxs("p", {
            className: "lede",
            children: [
              "Learned convolutional, transformer, and population tokenizers alongside training-free baselines. ",
              e.jsx(Term, { id: "single-neuron-tokenizer", children: "Single-neuron tokenizers" }),
              " encode each unit independently; ",
              e.jsx(Term, { id: "population-tokenizer", children: "population tokenizers" }),
              " encode all recorded units jointly.",
            ],
          }),
        ],
      }),
      e.jsxs("section", {
        "aria-labelledby": "h-families",
        children: [
          e.jsx("h2", { id: "h-families", children: "Families" }),
          e.jsx(FamilyList, { open, toggle }),
        ],
      }),
      e.jsx(DownloadModels, {}),
      e.jsxs("section", {
        "aria-labelledby": "h-playground",
        children: [
          e.jsx("h2", { id: "h-playground", children: "Bottleneck playground" }),
          e.jsx("div", {
            className: "tk-discs",
            children: e.jsx(Disclosure, {
              id: `sec-${PLAYGROUND}`,
              title: "Interactive playground",
              hint: "Quantize a toy latent, compare the five bottlenecks, and convert bits to a compression ratio.",
              open: open.has(PLAYGROUND),
              onToggle: () => toggle(PLAYGROUND),
              children: e.jsx(React.Suspense, {
                fallback: e.jsx(Skeleton, { h: 480 }),
                children: e.jsx(Playground, {}),
              }),
            }),
          }),
        ],
      }),
    ],
  });
}
export { TokenizersPage as default };
