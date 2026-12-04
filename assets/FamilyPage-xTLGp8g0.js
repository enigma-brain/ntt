const __vite__mapDeps = (
  i,
  m = __vite__mapDeps,
  d = m.f ||
    (m.f = [
      "./PcaExplorer-CrixvMyJ.js",
      "./index-Ci_kntPc.js",
      "./index-CyAAZJgQ.css",
      "./EChart-BOop5Y2T.js",
      "./SensingMatrix-C-tWEOuR.js",
      "./Math-BUuwxK60.js",
      "./katex-Dg_knMyg.js",
      "./katex-DLVrwanO.css",
      "./PoissonDemo-BuCtXnAG.js",
      "./Term-DRTKHrHY.js",
    ]),
) => i.map((i) => d[i]);
/* The content of one tokenizer family, shown inside its disclosure on the Tokenizers page
   (#tokenizers-<slug> opens it): the design choices, the idea, the block diagram, the family's demo, its models.
   No h1 and no lede here: the disclosure row carries the name and the one-sentence description.
   Headings are h4, with ids that include the slug, because several families can be open at once.
   Local names spell out the minified exports of the main chunk. */
import {
  K as isFamily,
  j as e,
  y as familyHref,
  h as href,
  M as useIsMobile,
  r as React,
  C as ChartFrame,
  b as useData,
  _ as preload,
  u as usePalette,
  q as familyColor,
} from "./index-Ci_kntPc.js";
import { A as ArchDiagram } from "./ArchDiagram-BLH1vTCV.js";
import { F as FAMILIES, D as BOTTLENECKS } from "./families-Fu7P5Snj.js";
/* empty css                   */
const PcaExplorer = React.lazy(() =>
    preload(() => import("./PcaExplorer-CrixvMyJ.js"), __vite__mapDeps([0, 1, 2, 3]), import.meta.url).then(
      (m) => ({ default: m.PcaExplorer }),
    ),
  ),
  SensingMatrix = React.lazy(() =>
    preload(
      () => import("./SensingMatrix-C-tWEOuR.js"),
      __vite__mapDeps([4, 1, 2, 5, 6, 7]),
      import.meta.url,
    ).then((m) => ({ default: m.SensingMatrix })),
  ),
  PoissonDemo = React.lazy(() =>
    preload(
      () => import("./PoissonDemo-BuCtXnAG.js"),
      __vite__mapDeps([8, 1, 2, 5, 6, 7, 9]),
      import.meta.url,
    ).then((m) => ({ default: m.PoissonDemo })),
  ),
  /* the family's own interactive demo: heading and component */
  DEMOS = {
    pca: ["Spectrum and components", PcaExplorer],
    cs: ["Sensing matrix", SensingMatrix],
    poisson: ["Poisson resampling", PoissonDemo],
  };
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
/* "Models": the family's models on Hugging Face as a plain list of title and name. Families without a
   model get no section. */
function Models({ slug, data }) {
  if (!data) return null;
  /* file order, except that the Conv-MMD-VAE variants of the Conv-VAE family follow its Conv-VAE models */
  const late = (m) => (m.name.startsWith("conv-mmd-vae") ? 1 : 0);
  const models = (data.models ?? []).filter((m) => m.family_slug === slug).sort((a, b) => late(a) - late(b));
  if (!models.length) return null;
  const n = models.length;
  return e.jsxs("section", {
    "aria-labelledby": `fam-${slug}-models`,
    children: [
      e.jsx("h4", { id: `fam-${slug}-models`, className: "tk-h", children: "Models" }),
      e.jsxs("p", {
        children: [
          n === 1 ? "One Hugging Face checkpoint" : `${n} Hugging Face checkpoints`,
          ". Compare scores in the ",
          e.jsx("a", { href: href("explorer"), children: "Explorer" }),
          ".",
        ],
      }),
      e.jsx("ul", {
        className: "tk-models",
        children: models.map((m) =>
          e.jsxs(
            "li",
            {
              children: [
                e.jsxs("a", {
                  href: m.url,
                  target: "_blank",
                  rel: "noopener noreferrer",
                  children: [m.title, e.jsx(ExtMark, {})],
                }),
                e.jsx("code", { className: "mono", children: m.name }),
              ],
            },
            m.name,
          ),
        ),
      }),
    ],
  });
}
function TokenizerNotFound({ rest }) {
  return e.jsxs("article", {
    className: "prose",
    children: [
      e.jsx("h1", { children: "No tokenizer page at this address" }),
      e.jsxs("p", {
        children: [
          "The route ",
          e.jsxs("code", { children: ["#tokenizers-", rest] }),
          " does not match a family. The ",
          e.jsx("a", { href: href("tokenizers"), children: "Tokenizers" }),
          " page lists every family.",
        ],
      }),
      rest === "nuclr"
        ? e.jsxs("p", {
            children: [
              "NuCLR is not a tokenizer. The ",
              e.jsx("a", { href: familyHref("perceiver-ldns"), children: "LDNS-Perceiver" }),
              " tokenizer uses its frozen neuron embeddings.",
            ],
          })
        : null,
    ],
  });
}
/* Kept for the shell's old family route: the family content on its own, or the not-found note. */
function FamilyRoute({ rest }) {
  return isFamily(rest) ? e.jsx(FamilyDetail, { slug: rest }) : e.jsx(TokenizerNotFound, { rest });
}
/* ---- Design choices: where the family sits on the four choices of the paper's Figure 2 ----
   Scope, latent type and time per token come from tokenizers.json (entries with a run or a paper table).
   The input bin is not a field there yet, so it is kept here, read from the ntt configs and model cards. */
const INPUT_BIN_MS = {
  "conv-vae": 1, "conv-discrete": 1, "transformer-vq": 1, pca: 1, "compressed-sensing": 1,
  "poisson-baseline": 1, "wavelet-fsq": 1, ldns: 10, "perceiver-ldns": 10,
};
const fmtMs = (v) => (v >= 1000 ? `${v / 1000} s` : `${v} ms`);
const GLYPH = (() => {
  const S = (b) => `<svg class="ds-glyph" viewBox="0 0 48 32" width="48" height="32" aria-hidden="true">${b}</svg>`;
  const ticks = (xs, y0, y1, cls = "ink") => xs.map((x) => `<path class="${cls}" d="M${x} ${y0}V${y1}"/>`).join("");
  const sh = [0.85, 0.45, 1, 0.3, 0.55, 0.75, 0.35, 0.65];
  let cont = '<rect class="contbox" x="2" y="3" width="44" height="26" rx="4"/>';
  for (let i = 0; i < 2; i++)
    for (let j = 0; j < 4; j++)
      cont += `<rect class="cont" x="${6 + j * 10}" y="${7 + i * 10}" width="8" height="8" rx="1.5" fill-opacity="${sh[i * 4 + j]}"/>`;
  let disc = "";
  [[5, "7"], [27, "12"]].forEach(([x, s]) => {
    disc += `<rect class="tile3" x="${x + 4}" y="4" width="16" height="16" rx="2"/><rect class="tile2" x="${x + 2}" y="6" width="16" height="16" rx="2"/><rect class="tile" x="${x}" y="8" width="16" height="16" rx="2"/><text class="num" x="${x + 8}" y="19.5">${s}</text>`;
  });
  const rows = [[8, 20, 33], [12, 27, 39], [6, 22, 35], [15, 30, 41]];
  const raster = '<rect class="box" x="2" y="2" width="44" height="28" rx="4"/>' + rows.map((xs, k) => ticks(xs, 6 + k * 6, 10 + k * 6)).join("");
  return {
    continuous: S(cont),
    discrete: S(disc),
    single_neuron: S(raster + '<rect class="hl" x="4" y="4" width="40" height="8" rx="3"/>'),
    population: S(raster + '<rect class="hl" x="10" y="3" width="9" height="26" rx="3"/>'),
    spikes: S('<path class="ink" d="M3 24H45"/>' + ticks([8, 15, 17, 26, 29, 31, 41], 12, 24)),
    binned: S(ticks([4, 12, 20, 28, 36, 44], 8, 28, "dash") + '<path class="ink" d="M4 22H12V26H20V16H28V10H36V20H44"/><path class="ink" d="M3 28H45"/>'),
    /* the bracket grows with the logarithm of the time one token covers */
    window: (ms) => {
      const w = Math.round(Math.max(10, Math.min(44, 8 + 12 * Math.log10(Math.max(1, ms)))));
      const n = Math.max(1, Math.round(w / 6));
      return S(`<rect class="hl" x="2" y="9" width="${w}" height="14" rx="4"/>` + ticks(Array.from({ length: n }, (_, k) => (4 + ((k + 0.5) * (w - 4)) / n).toFixed(1)), 13, 19));
    },
  };
})();
function DesignSpace({ slug, pal }) {
  const tk = useData("tokenizers.json");
  const list = ((tk.data && tk.data.tokenizers) || []).filter(
    (t) => t.family_slug === slug && ((t.run_names || []).length || (t.in_paper_tables || []).length),
  );
  if (!list.length) return null;
  const uniq = (xs) => [...new Set(xs)];
  const scopes = uniq(list.map((t) => t.scope).filter(Boolean));
  const latents = uniq(list.flatMap((t) => (t.latent_type === "mixed" ? ["continuous", "discrete"] : [t.latent_type])).filter(Boolean));
  const tokens = uniq(list.map((t) => t.token_bin_ms).filter((v) => typeof v === "number")).sort((a, b) => a - b);
  const bin = INPUT_BIN_MS[slug];
  const glyph = (html) => e.jsx("span", { className: "ds-glyph-wrap", dangerouslySetInnerHTML: { __html: html } });
  const opt = (key, label, html, on) =>
    e.jsxs("span", { className: `ds-opt ${on ? "is-on" : ""}`, children: [glyph(html), label, on ? e.jsx("span", { className: "sr-only", children: " (this family)" }) : null] }, key);
  const row = (title, gloss, children) =>
    e.jsxs("div", {
      className: "ds-row",
      children: [
        e.jsxs("div", { className: "ds-axis", children: [e.jsx("b", { children: title }), gloss ? e.jsx("span", { children: gloss }) : null] }),
        e.jsx("div", { className: "ds-opts", children }),
      ],
    }, title);
  return e.jsxs("section", {
    "aria-labelledby": `fam-${slug}-design`,
    children: [
      e.jsx("h4", { id: `fam-${slug}-design`, className: "tk-h", children: "Design choices" }),
      e.jsxs("div", {
        className: "ds",
        style: { "--bn-cont": pal.bottleneck.continuous, "--bn-disc": pal.bottleneck.discrete },
        children: [
          bin != null
            ? row("Resolution", "", [
                opt("s", "Single spikes", GLYPH.spikes, bin <= 1),
                opt("b", "Binned spikes", GLYPH.binned, bin > 1),
                e.jsx("span", { className: "ds-detail", children: `${fmtMs(bin)} bins` }, "d"),
              ])
            : null,
          scopes.length
            ? row("Scope", "", [
                opt("n", "One neuron", GLYPH.single_neuron, scopes.includes("single_neuron")),
                opt("p", "Population", GLYPH.population, scopes.includes("population")),
              ])
            : null,
          latents.length
            ? row("Latent type", "", [
                opt("c", "Continuous", GLYPH.continuous, latents.includes("continuous")),
                opt("d", "Discrete", GLYPH.discrete, latents.includes("discrete")),
              ])
            : null,
          tokens.length
            ? row("Window length", "", tokens.map((v) => opt(v, fmtMs(v), GLYPH.window(v), !0)))
            : null,
        ],
      }),
    ],
  });
}
function FamilyDetail({ slug }) {
  const pal = usePalette();
  const fam = FAMILIES[slug],
    phone = useIsMobile(),
    hf = useData("models.json"),
    [bottleneck, setBottleneck] = React.useState("rfsq");
  const rawSpec = React.useMemo(
      () => fam?.arch({ layout: phone ? "tb" : "lr", bottleneck }),
      [fam, phone, bottleneck],
    ),
    spec = React.useMemo(() => {
      if (!rawSpec) return rawSpec;
      const tall = rawSpec.nodes.length > 7;
      return { ...rawSpec, layout: phone || tall ? "tb" : "lr" };
    }, [rawSpec, phone]);
  if (!fam || !spec) return e.jsx(TokenizerNotFound, { rest: slug });
  const option = fam.bottleneckOptions ? BOTTLENECKS.find((b) => b.id === bottleneck) : null,
    frozen = spec.nodes.some((n) => n.kind === "frozen"),
    demo = fam.extra ? DEMOS[fam.extra] : null,
    Demo = demo ? demo[1] : null,
    controls = fam.bottleneckOptions
      ? e.jsx("div", {
          className: "seg",
          role: "group",
          "aria-label": "Bottleneck",
          children: fam.bottleneckOptions.map((b) =>
            e.jsx(
              "button",
              {
                type: "button",
                className: "seg-btn",
                "aria-pressed": bottleneck === b.id,
                onClick: () => setBottleneck(b.id),
                children: b.label,
              },
              b.id,
            ),
          ),
        })
      : null;
  return e.jsxs("div", {
    className: "tk-family tk-detail",
    style: { "--fam": familyColor(slug, pal) },
    children: [
      e.jsx(DesignSpace, { slug, pal }),
      e.jsxs("section", {
        "aria-labelledby": `fam-${slug}-how`,
        children: [
          e.jsx("h4", { id: `fam-${slug}-how`, className: "tk-h", children: "How it works" }),
          e.jsx("p", { children: fam.idea.join(" ") }),
          e.jsx(ChartFrame, {
            controls,
            caption: e.jsxs(e.Fragment, {
              children: [
                option ? `${option.blurb} ` : "",
                frozen ? "Click any block for layer parameters. Hatched blocks are frozen." : "Click any block for layer parameters.",
              ],
            }),
            children: e.jsx(ArchDiagram, { spec, nodeWidth: phone ? 150 : 164 }),
          }),
        ],
      }),
      Demo
        ? e.jsxs("section", {
            "aria-labelledby": `fam-${slug}-demo`,
            children: [
              e.jsx("h4", { id: `fam-${slug}-demo`, className: "tk-h", children: demo[0] }),
              e.jsx(React.Suspense, { fallback: e.jsx(Skeleton, {}), children: e.jsx(Demo, {}) }),
            ],
          })
        : null,
      e.jsx(Models, { slug, data: hf.data }),
    ],
  });
}
export { TokenizerNotFound, FamilyDetail, FamilyRoute as default };
