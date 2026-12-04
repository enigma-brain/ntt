import { e as I, j as s, g as f, h as d } from "./index-Ci_kntPc.js";
import { T as x } from "./Term-DRTKHrHY.js";
import { u as $, i as E, a as C, R as H, T as B, f as A, m as M, n as N } from "./DatasetsPage-BydPM_-W.js";
import "./EChart-BOop5Y2T.js";
/* a link that leaves the site */
function j({ href: t, children: i }) {
  return s.jsxs("a", {
    href: t,
    target: "_blank",
    rel: "noopener noreferrer",
    children: [i, s.jsx("span", { className: "sr-only", children: " (opens in a new tab)" })],
  });
}
/* one row of the fact list */
function n({ k: t, children: i }) {
  return s.jsxs("div", {
    className: "dc-fact",
    children: [s.jsx("dt", { children: t }), s.jsx("dd", { children: i })],
  });
}
/* held-out role in one line: held-out source, or training with the shares withheld per tier */
function role(t) {
  if (E(t))
    return s.jsxs(s.Fragment, {
      children: [
        "Held-out source (",
        s.jsx(x, { id: "xsrc", children: "xSrc" }),
        "); excluded from training.",
      ],
    });
  const i = B.filter((l) => (t.tier_fractions[l] ?? 0) > 0).map((l) => `${A(t.tier_fractions[l], 0)} as ${l}`);
  return i.length
    ? `Training. Recording time held out: ${i.length < 2 ? i.join("") : `${i.slice(0, -1).join(", ")} and ${i[i.length - 1]}`}.`
    : "Training.";
}
function X({ datasets: t }) {
  return s.jsxs("article", {
    children: [
      s.jsx("h1", { children: "Dataset not found" }),
      s.jsx("p", { children: "The benchmark uses these datasets:" }),
      s.jsx("ul", {
        children: t.map((i) =>
          s.jsx("li", { children: s.jsx("a", { href: d("datasets", i.id), children: i.display_name }) }, i.id),
        ),
      }),
    ],
  });
}
function Q({ rest: t }) {
  const { datasets: i, loading: l, error: y } = $(),
    e = i.find((a) => a.id === t.toLowerCase());
  if ((I((e == null ? void 0 : e.display_name) ?? null), l))
    return s.jsxs("div", {
      "aria-busy": "true",
      children: [
        s.jsx("div", { className: "chart-skeleton", style: { height: 28, width: "40%", marginBottom: 16 } }),
        s.jsx("div", { className: "chart-skeleton", style: { height: 14, width: "90%" } }),
      ],
    });
  if (y)
    return s.jsxs("article", {
      children: [
        s.jsx("h1", { children: "Dataset" }),
        s.jsx(f, {
          kind: "pending",
          title: "The dataset list failed to load",
          children: s.jsx("p", { children: "Reload the page to try again." }),
        }),
      ],
    });
  if (!e) return s.jsx(X, { datasets: i });
  return s.jsxs("article", {
    className: "dc-page",
    children: [
      s.jsxs("header", {
        children: [
          s.jsx("h1", { children: e.display_name }),
          s.jsx("p", { className: "lede", children: C(e) }),
        ],
      }),
      s.jsxs("dl", {
        className: "dc-facts",
        children: [
          s.jsx(n, { k: "Sessions", children: N(e.sessions) }),
          s.jsx(n, { k: "Units", children: N(e.units) }),
          s.jsx(n, { k: "Spikes", children: M(e.spikes) }),
          s.jsx(n, { k: "Held-out role", children: role(e) }),
          s.jsx(n, {
            k: "License",
            children: e.license_url ? s.jsx(j, { href: e.license_url, children: e.license }) : e.license,
          }),
          s.jsxs(n, {
            k: "Source",
            children: [
              s.jsx(j, {
                href: e.source_url,
                children: (e.source_repo ?? "data repository").replace(/\s*\(.*?\)/g, ""),
              }),
              e.doi
                ? s.jsxs(s.Fragment, {
                    children: [" · ", s.jsx(j, { href: `https://doi.org/${e.doi}`, children: `doi:${e.doi}` })],
                  })
                : null,
            ],
          }),
        ],
      }),
      s.jsx(H, { datasets: i, fixedId: e.id }),
    ],
  });
}
export { Q as default };
