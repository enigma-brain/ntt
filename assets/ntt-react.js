// Readable aliases for the app core that lives in the main chunk (index-Ci_kntPc.js).
// New modules import from here instead of using the minified export letters.
// IMPORTANT: modules that import this file must only ever be reached through a dynamic import()
// from the main chunk (React.lazy with a dynamic import), never statically imported by it.
export {
  r as React, //            the React namespace: const { useState, useEffect, useRef, useMemo } = React
  j as jsxRuntime, //       { jsx, jsxs, Fragment } (compiled pages use this)
  h as href, //             href("results", "decoding") -> "#results-decoding"; href("home") -> "#home"
  E as navigate, //         navigate("#results-decoding")
  b as useData, //          useData("datasets.json") -> { data, error, loading } (file under ./data/)
  nttLoadJson as loadJson, // loadJson("datasets.json") -> Promise<data> (same cache as useData)
  c as useSummary, //       useSummary() -> { data: summary.json, ... }
  N as Num, //              <Num id="corpus.n_datasets" digits={1} format="plain|si|percent" /> live number from summary.json
  C as ChartFrame, //       <ChartFrame title caption controls>…graphic…</ChartFrame> (.cf): short title, graphic, caption. Nothing else is drawn.
  R as Raster, //           <Raster spikes={{unitIds, times}} window={[t0,t1]} height={240} /> canvas spike raster
  W as DataTable, //        <DataTable table={{columns, rows}} caption digits maxRows />
  g as Callout, //          <Callout kind="note|tip|warn|synthetic|pending" title>…</Callout> plain indented text with a hairline at the left
  S as StatusBadge, //      renders nothing (kept so old imports keep loading); say "Simulated data." in the caption instead
  a8 as Popover, //         <Popover trigger={(props) => <button {...props}/>} label align="start|end">…</Popover>
  i as useTheme, //         "light" | "dark" (resolved, reactive)
  a as useReducedMotion, // boolean (reactive)
  u as usePalette, //       chart palette for the current theme: { tokenizerFamilies, bottleneck, datasets, tiers, reference, sequential, diverging, status }
  Z as getPalette, //       getPalette("light" | "dark")
  F as FAMILY_LABELS, //    { "conv-vae": "Conv-VAE", ... }
  m as FAMILY_IDS, //       ordered family slugs
  e as usePageTitle, //     usePageTitle("Authors")
  // Deprecated, kept only so old imports keep loading. Do not use in new code: no number tiles, no badges.
  nttPaperBadge as PaperBadge, // renders nothing
  nttRoutes as ROUTES,
  nttNavMain as NAV_MAIN,
  nttNavMore as NAV_MORE,
  nttParseHash as parseHash,
  nttSubnavModel as subnavModel, // subnavModel(section, datasetsJson, metricsJson) -> { label, href, items } | null (the sidebar's pages)
  nttThemeStore as themeStore,
} from "./index-Ci_kntPc.js";
