import { j as r, a8 as x, b as p } from "./index-Ci_kntPc.js";
function j() {
  const { data: e, loading: l, error: o } = p("glossary.json");
  return { terms: Array.isArray(e) ? e : ((e == null ? void 0 : e.terms) ?? []), loading: l, error: o };
}
function u({ id: e, children: l, className: o }) {
  var n;
  const { terms: t } = j(),
    s = t.find((a) => a.id === e),
    c = l ?? (s == null ? void 0 : s.term) ?? e;
  return r.jsx(x, {
    hover: !0,
    label: `Definition of ${(s == null ? void 0 : s.term) ?? e}`,
    className: `term-wrap ${o ?? ""}`,
    trigger: (a) =>
      r.jsx("button", { type: "button", className: "term", ...a, "data-term-id": e, children: c }),
    children: r.jsxs("div", {
      className: "term-pop",
      children: [
        r.jsx("div", {
          className: "term-pop-head",
          children: r.jsx("strong", { className: "term-pop-title", children: (s == null ? void 0 : s.term) ?? e }),
        }),
        r.jsx("p", {
          className: "term-pop-def small",
          children: (s == null ? void 0 : s.definition) ?? "No definition yet.",
        }),
        (n = s == null ? void 0 : s.see_also) != null && n.length
          ? r.jsxs("p", {
              className: "term-pop-see xs muted",
              children: [
                "See also: ",
                s.see_also.map((a, h) => {
                  var i;
                  return r.jsxs(
                    "span",
                    {
                      children: [
                        h > 0 ? ", " : "",
                        ((i = t.find((d) => d.id === a)) == null ? void 0 : i.term) ?? a,
                      ],
                    },
                    a,
                  );
                }),
              ],
            })
          : null,
      ],
    }),
  });
}
export { u as T };
