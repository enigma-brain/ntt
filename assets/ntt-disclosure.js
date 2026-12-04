/* Disclosure: a titled row with a chevron that opens its content in place.
   Used wherever a page folds a long part away: the tokenizer families, the bottleneck playground,
   the detailed results. Styles: section "5b. disclosure" of index-CyAAZJgQ.css.

   <Disclosure id title hint swatch open onToggle>content</Disclosure>
     id        id of the row; "#<section>-<part>" addresses scroll to the row with id "sec-<part>"
     title     the name shown in the row (the row is an h3 that holds a button)
     hint      optional one-line description after the name
     swatch    optional CSS color for a dot in front of the name
     open      whether the content is shown; the content is only rendered while open
     onToggle  called when the row is clicked

   const [open, toggle] = useDisclosures(rest)
     open      Set of the open keys
     toggle    toggle(key)
     rest      the part named by the address; it opens on arrival and whenever the address changes.
   Headings inside the content start at h4: the sidebar lists the h2 of a page. */
import { r as React, j as jsx } from "./index-Ci_kntPc.js";

export function Disclosure({ id, title, hint, swatch, open, onToggle, children }) {
  const bodyId = `${id}-body`;
  return jsx.jsxs("section", {
    id,
    className: `disc${open ? " is-open" : ""}`,
    children: [
      jsx.jsx("h3", {
        className: "disc-head",
        children: jsx.jsxs("button", {
          type: "button",
          className: "disc-btn",
          "aria-expanded": open,
          "aria-controls": bodyId,
          onClick: onToggle,
          children: [
            swatch
              ? jsx.jsx("span", { className: "disc-swatch", style: { background: swatch }, "aria-hidden": "true" })
              : null,
            jsx.jsx("span", { className: "disc-title", children: title }),
            hint ? jsx.jsx("span", { className: "disc-hint", children: hint }) : null,
            jsx.jsx("svg", {
              className: "disc-chevron",
              width: 18,
              height: 18,
              viewBox: "0 0 18 18",
              "aria-hidden": "true",
              children: jsx.jsx("path", {
                d: "M4.5 6.75l4.5 4.5 4.5-4.5",
                fill: "none",
                stroke: "currentColor",
                strokeWidth: 1.6,
                strokeLinecap: "round",
                strokeLinejoin: "round",
              }),
            }),
          ],
        }),
      }),
      open ? jsx.jsx("div", { id: bodyId, className: "disc-body", children }) : null,
    ],
  });
}

export function useDisclosures(rest) {
  const [open, setOpen] = React.useState(() => new Set(rest ? [rest] : []));
  React.useEffect(() => {
    rest && setOpen((s) => (s.has(rest) ? s : new Set(s).add(rest)));
  }, [rest]);
  const toggle = (key) =>
    setOpen((s) => {
      const n = new Set(s);
      return (n.has(key) ? n.delete(key) : n.add(key), n);
    });
  return [open, toggle];
}
