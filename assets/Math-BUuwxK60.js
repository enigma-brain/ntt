const __vite__mapDeps = (
  i,
  m = __vite__mapDeps,
  d = m.f || (m.f = ["./katex-Dg_knMyg.js", "./katex-DLVrwanO.css"]),
) => i.map((i) => d[i]);
import { r as i, j as a, _ as c } from "./index-Ci_kntPc.js";
import "./katex-Dg_knMyg.js";
let h = null;
function f() {
  return h ?? (h = c(() => import("./katex-Dg_knMyg.js"), __vite__mapDeps([0, 1]), import.meta.url));
}
function p({ tex: r, display: t = !1, className: n }) {
  const [l, e] = i.useState(null);
  i.useEffect(() => {
    let s = !0;
    return (
      f()
        .then((u) => {
          const m = u.default ?? u;
          if (s)
            try {
              e(m.renderToString(r, { displayMode: t, throwOnError: !1, strict: "ignore", output: "html" }));
            } catch {
              e(null);
            }
        })
        .catch(() => e(null)),
      () => {
        s = !1;
      }
    );
  }, [r, t]);
  /* a display formula wider than its column scrolls inside itself: say so (edge fade, keyboard focus) */
  const d = i.useRef(null),
    [g, w] = i.useState(!1);
  i.useEffect(() => {
    const s = d.current;
    if (!s || !t) return;
    const u = () => w(s.scrollWidth > s.clientWidth + 1);
    u();
    if (typeof ResizeObserver > "u") return;
    const m = new ResizeObserver(u);
    return (m.observe(s), () => m.disconnect());
  }, [l, t]);
  const o = t ? "div" : "span";
  return l === null
    ? a.jsx(o, {
        className: `math math-raw ${t ? "math-display" : ""} ${n ?? ""}`,
        children: a.jsx("code", { children: r }),
      })
    : a.jsx(o, {
        ref: d,
        className: `math ${t ? "math-display" : ""} ${g ? "is-scroll" : ""} ${n ?? ""}`,
        role: "math",
        "aria-label": r,
        tabIndex: g ? 0 : void 0,
        dangerouslySetInnerHTML: { __html: l },
      });
}
export { p as M };
