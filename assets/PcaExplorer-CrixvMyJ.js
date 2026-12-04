import { b as w, u as _, r as l, j as n, C } from "./index-Ci_kntPc.js";
import { E as A } from "./EChart-BOop5Y2T.js";
function L() {
  var u;
  const { data: e, loading: h, error: x } = w("pca_components.json"),
    m = _(),
    [o, g] = l.useState("cumulative"),
    [i, f] = l.useState(1),
    r = m.tokenizerFamilies.pca,
    c = l.useMemo(() => {
      if (!e) return null;
      if (o === "spectrum")
        return {
          grid: { left: 60, right: 24, top: 24, bottom: 44 },
          tooltip: {
            trigger: "axis",
            confine: !0,
            /* value first, then the series; the x position as a note instead of a raw "357.00" header */
            formatter: (a) => {
              const s = (Array.isArray(a) ? a[0] : a).value;
              return `<strong>${(Number(s[1]) * 100).toFixed(3)} %</strong> variance share<span class="tk-tip-note">component k = ${s[0]}</span>`;
            },
          },
          xAxis: {
            type: "value",
            name: "component k",
            nameLocation: "middle",
            nameGap: 28,
            min: 1,
            max: e.n_bins,
          },
          yAxis: {
            type: "log",
            name: "variance share (log)",
            nameLocation: "middle",
            nameGap: 44,
            axisLabel: { formatter: (a) => `${Number((a * 100).toPrecision(2))} %` },
          },
          series: [
            {
              type: "line",
              name: "variance share",
              color: r,
              showSymbol: !1,
              lineStyle: { width: 2 },
              data: e.eigenvalues_share.map((a, s) => [s + 1, Math.max(a, 1e-7)]),
            },
          ],
        };
      if (o === "cumulative")
        return {
          grid: { left: 60, right: 24, top: 24, bottom: 44 },
          tooltip: {
            trigger: "axis",
            confine: !0,
            formatter: (a) => {
              const s = (Array.isArray(a) ? a[0] : a).value;
              return `<strong>${(Number(s[1]) * 100).toFixed(1)} %</strong> cumulative share<span class="tk-tip-note">K = ${s[0]} components kept</span>`;
            },
          },
          xAxis: {
            type: "value",
            name: "components kept, K",
            nameLocation: "middle",
            nameGap: 28,
            min: 0,
            max: e.n_bins,
          },
          yAxis: {
            type: "value",
            name: "cumulative explained variance",
            nameLocation: "middle",
            nameGap: 44,
            min: 0,
            max: 1,
            axisLabel: { formatter: (a) => `${Math.round(a * 100)} %` },
          },
          series: [
            {
              type: "line",
              name: "cumulative share",
              color: r,
              showSymbol: !1,
              lineStyle: { width: 2 },
              areaStyle: { opacity: 0.08 },
              data: e.cumulative_share.map((a, s) => [s + 1, a]),
              /* drop lines from each paper marker to the axes; the label sits flat on the horizontal one */
              markLine: {
                silent: !0,
                symbol: "none",
                data: e.markers.flatMap((a) => [
                  [
                    {
                      coord: [0, a.percent / 100],
                      label: {
                        formatter: `K = ${a.K_paper} (${a.percent}%)`,
                        position: "insideEndTop",
                        distance: 6,
                      },
                    },
                    { coord: [a.K_paper, a.percent / 100] },
                  ],
                  [{ coord: [a.K_paper, 0], label: { show: !1 } }, { coord: [a.K_paper, a.percent / 100] }],
                ]),
              },
              markPoint: {
                symbol: "circle",
                symbolSize: 9,
                itemStyle: { color: m.status.warn },
                label: { show: !0, formatter: "{b}", distance: 6 },
                data: [
                  { coord: [1, e.cumulative_share[0]], name: "k = 1", label: { position: "right", offset: [4, 1] } },
                  { coord: [10, e.cumulative_share[9]], name: "k = 10", label: { position: "top", offset: [14, 0] } },
                ],
              },
            },
          ],
        };
      const t = e.components[i - 1];
      return {
        grid: { left: 60, right: 24, top: 24, bottom: 44 },
        tooltip: {
          trigger: "axis",
          confine: !0,
          formatter: (a) => {
            const s = (Array.isArray(a) ? a[0] : a).value;
            return `<strong>${Number(s[1]).toFixed(4)}</strong> PC${t.index} loading<span class="tk-tip-note">t = ${s[0]} ms · ${t.label}</span>`;
          },
        },
        xAxis: {
          type: "value",
          name: "time in window (ms)",
          nameLocation: "middle",
          nameGap: 28,
          min: 0,
          max: e.window_ms,
        },
        yAxis: { type: "value", name: `PC${t.index} loading`, nameLocation: "middle", nameGap: 44 },
        series: [
          {
            type: "line",
            name: t.label,
            color: r,
            showSymbol: !1,
            lineStyle: { width: 2 },
            data: t.values.map((a, s) => [s * e.bin_ms, a]),
            markLine: { silent: !0, symbol: "none", data: [{ yAxis: 0, label: { show: !1 } }] },
          },
        ],
      };
    }, [e, o, i, r, m.status.warn]),
    v = n.jsxs("div", {
      className: "tk-controls",
      children: [
        n.jsx("div", {
          className: "seg",
          role: "group",
          "aria-label": "View",
          children: ["spectrum", "cumulative", "components"].map((t) =>
            n.jsx(
              "button",
              {
                type: "button",
                className: "seg-btn",
                "aria-pressed": o === t,
                onClick: () => g(t),
                children:
                  t === "spectrum"
                    ? "Eigen-spectrum"
                    : t === "cumulative"
                      ? "Cumulative share"
                      : "Components",
              },
              t,
            ),
          ),
        }),
        o === "components" && e
          ? n.jsxs("label", {
              className: "tk-field tk-slider",
              children: [
                n.jsxs("span", {
                  className: "tk-field-head",
                  children: [
                    n.jsx("span", { className: "tk-label", children: "Component" }),
                    n.jsxs("output", {
                      className: "tk-value",
                      children: [i, " ", n.jsx("small", { children: (u = e.components[i - 1]) == null ? void 0 : u.label })],
                    }),
                  ],
                }),
                n.jsx("input", {
                  type: "range",
                  min: 1,
                  max: e.components.length,
                  value: i,
                  onChange: (t) => f(Number(t.target.value)),
                }),
              ],
            })
          : null,
      ],
    });
  return n.jsx(C, {
        caption:
          "Simulated data, shaped to the 50, 90 and 99 % marks the paper reports. The temporal spectrum is heavy-tailed: the top component carries only a few percent of the variance, so k = 1 or 10 keeps only the slowest modes.",
        controls: v,
        height: 380,
        children: h
          ? n.jsx("div", { className: "chart-skeleton", style: { height: 340 }, "aria-busy": "true" })
          : x || !e || !c
            ? n.jsx("p", {
                className: "muted small",
                style: { padding: 16 },
                children: "The components could not be loaded.",
              })
            : n.jsx(A, {
                option: c,
                height: 340,
                ariaLabel:
                  o === "spectrum"
                    ? "Eigenvalue spectrum on a log scale"
                    : o === "cumulative"
                      ? "Cumulative explained variance with 50, 90 and 99 percent markers"
                      : `Time course of principal component ${i}`,
              }),
      });
}
export { L as PcaExplorer };
