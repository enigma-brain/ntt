import * as NP from "./ntt-palette.js";
import { MARK_VIEWBOX as NTT_MARK_VIEWBOX, MARK_N as NTT_MARK_N, BOXES as NTT_MARK_BOXES, TOKENS as NTT_MARK_TOKENS } from "./ntt-logo.js";
const __vite__mapDeps = (
  i,
  m = __vite__mapDeps,
  d = m.f ||
    (m.f = [
      "./OverviewPage-Bd88ggSY.js",
      "./Term-DRTKHrHY.js",
      "./OverviewPage-CD_bhqRL.css",
      "./DatasetsPage-BydPM_-W.js",
      "./EChart-BOop5Y2T.js",
      "./DatasetsPage-De7J4QcX.css",
      "./DatasetCardPage-j_8xXGwT.js",
      "./TokenizersPage-DIVeHw3a.js",
      "./families-Fu7P5Snj.js",
      "./tokenizers-D4t1r2-L.css",
      "./FamilyPage-xTLGp8g0.js",
      "./ArchDiagram-BLH1vTCV.js",
      "./Math-BUuwxK60.js",
      "./katex-Dg_knMyg.js",
      "./katex-DLVrwanO.css",
      "./PlaygroundPage-CR4Aot6c.js",
      "./EvaluationPage-XDnkLqn8.js",
      "./evaluation-Ca2g6OWf.js",
      "./evaluation-Q32rsxm9.css",
      "./CompositeRadar-BmI7IuKD.js",
      "./d3-BAmWK87L.js",
      "./colors-BNFIJF04.js",
      "./MetricPage-BwRxHIAB.js",
      "./ResultsHubPage-Ch2bXOvs.js",
      "./results-D8Eewq7m.js",
      "./results-C2YAjVef.css",
      "./types-CUuJqUXJ.js",
      "./ReconstructionPage-D2Qo0AIB.js",
      "./GeneralizationPage-CGZDXvlA.js",
      "./DecodingPage-BU7ZGmHW.js",
      "./EncodingPage-DbDPJGcl.js",
      "./LatentPage-BXnuu-_a.js",
      "./CompressionPage-GL98zDkj.js",
      "./ComputePage-DhMc7n4y.js",
      "./ExplorerPage-Bi2YFtfo.js",
      "./explorer-CFE-lWRG.css",
    ]),
) => i.map((i) => d[i]);
var ad = Object.defineProperty;
var cd = (e, t, n) =>
  t in e ? ad(e, t, { enumerable: !0, configurable: !0, writable: !0, value: n }) : (e[t] = n);
var ds = (e, t, n) => cd(e, typeof t != "symbol" ? t + "" : t, n);
(function () {
  const t = document.createElement("link").relList;
  if (t && t.supports && t.supports("modulepreload")) return;
  for (const l of document.querySelectorAll('link[rel="modulepreload"]')) r(l);
  new MutationObserver((l) => {
    for (const o of l)
      if (o.type === "childList")
        for (const i of o.addedNodes) i.tagName === "LINK" && i.rel === "modulepreload" && r(i);
  }).observe(document, { childList: !0, subtree: !0 });
  function n(l) {
    const o = {};
    return (
      l.integrity && (o.integrity = l.integrity),
      l.referrerPolicy && (o.referrerPolicy = l.referrerPolicy),
      l.crossOrigin === "use-credentials"
        ? (o.credentials = "include")
        : l.crossOrigin === "anonymous"
          ? (o.credentials = "omit")
          : (o.credentials = "same-origin"),
      o
    );
  }
  function r(l) {
    if (l.ep) return;
    l.ep = !0;
    const o = n(l);
    fetch(l.href, o);
  }
})();
function dd(e) {
  return e && e.__esModule && Object.prototype.hasOwnProperty.call(e, "default") ? e.default : e;
}
var Bu = { exports: {} },
  _l = {},
  Vu = { exports: {} },
  F = {};
/**
 * @license React
 * react.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */ var vr = Symbol.for("react.element"),
  fd = Symbol.for("react.portal"),
  pd = Symbol.for("react.fragment"),
  md = Symbol.for("react.strict_mode"),
  hd = Symbol.for("react.profiler"),
  vd = Symbol.for("react.provider"),
  gd = Symbol.for("react.context"),
  yd = Symbol.for("react.forward_ref"),
  wd = Symbol.for("react.suspense"),
  kd = Symbol.for("react.memo"),
  xd = Symbol.for("react.lazy"),
  fs = Symbol.iterator;
function Sd(e) {
  return e === null || typeof e != "object"
    ? null
    : ((e = (fs && e[fs]) || e["@@iterator"]), typeof e == "function" ? e : null);
}
var Uu = {
    isMounted: function () {
      return !1;
    },
    enqueueForceUpdate: function () {},
    enqueueReplaceState: function () {},
    enqueueSetState: function () {},
  },
  Wu = Object.assign,
  Hu = {};
function Cn(e, t, n) {
  ((this.props = e), (this.context = t), (this.refs = Hu), (this.updater = n || Uu));
}
Cn.prototype.isReactComponent = {};
Cn.prototype.setState = function (e, t) {
  if (typeof e != "object" && typeof e != "function" && e != null)
    throw Error(
      "setState(...): takes an object of state variables to update or a function which returns an object of state variables.",
    );
  this.updater.enqueueSetState(this, e, t, "setState");
};
Cn.prototype.forceUpdate = function (e) {
  this.updater.enqueueForceUpdate(this, e, "forceUpdate");
};
function Qu() {}
Qu.prototype = Cn.prototype;
function fi(e, t, n) {
  ((this.props = e), (this.context = t), (this.refs = Hu), (this.updater = n || Uu));
}
var pi = (fi.prototype = new Qu());
pi.constructor = fi;
Wu(pi, Cn.prototype);
pi.isPureReactComponent = !0;
var ps = Array.isArray,
  Ku = Object.prototype.hasOwnProperty,
  mi = { current: null },
  Yu = { key: !0, ref: !0, __self: !0, __source: !0 };
function Gu(e, t, n) {
  var r,
    l = {},
    o = null,
    i = null;
  if (t != null)
    for (r in (t.ref !== void 0 && (i = t.ref), t.key !== void 0 && (o = "" + t.key), t))
      Ku.call(t, r) && !Yu.hasOwnProperty(r) && (l[r] = t[r]);
  var s = arguments.length - 2;
  if (s === 1) l.children = n;
  else if (1 < s) {
    for (var a = Array(s), d = 0; d < s; d++) a[d] = arguments[d + 2];
    l.children = a;
  }
  if (e && e.defaultProps) for (r in ((s = e.defaultProps), s)) l[r] === void 0 && (l[r] = s[r]);
  return { $$typeof: vr, type: e, key: o, ref: i, props: l, _owner: mi.current };
}
function _d(e, t) {
  return { $$typeof: vr, type: e.type, key: t, ref: e.ref, props: e.props, _owner: e._owner };
}
function hi(e) {
  return typeof e == "object" && e !== null && e.$$typeof === vr;
}
function Ed(e) {
  var t = { "=": "=0", ":": "=2" };
  return (
    "$" +
    e.replace(/[=:]/g, function (n) {
      return t[n];
    })
  );
}
var ms = /\/+/g;
function Bl(e, t) {
  return typeof e == "object" && e !== null && e.key != null ? Ed("" + e.key) : t.toString(36);
}
function Br(e, t, n, r, l) {
  var o = typeof e;
  (o === "undefined" || o === "boolean") && (e = null);
  var i = !1;
  if (e === null) i = !0;
  else
    switch (o) {
      case "string":
      case "number":
        i = !0;
        break;
      case "object":
        switch (e.$$typeof) {
          case vr:
          case fd:
            i = !0;
        }
    }
  if (i)
    return (
      (i = e),
      (l = l(i)),
      (e = r === "" ? "." + Bl(i, 0) : r),
      ps(l)
        ? ((n = ""),
          e != null && (n = e.replace(ms, "$&/") + "/"),
          Br(l, t, n, "", function (d) {
            return d;
          }))
        : l != null &&
          (hi(l) &&
            (l = _d(
              l,
              n + (!l.key || (i && i.key === l.key) ? "" : ("" + l.key).replace(ms, "$&/") + "/") + e,
            )),
          t.push(l)),
      1
    );
  if (((i = 0), (r = r === "" ? "." : r + ":"), ps(e)))
    for (var s = 0; s < e.length; s++) {
      o = e[s];
      var a = r + Bl(o, s);
      i += Br(o, t, n, a, l);
    }
  else if (((a = Sd(e)), typeof a == "function"))
    for (e = a.call(e), s = 0; !(o = e.next()).done;)
      ((o = o.value), (a = r + Bl(o, s++)), (i += Br(o, t, n, a, l)));
  else if (o === "object")
    throw (
      (t = String(e)),
      Error(
        "Objects are not valid as a React child (found: " +
          (t === "[object Object]" ? "object with keys {" + Object.keys(e).join(", ") + "}" : t) +
          "). If you meant to render a collection of children, use an array instead.",
      )
    );
  return i;
}
function Sr(e, t, n) {
  if (e == null) return e;
  var r = [],
    l = 0;
  return (
    Br(e, r, "", "", function (o) {
      return t.call(n, o, l++);
    }),
    r
  );
}
function jd(e) {
  if (e._status === -1) {
    var t = e._result;
    ((t = t()),
      t.then(
        function (n) {
          (e._status === 0 || e._status === -1) && ((e._status = 1), (e._result = n));
        },
        function (n) {
          (e._status === 0 || e._status === -1) && ((e._status = 2), (e._result = n));
        },
      ),
      e._status === -1 && ((e._status = 0), (e._result = t)));
  }
  if (e._status === 1) return e._result.default;
  throw e._result;
}
var we = { current: null },
  Vr = { transition: null },
  Nd = { ReactCurrentDispatcher: we, ReactCurrentBatchConfig: Vr, ReactCurrentOwner: mi };
function Xu() {
  throw Error("act(...) is not supported in production builds of React.");
}
F.Children = {
  map: Sr,
  forEach: function (e, t, n) {
    Sr(
      e,
      function () {
        t.apply(this, arguments);
      },
      n,
    );
  },
  count: function (e) {
    var t = 0;
    return (
      Sr(e, function () {
        t++;
      }),
      t
    );
  },
  toArray: function (e) {
    return (
      Sr(e, function (t) {
        return t;
      }) || []
    );
  },
  only: function (e) {
    if (!hi(e)) throw Error("React.Children.only expected to receive a single React element child.");
    return e;
  },
};
F.Component = Cn;
F.Fragment = pd;
F.Profiler = hd;
F.PureComponent = fi;
F.StrictMode = md;
F.Suspense = wd;
F.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED = Nd;
F.act = Xu;
F.cloneElement = function (e, t, n) {
  if (e == null)
    throw Error("React.cloneElement(...): The argument must be a React element, but you passed " + e + ".");
  var r = Wu({}, e.props),
    l = e.key,
    o = e.ref,
    i = e._owner;
  if (t != null) {
    if (
      (t.ref !== void 0 && ((o = t.ref), (i = mi.current)),
      t.key !== void 0 && (l = "" + t.key),
      e.type && e.type.defaultProps)
    )
      var s = e.type.defaultProps;
    for (a in t)
      Ku.call(t, a) && !Yu.hasOwnProperty(a) && (r[a] = t[a] === void 0 && s !== void 0 ? s[a] : t[a]);
  }
  var a = arguments.length - 2;
  if (a === 1) r.children = n;
  else if (1 < a) {
    s = Array(a);
    for (var d = 0; d < a; d++) s[d] = arguments[d + 2];
    r.children = s;
  }
  return { $$typeof: vr, type: e.type, key: l, ref: o, props: r, _owner: i };
};
F.createContext = function (e) {
  return (
    (e = {
      $$typeof: gd,
      _currentValue: e,
      _currentValue2: e,
      _threadCount: 0,
      Provider: null,
      Consumer: null,
      _defaultValue: null,
      _globalName: null,
    }),
    (e.Provider = { $$typeof: vd, _context: e }),
    (e.Consumer = e)
  );
};
F.createElement = Gu;
F.createFactory = function (e) {
  var t = Gu.bind(null, e);
  return ((t.type = e), t);
};
F.createRef = function () {
  return { current: null };
};
F.forwardRef = function (e) {
  return { $$typeof: yd, render: e };
};
F.isValidElement = hi;
F.lazy = function (e) {
  return { $$typeof: xd, _payload: { _status: -1, _result: e }, _init: jd };
};
F.memo = function (e, t) {
  return { $$typeof: kd, type: e, compare: t === void 0 ? null : t };
};
F.startTransition = function (e) {
  var t = Vr.transition;
  Vr.transition = {};
  try {
    e();
  } finally {
    Vr.transition = t;
  }
};
F.unstable_act = Xu;
F.useCallback = function (e, t) {
  return we.current.useCallback(e, t);
};
F.useContext = function (e) {
  return we.current.useContext(e);
};
F.useDebugValue = function () {};
F.useDeferredValue = function (e) {
  return we.current.useDeferredValue(e);
};
F.useEffect = function (e, t) {
  return we.current.useEffect(e, t);
};
F.useId = function () {
  return we.current.useId();
};
F.useImperativeHandle = function (e, t, n) {
  return we.current.useImperativeHandle(e, t, n);
};
F.useInsertionEffect = function (e, t) {
  return we.current.useInsertionEffect(e, t);
};
F.useLayoutEffect = function (e, t) {
  return we.current.useLayoutEffect(e, t);
};
F.useMemo = function (e, t) {
  return we.current.useMemo(e, t);
};
F.useReducer = function (e, t, n) {
  return we.current.useReducer(e, t, n);
};
F.useRef = function (e) {
  return we.current.useRef(e);
};
F.useState = function (e) {
  return we.current.useState(e);
};
F.useSyncExternalStore = function (e, t, n) {
  return we.current.useSyncExternalStore(e, t, n);
};
F.useTransition = function () {
  return we.current.useTransition();
};
F.version = "18.3.1";
Vu.exports = F;
var x = Vu.exports;
const An = dd(x);
/**
 * @license React
 * react-jsx-runtime.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */ var Cd = x,
  Td = Symbol.for("react.element"),
  Pd = Symbol.for("react.fragment"),
  Md = Object.prototype.hasOwnProperty,
  zd = Cd.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED.ReactCurrentOwner,
  Ld = { key: !0, ref: !0, __self: !0, __source: !0 };
function Zu(e, t, n) {
  var r,
    l = {},
    o = null,
    i = null;
  (n !== void 0 && (o = "" + n), t.key !== void 0 && (o = "" + t.key), t.ref !== void 0 && (i = t.ref));
  for (r in t) Md.call(t, r) && !Ld.hasOwnProperty(r) && (l[r] = t[r]);
  if (e && e.defaultProps) for (r in ((t = e.defaultProps), t)) l[r] === void 0 && (l[r] = t[r]);
  return { $$typeof: Td, type: e, key: o, ref: i, props: l, _owner: zd.current };
}
_l.Fragment = Pd;
_l.jsx = Zu;
_l.jsxs = Zu;
Bu.exports = _l;
var u = Bu.exports,
  mo = {},
  bu = { exports: {} },
  De = {},
  Ju = { exports: {} },
  qu = {};
/**
 * @license React
 * scheduler.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */ (function (e) {
  function t(z, P) {
    var T = z.length;
    z.push(P);
    e: for (; 0 < T;) {
      var I = (T - 1) >>> 1,
        C = z[I];
      if (0 < l(C, P)) ((z[I] = P), (z[T] = C), (T = I));
      else break e;
    }
  }
  function n(z) {
    return z.length === 0 ? null : z[0];
  }
  function r(z) {
    if (z.length === 0) return null;
    var P = z[0],
      T = z.pop();
    if (T !== P) {
      z[0] = T;
      e: for (var I = 0, C = z.length, W = C >>> 1; I < W;) {
        var he = 2 * (I + 1) - 1,
          We = z[he],
          lt = he + 1,
          Ot = z[lt];
        if (0 > l(We, T))
          lt < C && 0 > l(Ot, We)
            ? ((z[I] = Ot), (z[lt] = T), (I = lt))
            : ((z[I] = We), (z[he] = T), (I = he));
        else if (lt < C && 0 > l(Ot, T)) ((z[I] = Ot), (z[lt] = T), (I = lt));
        else break e;
      }
    }
    return P;
  }
  function l(z, P) {
    var T = z.sortIndex - P.sortIndex;
    return T !== 0 ? T : z.id - P.id;
  }
  if (typeof performance == "object" && typeof performance.now == "function") {
    var o = performance;
    e.unstable_now = function () {
      return o.now();
    };
  } else {
    var i = Date,
      s = i.now();
    e.unstable_now = function () {
      return i.now() - s;
    };
  }
  var a = [],
    d = [],
    g = 1,
    v = null,
    m = 3,
    w = !1,
    y = !1,
    k = !1,
    L = typeof setTimeout == "function" ? setTimeout : null,
    f = typeof clearTimeout == "function" ? clearTimeout : null,
    c = typeof setImmediate < "u" ? setImmediate : null;
  typeof navigator < "u" &&
    navigator.scheduling !== void 0 &&
    navigator.scheduling.isInputPending !== void 0 &&
    navigator.scheduling.isInputPending.bind(navigator.scheduling);
  function p(z) {
    for (var P = n(d); P !== null;) {
      if (P.callback === null) r(d);
      else if (P.startTime <= z) (r(d), (P.sortIndex = P.expirationTime), t(a, P));
      else break;
      P = n(d);
    }
  }
  function h(z) {
    if (((k = !1), p(z), !y))
      if (n(a) !== null) ((y = !0), Ce(E));
      else {
        var P = n(d);
        P !== null && xe(h, P.startTime - z);
      }
  }
  function E(z, P) {
    ((y = !1), k && ((k = !1), f(N), (N = -1)), (w = !0));
    var T = m;
    try {
      for (p(P), v = n(a); v !== null && (!(v.expirationTime > P) || (z && !O()));) {
        var I = v.callback;
        if (typeof I == "function") {
          ((v.callback = null), (m = v.priorityLevel));
          var C = I(v.expirationTime <= P);
          ((P = e.unstable_now()), typeof C == "function" ? (v.callback = C) : v === n(a) && r(a), p(P));
        } else r(a);
        v = n(a);
      }
      if (v !== null) var W = !0;
      else {
        var he = n(d);
        (he !== null && xe(h, he.startTime - P), (W = !1));
      }
      return W;
    } finally {
      ((v = null), (m = T), (w = !1));
    }
  }
  var j = !1,
    S = null,
    N = -1,
    D = 5,
    M = -1;
  function O() {
    return !(e.unstable_now() - M < D);
  }
  function H() {
    if (S !== null) {
      var z = e.unstable_now();
      M = z;
      var P = !0;
      try {
        P = S(!0, z);
      } finally {
        P ? q() : ((j = !1), (S = null));
      }
    } else j = !1;
  }
  var q;
  if (typeof c == "function")
    q = function () {
      c(H);
    };
  else if (typeof MessageChannel < "u") {
    var be = new MessageChannel(),
      le = be.port2;
    ((be.port1.onmessage = H),
      (q = function () {
        le.postMessage(null);
      }));
  } else
    q = function () {
      L(H, 0);
    };
  function Ce(z) {
    ((S = z), j || ((j = !0), q()));
  }
  function xe(z, P) {
    N = L(function () {
      z(e.unstable_now());
    }, P);
  }
  ((e.unstable_IdlePriority = 5),
    (e.unstable_ImmediatePriority = 1),
    (e.unstable_LowPriority = 4),
    (e.unstable_NormalPriority = 3),
    (e.unstable_Profiling = null),
    (e.unstable_UserBlockingPriority = 2),
    (e.unstable_cancelCallback = function (z) {
      z.callback = null;
    }),
    (e.unstable_continueExecution = function () {
      y || w || ((y = !0), Ce(E));
    }),
    (e.unstable_forceFrameRate = function (z) {
      0 > z || 125 < z
        ? console.error(
            "forceFrameRate takes a positive int between 0 and 125, forcing frame rates higher than 125 fps is not supported",
          )
        : (D = 0 < z ? Math.floor(1e3 / z) : 5);
    }),
    (e.unstable_getCurrentPriorityLevel = function () {
      return m;
    }),
    (e.unstable_getFirstCallbackNode = function () {
      return n(a);
    }),
    (e.unstable_next = function (z) {
      switch (m) {
        case 1:
        case 2:
        case 3:
          var P = 3;
          break;
        default:
          P = m;
      }
      var T = m;
      m = P;
      try {
        return z();
      } finally {
        m = T;
      }
    }),
    (e.unstable_pauseExecution = function () {}),
    (e.unstable_requestPaint = function () {}),
    (e.unstable_runWithPriority = function (z, P) {
      switch (z) {
        case 1:
        case 2:
        case 3:
        case 4:
        case 5:
          break;
        default:
          z = 3;
      }
      var T = m;
      m = z;
      try {
        return P();
      } finally {
        m = T;
      }
    }),
    (e.unstable_scheduleCallback = function (z, P, T) {
      var I = e.unstable_now();
      switch (
        (typeof T == "object" && T !== null
          ? ((T = T.delay), (T = typeof T == "number" && 0 < T ? I + T : I))
          : (T = I),
        z)
      ) {
        case 1:
          var C = -1;
          break;
        case 2:
          C = 250;
          break;
        case 5:
          C = 1073741823;
          break;
        case 4:
          C = 1e4;
          break;
        default:
          C = 5e3;
      }
      return (
        (C = T + C),
        (z = { id: g++, callback: P, priorityLevel: z, startTime: T, expirationTime: C, sortIndex: -1 }),
        T > I
          ? ((z.sortIndex = T),
            t(d, z),
            n(a) === null && z === n(d) && (k ? (f(N), (N = -1)) : (k = !0), xe(h, T - I)))
          : ((z.sortIndex = C), t(a, z), y || w || ((y = !0), Ce(E))),
        z
      );
    }),
    (e.unstable_shouldYield = O),
    (e.unstable_wrapCallback = function (z) {
      var P = m;
      return function () {
        var T = m;
        m = P;
        try {
          return z.apply(this, arguments);
        } finally {
          m = T;
        }
      };
    }));
})(qu);
Ju.exports = qu;
var Rd = Ju.exports;
/**
 * @license React
 * react-dom.production.min.js
 *
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */ var Dd = x,
  Re = Rd;
function _(e) {
  for (var t = "https://reactjs.org/docs/error-decoder.html?invariant=" + e, n = 1; n < arguments.length; n++)
    t += "&args[]=" + encodeURIComponent(arguments[n]);
  return (
    "Minified React error #" +
    e +
    "; visit " +
    t +
    " for the full message or use the non-minified dev environment for full errors and additional helpful warnings."
  );
}
var ea = new Set(),
  qn = {};
function Zt(e, t) {
  (kn(e, t), kn(e + "Capture", t));
}
function kn(e, t) {
  for (qn[e] = t, e = 0; e < t.length; e++) ea.add(t[e]);
}
var dt = !(typeof window > "u" || typeof window.document > "u" || typeof window.document.createElement > "u"),
  ho = Object.prototype.hasOwnProperty,
  Id =
    /^[:A-Z_a-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD][:A-Z_a-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF\u200C-\u200D\u2070-\u218F\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD\-.0-9\u00B7\u0300-\u036F\u203F-\u2040]*$/,
  hs = {},
  vs = {};
function Od(e) {
  return ho.call(vs, e) ? !0 : ho.call(hs, e) ? !1 : Id.test(e) ? (vs[e] = !0) : ((hs[e] = !0), !1);
}
function Fd(e, t, n, r) {
  if (n !== null && n.type === 0) return !1;
  switch (typeof t) {
    case "function":
    case "symbol":
      return !0;
    case "boolean":
      return r
        ? !1
        : n !== null
          ? !n.acceptsBooleans
          : ((e = e.toLowerCase().slice(0, 5)), e !== "data-" && e !== "aria-");
    default:
      return !1;
  }
}
function $d(e, t, n, r) {
  if (t === null || typeof t > "u" || Fd(e, t, n, r)) return !0;
  if (r) return !1;
  if (n !== null)
    switch (n.type) {
      case 3:
        return !t;
      case 4:
        return t === !1;
      case 5:
        return isNaN(t);
      case 6:
        return isNaN(t) || 1 > t;
    }
  return !1;
}
function ke(e, t, n, r, l, o, i) {
  ((this.acceptsBooleans = t === 2 || t === 3 || t === 4),
    (this.attributeName = r),
    (this.attributeNamespace = l),
    (this.mustUseProperty = n),
    (this.propertyName = e),
    (this.type = t),
    (this.sanitizeURL = o),
    (this.removeEmptyString = i));
}
var ce = {};
"children dangerouslySetInnerHTML defaultValue defaultChecked innerHTML suppressContentEditableWarning suppressHydrationWarning style"
  .split(" ")
  .forEach(function (e) {
    ce[e] = new ke(e, 0, !1, e, null, !1, !1);
  });
[
  ["acceptCharset", "accept-charset"],
  ["className", "class"],
  ["htmlFor", "for"],
  ["httpEquiv", "http-equiv"],
].forEach(function (e) {
  var t = e[0];
  ce[t] = new ke(t, 1, !1, e[1], null, !1, !1);
});
["contentEditable", "draggable", "spellCheck", "value"].forEach(function (e) {
  ce[e] = new ke(e, 2, !1, e.toLowerCase(), null, !1, !1);
});
["autoReverse", "externalResourcesRequired", "focusable", "preserveAlpha"].forEach(function (e) {
  ce[e] = new ke(e, 2, !1, e, null, !1, !1);
});
"allowFullScreen async autoFocus autoPlay controls default defer disabled disablePictureInPicture disableRemotePlayback formNoValidate hidden loop noModule noValidate open playsInline readOnly required reversed scoped seamless itemScope"
  .split(" ")
  .forEach(function (e) {
    ce[e] = new ke(e, 3, !1, e.toLowerCase(), null, !1, !1);
  });
["checked", "multiple", "muted", "selected"].forEach(function (e) {
  ce[e] = new ke(e, 3, !0, e, null, !1, !1);
});
["capture", "download"].forEach(function (e) {
  ce[e] = new ke(e, 4, !1, e, null, !1, !1);
});
["cols", "rows", "size", "span"].forEach(function (e) {
  ce[e] = new ke(e, 6, !1, e, null, !1, !1);
});
["rowSpan", "start"].forEach(function (e) {
  ce[e] = new ke(e, 5, !1, e.toLowerCase(), null, !1, !1);
});
var vi = /[\-:]([a-z])/g;
function gi(e) {
  return e[1].toUpperCase();
}
"accent-height alignment-baseline arabic-form baseline-shift cap-height clip-path clip-rule color-interpolation color-interpolation-filters color-profile color-rendering dominant-baseline enable-background fill-opacity fill-rule flood-color flood-opacity font-family font-size font-size-adjust font-stretch font-style font-variant font-weight glyph-name glyph-orientation-horizontal glyph-orientation-vertical horiz-adv-x horiz-origin-x image-rendering letter-spacing lighting-color marker-end marker-mid marker-start overline-position overline-thickness paint-order panose-1 pointer-events rendering-intent shape-rendering stop-color stop-opacity strikethrough-position strikethrough-thickness stroke-dasharray stroke-dashoffset stroke-linecap stroke-linejoin stroke-miterlimit stroke-opacity stroke-width text-anchor text-decoration text-rendering underline-position underline-thickness unicode-bidi unicode-range units-per-em v-alphabetic v-hanging v-ideographic v-mathematical vector-effect vert-adv-y vert-origin-x vert-origin-y word-spacing writing-mode xmlns:xlink x-height"
  .split(" ")
  .forEach(function (e) {
    var t = e.replace(vi, gi);
    ce[t] = new ke(t, 1, !1, e, null, !1, !1);
  });
"xlink:actuate xlink:arcrole xlink:role xlink:show xlink:title xlink:type".split(" ").forEach(function (e) {
  var t = e.replace(vi, gi);
  ce[t] = new ke(t, 1, !1, e, "http://www.w3.org/1999/xlink", !1, !1);
});
["xml:base", "xml:lang", "xml:space"].forEach(function (e) {
  var t = e.replace(vi, gi);
  ce[t] = new ke(t, 1, !1, e, "http://www.w3.org/XML/1998/namespace", !1, !1);
});
["tabIndex", "crossOrigin"].forEach(function (e) {
  ce[e] = new ke(e, 1, !1, e.toLowerCase(), null, !1, !1);
});
ce.xlinkHref = new ke("xlinkHref", 1, !1, "xlink:href", "http://www.w3.org/1999/xlink", !0, !1);
["src", "href", "action", "formAction"].forEach(function (e) {
  ce[e] = new ke(e, 1, !1, e.toLowerCase(), null, !0, !0);
});
function yi(e, t, n, r) {
  var l = ce.hasOwnProperty(t) ? ce[t] : null;
  (l !== null
    ? l.type !== 0
    : r || !(2 < t.length) || (t[0] !== "o" && t[0] !== "O") || (t[1] !== "n" && t[1] !== "N")) &&
    ($d(t, n, l, r) && (n = null),
    r || l === null
      ? Od(t) && (n === null ? e.removeAttribute(t) : e.setAttribute(t, "" + n))
      : l.mustUseProperty
        ? (e[l.propertyName] = n === null ? (l.type === 3 ? !1 : "") : n)
        : ((t = l.attributeName),
          (r = l.attributeNamespace),
          n === null
            ? e.removeAttribute(t)
            : ((l = l.type),
              (n = l === 3 || (l === 4 && n === !0) ? "" : "" + n),
              r ? e.setAttributeNS(r, t, n) : e.setAttribute(t, n))));
}
var ht = Dd.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED,
  _r = Symbol.for("react.element"),
  tn = Symbol.for("react.portal"),
  nn = Symbol.for("react.fragment"),
  wi = Symbol.for("react.strict_mode"),
  vo = Symbol.for("react.profiler"),
  ta = Symbol.for("react.provider"),
  na = Symbol.for("react.context"),
  ki = Symbol.for("react.forward_ref"),
  go = Symbol.for("react.suspense"),
  yo = Symbol.for("react.suspense_list"),
  xi = Symbol.for("react.memo"),
  gt = Symbol.for("react.lazy"),
  ra = Symbol.for("react.offscreen"),
  gs = Symbol.iterator;
function Mn(e) {
  return e === null || typeof e != "object"
    ? null
    : ((e = (gs && e[gs]) || e["@@iterator"]), typeof e == "function" ? e : null);
}
var b = Object.assign,
  Vl;
function Bn(e) {
  if (Vl === void 0)
    try {
      throw Error();
    } catch (n) {
      var t = n.stack.trim().match(/\n( *(at )?)/);
      Vl = (t && t[1]) || "";
    }
  return (
    `
` +
    Vl +
    e
  );
}
var Ul = !1;
function Wl(e, t) {
  if (!e || Ul) return "";
  Ul = !0;
  var n = Error.prepareStackTrace;
  Error.prepareStackTrace = void 0;
  try {
    if (t)
      if (
        ((t = function () {
          throw Error();
        }),
        Object.defineProperty(t.prototype, "props", {
          set: function () {
            throw Error();
          },
        }),
        typeof Reflect == "object" && Reflect.construct)
      ) {
        try {
          Reflect.construct(t, []);
        } catch (d) {
          var r = d;
        }
        Reflect.construct(e, [], t);
      } else {
        try {
          t.call();
        } catch (d) {
          r = d;
        }
        e.call(t.prototype);
      }
    else {
      try {
        throw Error();
      } catch (d) {
        r = d;
      }
      e();
    }
  } catch (d) {
    if (d && r && typeof d.stack == "string") {
      for (
        var l = d.stack.split(`
`),
          o = r.stack.split(`
`),
          i = l.length - 1,
          s = o.length - 1;
        1 <= i && 0 <= s && l[i] !== o[s];
      )
        s--;
      for (; 1 <= i && 0 <= s; i--, s--)
        if (l[i] !== o[s]) {
          if (i !== 1 || s !== 1)
            do
              if ((i--, s--, 0 > s || l[i] !== o[s])) {
                var a =
                  `
` + l[i].replace(" at new ", " at ");
                return (
                  e.displayName && a.includes("<anonymous>") && (a = a.replace("<anonymous>", e.displayName)),
                  a
                );
              }
            while (1 <= i && 0 <= s);
          break;
        }
    }
  } finally {
    ((Ul = !1), (Error.prepareStackTrace = n));
  }
  return (e = e ? e.displayName || e.name : "") ? Bn(e) : "";
}
function Ad(e) {
  switch (e.tag) {
    case 5:
      return Bn(e.type);
    case 16:
      return Bn("Lazy");
    case 13:
      return Bn("Suspense");
    case 19:
      return Bn("SuspenseList");
    case 0:
    case 2:
    case 15:
      return ((e = Wl(e.type, !1)), e);
    case 11:
      return ((e = Wl(e.type.render, !1)), e);
    case 1:
      return ((e = Wl(e.type, !0)), e);
    default:
      return "";
  }
}
function wo(e) {
  if (e == null) return null;
  if (typeof e == "function") return e.displayName || e.name || null;
  if (typeof e == "string") return e;
  switch (e) {
    case nn:
      return "Fragment";
    case tn:
      return "Portal";
    case vo:
      return "Profiler";
    case wi:
      return "StrictMode";
    case go:
      return "Suspense";
    case yo:
      return "SuspenseList";
  }
  if (typeof e == "object")
    switch (e.$$typeof) {
      case na:
        return (e.displayName || "Context") + ".Consumer";
      case ta:
        return (e._context.displayName || "Context") + ".Provider";
      case ki:
        var t = e.render;
        return (
          (e = e.displayName),
          e || ((e = t.displayName || t.name || ""), (e = e !== "" ? "ForwardRef(" + e + ")" : "ForwardRef")),
          e
        );
      case xi:
        return ((t = e.displayName || null), t !== null ? t : wo(e.type) || "Memo");
      case gt:
        ((t = e._payload), (e = e._init));
        try {
          return wo(e(t));
        } catch {}
    }
  return null;
}
function Bd(e) {
  var t = e.type;
  switch (e.tag) {
    case 24:
      return "Cache";
    case 9:
      return (t.displayName || "Context") + ".Consumer";
    case 10:
      return (t._context.displayName || "Context") + ".Provider";
    case 18:
      return "DehydratedFragment";
    case 11:
      return (
        (e = t.render),
        (e = e.displayName || e.name || ""),
        t.displayName || (e !== "" ? "ForwardRef(" + e + ")" : "ForwardRef")
      );
    case 7:
      return "Fragment";
    case 5:
      return t;
    case 4:
      return "Portal";
    case 3:
      return "Root";
    case 6:
      return "Text";
    case 16:
      return wo(t);
    case 8:
      return t === wi ? "StrictMode" : "Mode";
    case 22:
      return "Offscreen";
    case 12:
      return "Profiler";
    case 21:
      return "Scope";
    case 13:
      return "Suspense";
    case 19:
      return "SuspenseList";
    case 25:
      return "TracingMarker";
    case 1:
    case 0:
    case 17:
    case 2:
    case 14:
    case 15:
      if (typeof t == "function") return t.displayName || t.name || null;
      if (typeof t == "string") return t;
  }
  return null;
}
function zt(e) {
  switch (typeof e) {
    case "boolean":
    case "number":
    case "string":
    case "undefined":
      return e;
    case "object":
      return e;
    default:
      return "";
  }
}
function la(e) {
  var t = e.type;
  return (e = e.nodeName) && e.toLowerCase() === "input" && (t === "checkbox" || t === "radio");
}
function Vd(e) {
  var t = la(e) ? "checked" : "value",
    n = Object.getOwnPropertyDescriptor(e.constructor.prototype, t),
    r = "" + e[t];
  if (!e.hasOwnProperty(t) && typeof n < "u" && typeof n.get == "function" && typeof n.set == "function") {
    var l = n.get,
      o = n.set;
    return (
      Object.defineProperty(e, t, {
        configurable: !0,
        get: function () {
          return l.call(this);
        },
        set: function (i) {
          ((r = "" + i), o.call(this, i));
        },
      }),
      Object.defineProperty(e, t, { enumerable: n.enumerable }),
      {
        getValue: function () {
          return r;
        },
        setValue: function (i) {
          r = "" + i;
        },
        stopTracking: function () {
          ((e._valueTracker = null), delete e[t]);
        },
      }
    );
  }
}
function Er(e) {
  e._valueTracker || (e._valueTracker = Vd(e));
}
function oa(e) {
  if (!e) return !1;
  var t = e._valueTracker;
  if (!t) return !0;
  var n = t.getValue(),
    r = "";
  return (
    e && (r = la(e) ? (e.checked ? "true" : "false") : e.value),
    (e = r),
    e !== n ? (t.setValue(e), !0) : !1
  );
}
function Jr(e) {
  if (((e = e || (typeof document < "u" ? document : void 0)), typeof e > "u")) return null;
  try {
    return e.activeElement || e.body;
  } catch {
    return e.body;
  }
}
function ko(e, t) {
  var n = t.checked;
  return b({}, t, {
    defaultChecked: void 0,
    defaultValue: void 0,
    value: void 0,
    checked: n ?? e._wrapperState.initialChecked,
  });
}
function ys(e, t) {
  var n = t.defaultValue == null ? "" : t.defaultValue,
    r = t.checked != null ? t.checked : t.defaultChecked;
  ((n = zt(t.value != null ? t.value : n)),
    (e._wrapperState = {
      initialChecked: r,
      initialValue: n,
      controlled: t.type === "checkbox" || t.type === "radio" ? t.checked != null : t.value != null,
    }));
}
function ia(e, t) {
  ((t = t.checked), t != null && yi(e, "checked", t, !1));
}
function xo(e, t) {
  ia(e, t);
  var n = zt(t.value),
    r = t.type;
  if (n != null)
    r === "number"
      ? ((n === 0 && e.value === "") || e.value != n) && (e.value = "" + n)
      : e.value !== "" + n && (e.value = "" + n);
  else if (r === "submit" || r === "reset") {
    e.removeAttribute("value");
    return;
  }
  (t.hasOwnProperty("value")
    ? So(e, t.type, n)
    : t.hasOwnProperty("defaultValue") && So(e, t.type, zt(t.defaultValue)),
    t.checked == null && t.defaultChecked != null && (e.defaultChecked = !!t.defaultChecked));
}
function ws(e, t, n) {
  if (t.hasOwnProperty("value") || t.hasOwnProperty("defaultValue")) {
    var r = t.type;
    if (!((r !== "submit" && r !== "reset") || (t.value !== void 0 && t.value !== null))) return;
    ((t = "" + e._wrapperState.initialValue), n || t === e.value || (e.value = t), (e.defaultValue = t));
  }
  ((n = e.name),
    n !== "" && (e.name = ""),
    (e.defaultChecked = !!e._wrapperState.initialChecked),
    n !== "" && (e.name = n));
}
function So(e, t, n) {
  (t !== "number" || Jr(e.ownerDocument) !== e) &&
    (n == null
      ? (e.defaultValue = "" + e._wrapperState.initialValue)
      : e.defaultValue !== "" + n && (e.defaultValue = "" + n));
}
var Vn = Array.isArray;
function mn(e, t, n, r) {
  if (((e = e.options), t)) {
    t = {};
    for (var l = 0; l < n.length; l++) t["$" + n[l]] = !0;
    for (n = 0; n < e.length; n++)
      ((l = t.hasOwnProperty("$" + e[n].value)),
        e[n].selected !== l && (e[n].selected = l),
        l && r && (e[n].defaultSelected = !0));
  } else {
    for (n = "" + zt(n), t = null, l = 0; l < e.length; l++) {
      if (e[l].value === n) {
        ((e[l].selected = !0), r && (e[l].defaultSelected = !0));
        return;
      }
      t !== null || e[l].disabled || (t = e[l]);
    }
    t !== null && (t.selected = !0);
  }
}
function _o(e, t) {
  if (t.dangerouslySetInnerHTML != null) throw Error(_(91));
  return b({}, t, { value: void 0, defaultValue: void 0, children: "" + e._wrapperState.initialValue });
}
function ks(e, t) {
  var n = t.value;
  if (n == null) {
    if (((n = t.children), (t = t.defaultValue), n != null)) {
      if (t != null) throw Error(_(92));
      if (Vn(n)) {
        if (1 < n.length) throw Error(_(93));
        n = n[0];
      }
      t = n;
    }
    (t == null && (t = ""), (n = t));
  }
  e._wrapperState = { initialValue: zt(n) };
}
function sa(e, t) {
  var n = zt(t.value),
    r = zt(t.defaultValue);
  (n != null &&
    ((n = "" + n),
    n !== e.value && (e.value = n),
    t.defaultValue == null && e.defaultValue !== n && (e.defaultValue = n)),
    r != null && (e.defaultValue = "" + r));
}
function xs(e) {
  var t = e.textContent;
  t === e._wrapperState.initialValue && t !== "" && t !== null && (e.value = t);
}
function ua(e) {
  switch (e) {
    case "svg":
      return "http://www.w3.org/2000/svg";
    case "math":
      return "http://www.w3.org/1998/Math/MathML";
    default:
      return "http://www.w3.org/1999/xhtml";
  }
}
function Eo(e, t) {
  return e == null || e === "http://www.w3.org/1999/xhtml"
    ? ua(t)
    : e === "http://www.w3.org/2000/svg" && t === "foreignObject"
      ? "http://www.w3.org/1999/xhtml"
      : e;
}
var jr,
  aa = (function (e) {
    return typeof MSApp < "u" && MSApp.execUnsafeLocalFunction
      ? function (t, n, r, l) {
          MSApp.execUnsafeLocalFunction(function () {
            return e(t, n, r, l);
          });
        }
      : e;
  })(function (e, t) {
    if (e.namespaceURI !== "http://www.w3.org/2000/svg" || "innerHTML" in e) e.innerHTML = t;
    else {
      for (
        jr = jr || document.createElement("div"),
          jr.innerHTML = "<svg>" + t.valueOf().toString() + "</svg>",
          t = jr.firstChild;
        e.firstChild;
      )
        e.removeChild(e.firstChild);
      for (; t.firstChild;) e.appendChild(t.firstChild);
    }
  });
function er(e, t) {
  if (t) {
    var n = e.firstChild;
    if (n && n === e.lastChild && n.nodeType === 3) {
      n.nodeValue = t;
      return;
    }
  }
  e.textContent = t;
}
var Hn = {
    animationIterationCount: !0,
    aspectRatio: !0,
    borderImageOutset: !0,
    borderImageSlice: !0,
    borderImageWidth: !0,
    boxFlex: !0,
    boxFlexGroup: !0,
    boxOrdinalGroup: !0,
    columnCount: !0,
    columns: !0,
    flex: !0,
    flexGrow: !0,
    flexPositive: !0,
    flexShrink: !0,
    flexNegative: !0,
    flexOrder: !0,
    gridArea: !0,
    gridRow: !0,
    gridRowEnd: !0,
    gridRowSpan: !0,
    gridRowStart: !0,
    gridColumn: !0,
    gridColumnEnd: !0,
    gridColumnSpan: !0,
    gridColumnStart: !0,
    fontWeight: !0,
    lineClamp: !0,
    lineHeight: !0,
    opacity: !0,
    order: !0,
    orphans: !0,
    tabSize: !0,
    widows: !0,
    zIndex: !0,
    zoom: !0,
    fillOpacity: !0,
    floodOpacity: !0,
    stopOpacity: !0,
    strokeDasharray: !0,
    strokeDashoffset: !0,
    strokeMiterlimit: !0,
    strokeOpacity: !0,
    strokeWidth: !0,
  },
  Ud = ["Webkit", "ms", "Moz", "O"];
Object.keys(Hn).forEach(function (e) {
  Ud.forEach(function (t) {
    ((t = t + e.charAt(0).toUpperCase() + e.substring(1)), (Hn[t] = Hn[e]));
  });
});
function ca(e, t, n) {
  return t == null || typeof t == "boolean" || t === ""
    ? ""
    : n || typeof t != "number" || t === 0 || (Hn.hasOwnProperty(e) && Hn[e])
      ? ("" + t).trim()
      : t + "px";
}
function da(e, t) {
  e = e.style;
  for (var n in t)
    if (t.hasOwnProperty(n)) {
      var r = n.indexOf("--") === 0,
        l = ca(n, t[n], r);
      (n === "float" && (n = "cssFloat"), r ? e.setProperty(n, l) : (e[n] = l));
    }
}
var Wd = b(
  { menuitem: !0 },
  {
    area: !0,
    base: !0,
    br: !0,
    col: !0,
    embed: !0,
    hr: !0,
    img: !0,
    input: !0,
    keygen: !0,
    link: !0,
    meta: !0,
    param: !0,
    source: !0,
    track: !0,
    wbr: !0,
  },
);
function jo(e, t) {
  if (t) {
    if (Wd[e] && (t.children != null || t.dangerouslySetInnerHTML != null)) throw Error(_(137, e));
    if (t.dangerouslySetInnerHTML != null) {
      if (t.children != null) throw Error(_(60));
      if (typeof t.dangerouslySetInnerHTML != "object" || !("__html" in t.dangerouslySetInnerHTML))
        throw Error(_(61));
    }
    if (t.style != null && typeof t.style != "object") throw Error(_(62));
  }
}
function No(e, t) {
  if (e.indexOf("-") === -1) return typeof t.is == "string";
  switch (e) {
    case "annotation-xml":
    case "color-profile":
    case "font-face":
    case "font-face-src":
    case "font-face-uri":
    case "font-face-format":
    case "font-face-name":
    case "missing-glyph":
      return !1;
    default:
      return !0;
  }
}
var Co = null;
function Si(e) {
  return (
    (e = e.target || e.srcElement || window),
    e.correspondingUseElement && (e = e.correspondingUseElement),
    e.nodeType === 3 ? e.parentNode : e
  );
}
var To = null,
  hn = null,
  vn = null;
function Ss(e) {
  if ((e = wr(e))) {
    if (typeof To != "function") throw Error(_(280));
    var t = e.stateNode;
    t && ((t = Tl(t)), To(e.stateNode, e.type, t));
  }
}
function fa(e) {
  hn ? (vn ? vn.push(e) : (vn = [e])) : (hn = e);
}
function pa() {
  if (hn) {
    var e = hn,
      t = vn;
    if (((vn = hn = null), Ss(e), t)) for (e = 0; e < t.length; e++) Ss(t[e]);
  }
}
function ma(e, t) {
  return e(t);
}
function ha() {}
var Hl = !1;
function va(e, t, n) {
  if (Hl) return e(t, n);
  Hl = !0;
  try {
    return ma(e, t, n);
  } finally {
    ((Hl = !1), (hn !== null || vn !== null) && (ha(), pa()));
  }
}
function tr(e, t) {
  var n = e.stateNode;
  if (n === null) return null;
  var r = Tl(n);
  if (r === null) return null;
  n = r[t];
  e: switch (t) {
    case "onClick":
    case "onClickCapture":
    case "onDoubleClick":
    case "onDoubleClickCapture":
    case "onMouseDown":
    case "onMouseDownCapture":
    case "onMouseMove":
    case "onMouseMoveCapture":
    case "onMouseUp":
    case "onMouseUpCapture":
    case "onMouseEnter":
      ((r = !r.disabled) ||
        ((e = e.type), (r = !(e === "button" || e === "input" || e === "select" || e === "textarea"))),
        (e = !r));
      break e;
    default:
      e = !1;
  }
  if (e) return null;
  if (n && typeof n != "function") throw Error(_(231, t, typeof n));
  return n;
}
var Po = !1;
if (dt)
  try {
    var zn = {};
    (Object.defineProperty(zn, "passive", {
      get: function () {
        Po = !0;
      },
    }),
      window.addEventListener("test", zn, zn),
      window.removeEventListener("test", zn, zn));
  } catch {
    Po = !1;
  }
function Hd(e, t, n, r, l, o, i, s, a) {
  var d = Array.prototype.slice.call(arguments, 3);
  try {
    t.apply(n, d);
  } catch (g) {
    this.onError(g);
  }
}
var Qn = !1,
  qr = null,
  el = !1,
  Mo = null,
  Qd = {
    onError: function (e) {
      ((Qn = !0), (qr = e));
    },
  };
function Kd(e, t, n, r, l, o, i, s, a) {
  ((Qn = !1), (qr = null), Hd.apply(Qd, arguments));
}
function Yd(e, t, n, r, l, o, i, s, a) {
  if ((Kd.apply(this, arguments), Qn)) {
    if (Qn) {
      var d = qr;
      ((Qn = !1), (qr = null));
    } else throw Error(_(198));
    el || ((el = !0), (Mo = d));
  }
}
function bt(e) {
  var t = e,
    n = e;
  if (e.alternate) for (; t.return;) t = t.return;
  else {
    e = t;
    do ((t = e), t.flags & 4098 && (n = t.return), (e = t.return));
    while (e);
  }
  return t.tag === 3 ? n : null;
}
function ga(e) {
  if (e.tag === 13) {
    var t = e.memoizedState;
    if ((t === null && ((e = e.alternate), e !== null && (t = e.memoizedState)), t !== null))
      return t.dehydrated;
  }
  return null;
}
function _s(e) {
  if (bt(e) !== e) throw Error(_(188));
}
function Gd(e) {
  var t = e.alternate;
  if (!t) {
    if (((t = bt(e)), t === null)) throw Error(_(188));
    return t !== e ? null : e;
  }
  for (var n = e, r = t; ;) {
    var l = n.return;
    if (l === null) break;
    var o = l.alternate;
    if (o === null) {
      if (((r = l.return), r !== null)) {
        n = r;
        continue;
      }
      break;
    }
    if (l.child === o.child) {
      for (o = l.child; o;) {
        if (o === n) return (_s(l), e);
        if (o === r) return (_s(l), t);
        o = o.sibling;
      }
      throw Error(_(188));
    }
    if (n.return !== r.return) ((n = l), (r = o));
    else {
      for (var i = !1, s = l.child; s;) {
        if (s === n) {
          ((i = !0), (n = l), (r = o));
          break;
        }
        if (s === r) {
          ((i = !0), (r = l), (n = o));
          break;
        }
        s = s.sibling;
      }
      if (!i) {
        for (s = o.child; s;) {
          if (s === n) {
            ((i = !0), (n = o), (r = l));
            break;
          }
          if (s === r) {
            ((i = !0), (r = o), (n = l));
            break;
          }
          s = s.sibling;
        }
        if (!i) throw Error(_(189));
      }
    }
    if (n.alternate !== r) throw Error(_(190));
  }
  if (n.tag !== 3) throw Error(_(188));
  return n.stateNode.current === n ? e : t;
}
function ya(e) {
  return ((e = Gd(e)), e !== null ? wa(e) : null);
}
function wa(e) {
  if (e.tag === 5 || e.tag === 6) return e;
  for (e = e.child; e !== null;) {
    var t = wa(e);
    if (t !== null) return t;
    e = e.sibling;
  }
  return null;
}
var ka = Re.unstable_scheduleCallback,
  Es = Re.unstable_cancelCallback,
  Xd = Re.unstable_shouldYield,
  Zd = Re.unstable_requestPaint,
  ee = Re.unstable_now,
  bd = Re.unstable_getCurrentPriorityLevel,
  _i = Re.unstable_ImmediatePriority,
  xa = Re.unstable_UserBlockingPriority,
  tl = Re.unstable_NormalPriority,
  Jd = Re.unstable_LowPriority,
  Sa = Re.unstable_IdlePriority,
  El = null,
  nt = null;
function qd(e) {
  if (nt && typeof nt.onCommitFiberRoot == "function")
    try {
      nt.onCommitFiberRoot(El, e, void 0, (e.current.flags & 128) === 128);
    } catch {}
}
var Ge = Math.clz32 ? Math.clz32 : nf,
  ef = Math.log,
  tf = Math.LN2;
function nf(e) {
  return ((e >>>= 0), e === 0 ? 32 : (31 - ((ef(e) / tf) | 0)) | 0);
}
var Nr = 64,
  Cr = 4194304;
function Un(e) {
  switch (e & -e) {
    case 1:
      return 1;
    case 2:
      return 2;
    case 4:
      return 4;
    case 8:
      return 8;
    case 16:
      return 16;
    case 32:
      return 32;
    case 64:
    case 128:
    case 256:
    case 512:
    case 1024:
    case 2048:
    case 4096:
    case 8192:
    case 16384:
    case 32768:
    case 65536:
    case 131072:
    case 262144:
    case 524288:
    case 1048576:
    case 2097152:
      return e & 4194240;
    case 4194304:
    case 8388608:
    case 16777216:
    case 33554432:
    case 67108864:
      return e & 130023424;
    case 134217728:
      return 134217728;
    case 268435456:
      return 268435456;
    case 536870912:
      return 536870912;
    case 1073741824:
      return 1073741824;
    default:
      return e;
  }
}
function nl(e, t) {
  var n = e.pendingLanes;
  if (n === 0) return 0;
  var r = 0,
    l = e.suspendedLanes,
    o = e.pingedLanes,
    i = n & 268435455;
  if (i !== 0) {
    var s = i & ~l;
    s !== 0 ? (r = Un(s)) : ((o &= i), o !== 0 && (r = Un(o)));
  } else ((i = n & ~l), i !== 0 ? (r = Un(i)) : o !== 0 && (r = Un(o)));
  if (r === 0) return 0;
  if (
    t !== 0 &&
    t !== r &&
    !(t & l) &&
    ((l = r & -r), (o = t & -t), l >= o || (l === 16 && (o & 4194240) !== 0))
  )
    return t;
  if ((r & 4 && (r |= n & 16), (t = e.entangledLanes), t !== 0))
    for (e = e.entanglements, t &= r; 0 < t;) ((n = 31 - Ge(t)), (l = 1 << n), (r |= e[n]), (t &= ~l));
  return r;
}
function rf(e, t) {
  switch (e) {
    case 1:
    case 2:
    case 4:
      return t + 250;
    case 8:
    case 16:
    case 32:
    case 64:
    case 128:
    case 256:
    case 512:
    case 1024:
    case 2048:
    case 4096:
    case 8192:
    case 16384:
    case 32768:
    case 65536:
    case 131072:
    case 262144:
    case 524288:
    case 1048576:
    case 2097152:
      return t + 5e3;
    case 4194304:
    case 8388608:
    case 16777216:
    case 33554432:
    case 67108864:
      return -1;
    case 134217728:
    case 268435456:
    case 536870912:
    case 1073741824:
      return -1;
    default:
      return -1;
  }
}
function lf(e, t) {
  for (var n = e.suspendedLanes, r = e.pingedLanes, l = e.expirationTimes, o = e.pendingLanes; 0 < o;) {
    var i = 31 - Ge(o),
      s = 1 << i,
      a = l[i];
    (a === -1 ? (!(s & n) || s & r) && (l[i] = rf(s, t)) : a <= t && (e.expiredLanes |= s), (o &= ~s));
  }
}
function zo(e) {
  return ((e = e.pendingLanes & -1073741825), e !== 0 ? e : e & 1073741824 ? 1073741824 : 0);
}
function _a() {
  var e = Nr;
  return ((Nr <<= 1), !(Nr & 4194240) && (Nr = 64), e);
}
function Ql(e) {
  for (var t = [], n = 0; 31 > n; n++) t.push(e);
  return t;
}
function gr(e, t, n) {
  ((e.pendingLanes |= t),
    t !== 536870912 && ((e.suspendedLanes = 0), (e.pingedLanes = 0)),
    (e = e.eventTimes),
    (t = 31 - Ge(t)),
    (e[t] = n));
}
function of(e, t) {
  var n = e.pendingLanes & ~t;
  ((e.pendingLanes = t),
    (e.suspendedLanes = 0),
    (e.pingedLanes = 0),
    (e.expiredLanes &= t),
    (e.mutableReadLanes &= t),
    (e.entangledLanes &= t),
    (t = e.entanglements));
  var r = e.eventTimes;
  for (e = e.expirationTimes; 0 < n;) {
    var l = 31 - Ge(n),
      o = 1 << l;
    ((t[l] = 0), (r[l] = -1), (e[l] = -1), (n &= ~o));
  }
}
function Ei(e, t) {
  var n = (e.entangledLanes |= t);
  for (e = e.entanglements; n;) {
    var r = 31 - Ge(n),
      l = 1 << r;
    ((l & t) | (e[r] & t) && (e[r] |= t), (n &= ~l));
  }
}
var V = 0;
function Ea(e) {
  return ((e &= -e), 1 < e ? (4 < e ? (e & 268435455 ? 16 : 536870912) : 4) : 1);
}
var ja,
  ji,
  Na,
  Ca,
  Ta,
  Lo = !1,
  Tr = [],
  _t = null,
  Et = null,
  jt = null,
  nr = new Map(),
  rr = new Map(),
  wt = [],
  sf =
    "mousedown mouseup touchcancel touchend touchstart auxclick dblclick pointercancel pointerdown pointerup dragend dragstart drop compositionend compositionstart keydown keypress keyup input textInput copy cut paste click change contextmenu reset submit".split(
      " ",
    );
function js(e, t) {
  switch (e) {
    case "focusin":
    case "focusout":
      _t = null;
      break;
    case "dragenter":
    case "dragleave":
      Et = null;
      break;
    case "mouseover":
    case "mouseout":
      jt = null;
      break;
    case "pointerover":
    case "pointerout":
      nr.delete(t.pointerId);
      break;
    case "gotpointercapture":
    case "lostpointercapture":
      rr.delete(t.pointerId);
  }
}
function Ln(e, t, n, r, l, o) {
  return e === null || e.nativeEvent !== o
    ? ((e = { blockedOn: t, domEventName: n, eventSystemFlags: r, nativeEvent: o, targetContainers: [l] }),
      t !== null && ((t = wr(t)), t !== null && ji(t)),
      e)
    : ((e.eventSystemFlags |= r),
      (t = e.targetContainers),
      l !== null && t.indexOf(l) === -1 && t.push(l),
      e);
}
function uf(e, t, n, r, l) {
  switch (t) {
    case "focusin":
      return ((_t = Ln(_t, e, t, n, r, l)), !0);
    case "dragenter":
      return ((Et = Ln(Et, e, t, n, r, l)), !0);
    case "mouseover":
      return ((jt = Ln(jt, e, t, n, r, l)), !0);
    case "pointerover":
      var o = l.pointerId;
      return (nr.set(o, Ln(nr.get(o) || null, e, t, n, r, l)), !0);
    case "gotpointercapture":
      return ((o = l.pointerId), rr.set(o, Ln(rr.get(o) || null, e, t, n, r, l)), !0);
  }
  return !1;
}
function Pa(e) {
  var t = Bt(e.target);
  if (t !== null) {
    var n = bt(t);
    if (n !== null) {
      if (((t = n.tag), t === 13)) {
        if (((t = ga(n)), t !== null)) {
          ((e.blockedOn = t),
            Ta(e.priority, function () {
              Na(n);
            }));
          return;
        }
      } else if (t === 3 && n.stateNode.current.memoizedState.isDehydrated) {
        e.blockedOn = n.tag === 3 ? n.stateNode.containerInfo : null;
        return;
      }
    }
  }
  e.blockedOn = null;
}
function Ur(e) {
  if (e.blockedOn !== null) return !1;
  for (var t = e.targetContainers; 0 < t.length;) {
    var n = Ro(e.domEventName, e.eventSystemFlags, t[0], e.nativeEvent);
    if (n === null) {
      n = e.nativeEvent;
      var r = new n.constructor(n.type, n);
      ((Co = r), n.target.dispatchEvent(r), (Co = null));
    } else return ((t = wr(n)), t !== null && ji(t), (e.blockedOn = n), !1);
    t.shift();
  }
  return !0;
}
function Ns(e, t, n) {
  Ur(e) && n.delete(t);
}
function af() {
  ((Lo = !1),
    _t !== null && Ur(_t) && (_t = null),
    Et !== null && Ur(Et) && (Et = null),
    jt !== null && Ur(jt) && (jt = null),
    nr.forEach(Ns),
    rr.forEach(Ns));
}
function Rn(e, t) {
  e.blockedOn === t &&
    ((e.blockedOn = null), Lo || ((Lo = !0), Re.unstable_scheduleCallback(Re.unstable_NormalPriority, af)));
}
function lr(e) {
  function t(l) {
    return Rn(l, e);
  }
  if (0 < Tr.length) {
    Rn(Tr[0], e);
    for (var n = 1; n < Tr.length; n++) {
      var r = Tr[n];
      r.blockedOn === e && (r.blockedOn = null);
    }
  }
  for (
    _t !== null && Rn(_t, e),
      Et !== null && Rn(Et, e),
      jt !== null && Rn(jt, e),
      nr.forEach(t),
      rr.forEach(t),
      n = 0;
    n < wt.length;
    n++
  )
    ((r = wt[n]), r.blockedOn === e && (r.blockedOn = null));
  for (; 0 < wt.length && ((n = wt[0]), n.blockedOn === null);) (Pa(n), n.blockedOn === null && wt.shift());
}
var gn = ht.ReactCurrentBatchConfig,
  rl = !0;
function cf(e, t, n, r) {
  var l = V,
    o = gn.transition;
  gn.transition = null;
  try {
    ((V = 1), Ni(e, t, n, r));
  } finally {
    ((V = l), (gn.transition = o));
  }
}
function df(e, t, n, r) {
  var l = V,
    o = gn.transition;
  gn.transition = null;
  try {
    ((V = 4), Ni(e, t, n, r));
  } finally {
    ((V = l), (gn.transition = o));
  }
}
function Ni(e, t, n, r) {
  if (rl) {
    var l = Ro(e, t, n, r);
    if (l === null) (to(e, t, r, ll, n), js(e, r));
    else if (uf(l, e, t, n, r)) r.stopPropagation();
    else if ((js(e, r), t & 4 && -1 < sf.indexOf(e))) {
      for (; l !== null;) {
        var o = wr(l);
        if ((o !== null && ja(o), (o = Ro(e, t, n, r)), o === null && to(e, t, r, ll, n), o === l)) break;
        l = o;
      }
      l !== null && r.stopPropagation();
    } else to(e, t, r, null, n);
  }
}
var ll = null;
function Ro(e, t, n, r) {
  if (((ll = null), (e = Si(r)), (e = Bt(e)), e !== null))
    if (((t = bt(e)), t === null)) e = null;
    else if (((n = t.tag), n === 13)) {
      if (((e = ga(t)), e !== null)) return e;
      e = null;
    } else if (n === 3) {
      if (t.stateNode.current.memoizedState.isDehydrated)
        return t.tag === 3 ? t.stateNode.containerInfo : null;
      e = null;
    } else t !== e && (e = null);
  return ((ll = e), null);
}
function Ma(e) {
  switch (e) {
    case "cancel":
    case "click":
    case "close":
    case "contextmenu":
    case "copy":
    case "cut":
    case "auxclick":
    case "dblclick":
    case "dragend":
    case "dragstart":
    case "drop":
    case "focusin":
    case "focusout":
    case "input":
    case "invalid":
    case "keydown":
    case "keypress":
    case "keyup":
    case "mousedown":
    case "mouseup":
    case "paste":
    case "pause":
    case "play":
    case "pointercancel":
    case "pointerdown":
    case "pointerup":
    case "ratechange":
    case "reset":
    case "resize":
    case "seeked":
    case "submit":
    case "touchcancel":
    case "touchend":
    case "touchstart":
    case "volumechange":
    case "change":
    case "selectionchange":
    case "textInput":
    case "compositionstart":
    case "compositionend":
    case "compositionupdate":
    case "beforeblur":
    case "afterblur":
    case "beforeinput":
    case "blur":
    case "fullscreenchange":
    case "focus":
    case "hashchange":
    case "popstate":
    case "select":
    case "selectstart":
      return 1;
    case "drag":
    case "dragenter":
    case "dragexit":
    case "dragleave":
    case "dragover":
    case "mousemove":
    case "mouseout":
    case "mouseover":
    case "pointermove":
    case "pointerout":
    case "pointerover":
    case "scroll":
    case "toggle":
    case "touchmove":
    case "wheel":
    case "mouseenter":
    case "mouseleave":
    case "pointerenter":
    case "pointerleave":
      return 4;
    case "message":
      switch (bd()) {
        case _i:
          return 1;
        case xa:
          return 4;
        case tl:
        case Jd:
          return 16;
        case Sa:
          return 536870912;
        default:
          return 16;
      }
    default:
      return 16;
  }
}
var xt = null,
  Ci = null,
  Wr = null;
function za() {
  if (Wr) return Wr;
  var e,
    t = Ci,
    n = t.length,
    r,
    l = "value" in xt ? xt.value : xt.textContent,
    o = l.length;
  for (e = 0; e < n && t[e] === l[e]; e++);
  var i = n - e;
  for (r = 1; r <= i && t[n - r] === l[o - r]; r++);
  return (Wr = l.slice(e, 1 < r ? 1 - r : void 0));
}
function Hr(e) {
  var t = e.keyCode;
  return (
    "charCode" in e ? ((e = e.charCode), e === 0 && t === 13 && (e = 13)) : (e = t),
    e === 10 && (e = 13),
    32 <= e || e === 13 ? e : 0
  );
}
function Pr() {
  return !0;
}
function Cs() {
  return !1;
}
function Ie(e) {
  function t(n, r, l, o, i) {
    ((this._reactName = n),
      (this._targetInst = l),
      (this.type = r),
      (this.nativeEvent = o),
      (this.target = i),
      (this.currentTarget = null));
    for (var s in e) e.hasOwnProperty(s) && ((n = e[s]), (this[s] = n ? n(o) : o[s]));
    return (
      (this.isDefaultPrevented = (o.defaultPrevented != null ? o.defaultPrevented : o.returnValue === !1)
        ? Pr
        : Cs),
      (this.isPropagationStopped = Cs),
      this
    );
  }
  return (
    b(t.prototype, {
      preventDefault: function () {
        this.defaultPrevented = !0;
        var n = this.nativeEvent;
        n &&
          (n.preventDefault ? n.preventDefault() : typeof n.returnValue != "unknown" && (n.returnValue = !1),
          (this.isDefaultPrevented = Pr));
      },
      stopPropagation: function () {
        var n = this.nativeEvent;
        n &&
          (n.stopPropagation
            ? n.stopPropagation()
            : typeof n.cancelBubble != "unknown" && (n.cancelBubble = !0),
          (this.isPropagationStopped = Pr));
      },
      persist: function () {},
      isPersistent: Pr,
    }),
    t
  );
}
var Tn = {
    eventPhase: 0,
    bubbles: 0,
    cancelable: 0,
    timeStamp: function (e) {
      return e.timeStamp || Date.now();
    },
    defaultPrevented: 0,
    isTrusted: 0,
  },
  Ti = Ie(Tn),
  yr = b({}, Tn, { view: 0, detail: 0 }),
  ff = Ie(yr),
  Kl,
  Yl,
  Dn,
  jl = b({}, yr, {
    screenX: 0,
    screenY: 0,
    clientX: 0,
    clientY: 0,
    pageX: 0,
    pageY: 0,
    ctrlKey: 0,
    shiftKey: 0,
    altKey: 0,
    metaKey: 0,
    getModifierState: Pi,
    button: 0,
    buttons: 0,
    relatedTarget: function (e) {
      return e.relatedTarget === void 0
        ? e.fromElement === e.srcElement
          ? e.toElement
          : e.fromElement
        : e.relatedTarget;
    },
    movementX: function (e) {
      return "movementX" in e
        ? e.movementX
        : (e !== Dn &&
            (Dn && e.type === "mousemove"
              ? ((Kl = e.screenX - Dn.screenX), (Yl = e.screenY - Dn.screenY))
              : (Yl = Kl = 0),
            (Dn = e)),
          Kl);
    },
    movementY: function (e) {
      return "movementY" in e ? e.movementY : Yl;
    },
  }),
  Ts = Ie(jl),
  pf = b({}, jl, { dataTransfer: 0 }),
  mf = Ie(pf),
  hf = b({}, yr, { relatedTarget: 0 }),
  Gl = Ie(hf),
  vf = b({}, Tn, { animationName: 0, elapsedTime: 0, pseudoElement: 0 }),
  gf = Ie(vf),
  yf = b({}, Tn, {
    clipboardData: function (e) {
      return "clipboardData" in e ? e.clipboardData : window.clipboardData;
    },
  }),
  wf = Ie(yf),
  kf = b({}, Tn, { data: 0 }),
  Ps = Ie(kf),
  xf = {
    Esc: "Escape",
    Spacebar: " ",
    Left: "ArrowLeft",
    Up: "ArrowUp",
    Right: "ArrowRight",
    Down: "ArrowDown",
    Del: "Delete",
    Win: "OS",
    Menu: "ContextMenu",
    Apps: "ContextMenu",
    Scroll: "ScrollLock",
    MozPrintableKey: "Unidentified",
  },
  Sf = {
    8: "Backspace",
    9: "Tab",
    12: "Clear",
    13: "Enter",
    16: "Shift",
    17: "Control",
    18: "Alt",
    19: "Pause",
    20: "CapsLock",
    27: "Escape",
    32: " ",
    33: "PageUp",
    34: "PageDown",
    35: "End",
    36: "Home",
    37: "ArrowLeft",
    38: "ArrowUp",
    39: "ArrowRight",
    40: "ArrowDown",
    45: "Insert",
    46: "Delete",
    112: "F1",
    113: "F2",
    114: "F3",
    115: "F4",
    116: "F5",
    117: "F6",
    118: "F7",
    119: "F8",
    120: "F9",
    121: "F10",
    122: "F11",
    123: "F12",
    144: "NumLock",
    145: "ScrollLock",
    224: "Meta",
  },
  _f = { Alt: "altKey", Control: "ctrlKey", Meta: "metaKey", Shift: "shiftKey" };
function Ef(e) {
  var t = this.nativeEvent;
  return t.getModifierState ? t.getModifierState(e) : (e = _f[e]) ? !!t[e] : !1;
}
function Pi() {
  return Ef;
}
var jf = b({}, yr, {
    key: function (e) {
      if (e.key) {
        var t = xf[e.key] || e.key;
        if (t !== "Unidentified") return t;
      }
      return e.type === "keypress"
        ? ((e = Hr(e)), e === 13 ? "Enter" : String.fromCharCode(e))
        : e.type === "keydown" || e.type === "keyup"
          ? Sf[e.keyCode] || "Unidentified"
          : "";
    },
    code: 0,
    location: 0,
    ctrlKey: 0,
    shiftKey: 0,
    altKey: 0,
    metaKey: 0,
    repeat: 0,
    locale: 0,
    getModifierState: Pi,
    charCode: function (e) {
      return e.type === "keypress" ? Hr(e) : 0;
    },
    keyCode: function (e) {
      return e.type === "keydown" || e.type === "keyup" ? e.keyCode : 0;
    },
    which: function (e) {
      return e.type === "keypress" ? Hr(e) : e.type === "keydown" || e.type === "keyup" ? e.keyCode : 0;
    },
  }),
  Nf = Ie(jf),
  Cf = b({}, jl, {
    pointerId: 0,
    width: 0,
    height: 0,
    pressure: 0,
    tangentialPressure: 0,
    tiltX: 0,
    tiltY: 0,
    twist: 0,
    pointerType: 0,
    isPrimary: 0,
  }),
  Ms = Ie(Cf),
  Tf = b({}, yr, {
    touches: 0,
    targetTouches: 0,
    changedTouches: 0,
    altKey: 0,
    metaKey: 0,
    ctrlKey: 0,
    shiftKey: 0,
    getModifierState: Pi,
  }),
  Pf = Ie(Tf),
  Mf = b({}, Tn, { propertyName: 0, elapsedTime: 0, pseudoElement: 0 }),
  zf = Ie(Mf),
  Lf = b({}, jl, {
    deltaX: function (e) {
      return "deltaX" in e ? e.deltaX : "wheelDeltaX" in e ? -e.wheelDeltaX : 0;
    },
    deltaY: function (e) {
      return "deltaY" in e
        ? e.deltaY
        : "wheelDeltaY" in e
          ? -e.wheelDeltaY
          : "wheelDelta" in e
            ? -e.wheelDelta
            : 0;
    },
    deltaZ: 0,
    deltaMode: 0,
  }),
  Rf = Ie(Lf),
  Df = [9, 13, 27, 32],
  Mi = dt && "CompositionEvent" in window,
  Kn = null;
dt && "documentMode" in document && (Kn = document.documentMode);
var If = dt && "TextEvent" in window && !Kn,
  La = dt && (!Mi || (Kn && 8 < Kn && 11 >= Kn)),
  zs = " ",
  Ls = !1;
function Ra(e, t) {
  switch (e) {
    case "keyup":
      return Df.indexOf(t.keyCode) !== -1;
    case "keydown":
      return t.keyCode !== 229;
    case "keypress":
    case "mousedown":
    case "focusout":
      return !0;
    default:
      return !1;
  }
}
function Da(e) {
  return ((e = e.detail), typeof e == "object" && "data" in e ? e.data : null);
}
var rn = !1;
function Of(e, t) {
  switch (e) {
    case "compositionend":
      return Da(t);
    case "keypress":
      return t.which !== 32 ? null : ((Ls = !0), zs);
    case "textInput":
      return ((e = t.data), e === zs && Ls ? null : e);
    default:
      return null;
  }
}
function Ff(e, t) {
  if (rn)
    return e === "compositionend" || (!Mi && Ra(e, t))
      ? ((e = za()), (Wr = Ci = xt = null), (rn = !1), e)
      : null;
  switch (e) {
    case "paste":
      return null;
    case "keypress":
      if (!(t.ctrlKey || t.altKey || t.metaKey) || (t.ctrlKey && t.altKey)) {
        if (t.char && 1 < t.char.length) return t.char;
        if (t.which) return String.fromCharCode(t.which);
      }
      return null;
    case "compositionend":
      return La && t.locale !== "ko" ? null : t.data;
    default:
      return null;
  }
}
var $f = {
  color: !0,
  date: !0,
  datetime: !0,
  "datetime-local": !0,
  email: !0,
  month: !0,
  number: !0,
  password: !0,
  range: !0,
  search: !0,
  tel: !0,
  text: !0,
  time: !0,
  url: !0,
  week: !0,
};
function Rs(e) {
  var t = e && e.nodeName && e.nodeName.toLowerCase();
  return t === "input" ? !!$f[e.type] : t === "textarea";
}
function Ia(e, t, n, r) {
  (fa(r),
    (t = ol(t, "onChange")),
    0 < t.length && ((n = new Ti("onChange", "change", null, n, r)), e.push({ event: n, listeners: t })));
}
var Yn = null,
  or = null;
function Af(e) {
  Ka(e, 0);
}
function Nl(e) {
  var t = sn(e);
  if (oa(t)) return e;
}
function Bf(e, t) {
  if (e === "change") return t;
}
var Oa = !1;
if (dt) {
  var Xl;
  if (dt) {
    var Zl = "oninput" in document;
    if (!Zl) {
      var Ds = document.createElement("div");
      (Ds.setAttribute("oninput", "return;"), (Zl = typeof Ds.oninput == "function"));
    }
    Xl = Zl;
  } else Xl = !1;
  Oa = Xl && (!document.documentMode || 9 < document.documentMode);
}
function Is() {
  Yn && (Yn.detachEvent("onpropertychange", Fa), (or = Yn = null));
}
function Fa(e) {
  if (e.propertyName === "value" && Nl(or)) {
    var t = [];
    (Ia(t, or, e, Si(e)), va(Af, t));
  }
}
function Vf(e, t, n) {
  e === "focusin"
    ? (Is(), (Yn = t), (or = n), Yn.attachEvent("onpropertychange", Fa))
    : e === "focusout" && Is();
}
function Uf(e) {
  if (e === "selectionchange" || e === "keyup" || e === "keydown") return Nl(or);
}
function Wf(e, t) {
  if (e === "click") return Nl(t);
}
function Hf(e, t) {
  if (e === "input" || e === "change") return Nl(t);
}
function Qf(e, t) {
  return (e === t && (e !== 0 || 1 / e === 1 / t)) || (e !== e && t !== t);
}
var Ze = typeof Object.is == "function" ? Object.is : Qf;
function ir(e, t) {
  if (Ze(e, t)) return !0;
  if (typeof e != "object" || e === null || typeof t != "object" || t === null) return !1;
  var n = Object.keys(e),
    r = Object.keys(t);
  if (n.length !== r.length) return !1;
  for (r = 0; r < n.length; r++) {
    var l = n[r];
    if (!ho.call(t, l) || !Ze(e[l], t[l])) return !1;
  }
  return !0;
}
function Os(e) {
  for (; e && e.firstChild;) e = e.firstChild;
  return e;
}
function Fs(e, t) {
  var n = Os(e);
  e = 0;
  for (var r; n;) {
    if (n.nodeType === 3) {
      if (((r = e + n.textContent.length), e <= t && r >= t)) return { node: n, offset: t - e };
      e = r;
    }
    e: {
      for (; n;) {
        if (n.nextSibling) {
          n = n.nextSibling;
          break e;
        }
        n = n.parentNode;
      }
      n = void 0;
    }
    n = Os(n);
  }
}
function $a(e, t) {
  return e && t
    ? e === t
      ? !0
      : e && e.nodeType === 3
        ? !1
        : t && t.nodeType === 3
          ? $a(e, t.parentNode)
          : "contains" in e
            ? e.contains(t)
            : e.compareDocumentPosition
              ? !!(e.compareDocumentPosition(t) & 16)
              : !1
    : !1;
}
function Aa() {
  for (var e = window, t = Jr(); t instanceof e.HTMLIFrameElement;) {
    try {
      var n = typeof t.contentWindow.location.href == "string";
    } catch {
      n = !1;
    }
    if (n) e = t.contentWindow;
    else break;
    t = Jr(e.document);
  }
  return t;
}
function zi(e) {
  var t = e && e.nodeName && e.nodeName.toLowerCase();
  return (
    t &&
    ((t === "input" &&
      (e.type === "text" ||
        e.type === "search" ||
        e.type === "tel" ||
        e.type === "url" ||
        e.type === "password")) ||
      t === "textarea" ||
      e.contentEditable === "true")
  );
}
function Kf(e) {
  var t = Aa(),
    n = e.focusedElem,
    r = e.selectionRange;
  if (t !== n && n && n.ownerDocument && $a(n.ownerDocument.documentElement, n)) {
    if (r !== null && zi(n)) {
      if (((t = r.start), (e = r.end), e === void 0 && (e = t), "selectionStart" in n))
        ((n.selectionStart = t), (n.selectionEnd = Math.min(e, n.value.length)));
      else if (((e = ((t = n.ownerDocument || document) && t.defaultView) || window), e.getSelection)) {
        e = e.getSelection();
        var l = n.textContent.length,
          o = Math.min(r.start, l);
        ((r = r.end === void 0 ? o : Math.min(r.end, l)),
          !e.extend && o > r && ((l = r), (r = o), (o = l)),
          (l = Fs(n, o)));
        var i = Fs(n, r);
        l &&
          i &&
          (e.rangeCount !== 1 ||
            e.anchorNode !== l.node ||
            e.anchorOffset !== l.offset ||
            e.focusNode !== i.node ||
            e.focusOffset !== i.offset) &&
          ((t = t.createRange()),
          t.setStart(l.node, l.offset),
          e.removeAllRanges(),
          o > r ? (e.addRange(t), e.extend(i.node, i.offset)) : (t.setEnd(i.node, i.offset), e.addRange(t)));
      }
    }
    for (t = [], e = n; (e = e.parentNode);)
      e.nodeType === 1 && t.push({ element: e, left: e.scrollLeft, top: e.scrollTop });
    for (typeof n.focus == "function" && n.focus(), n = 0; n < t.length; n++)
      ((e = t[n]), (e.element.scrollLeft = e.left), (e.element.scrollTop = e.top));
  }
}
var Yf = dt && "documentMode" in document && 11 >= document.documentMode,
  ln = null,
  Do = null,
  Gn = null,
  Io = !1;
function $s(e, t, n) {
  var r = n.window === n ? n.document : n.nodeType === 9 ? n : n.ownerDocument;
  Io ||
    ln == null ||
    ln !== Jr(r) ||
    ((r = ln),
    "selectionStart" in r && zi(r)
      ? (r = { start: r.selectionStart, end: r.selectionEnd })
      : ((r = ((r.ownerDocument && r.ownerDocument.defaultView) || window).getSelection()),
        (r = {
          anchorNode: r.anchorNode,
          anchorOffset: r.anchorOffset,
          focusNode: r.focusNode,
          focusOffset: r.focusOffset,
        })),
    (Gn && ir(Gn, r)) ||
      ((Gn = r),
      (r = ol(Do, "onSelect")),
      0 < r.length &&
        ((t = new Ti("onSelect", "select", null, t, n)),
        e.push({ event: t, listeners: r }),
        (t.target = ln))));
}
function Mr(e, t) {
  var n = {};
  return (
    (n[e.toLowerCase()] = t.toLowerCase()),
    (n["Webkit" + e] = "webkit" + t),
    (n["Moz" + e] = "moz" + t),
    n
  );
}
var on = {
    animationend: Mr("Animation", "AnimationEnd"),
    animationiteration: Mr("Animation", "AnimationIteration"),
    animationstart: Mr("Animation", "AnimationStart"),
    transitionend: Mr("Transition", "TransitionEnd"),
  },
  bl = {},
  Ba = {};
dt &&
  ((Ba = document.createElement("div").style),
  "AnimationEvent" in window ||
    (delete on.animationend.animation,
    delete on.animationiteration.animation,
    delete on.animationstart.animation),
  "TransitionEvent" in window || delete on.transitionend.transition);
function Cl(e) {
  if (bl[e]) return bl[e];
  if (!on[e]) return e;
  var t = on[e],
    n;
  for (n in t) if (t.hasOwnProperty(n) && n in Ba) return (bl[e] = t[n]);
  return e;
}
var Va = Cl("animationend"),
  Ua = Cl("animationiteration"),
  Wa = Cl("animationstart"),
  Ha = Cl("transitionend"),
  Qa = new Map(),
  As =
    "abort auxClick cancel canPlay canPlayThrough click close contextMenu copy cut drag dragEnd dragEnter dragExit dragLeave dragOver dragStart drop durationChange emptied encrypted ended error gotPointerCapture input invalid keyDown keyPress keyUp load loadedData loadedMetadata loadStart lostPointerCapture mouseDown mouseMove mouseOut mouseOver mouseUp paste pause play playing pointerCancel pointerDown pointerMove pointerOut pointerOver pointerUp progress rateChange reset resize seeked seeking stalled submit suspend timeUpdate touchCancel touchEnd touchStart volumeChange scroll toggle touchMove waiting wheel".split(
      " ",
    );
function Rt(e, t) {
  (Qa.set(e, t), Zt(t, [e]));
}
for (var Jl = 0; Jl < As.length; Jl++) {
  var ql = As[Jl],
    Gf = ql.toLowerCase(),
    Xf = ql[0].toUpperCase() + ql.slice(1);
  Rt(Gf, "on" + Xf);
}
Rt(Va, "onAnimationEnd");
Rt(Ua, "onAnimationIteration");
Rt(Wa, "onAnimationStart");
Rt("dblclick", "onDoubleClick");
Rt("focusin", "onFocus");
Rt("focusout", "onBlur");
Rt(Ha, "onTransitionEnd");
kn("onMouseEnter", ["mouseout", "mouseover"]);
kn("onMouseLeave", ["mouseout", "mouseover"]);
kn("onPointerEnter", ["pointerout", "pointerover"]);
kn("onPointerLeave", ["pointerout", "pointerover"]);
Zt("onChange", "change click focusin focusout input keydown keyup selectionchange".split(" "));
Zt(
  "onSelect",
  "focusout contextmenu dragend focusin keydown keyup mousedown mouseup selectionchange".split(" "),
);
Zt("onBeforeInput", ["compositionend", "keypress", "textInput", "paste"]);
Zt("onCompositionEnd", "compositionend focusout keydown keypress keyup mousedown".split(" "));
Zt("onCompositionStart", "compositionstart focusout keydown keypress keyup mousedown".split(" "));
Zt("onCompositionUpdate", "compositionupdate focusout keydown keypress keyup mousedown".split(" "));
var Wn =
    "abort canplay canplaythrough durationchange emptied encrypted ended error loadeddata loadedmetadata loadstart pause play playing progress ratechange resize seeked seeking stalled suspend timeupdate volumechange waiting".split(
      " ",
    ),
  Zf = new Set("cancel close invalid load scroll toggle".split(" ").concat(Wn));
function Bs(e, t, n) {
  var r = e.type || "unknown-event";
  ((e.currentTarget = n), Yd(r, t, void 0, e), (e.currentTarget = null));
}
function Ka(e, t) {
  t = (t & 4) !== 0;
  for (var n = 0; n < e.length; n++) {
    var r = e[n],
      l = r.event;
    r = r.listeners;
    e: {
      var o = void 0;
      if (t)
        for (var i = r.length - 1; 0 <= i; i--) {
          var s = r[i],
            a = s.instance,
            d = s.currentTarget;
          if (((s = s.listener), a !== o && l.isPropagationStopped())) break e;
          (Bs(l, s, d), (o = a));
        }
      else
        for (i = 0; i < r.length; i++) {
          if (
            ((s = r[i]),
            (a = s.instance),
            (d = s.currentTarget),
            (s = s.listener),
            a !== o && l.isPropagationStopped())
          )
            break e;
          (Bs(l, s, d), (o = a));
        }
    }
  }
  if (el) throw ((e = Mo), (el = !1), (Mo = null), e);
}
function K(e, t) {
  var n = t[Bo];
  n === void 0 && (n = t[Bo] = new Set());
  var r = e + "__bubble";
  n.has(r) || (Ya(t, e, 2, !1), n.add(r));
}
function eo(e, t, n) {
  var r = 0;
  (t && (r |= 4), Ya(n, e, r, t));
}
var zr = "_reactListening" + Math.random().toString(36).slice(2);
function sr(e) {
  if (!e[zr]) {
    ((e[zr] = !0),
      ea.forEach(function (n) {
        n !== "selectionchange" && (Zf.has(n) || eo(n, !1, e), eo(n, !0, e));
      }));
    var t = e.nodeType === 9 ? e : e.ownerDocument;
    t === null || t[zr] || ((t[zr] = !0), eo("selectionchange", !1, t));
  }
}
function Ya(e, t, n, r) {
  switch (Ma(t)) {
    case 1:
      var l = cf;
      break;
    case 4:
      l = df;
      break;
    default:
      l = Ni;
  }
  ((n = l.bind(null, t, n, e)),
    (l = void 0),
    !Po || (t !== "touchstart" && t !== "touchmove" && t !== "wheel") || (l = !0),
    r
      ? l !== void 0
        ? e.addEventListener(t, n, { capture: !0, passive: l })
        : e.addEventListener(t, n, !0)
      : l !== void 0
        ? e.addEventListener(t, n, { passive: l })
        : e.addEventListener(t, n, !1));
}
function to(e, t, n, r, l) {
  var o = r;
  if (!(t & 1) && !(t & 2) && r !== null)
    e: for (;;) {
      if (r === null) return;
      var i = r.tag;
      if (i === 3 || i === 4) {
        var s = r.stateNode.containerInfo;
        if (s === l || (s.nodeType === 8 && s.parentNode === l)) break;
        if (i === 4)
          for (i = r.return; i !== null;) {
            var a = i.tag;
            if (
              (a === 3 || a === 4) &&
              ((a = i.stateNode.containerInfo), a === l || (a.nodeType === 8 && a.parentNode === l))
            )
              return;
            i = i.return;
          }
        for (; s !== null;) {
          if (((i = Bt(s)), i === null)) return;
          if (((a = i.tag), a === 5 || a === 6)) {
            r = o = i;
            continue e;
          }
          s = s.parentNode;
        }
      }
      r = r.return;
    }
  va(function () {
    var d = o,
      g = Si(n),
      v = [];
    e: {
      var m = Qa.get(e);
      if (m !== void 0) {
        var w = Ti,
          y = e;
        switch (e) {
          case "keypress":
            if (Hr(n) === 0) break e;
          case "keydown":
          case "keyup":
            w = Nf;
            break;
          case "focusin":
            ((y = "focus"), (w = Gl));
            break;
          case "focusout":
            ((y = "blur"), (w = Gl));
            break;
          case "beforeblur":
          case "afterblur":
            w = Gl;
            break;
          case "click":
            if (n.button === 2) break e;
          case "auxclick":
          case "dblclick":
          case "mousedown":
          case "mousemove":
          case "mouseup":
          case "mouseout":
          case "mouseover":
          case "contextmenu":
            w = Ts;
            break;
          case "drag":
          case "dragend":
          case "dragenter":
          case "dragexit":
          case "dragleave":
          case "dragover":
          case "dragstart":
          case "drop":
            w = mf;
            break;
          case "touchcancel":
          case "touchend":
          case "touchmove":
          case "touchstart":
            w = Pf;
            break;
          case Va:
          case Ua:
          case Wa:
            w = gf;
            break;
          case Ha:
            w = zf;
            break;
          case "scroll":
            w = ff;
            break;
          case "wheel":
            w = Rf;
            break;
          case "copy":
          case "cut":
          case "paste":
            w = wf;
            break;
          case "gotpointercapture":
          case "lostpointercapture":
          case "pointercancel":
          case "pointerdown":
          case "pointermove":
          case "pointerout":
          case "pointerover":
          case "pointerup":
            w = Ms;
        }
        var k = (t & 4) !== 0,
          L = !k && e === "scroll",
          f = k ? (m !== null ? m + "Capture" : null) : m;
        k = [];
        for (var c = d, p; c !== null;) {
          p = c;
          var h = p.stateNode;
          if (
            (p.tag === 5 &&
              h !== null &&
              ((p = h), f !== null && ((h = tr(c, f)), h != null && k.push(ur(c, h, p)))),
            L)
          )
            break;
          c = c.return;
        }
        0 < k.length && ((m = new w(m, y, null, n, g)), v.push({ event: m, listeners: k }));
      }
    }
    if (!(t & 7)) {
      e: {
        if (
          ((m = e === "mouseover" || e === "pointerover"),
          (w = e === "mouseout" || e === "pointerout"),
          m && n !== Co && (y = n.relatedTarget || n.fromElement) && (Bt(y) || y[ft]))
        )
          break e;
        if (
          (w || m) &&
          ((m = g.window === g ? g : (m = g.ownerDocument) ? m.defaultView || m.parentWindow : window),
          w
            ? ((y = n.relatedTarget || n.toElement),
              (w = d),
              (y = y ? Bt(y) : null),
              y !== null && ((L = bt(y)), y !== L || (y.tag !== 5 && y.tag !== 6)) && (y = null))
            : ((w = null), (y = d)),
          w !== y)
        ) {
          if (
            ((k = Ts),
            (h = "onMouseLeave"),
            (f = "onMouseEnter"),
            (c = "mouse"),
            (e === "pointerout" || e === "pointerover") &&
              ((k = Ms), (h = "onPointerLeave"), (f = "onPointerEnter"), (c = "pointer")),
            (L = w == null ? m : sn(w)),
            (p = y == null ? m : sn(y)),
            (m = new k(h, c + "leave", w, n, g)),
            (m.target = L),
            (m.relatedTarget = p),
            (h = null),
            Bt(g) === d &&
              ((k = new k(f, c + "enter", y, n, g)), (k.target = p), (k.relatedTarget = L), (h = k)),
            (L = h),
            w && y)
          )
            t: {
              for (k = w, f = y, c = 0, p = k; p; p = qt(p)) c++;
              for (p = 0, h = f; h; h = qt(h)) p++;
              for (; 0 < c - p;) ((k = qt(k)), c--);
              for (; 0 < p - c;) ((f = qt(f)), p--);
              for (; c--;) {
                if (k === f || (f !== null && k === f.alternate)) break t;
                ((k = qt(k)), (f = qt(f)));
              }
              k = null;
            }
          else k = null;
          (w !== null && Vs(v, m, w, k, !1), y !== null && L !== null && Vs(v, L, y, k, !0));
        }
      }
      e: {
        if (
          ((m = d ? sn(d) : window),
          (w = m.nodeName && m.nodeName.toLowerCase()),
          w === "select" || (w === "input" && m.type === "file"))
        )
          var E = Bf;
        else if (Rs(m))
          if (Oa) E = Hf;
          else {
            E = Uf;
            var j = Vf;
          }
        else
          (w = m.nodeName) &&
            w.toLowerCase() === "input" &&
            (m.type === "checkbox" || m.type === "radio") &&
            (E = Wf);
        if (E && (E = E(e, d))) {
          Ia(v, E, n, g);
          break e;
        }
        (j && j(e, m, d),
          e === "focusout" &&
            (j = m._wrapperState) &&
            j.controlled &&
            m.type === "number" &&
            So(m, "number", m.value));
      }
      switch (((j = d ? sn(d) : window), e)) {
        case "focusin":
          (Rs(j) || j.contentEditable === "true") && ((ln = j), (Do = d), (Gn = null));
          break;
        case "focusout":
          Gn = Do = ln = null;
          break;
        case "mousedown":
          Io = !0;
          break;
        case "contextmenu":
        case "mouseup":
        case "dragend":
          ((Io = !1), $s(v, n, g));
          break;
        case "selectionchange":
          if (Yf) break;
        case "keydown":
        case "keyup":
          $s(v, n, g);
      }
      var S;
      if (Mi)
        e: {
          switch (e) {
            case "compositionstart":
              var N = "onCompositionStart";
              break e;
            case "compositionend":
              N = "onCompositionEnd";
              break e;
            case "compositionupdate":
              N = "onCompositionUpdate";
              break e;
          }
          N = void 0;
        }
      else
        rn
          ? Ra(e, n) && (N = "onCompositionEnd")
          : e === "keydown" && n.keyCode === 229 && (N = "onCompositionStart");
      (N &&
        (La &&
          n.locale !== "ko" &&
          (rn || N !== "onCompositionStart"
            ? N === "onCompositionEnd" && rn && (S = za())
            : ((xt = g), (Ci = "value" in xt ? xt.value : xt.textContent), (rn = !0))),
        (j = ol(d, N)),
        0 < j.length &&
          ((N = new Ps(N, e, null, n, g)),
          v.push({ event: N, listeners: j }),
          S ? (N.data = S) : ((S = Da(n)), S !== null && (N.data = S)))),
        (S = If ? Of(e, n) : Ff(e, n)) &&
          ((d = ol(d, "onBeforeInput")),
          0 < d.length &&
            ((g = new Ps("onBeforeInput", "beforeinput", null, n, g)),
            v.push({ event: g, listeners: d }),
            (g.data = S))));
    }
    Ka(v, t);
  });
}
function ur(e, t, n) {
  return { instance: e, listener: t, currentTarget: n };
}
function ol(e, t) {
  for (var n = t + "Capture", r = []; e !== null;) {
    var l = e,
      o = l.stateNode;
    (l.tag === 5 &&
      o !== null &&
      ((l = o),
      (o = tr(e, n)),
      o != null && r.unshift(ur(e, o, l)),
      (o = tr(e, t)),
      o != null && r.push(ur(e, o, l))),
      (e = e.return));
  }
  return r;
}
function qt(e) {
  if (e === null) return null;
  do e = e.return;
  while (e && e.tag !== 5);
  return e || null;
}
function Vs(e, t, n, r, l) {
  for (var o = t._reactName, i = []; n !== null && n !== r;) {
    var s = n,
      a = s.alternate,
      d = s.stateNode;
    if (a !== null && a === r) break;
    (s.tag === 5 &&
      d !== null &&
      ((s = d),
      l
        ? ((a = tr(n, o)), a != null && i.unshift(ur(n, a, s)))
        : l || ((a = tr(n, o)), a != null && i.push(ur(n, a, s)))),
      (n = n.return));
  }
  i.length !== 0 && e.push({ event: t, listeners: i });
}
var bf = /\r\n?/g,
  Jf = /\u0000|\uFFFD/g;
function Us(e) {
  return (typeof e == "string" ? e : "" + e)
    .replace(
      bf,
      `
`,
    )
    .replace(Jf, "");
}
function Lr(e, t, n) {
  if (((t = Us(t)), Us(e) !== t && n)) throw Error(_(425));
}
function il() {}
var Oo = null,
  Fo = null;
function $o(e, t) {
  return (
    e === "textarea" ||
    e === "noscript" ||
    typeof t.children == "string" ||
    typeof t.children == "number" ||
    (typeof t.dangerouslySetInnerHTML == "object" &&
      t.dangerouslySetInnerHTML !== null &&
      t.dangerouslySetInnerHTML.__html != null)
  );
}
var Ao = typeof setTimeout == "function" ? setTimeout : void 0,
  qf = typeof clearTimeout == "function" ? clearTimeout : void 0,
  Ws = typeof Promise == "function" ? Promise : void 0,
  ep =
    typeof queueMicrotask == "function"
      ? queueMicrotask
      : typeof Ws < "u"
        ? function (e) {
            return Ws.resolve(null).then(e).catch(tp);
          }
        : Ao;
function tp(e) {
  setTimeout(function () {
    throw e;
  });
}
function no(e, t) {
  var n = t,
    r = 0;
  do {
    var l = n.nextSibling;
    if ((e.removeChild(n), l && l.nodeType === 8))
      if (((n = l.data), n === "/$")) {
        if (r === 0) {
          (e.removeChild(l), lr(t));
          return;
        }
        r--;
      } else (n !== "$" && n !== "$?" && n !== "$!") || r++;
    n = l;
  } while (n);
  lr(t);
}
function Nt(e) {
  for (; e != null; e = e.nextSibling) {
    var t = e.nodeType;
    if (t === 1 || t === 3) break;
    if (t === 8) {
      if (((t = e.data), t === "$" || t === "$!" || t === "$?")) break;
      if (t === "/$") return null;
    }
  }
  return e;
}
function Hs(e) {
  e = e.previousSibling;
  for (var t = 0; e;) {
    if (e.nodeType === 8) {
      var n = e.data;
      if (n === "$" || n === "$!" || n === "$?") {
        if (t === 0) return e;
        t--;
      } else n === "/$" && t++;
    }
    e = e.previousSibling;
  }
  return null;
}
var Pn = Math.random().toString(36).slice(2),
  tt = "__reactFiber$" + Pn,
  ar = "__reactProps$" + Pn,
  ft = "__reactContainer$" + Pn,
  Bo = "__reactEvents$" + Pn,
  np = "__reactListeners$" + Pn,
  rp = "__reactHandles$" + Pn;
function Bt(e) {
  var t = e[tt];
  if (t) return t;
  for (var n = e.parentNode; n;) {
    if ((t = n[ft] || n[tt])) {
      if (((n = t.alternate), t.child !== null || (n !== null && n.child !== null)))
        for (e = Hs(e); e !== null;) {
          if ((n = e[tt])) return n;
          e = Hs(e);
        }
      return t;
    }
    ((e = n), (n = e.parentNode));
  }
  return null;
}
function wr(e) {
  return ((e = e[tt] || e[ft]), !e || (e.tag !== 5 && e.tag !== 6 && e.tag !== 13 && e.tag !== 3) ? null : e);
}
function sn(e) {
  if (e.tag === 5 || e.tag === 6) return e.stateNode;
  throw Error(_(33));
}
function Tl(e) {
  return e[ar] || null;
}
var Vo = [],
  un = -1;
function Dt(e) {
  return { current: e };
}
function Y(e) {
  0 > un || ((e.current = Vo[un]), (Vo[un] = null), un--);
}
function Q(e, t) {
  (un++, (Vo[un] = e.current), (e.current = t));
}
var Lt = {},
  me = Dt(Lt),
  Ee = Dt(!1),
  Qt = Lt;
function xn(e, t) {
  var n = e.type.contextTypes;
  if (!n) return Lt;
  var r = e.stateNode;
  if (r && r.__reactInternalMemoizedUnmaskedChildContext === t)
    return r.__reactInternalMemoizedMaskedChildContext;
  var l = {},
    o;
  for (o in n) l[o] = t[o];
  return (
    r &&
      ((e = e.stateNode),
      (e.__reactInternalMemoizedUnmaskedChildContext = t),
      (e.__reactInternalMemoizedMaskedChildContext = l)),
    l
  );
}
function je(e) {
  return ((e = e.childContextTypes), e != null);
}
function sl() {
  (Y(Ee), Y(me));
}
function Qs(e, t, n) {
  if (me.current !== Lt) throw Error(_(168));
  (Q(me, t), Q(Ee, n));
}
function Ga(e, t, n) {
  var r = e.stateNode;
  if (((t = t.childContextTypes), typeof r.getChildContext != "function")) return n;
  r = r.getChildContext();
  for (var l in r) if (!(l in t)) throw Error(_(108, Bd(e) || "Unknown", l));
  return b({}, n, r);
}
function ul(e) {
  return (
    (e = ((e = e.stateNode) && e.__reactInternalMemoizedMergedChildContext) || Lt),
    (Qt = me.current),
    Q(me, e),
    Q(Ee, Ee.current),
    !0
  );
}
function Ks(e, t, n) {
  var r = e.stateNode;
  if (!r) throw Error(_(169));
  (n
    ? ((e = Ga(e, t, Qt)), (r.__reactInternalMemoizedMergedChildContext = e), Y(Ee), Y(me), Q(me, e))
    : Y(Ee),
    Q(Ee, n));
}
var st = null,
  Pl = !1,
  ro = !1;
function Xa(e) {
  st === null ? (st = [e]) : st.push(e);
}
function lp(e) {
  ((Pl = !0), Xa(e));
}
function It() {
  if (!ro && st !== null) {
    ro = !0;
    var e = 0,
      t = V;
    try {
      var n = st;
      for (V = 1; e < n.length; e++) {
        var r = n[e];
        do r = r(!0);
        while (r !== null);
      }
      ((st = null), (Pl = !1));
    } catch (l) {
      throw (st !== null && (st = st.slice(e + 1)), ka(_i, It), l);
    } finally {
      ((V = t), (ro = !1));
    }
  }
  return null;
}
var an = [],
  cn = 0,
  al = null,
  cl = 0,
  Oe = [],
  Fe = 0,
  Kt = null,
  ut = 1,
  at = "";
function $t(e, t) {
  ((an[cn++] = cl), (an[cn++] = al), (al = e), (cl = t));
}
function Za(e, t, n) {
  ((Oe[Fe++] = ut), (Oe[Fe++] = at), (Oe[Fe++] = Kt), (Kt = e));
  var r = ut;
  e = at;
  var l = 32 - Ge(r) - 1;
  ((r &= ~(1 << l)), (n += 1));
  var o = 32 - Ge(t) + l;
  if (30 < o) {
    var i = l - (l % 5);
    ((o = (r & ((1 << i) - 1)).toString(32)),
      (r >>= i),
      (l -= i),
      (ut = (1 << (32 - Ge(t) + l)) | (n << l) | r),
      (at = o + e));
  } else ((ut = (1 << o) | (n << l) | r), (at = e));
}
function Li(e) {
  e.return !== null && ($t(e, 1), Za(e, 1, 0));
}
function Ri(e) {
  for (; e === al;) ((al = an[--cn]), (an[cn] = null), (cl = an[--cn]), (an[cn] = null));
  for (; e === Kt;)
    ((Kt = Oe[--Fe]), (Oe[Fe] = null), (at = Oe[--Fe]), (Oe[Fe] = null), (ut = Oe[--Fe]), (Oe[Fe] = null));
}
var Le = null,
  ze = null,
  G = !1,
  Ye = null;
function ba(e, t) {
  var n = Ae(5, null, null, 0);
  ((n.elementType = "DELETED"),
    (n.stateNode = t),
    (n.return = e),
    (t = e.deletions),
    t === null ? ((e.deletions = [n]), (e.flags |= 16)) : t.push(n));
}
function Ys(e, t) {
  switch (e.tag) {
    case 5:
      var n = e.type;
      return (
        (t = t.nodeType !== 1 || n.toLowerCase() !== t.nodeName.toLowerCase() ? null : t),
        t !== null ? ((e.stateNode = t), (Le = e), (ze = Nt(t.firstChild)), !0) : !1
      );
    case 6:
      return (
        (t = e.pendingProps === "" || t.nodeType !== 3 ? null : t),
        t !== null ? ((e.stateNode = t), (Le = e), (ze = null), !0) : !1
      );
    case 13:
      return (
        (t = t.nodeType !== 8 ? null : t),
        t !== null
          ? ((n = Kt !== null ? { id: ut, overflow: at } : null),
            (e.memoizedState = { dehydrated: t, treeContext: n, retryLane: 1073741824 }),
            (n = Ae(18, null, null, 0)),
            (n.stateNode = t),
            (n.return = e),
            (e.child = n),
            (Le = e),
            (ze = null),
            !0)
          : !1
      );
    default:
      return !1;
  }
}
function Uo(e) {
  return (e.mode & 1) !== 0 && (e.flags & 128) === 0;
}
function Wo(e) {
  if (G) {
    var t = ze;
    if (t) {
      var n = t;
      if (!Ys(e, t)) {
        if (Uo(e)) throw Error(_(418));
        t = Nt(n.nextSibling);
        var r = Le;
        t && Ys(e, t) ? ba(r, n) : ((e.flags = (e.flags & -4097) | 2), (G = !1), (Le = e));
      }
    } else {
      if (Uo(e)) throw Error(_(418));
      ((e.flags = (e.flags & -4097) | 2), (G = !1), (Le = e));
    }
  }
}
function Gs(e) {
  for (e = e.return; e !== null && e.tag !== 5 && e.tag !== 3 && e.tag !== 13;) e = e.return;
  Le = e;
}
function Rr(e) {
  if (e !== Le) return !1;
  if (!G) return (Gs(e), (G = !0), !1);
  var t;
  if (
    ((t = e.tag !== 3) &&
      !(t = e.tag !== 5) &&
      ((t = e.type), (t = t !== "head" && t !== "body" && !$o(e.type, e.memoizedProps))),
    t && (t = ze))
  ) {
    if (Uo(e)) throw (Ja(), Error(_(418)));
    for (; t;) (ba(e, t), (t = Nt(t.nextSibling)));
  }
  if ((Gs(e), e.tag === 13)) {
    if (((e = e.memoizedState), (e = e !== null ? e.dehydrated : null), !e)) throw Error(_(317));
    e: {
      for (e = e.nextSibling, t = 0; e;) {
        if (e.nodeType === 8) {
          var n = e.data;
          if (n === "/$") {
            if (t === 0) {
              ze = Nt(e.nextSibling);
              break e;
            }
            t--;
          } else (n !== "$" && n !== "$!" && n !== "$?") || t++;
        }
        e = e.nextSibling;
      }
      ze = null;
    }
  } else ze = Le ? Nt(e.stateNode.nextSibling) : null;
  return !0;
}
function Ja() {
  for (var e = ze; e;) e = Nt(e.nextSibling);
}
function Sn() {
  ((ze = Le = null), (G = !1));
}
function Di(e) {
  Ye === null ? (Ye = [e]) : Ye.push(e);
}
var op = ht.ReactCurrentBatchConfig;
function In(e, t, n) {
  if (((e = n.ref), e !== null && typeof e != "function" && typeof e != "object")) {
    if (n._owner) {
      if (((n = n._owner), n)) {
        if (n.tag !== 1) throw Error(_(309));
        var r = n.stateNode;
      }
      if (!r) throw Error(_(147, e));
      var l = r,
        o = "" + e;
      return t !== null && t.ref !== null && typeof t.ref == "function" && t.ref._stringRef === o
        ? t.ref
        : ((t = function (i) {
            var s = l.refs;
            i === null ? delete s[o] : (s[o] = i);
          }),
          (t._stringRef = o),
          t);
    }
    if (typeof e != "string") throw Error(_(284));
    if (!n._owner) throw Error(_(290, e));
  }
  return e;
}
function Dr(e, t) {
  throw (
    (e = Object.prototype.toString.call(t)),
    Error(_(31, e === "[object Object]" ? "object with keys {" + Object.keys(t).join(", ") + "}" : e))
  );
}
function Xs(e) {
  var t = e._init;
  return t(e._payload);
}
function qa(e) {
  function t(f, c) {
    if (e) {
      var p = f.deletions;
      p === null ? ((f.deletions = [c]), (f.flags |= 16)) : p.push(c);
    }
  }
  function n(f, c) {
    if (!e) return null;
    for (; c !== null;) (t(f, c), (c = c.sibling));
    return null;
  }
  function r(f, c) {
    for (f = new Map(); c !== null;) (c.key !== null ? f.set(c.key, c) : f.set(c.index, c), (c = c.sibling));
    return f;
  }
  function l(f, c) {
    return ((f = Mt(f, c)), (f.index = 0), (f.sibling = null), f);
  }
  function o(f, c, p) {
    return (
      (f.index = p),
      e
        ? ((p = f.alternate),
          p !== null ? ((p = p.index), p < c ? ((f.flags |= 2), c) : p) : ((f.flags |= 2), c))
        : ((f.flags |= 1048576), c)
    );
  }
  function i(f) {
    return (e && f.alternate === null && (f.flags |= 2), f);
  }
  function s(f, c, p, h) {
    return c === null || c.tag !== 6
      ? ((c = co(p, f.mode, h)), (c.return = f), c)
      : ((c = l(c, p)), (c.return = f), c);
  }
  function a(f, c, p, h) {
    var E = p.type;
    return E === nn
      ? g(f, c, p.props.children, h, p.key)
      : c !== null &&
          (c.elementType === E ||
            (typeof E == "object" && E !== null && E.$$typeof === gt && Xs(E) === c.type))
        ? ((h = l(c, p.props)), (h.ref = In(f, c, p)), (h.return = f), h)
        : ((h = br(p.type, p.key, p.props, null, f.mode, h)), (h.ref = In(f, c, p)), (h.return = f), h);
  }
  function d(f, c, p, h) {
    return c === null ||
      c.tag !== 4 ||
      c.stateNode.containerInfo !== p.containerInfo ||
      c.stateNode.implementation !== p.implementation
      ? ((c = fo(p, f.mode, h)), (c.return = f), c)
      : ((c = l(c, p.children || [])), (c.return = f), c);
  }
  function g(f, c, p, h, E) {
    return c === null || c.tag !== 7
      ? ((c = Ht(p, f.mode, h, E)), (c.return = f), c)
      : ((c = l(c, p)), (c.return = f), c);
  }
  function v(f, c, p) {
    if ((typeof c == "string" && c !== "") || typeof c == "number")
      return ((c = co("" + c, f.mode, p)), (c.return = f), c);
    if (typeof c == "object" && c !== null) {
      switch (c.$$typeof) {
        case _r:
          return (
            (p = br(c.type, c.key, c.props, null, f.mode, p)),
            (p.ref = In(f, null, c)),
            (p.return = f),
            p
          );
        case tn:
          return ((c = fo(c, f.mode, p)), (c.return = f), c);
        case gt:
          var h = c._init;
          return v(f, h(c._payload), p);
      }
      if (Vn(c) || Mn(c)) return ((c = Ht(c, f.mode, p, null)), (c.return = f), c);
      Dr(f, c);
    }
    return null;
  }
  function m(f, c, p, h) {
    var E = c !== null ? c.key : null;
    if ((typeof p == "string" && p !== "") || typeof p == "number")
      return E !== null ? null : s(f, c, "" + p, h);
    if (typeof p == "object" && p !== null) {
      switch (p.$$typeof) {
        case _r:
          return p.key === E ? a(f, c, p, h) : null;
        case tn:
          return p.key === E ? d(f, c, p, h) : null;
        case gt:
          return ((E = p._init), m(f, c, E(p._payload), h));
      }
      if (Vn(p) || Mn(p)) return E !== null ? null : g(f, c, p, h, null);
      Dr(f, p);
    }
    return null;
  }
  function w(f, c, p, h, E) {
    if ((typeof h == "string" && h !== "") || typeof h == "number")
      return ((f = f.get(p) || null), s(c, f, "" + h, E));
    if (typeof h == "object" && h !== null) {
      switch (h.$$typeof) {
        case _r:
          return ((f = f.get(h.key === null ? p : h.key) || null), a(c, f, h, E));
        case tn:
          return ((f = f.get(h.key === null ? p : h.key) || null), d(c, f, h, E));
        case gt:
          var j = h._init;
          return w(f, c, p, j(h._payload), E);
      }
      if (Vn(h) || Mn(h)) return ((f = f.get(p) || null), g(c, f, h, E, null));
      Dr(c, h);
    }
    return null;
  }
  function y(f, c, p, h) {
    for (var E = null, j = null, S = c, N = (c = 0), D = null; S !== null && N < p.length; N++) {
      S.index > N ? ((D = S), (S = null)) : (D = S.sibling);
      var M = m(f, S, p[N], h);
      if (M === null) {
        S === null && (S = D);
        break;
      }
      (e && S && M.alternate === null && t(f, S),
        (c = o(M, c, N)),
        j === null ? (E = M) : (j.sibling = M),
        (j = M),
        (S = D));
    }
    if (N === p.length) return (n(f, S), G && $t(f, N), E);
    if (S === null) {
      for (; N < p.length; N++)
        ((S = v(f, p[N], h)),
          S !== null && ((c = o(S, c, N)), j === null ? (E = S) : (j.sibling = S), (j = S)));
      return (G && $t(f, N), E);
    }
    for (S = r(f, S); N < p.length; N++)
      ((D = w(S, f, N, p[N], h)),
        D !== null &&
          (e && D.alternate !== null && S.delete(D.key === null ? N : D.key),
          (c = o(D, c, N)),
          j === null ? (E = D) : (j.sibling = D),
          (j = D)));
    return (
      e &&
        S.forEach(function (O) {
          return t(f, O);
        }),
      G && $t(f, N),
      E
    );
  }
  function k(f, c, p, h) {
    var E = Mn(p);
    if (typeof E != "function") throw Error(_(150));
    if (((p = E.call(p)), p == null)) throw Error(_(151));
    for (
      var j = (E = null), S = c, N = (c = 0), D = null, M = p.next();
      S !== null && !M.done;
      N++, M = p.next()
    ) {
      S.index > N ? ((D = S), (S = null)) : (D = S.sibling);
      var O = m(f, S, M.value, h);
      if (O === null) {
        S === null && (S = D);
        break;
      }
      (e && S && O.alternate === null && t(f, S),
        (c = o(O, c, N)),
        j === null ? (E = O) : (j.sibling = O),
        (j = O),
        (S = D));
    }
    if (M.done) return (n(f, S), G && $t(f, N), E);
    if (S === null) {
      for (; !M.done; N++, M = p.next())
        ((M = v(f, M.value, h)),
          M !== null && ((c = o(M, c, N)), j === null ? (E = M) : (j.sibling = M), (j = M)));
      return (G && $t(f, N), E);
    }
    for (S = r(f, S); !M.done; N++, M = p.next())
      ((M = w(S, f, N, M.value, h)),
        M !== null &&
          (e && M.alternate !== null && S.delete(M.key === null ? N : M.key),
          (c = o(M, c, N)),
          j === null ? (E = M) : (j.sibling = M),
          (j = M)));
    return (
      e &&
        S.forEach(function (H) {
          return t(f, H);
        }),
      G && $t(f, N),
      E
    );
  }
  function L(f, c, p, h) {
    if (
      (typeof p == "object" && p !== null && p.type === nn && p.key === null && (p = p.props.children),
      typeof p == "object" && p !== null)
    ) {
      switch (p.$$typeof) {
        case _r:
          e: {
            for (var E = p.key, j = c; j !== null;) {
              if (j.key === E) {
                if (((E = p.type), E === nn)) {
                  if (j.tag === 7) {
                    (n(f, j.sibling), (c = l(j, p.props.children)), (c.return = f), (f = c));
                    break e;
                  }
                } else if (
                  j.elementType === E ||
                  (typeof E == "object" && E !== null && E.$$typeof === gt && Xs(E) === j.type)
                ) {
                  (n(f, j.sibling), (c = l(j, p.props)), (c.ref = In(f, j, p)), (c.return = f), (f = c));
                  break e;
                }
                n(f, j);
                break;
              } else t(f, j);
              j = j.sibling;
            }
            p.type === nn
              ? ((c = Ht(p.props.children, f.mode, h, p.key)), (c.return = f), (f = c))
              : ((h = br(p.type, p.key, p.props, null, f.mode, h)),
                (h.ref = In(f, c, p)),
                (h.return = f),
                (f = h));
          }
          return i(f);
        case tn:
          e: {
            for (j = p.key; c !== null;) {
              if (c.key === j)
                if (
                  c.tag === 4 &&
                  c.stateNode.containerInfo === p.containerInfo &&
                  c.stateNode.implementation === p.implementation
                ) {
                  (n(f, c.sibling), (c = l(c, p.children || [])), (c.return = f), (f = c));
                  break e;
                } else {
                  n(f, c);
                  break;
                }
              else t(f, c);
              c = c.sibling;
            }
            ((c = fo(p, f.mode, h)), (c.return = f), (f = c));
          }
          return i(f);
        case gt:
          return ((j = p._init), L(f, c, j(p._payload), h));
      }
      if (Vn(p)) return y(f, c, p, h);
      if (Mn(p)) return k(f, c, p, h);
      Dr(f, p);
    }
    return (typeof p == "string" && p !== "") || typeof p == "number"
      ? ((p = "" + p),
        c !== null && c.tag === 6
          ? (n(f, c.sibling), (c = l(c, p)), (c.return = f), (f = c))
          : (n(f, c), (c = co(p, f.mode, h)), (c.return = f), (f = c)),
        i(f))
      : n(f, c);
  }
  return L;
}
var _n = qa(!0),
  ec = qa(!1),
  dl = Dt(null),
  fl = null,
  dn = null,
  Ii = null;
function Oi() {
  Ii = dn = fl = null;
}
function Fi(e) {
  var t = dl.current;
  (Y(dl), (e._currentValue = t));
}
function Ho(e, t, n) {
  for (; e !== null;) {
    var r = e.alternate;
    if (
      ((e.childLanes & t) !== t
        ? ((e.childLanes |= t), r !== null && (r.childLanes |= t))
        : r !== null && (r.childLanes & t) !== t && (r.childLanes |= t),
      e === n)
    )
      break;
    e = e.return;
  }
}
function yn(e, t) {
  ((fl = e),
    (Ii = dn = null),
    (e = e.dependencies),
    e !== null && e.firstContext !== null && (e.lanes & t && (_e = !0), (e.firstContext = null)));
}
function Ve(e) {
  var t = e._currentValue;
  if (Ii !== e)
    if (((e = { context: e, memoizedValue: t, next: null }), dn === null)) {
      if (fl === null) throw Error(_(308));
      ((dn = e), (fl.dependencies = { lanes: 0, firstContext: e }));
    } else dn = dn.next = e;
  return t;
}
var Vt = null;
function $i(e) {
  Vt === null ? (Vt = [e]) : Vt.push(e);
}
function tc(e, t, n, r) {
  var l = t.interleaved;
  return (
    l === null ? ((n.next = n), $i(t)) : ((n.next = l.next), (l.next = n)),
    (t.interleaved = n),
    pt(e, r)
  );
}
function pt(e, t) {
  e.lanes |= t;
  var n = e.alternate;
  for (n !== null && (n.lanes |= t), n = e, e = e.return; e !== null;)
    ((e.childLanes |= t), (n = e.alternate), n !== null && (n.childLanes |= t), (n = e), (e = e.return));
  return n.tag === 3 ? n.stateNode : null;
}
var yt = !1;
function Ai(e) {
  e.updateQueue = {
    baseState: e.memoizedState,
    firstBaseUpdate: null,
    lastBaseUpdate: null,
    shared: { pending: null, interleaved: null, lanes: 0 },
    effects: null,
  };
}
function nc(e, t) {
  ((e = e.updateQueue),
    t.updateQueue === e &&
      (t.updateQueue = {
        baseState: e.baseState,
        firstBaseUpdate: e.firstBaseUpdate,
        lastBaseUpdate: e.lastBaseUpdate,
        shared: e.shared,
        effects: e.effects,
      }));
}
function ct(e, t) {
  return { eventTime: e, lane: t, tag: 0, payload: null, callback: null, next: null };
}
function Ct(e, t, n) {
  var r = e.updateQueue;
  if (r === null) return null;
  if (((r = r.shared), A & 2)) {
    var l = r.pending;
    return (l === null ? (t.next = t) : ((t.next = l.next), (l.next = t)), (r.pending = t), pt(e, n));
  }
  return (
    (l = r.interleaved),
    l === null ? ((t.next = t), $i(r)) : ((t.next = l.next), (l.next = t)),
    (r.interleaved = t),
    pt(e, n)
  );
}
function Qr(e, t, n) {
  if (((t = t.updateQueue), t !== null && ((t = t.shared), (n & 4194240) !== 0))) {
    var r = t.lanes;
    ((r &= e.pendingLanes), (n |= r), (t.lanes = n), Ei(e, n));
  }
}
function Zs(e, t) {
  var n = e.updateQueue,
    r = e.alternate;
  if (r !== null && ((r = r.updateQueue), n === r)) {
    var l = null,
      o = null;
    if (((n = n.firstBaseUpdate), n !== null)) {
      do {
        var i = {
          eventTime: n.eventTime,
          lane: n.lane,
          tag: n.tag,
          payload: n.payload,
          callback: n.callback,
          next: null,
        };
        (o === null ? (l = o = i) : (o = o.next = i), (n = n.next));
      } while (n !== null);
      o === null ? (l = o = t) : (o = o.next = t);
    } else l = o = t;
    ((n = {
      baseState: r.baseState,
      firstBaseUpdate: l,
      lastBaseUpdate: o,
      shared: r.shared,
      effects: r.effects,
    }),
      (e.updateQueue = n));
    return;
  }
  ((e = n.lastBaseUpdate), e === null ? (n.firstBaseUpdate = t) : (e.next = t), (n.lastBaseUpdate = t));
}
function pl(e, t, n, r) {
  var l = e.updateQueue;
  yt = !1;
  var o = l.firstBaseUpdate,
    i = l.lastBaseUpdate,
    s = l.shared.pending;
  if (s !== null) {
    l.shared.pending = null;
    var a = s,
      d = a.next;
    ((a.next = null), i === null ? (o = d) : (i.next = d), (i = a));
    var g = e.alternate;
    g !== null &&
      ((g = g.updateQueue),
      (s = g.lastBaseUpdate),
      s !== i && (s === null ? (g.firstBaseUpdate = d) : (s.next = d), (g.lastBaseUpdate = a)));
  }
  if (o !== null) {
    var v = l.baseState;
    ((i = 0), (g = d = a = null), (s = o));
    do {
      var m = s.lane,
        w = s.eventTime;
      if ((r & m) === m) {
        g !== null &&
          (g = g.next =
            { eventTime: w, lane: 0, tag: s.tag, payload: s.payload, callback: s.callback, next: null });
        e: {
          var y = e,
            k = s;
          switch (((m = t), (w = n), k.tag)) {
            case 1:
              if (((y = k.payload), typeof y == "function")) {
                v = y.call(w, v, m);
                break e;
              }
              v = y;
              break e;
            case 3:
              y.flags = (y.flags & -65537) | 128;
            case 0:
              if (((y = k.payload), (m = typeof y == "function" ? y.call(w, v, m) : y), m == null)) break e;
              v = b({}, v, m);
              break e;
            case 2:
              yt = !0;
          }
        }
        s.callback !== null &&
          s.lane !== 0 &&
          ((e.flags |= 64), (m = l.effects), m === null ? (l.effects = [s]) : m.push(s));
      } else
        ((w = { eventTime: w, lane: m, tag: s.tag, payload: s.payload, callback: s.callback, next: null }),
          g === null ? ((d = g = w), (a = v)) : (g = g.next = w),
          (i |= m));
      if (((s = s.next), s === null)) {
        if (((s = l.shared.pending), s === null)) break;
        ((m = s), (s = m.next), (m.next = null), (l.lastBaseUpdate = m), (l.shared.pending = null));
      }
    } while (!0);
    if (
      (g === null && (a = v),
      (l.baseState = a),
      (l.firstBaseUpdate = d),
      (l.lastBaseUpdate = g),
      (t = l.shared.interleaved),
      t !== null)
    ) {
      l = t;
      do ((i |= l.lane), (l = l.next));
      while (l !== t);
    } else o === null && (l.shared.lanes = 0);
    ((Gt |= i), (e.lanes = i), (e.memoizedState = v));
  }
}
function bs(e, t, n) {
  if (((e = t.effects), (t.effects = null), e !== null))
    for (t = 0; t < e.length; t++) {
      var r = e[t],
        l = r.callback;
      if (l !== null) {
        if (((r.callback = null), (r = n), typeof l != "function")) throw Error(_(191, l));
        l.call(r);
      }
    }
}
var kr = {},
  rt = Dt(kr),
  cr = Dt(kr),
  dr = Dt(kr);
function Ut(e) {
  if (e === kr) throw Error(_(174));
  return e;
}
function Bi(e, t) {
  switch ((Q(dr, t), Q(cr, e), Q(rt, kr), (e = t.nodeType), e)) {
    case 9:
    case 11:
      t = (t = t.documentElement) ? t.namespaceURI : Eo(null, "");
      break;
    default:
      ((e = e === 8 ? t.parentNode : t), (t = e.namespaceURI || null), (e = e.tagName), (t = Eo(t, e)));
  }
  (Y(rt), Q(rt, t));
}
function En() {
  (Y(rt), Y(cr), Y(dr));
}
function rc(e) {
  Ut(dr.current);
  var t = Ut(rt.current),
    n = Eo(t, e.type);
  t !== n && (Q(cr, e), Q(rt, n));
}
function Vi(e) {
  cr.current === e && (Y(rt), Y(cr));
}
var X = Dt(0);
function ml(e) {
  for (var t = e; t !== null;) {
    if (t.tag === 13) {
      var n = t.memoizedState;
      if (n !== null && ((n = n.dehydrated), n === null || n.data === "$?" || n.data === "$!")) return t;
    } else if (t.tag === 19 && t.memoizedProps.revealOrder !== void 0) {
      if (t.flags & 128) return t;
    } else if (t.child !== null) {
      ((t.child.return = t), (t = t.child));
      continue;
    }
    if (t === e) break;
    for (; t.sibling === null;) {
      if (t.return === null || t.return === e) return null;
      t = t.return;
    }
    ((t.sibling.return = t.return), (t = t.sibling));
  }
  return null;
}
var lo = [];
function Ui() {
  for (var e = 0; e < lo.length; e++) lo[e]._workInProgressVersionPrimary = null;
  lo.length = 0;
}
var Kr = ht.ReactCurrentDispatcher,
  oo = ht.ReactCurrentBatchConfig,
  Yt = 0,
  Z = null,
  ne = null,
  oe = null,
  hl = !1,
  Xn = !1,
  fr = 0,
  ip = 0;
function de() {
  throw Error(_(321));
}
function Wi(e, t) {
  if (t === null) return !1;
  for (var n = 0; n < t.length && n < e.length; n++) if (!Ze(e[n], t[n])) return !1;
  return !0;
}
function Hi(e, t, n, r, l, o) {
  if (
    ((Yt = o),
    (Z = t),
    (t.memoizedState = null),
    (t.updateQueue = null),
    (t.lanes = 0),
    (Kr.current = e === null || e.memoizedState === null ? cp : dp),
    (e = n(r, l)),
    Xn)
  ) {
    o = 0;
    do {
      if (((Xn = !1), (fr = 0), 25 <= o)) throw Error(_(301));
      ((o += 1), (oe = ne = null), (t.updateQueue = null), (Kr.current = fp), (e = n(r, l)));
    } while (Xn);
  }
  if (
    ((Kr.current = vl), (t = ne !== null && ne.next !== null), (Yt = 0), (oe = ne = Z = null), (hl = !1), t)
  )
    throw Error(_(300));
  return e;
}
function Qi() {
  var e = fr !== 0;
  return ((fr = 0), e);
}
function et() {
  var e = { memoizedState: null, baseState: null, baseQueue: null, queue: null, next: null };
  return (oe === null ? (Z.memoizedState = oe = e) : (oe = oe.next = e), oe);
}
function Ue() {
  if (ne === null) {
    var e = Z.alternate;
    e = e !== null ? e.memoizedState : null;
  } else e = ne.next;
  var t = oe === null ? Z.memoizedState : oe.next;
  if (t !== null) ((oe = t), (ne = e));
  else {
    if (e === null) throw Error(_(310));
    ((ne = e),
      (e = {
        memoizedState: ne.memoizedState,
        baseState: ne.baseState,
        baseQueue: ne.baseQueue,
        queue: ne.queue,
        next: null,
      }),
      oe === null ? (Z.memoizedState = oe = e) : (oe = oe.next = e));
  }
  return oe;
}
function pr(e, t) {
  return typeof t == "function" ? t(e) : t;
}
function io(e) {
  var t = Ue(),
    n = t.queue;
  if (n === null) throw Error(_(311));
  n.lastRenderedReducer = e;
  var r = ne,
    l = r.baseQueue,
    o = n.pending;
  if (o !== null) {
    if (l !== null) {
      var i = l.next;
      ((l.next = o.next), (o.next = i));
    }
    ((r.baseQueue = l = o), (n.pending = null));
  }
  if (l !== null) {
    ((o = l.next), (r = r.baseState));
    var s = (i = null),
      a = null,
      d = o;
    do {
      var g = d.lane;
      if ((Yt & g) === g)
        (a !== null &&
          (a = a.next =
            {
              lane: 0,
              action: d.action,
              hasEagerState: d.hasEagerState,
              eagerState: d.eagerState,
              next: null,
            }),
          (r = d.hasEagerState ? d.eagerState : e(r, d.action)));
      else {
        var v = {
          lane: g,
          action: d.action,
          hasEagerState: d.hasEagerState,
          eagerState: d.eagerState,
          next: null,
        };
        (a === null ? ((s = a = v), (i = r)) : (a = a.next = v), (Z.lanes |= g), (Gt |= g));
      }
      d = d.next;
    } while (d !== null && d !== o);
    (a === null ? (i = r) : (a.next = s),
      Ze(r, t.memoizedState) || (_e = !0),
      (t.memoizedState = r),
      (t.baseState = i),
      (t.baseQueue = a),
      (n.lastRenderedState = r));
  }
  if (((e = n.interleaved), e !== null)) {
    l = e;
    do ((o = l.lane), (Z.lanes |= o), (Gt |= o), (l = l.next));
    while (l !== e);
  } else l === null && (n.lanes = 0);
  return [t.memoizedState, n.dispatch];
}
function so(e) {
  var t = Ue(),
    n = t.queue;
  if (n === null) throw Error(_(311));
  n.lastRenderedReducer = e;
  var r = n.dispatch,
    l = n.pending,
    o = t.memoizedState;
  if (l !== null) {
    n.pending = null;
    var i = (l = l.next);
    do ((o = e(o, i.action)), (i = i.next));
    while (i !== l);
    (Ze(o, t.memoizedState) || (_e = !0),
      (t.memoizedState = o),
      t.baseQueue === null && (t.baseState = o),
      (n.lastRenderedState = o));
  }
  return [o, r];
}
function lc() {}
function oc(e, t) {
  var n = Z,
    r = Ue(),
    l = t(),
    o = !Ze(r.memoizedState, l);
  if (
    (o && ((r.memoizedState = l), (_e = !0)),
    (r = r.queue),
    Ki(uc.bind(null, n, r, e), [e]),
    r.getSnapshot !== t || o || (oe !== null && oe.memoizedState.tag & 1))
  ) {
    if (((n.flags |= 2048), mr(9, sc.bind(null, n, r, l, t), void 0, null), ie === null)) throw Error(_(349));
    Yt & 30 || ic(n, t, l);
  }
  return l;
}
function ic(e, t, n) {
  ((e.flags |= 16384),
    (e = { getSnapshot: t, value: n }),
    (t = Z.updateQueue),
    t === null
      ? ((t = { lastEffect: null, stores: null }), (Z.updateQueue = t), (t.stores = [e]))
      : ((n = t.stores), n === null ? (t.stores = [e]) : n.push(e)));
}
function sc(e, t, n, r) {
  ((t.value = n), (t.getSnapshot = r), ac(t) && cc(e));
}
function uc(e, t, n) {
  return n(function () {
    ac(t) && cc(e);
  });
}
function ac(e) {
  var t = e.getSnapshot;
  e = e.value;
  try {
    var n = t();
    return !Ze(e, n);
  } catch {
    return !0;
  }
}
function cc(e) {
  var t = pt(e, 1);
  t !== null && Xe(t, e, 1, -1);
}
function Js(e) {
  var t = et();
  return (
    typeof e == "function" && (e = e()),
    (t.memoizedState = t.baseState = e),
    (e = {
      pending: null,
      interleaved: null,
      lanes: 0,
      dispatch: null,
      lastRenderedReducer: pr,
      lastRenderedState: e,
    }),
    (t.queue = e),
    (e = e.dispatch = ap.bind(null, Z, e)),
    [t.memoizedState, e]
  );
}
function mr(e, t, n, r) {
  return (
    (e = { tag: e, create: t, destroy: n, deps: r, next: null }),
    (t = Z.updateQueue),
    t === null
      ? ((t = { lastEffect: null, stores: null }), (Z.updateQueue = t), (t.lastEffect = e.next = e))
      : ((n = t.lastEffect),
        n === null
          ? (t.lastEffect = e.next = e)
          : ((r = n.next), (n.next = e), (e.next = r), (t.lastEffect = e))),
    e
  );
}
function dc() {
  return Ue().memoizedState;
}
function Yr(e, t, n, r) {
  var l = et();
  ((Z.flags |= e), (l.memoizedState = mr(1 | t, n, void 0, r === void 0 ? null : r)));
}
function Ml(e, t, n, r) {
  var l = Ue();
  r = r === void 0 ? null : r;
  var o = void 0;
  if (ne !== null) {
    var i = ne.memoizedState;
    if (((o = i.destroy), r !== null && Wi(r, i.deps))) {
      l.memoizedState = mr(t, n, o, r);
      return;
    }
  }
  ((Z.flags |= e), (l.memoizedState = mr(1 | t, n, o, r)));
}
function qs(e, t) {
  return Yr(8390656, 8, e, t);
}
function Ki(e, t) {
  return Ml(2048, 8, e, t);
}
function fc(e, t) {
  return Ml(4, 2, e, t);
}
function pc(e, t) {
  return Ml(4, 4, e, t);
}
function mc(e, t) {
  if (typeof t == "function")
    return (
      (e = e()),
      t(e),
      function () {
        t(null);
      }
    );
  if (t != null)
    return (
      (e = e()),
      (t.current = e),
      function () {
        t.current = null;
      }
    );
}
function hc(e, t, n) {
  return ((n = n != null ? n.concat([e]) : null), Ml(4, 4, mc.bind(null, t, e), n));
}
function Yi() {}
function vc(e, t) {
  var n = Ue();
  t = t === void 0 ? null : t;
  var r = n.memoizedState;
  return r !== null && t !== null && Wi(t, r[1]) ? r[0] : ((n.memoizedState = [e, t]), e);
}
function gc(e, t) {
  var n = Ue();
  t = t === void 0 ? null : t;
  var r = n.memoizedState;
  return r !== null && t !== null && Wi(t, r[1]) ? r[0] : ((e = e()), (n.memoizedState = [e, t]), e);
}
function yc(e, t, n) {
  return Yt & 21
    ? (Ze(n, t) || ((n = _a()), (Z.lanes |= n), (Gt |= n), (e.baseState = !0)), t)
    : (e.baseState && ((e.baseState = !1), (_e = !0)), (e.memoizedState = n));
}
function sp(e, t) {
  var n = V;
  ((V = n !== 0 && 4 > n ? n : 4), e(!0));
  var r = oo.transition;
  oo.transition = {};
  try {
    (e(!1), t());
  } finally {
    ((V = n), (oo.transition = r));
  }
}
function wc() {
  return Ue().memoizedState;
}
function up(e, t, n) {
  var r = Pt(e);
  if (((n = { lane: r, action: n, hasEagerState: !1, eagerState: null, next: null }), kc(e))) xc(t, n);
  else if (((n = tc(e, t, n, r)), n !== null)) {
    var l = ye();
    (Xe(n, e, r, l), Sc(n, t, r));
  }
}
function ap(e, t, n) {
  var r = Pt(e),
    l = { lane: r, action: n, hasEagerState: !1, eagerState: null, next: null };
  if (kc(e)) xc(t, l);
  else {
    var o = e.alternate;
    if (e.lanes === 0 && (o === null || o.lanes === 0) && ((o = t.lastRenderedReducer), o !== null))
      try {
        var i = t.lastRenderedState,
          s = o(i, n);
        if (((l.hasEagerState = !0), (l.eagerState = s), Ze(s, i))) {
          var a = t.interleaved;
          (a === null ? ((l.next = l), $i(t)) : ((l.next = a.next), (a.next = l)), (t.interleaved = l));
          return;
        }
      } catch {
      } finally {
      }
    ((n = tc(e, t, l, r)), n !== null && ((l = ye()), Xe(n, e, r, l), Sc(n, t, r)));
  }
}
function kc(e) {
  var t = e.alternate;
  return e === Z || (t !== null && t === Z);
}
function xc(e, t) {
  Xn = hl = !0;
  var n = e.pending;
  (n === null ? (t.next = t) : ((t.next = n.next), (n.next = t)), (e.pending = t));
}
function Sc(e, t, n) {
  if (n & 4194240) {
    var r = t.lanes;
    ((r &= e.pendingLanes), (n |= r), (t.lanes = n), Ei(e, n));
  }
}
var vl = {
    readContext: Ve,
    useCallback: de,
    useContext: de,
    useEffect: de,
    useImperativeHandle: de,
    useInsertionEffect: de,
    useLayoutEffect: de,
    useMemo: de,
    useReducer: de,
    useRef: de,
    useState: de,
    useDebugValue: de,
    useDeferredValue: de,
    useTransition: de,
    useMutableSource: de,
    useSyncExternalStore: de,
    useId: de,
    unstable_isNewReconciler: !1,
  },
  cp = {
    readContext: Ve,
    useCallback: function (e, t) {
      return ((et().memoizedState = [e, t === void 0 ? null : t]), e);
    },
    useContext: Ve,
    useEffect: qs,
    useImperativeHandle: function (e, t, n) {
      return ((n = n != null ? n.concat([e]) : null), Yr(4194308, 4, mc.bind(null, t, e), n));
    },
    useLayoutEffect: function (e, t) {
      return Yr(4194308, 4, e, t);
    },
    useInsertionEffect: function (e, t) {
      return Yr(4, 2, e, t);
    },
    useMemo: function (e, t) {
      var n = et();
      return ((t = t === void 0 ? null : t), (e = e()), (n.memoizedState = [e, t]), e);
    },
    useReducer: function (e, t, n) {
      var r = et();
      return (
        (t = n !== void 0 ? n(t) : t),
        (r.memoizedState = r.baseState = t),
        (e = {
          pending: null,
          interleaved: null,
          lanes: 0,
          dispatch: null,
          lastRenderedReducer: e,
          lastRenderedState: t,
        }),
        (r.queue = e),
        (e = e.dispatch = up.bind(null, Z, e)),
        [r.memoizedState, e]
      );
    },
    useRef: function (e) {
      var t = et();
      return ((e = { current: e }), (t.memoizedState = e));
    },
    useState: Js,
    useDebugValue: Yi,
    useDeferredValue: function (e) {
      return (et().memoizedState = e);
    },
    useTransition: function () {
      var e = Js(!1),
        t = e[0];
      return ((e = sp.bind(null, e[1])), (et().memoizedState = e), [t, e]);
    },
    useMutableSource: function () {},
    useSyncExternalStore: function (e, t, n) {
      var r = Z,
        l = et();
      if (G) {
        if (n === void 0) throw Error(_(407));
        n = n();
      } else {
        if (((n = t()), ie === null)) throw Error(_(349));
        Yt & 30 || ic(r, t, n);
      }
      l.memoizedState = n;
      var o = { value: n, getSnapshot: t };
      return (
        (l.queue = o),
        qs(uc.bind(null, r, o, e), [e]),
        (r.flags |= 2048),
        mr(9, sc.bind(null, r, o, n, t), void 0, null),
        n
      );
    },
    useId: function () {
      var e = et(),
        t = ie.identifierPrefix;
      if (G) {
        var n = at,
          r = ut;
        ((n = (r & ~(1 << (32 - Ge(r) - 1))).toString(32) + n),
          (t = ":" + t + "R" + n),
          (n = fr++),
          0 < n && (t += "H" + n.toString(32)),
          (t += ":"));
      } else ((n = ip++), (t = ":" + t + "r" + n.toString(32) + ":"));
      return (e.memoizedState = t);
    },
    unstable_isNewReconciler: !1,
  },
  dp = {
    readContext: Ve,
    useCallback: vc,
    useContext: Ve,
    useEffect: Ki,
    useImperativeHandle: hc,
    useInsertionEffect: fc,
    useLayoutEffect: pc,
    useMemo: gc,
    useReducer: io,
    useRef: dc,
    useState: function () {
      return io(pr);
    },
    useDebugValue: Yi,
    useDeferredValue: function (e) {
      var t = Ue();
      return yc(t, ne.memoizedState, e);
    },
    useTransition: function () {
      var e = io(pr)[0],
        t = Ue().memoizedState;
      return [e, t];
    },
    useMutableSource: lc,
    useSyncExternalStore: oc,
    useId: wc,
    unstable_isNewReconciler: !1,
  },
  fp = {
    readContext: Ve,
    useCallback: vc,
    useContext: Ve,
    useEffect: Ki,
    useImperativeHandle: hc,
    useInsertionEffect: fc,
    useLayoutEffect: pc,
    useMemo: gc,
    useReducer: so,
    useRef: dc,
    useState: function () {
      return so(pr);
    },
    useDebugValue: Yi,
    useDeferredValue: function (e) {
      var t = Ue();
      return ne === null ? (t.memoizedState = e) : yc(t, ne.memoizedState, e);
    },
    useTransition: function () {
      var e = so(pr)[0],
        t = Ue().memoizedState;
      return [e, t];
    },
    useMutableSource: lc,
    useSyncExternalStore: oc,
    useId: wc,
    unstable_isNewReconciler: !1,
  };
function Qe(e, t) {
  if (e && e.defaultProps) {
    ((t = b({}, t)), (e = e.defaultProps));
    for (var n in e) t[n] === void 0 && (t[n] = e[n]);
    return t;
  }
  return t;
}
function Qo(e, t, n, r) {
  ((t = e.memoizedState),
    (n = n(r, t)),
    (n = n == null ? t : b({}, t, n)),
    (e.memoizedState = n),
    e.lanes === 0 && (e.updateQueue.baseState = n));
}
var zl = {
  isMounted: function (e) {
    return (e = e._reactInternals) ? bt(e) === e : !1;
  },
  enqueueSetState: function (e, t, n) {
    e = e._reactInternals;
    var r = ye(),
      l = Pt(e),
      o = ct(r, l);
    ((o.payload = t),
      n != null && (o.callback = n),
      (t = Ct(e, o, l)),
      t !== null && (Xe(t, e, l, r), Qr(t, e, l)));
  },
  enqueueReplaceState: function (e, t, n) {
    e = e._reactInternals;
    var r = ye(),
      l = Pt(e),
      o = ct(r, l);
    ((o.tag = 1),
      (o.payload = t),
      n != null && (o.callback = n),
      (t = Ct(e, o, l)),
      t !== null && (Xe(t, e, l, r), Qr(t, e, l)));
  },
  enqueueForceUpdate: function (e, t) {
    e = e._reactInternals;
    var n = ye(),
      r = Pt(e),
      l = ct(n, r);
    ((l.tag = 2),
      t != null && (l.callback = t),
      (t = Ct(e, l, r)),
      t !== null && (Xe(t, e, r, n), Qr(t, e, r)));
  },
};
function eu(e, t, n, r, l, o, i) {
  return (
    (e = e.stateNode),
    typeof e.shouldComponentUpdate == "function"
      ? e.shouldComponentUpdate(r, o, i)
      : t.prototype && t.prototype.isPureReactComponent
        ? !ir(n, r) || !ir(l, o)
        : !0
  );
}
function _c(e, t, n) {
  var r = !1,
    l = Lt,
    o = t.contextType;
  return (
    typeof o == "object" && o !== null
      ? (o = Ve(o))
      : ((l = je(t) ? Qt : me.current), (r = t.contextTypes), (o = (r = r != null) ? xn(e, l) : Lt)),
    (t = new t(n, o)),
    (e.memoizedState = t.state !== null && t.state !== void 0 ? t.state : null),
    (t.updater = zl),
    (e.stateNode = t),
    (t._reactInternals = e),
    r &&
      ((e = e.stateNode),
      (e.__reactInternalMemoizedUnmaskedChildContext = l),
      (e.__reactInternalMemoizedMaskedChildContext = o)),
    t
  );
}
function tu(e, t, n, r) {
  ((e = t.state),
    typeof t.componentWillReceiveProps == "function" && t.componentWillReceiveProps(n, r),
    typeof t.UNSAFE_componentWillReceiveProps == "function" && t.UNSAFE_componentWillReceiveProps(n, r),
    t.state !== e && zl.enqueueReplaceState(t, t.state, null));
}
function Ko(e, t, n, r) {
  var l = e.stateNode;
  ((l.props = n), (l.state = e.memoizedState), (l.refs = {}), Ai(e));
  var o = t.contextType;
  (typeof o == "object" && o !== null
    ? (l.context = Ve(o))
    : ((o = je(t) ? Qt : me.current), (l.context = xn(e, o))),
    (l.state = e.memoizedState),
    (o = t.getDerivedStateFromProps),
    typeof o == "function" && (Qo(e, t, o, n), (l.state = e.memoizedState)),
    typeof t.getDerivedStateFromProps == "function" ||
      typeof l.getSnapshotBeforeUpdate == "function" ||
      (typeof l.UNSAFE_componentWillMount != "function" && typeof l.componentWillMount != "function") ||
      ((t = l.state),
      typeof l.componentWillMount == "function" && l.componentWillMount(),
      typeof l.UNSAFE_componentWillMount == "function" && l.UNSAFE_componentWillMount(),
      t !== l.state && zl.enqueueReplaceState(l, l.state, null),
      pl(e, n, l, r),
      (l.state = e.memoizedState)),
    typeof l.componentDidMount == "function" && (e.flags |= 4194308));
}
function jn(e, t) {
  try {
    var n = "",
      r = t;
    do ((n += Ad(r)), (r = r.return));
    while (r);
    var l = n;
  } catch (o) {
    l =
      `
Error generating stack: ` +
      o.message +
      `
` +
      o.stack;
  }
  return { value: e, source: t, stack: l, digest: null };
}
function uo(e, t, n) {
  return { value: e, source: null, stack: n ?? null, digest: t ?? null };
}
function Yo(e, t) {
  try {
    console.error(t.value);
  } catch (n) {
    setTimeout(function () {
      throw n;
    });
  }
}
var pp = typeof WeakMap == "function" ? WeakMap : Map;
function Ec(e, t, n) {
  ((n = ct(-1, n)), (n.tag = 3), (n.payload = { element: null }));
  var r = t.value;
  return (
    (n.callback = function () {
      (yl || ((yl = !0), (ri = r)), Yo(e, t));
    }),
    n
  );
}
function jc(e, t, n) {
  ((n = ct(-1, n)), (n.tag = 3));
  var r = e.type.getDerivedStateFromError;
  if (typeof r == "function") {
    var l = t.value;
    ((n.payload = function () {
      return r(l);
    }),
      (n.callback = function () {
        Yo(e, t);
      }));
  }
  var o = e.stateNode;
  return (
    o !== null &&
      typeof o.componentDidCatch == "function" &&
      (n.callback = function () {
        (Yo(e, t), typeof r != "function" && (Tt === null ? (Tt = new Set([this])) : Tt.add(this)));
        var i = t.stack;
        this.componentDidCatch(t.value, { componentStack: i !== null ? i : "" });
      }),
    n
  );
}
function nu(e, t, n) {
  var r = e.pingCache;
  if (r === null) {
    r = e.pingCache = new pp();
    var l = new Set();
    r.set(t, l);
  } else ((l = r.get(t)), l === void 0 && ((l = new Set()), r.set(t, l)));
  l.has(n) || (l.add(n), (e = Cp.bind(null, e, t, n)), t.then(e, e));
}
function ru(e) {
  do {
    var t;
    if (((t = e.tag === 13) && ((t = e.memoizedState), (t = t !== null ? t.dehydrated !== null : !0)), t))
      return e;
    e = e.return;
  } while (e !== null);
  return null;
}
function lu(e, t, n, r, l) {
  return e.mode & 1
    ? ((e.flags |= 65536), (e.lanes = l), e)
    : (e === t
        ? (e.flags |= 65536)
        : ((e.flags |= 128),
          (n.flags |= 131072),
          (n.flags &= -52805),
          n.tag === 1 && (n.alternate === null ? (n.tag = 17) : ((t = ct(-1, 1)), (t.tag = 2), Ct(n, t, 1))),
          (n.lanes |= 1)),
      e);
}
var mp = ht.ReactCurrentOwner,
  _e = !1;
function ge(e, t, n, r) {
  t.child = e === null ? ec(t, null, n, r) : _n(t, e.child, n, r);
}
function ou(e, t, n, r, l) {
  n = n.render;
  var o = t.ref;
  return (
    yn(t, l),
    (r = Hi(e, t, n, r, o, l)),
    (n = Qi()),
    e !== null && !_e
      ? ((t.updateQueue = e.updateQueue), (t.flags &= -2053), (e.lanes &= ~l), mt(e, t, l))
      : (G && n && Li(t), (t.flags |= 1), ge(e, t, r, l), t.child)
  );
}
function iu(e, t, n, r, l) {
  if (e === null) {
    var o = n.type;
    return typeof o == "function" &&
      !ts(o) &&
      o.defaultProps === void 0 &&
      n.compare === null &&
      n.defaultProps === void 0
      ? ((t.tag = 15), (t.type = o), Nc(e, t, o, r, l))
      : ((e = br(n.type, null, r, t, t.mode, l)), (e.ref = t.ref), (e.return = t), (t.child = e));
  }
  if (((o = e.child), !(e.lanes & l))) {
    var i = o.memoizedProps;
    if (((n = n.compare), (n = n !== null ? n : ir), n(i, r) && e.ref === t.ref)) return mt(e, t, l);
  }
  return ((t.flags |= 1), (e = Mt(o, r)), (e.ref = t.ref), (e.return = t), (t.child = e));
}
function Nc(e, t, n, r, l) {
  if (e !== null) {
    var o = e.memoizedProps;
    if (ir(o, r) && e.ref === t.ref)
      if (((_e = !1), (t.pendingProps = r = o), (e.lanes & l) !== 0)) e.flags & 131072 && (_e = !0);
      else return ((t.lanes = e.lanes), mt(e, t, l));
  }
  return Go(e, t, n, r, l);
}
function Cc(e, t, n) {
  var r = t.pendingProps,
    l = r.children,
    o = e !== null ? e.memoizedState : null;
  if (r.mode === "hidden")
    if (!(t.mode & 1))
      ((t.memoizedState = { baseLanes: 0, cachePool: null, transitions: null }), Q(pn, Me), (Me |= n));
    else {
      if (!(n & 1073741824))
        return (
          (e = o !== null ? o.baseLanes | n : n),
          (t.lanes = t.childLanes = 1073741824),
          (t.memoizedState = { baseLanes: e, cachePool: null, transitions: null }),
          (t.updateQueue = null),
          Q(pn, Me),
          (Me |= e),
          null
        );
      ((t.memoizedState = { baseLanes: 0, cachePool: null, transitions: null }),
        (r = o !== null ? o.baseLanes : n),
        Q(pn, Me),
        (Me |= r));
    }
  else (o !== null ? ((r = o.baseLanes | n), (t.memoizedState = null)) : (r = n), Q(pn, Me), (Me |= r));
  return (ge(e, t, l, n), t.child);
}
function Tc(e, t) {
  var n = t.ref;
  ((e === null && n !== null) || (e !== null && e.ref !== n)) && ((t.flags |= 512), (t.flags |= 2097152));
}
function Go(e, t, n, r, l) {
  var o = je(n) ? Qt : me.current;
  return (
    (o = xn(t, o)),
    yn(t, l),
    (n = Hi(e, t, n, r, o, l)),
    (r = Qi()),
    e !== null && !_e
      ? ((t.updateQueue = e.updateQueue), (t.flags &= -2053), (e.lanes &= ~l), mt(e, t, l))
      : (G && r && Li(t), (t.flags |= 1), ge(e, t, n, l), t.child)
  );
}
function su(e, t, n, r, l) {
  if (je(n)) {
    var o = !0;
    ul(t);
  } else o = !1;
  if ((yn(t, l), t.stateNode === null)) (Gr(e, t), _c(t, n, r), Ko(t, n, r, l), (r = !0));
  else if (e === null) {
    var i = t.stateNode,
      s = t.memoizedProps;
    i.props = s;
    var a = i.context,
      d = n.contextType;
    typeof d == "object" && d !== null ? (d = Ve(d)) : ((d = je(n) ? Qt : me.current), (d = xn(t, d)));
    var g = n.getDerivedStateFromProps,
      v = typeof g == "function" || typeof i.getSnapshotBeforeUpdate == "function";
    (v ||
      (typeof i.UNSAFE_componentWillReceiveProps != "function" &&
        typeof i.componentWillReceiveProps != "function") ||
      ((s !== r || a !== d) && tu(t, i, r, d)),
      (yt = !1));
    var m = t.memoizedState;
    ((i.state = m),
      pl(t, r, i, l),
      (a = t.memoizedState),
      s !== r || m !== a || Ee.current || yt
        ? (typeof g == "function" && (Qo(t, n, g, r), (a = t.memoizedState)),
          (s = yt || eu(t, n, s, r, m, a, d))
            ? (v ||
                (typeof i.UNSAFE_componentWillMount != "function" &&
                  typeof i.componentWillMount != "function") ||
                (typeof i.componentWillMount == "function" && i.componentWillMount(),
                typeof i.UNSAFE_componentWillMount == "function" && i.UNSAFE_componentWillMount()),
              typeof i.componentDidMount == "function" && (t.flags |= 4194308))
            : (typeof i.componentDidMount == "function" && (t.flags |= 4194308),
              (t.memoizedProps = r),
              (t.memoizedState = a)),
          (i.props = r),
          (i.state = a),
          (i.context = d),
          (r = s))
        : (typeof i.componentDidMount == "function" && (t.flags |= 4194308), (r = !1)));
  } else {
    ((i = t.stateNode),
      nc(e, t),
      (s = t.memoizedProps),
      (d = t.type === t.elementType ? s : Qe(t.type, s)),
      (i.props = d),
      (v = t.pendingProps),
      (m = i.context),
      (a = n.contextType),
      typeof a == "object" && a !== null ? (a = Ve(a)) : ((a = je(n) ? Qt : me.current), (a = xn(t, a))));
    var w = n.getDerivedStateFromProps;
    ((g = typeof w == "function" || typeof i.getSnapshotBeforeUpdate == "function") ||
      (typeof i.UNSAFE_componentWillReceiveProps != "function" &&
        typeof i.componentWillReceiveProps != "function") ||
      ((s !== v || m !== a) && tu(t, i, r, a)),
      (yt = !1),
      (m = t.memoizedState),
      (i.state = m),
      pl(t, r, i, l));
    var y = t.memoizedState;
    s !== v || m !== y || Ee.current || yt
      ? (typeof w == "function" && (Qo(t, n, w, r), (y = t.memoizedState)),
        (d = yt || eu(t, n, d, r, m, y, a) || !1)
          ? (g ||
              (typeof i.UNSAFE_componentWillUpdate != "function" &&
                typeof i.componentWillUpdate != "function") ||
              (typeof i.componentWillUpdate == "function" && i.componentWillUpdate(r, y, a),
              typeof i.UNSAFE_componentWillUpdate == "function" && i.UNSAFE_componentWillUpdate(r, y, a)),
            typeof i.componentDidUpdate == "function" && (t.flags |= 4),
            typeof i.getSnapshotBeforeUpdate == "function" && (t.flags |= 1024))
          : (typeof i.componentDidUpdate != "function" ||
              (s === e.memoizedProps && m === e.memoizedState) ||
              (t.flags |= 4),
            typeof i.getSnapshotBeforeUpdate != "function" ||
              (s === e.memoizedProps && m === e.memoizedState) ||
              (t.flags |= 1024),
            (t.memoizedProps = r),
            (t.memoizedState = y)),
        (i.props = r),
        (i.state = y),
        (i.context = a),
        (r = d))
      : (typeof i.componentDidUpdate != "function" ||
          (s === e.memoizedProps && m === e.memoizedState) ||
          (t.flags |= 4),
        typeof i.getSnapshotBeforeUpdate != "function" ||
          (s === e.memoizedProps && m === e.memoizedState) ||
          (t.flags |= 1024),
        (r = !1));
  }
  return Xo(e, t, n, r, o, l);
}
function Xo(e, t, n, r, l, o) {
  Tc(e, t);
  var i = (t.flags & 128) !== 0;
  if (!r && !i) return (l && Ks(t, n, !1), mt(e, t, o));
  ((r = t.stateNode), (mp.current = t));
  var s = i && typeof n.getDerivedStateFromError != "function" ? null : r.render();
  return (
    (t.flags |= 1),
    e !== null && i ? ((t.child = _n(t, e.child, null, o)), (t.child = _n(t, null, s, o))) : ge(e, t, s, o),
    (t.memoizedState = r.state),
    l && Ks(t, n, !0),
    t.child
  );
}
function Pc(e) {
  var t = e.stateNode;
  (t.pendingContext
    ? Qs(e, t.pendingContext, t.pendingContext !== t.context)
    : t.context && Qs(e, t.context, !1),
    Bi(e, t.containerInfo));
}
function uu(e, t, n, r, l) {
  return (Sn(), Di(l), (t.flags |= 256), ge(e, t, n, r), t.child);
}
var Zo = { dehydrated: null, treeContext: null, retryLane: 0 };
function bo(e) {
  return { baseLanes: e, cachePool: null, transitions: null };
}
function Mc(e, t, n) {
  var r = t.pendingProps,
    l = X.current,
    o = !1,
    i = (t.flags & 128) !== 0,
    s;
  if (
    ((s = i) || (s = e !== null && e.memoizedState === null ? !1 : (l & 2) !== 0),
    s ? ((o = !0), (t.flags &= -129)) : (e === null || e.memoizedState !== null) && (l |= 1),
    Q(X, l & 1),
    e === null)
  )
    return (
      Wo(t),
      (e = t.memoizedState),
      e !== null && ((e = e.dehydrated), e !== null)
        ? (t.mode & 1 ? (e.data === "$!" ? (t.lanes = 8) : (t.lanes = 1073741824)) : (t.lanes = 1), null)
        : ((i = r.children),
          (e = r.fallback),
          o
            ? ((r = t.mode),
              (o = t.child),
              (i = { mode: "hidden", children: i }),
              !(r & 1) && o !== null ? ((o.childLanes = 0), (o.pendingProps = i)) : (o = Dl(i, r, 0, null)),
              (e = Ht(e, r, n, null)),
              (o.return = t),
              (e.return = t),
              (o.sibling = e),
              (t.child = o),
              (t.child.memoizedState = bo(n)),
              (t.memoizedState = Zo),
              e)
            : Gi(t, i))
    );
  if (((l = e.memoizedState), l !== null && ((s = l.dehydrated), s !== null))) return hp(e, t, i, r, s, l, n);
  if (o) {
    ((o = r.fallback), (i = t.mode), (l = e.child), (s = l.sibling));
    var a = { mode: "hidden", children: r.children };
    return (
      !(i & 1) && t.child !== l
        ? ((r = t.child), (r.childLanes = 0), (r.pendingProps = a), (t.deletions = null))
        : ((r = Mt(l, a)), (r.subtreeFlags = l.subtreeFlags & 14680064)),
      s !== null ? (o = Mt(s, o)) : ((o = Ht(o, i, n, null)), (o.flags |= 2)),
      (o.return = t),
      (r.return = t),
      (r.sibling = o),
      (t.child = r),
      (r = o),
      (o = t.child),
      (i = e.child.memoizedState),
      (i = i === null ? bo(n) : { baseLanes: i.baseLanes | n, cachePool: null, transitions: i.transitions }),
      (o.memoizedState = i),
      (o.childLanes = e.childLanes & ~n),
      (t.memoizedState = Zo),
      r
    );
  }
  return (
    (o = e.child),
    (e = o.sibling),
    (r = Mt(o, { mode: "visible", children: r.children })),
    !(t.mode & 1) && (r.lanes = n),
    (r.return = t),
    (r.sibling = null),
    e !== null && ((n = t.deletions), n === null ? ((t.deletions = [e]), (t.flags |= 16)) : n.push(e)),
    (t.child = r),
    (t.memoizedState = null),
    r
  );
}
function Gi(e, t) {
  return ((t = Dl({ mode: "visible", children: t }, e.mode, 0, null)), (t.return = e), (e.child = t));
}
function Ir(e, t, n, r) {
  return (
    r !== null && Di(r),
    _n(t, e.child, null, n),
    (e = Gi(t, t.pendingProps.children)),
    (e.flags |= 2),
    (t.memoizedState = null),
    e
  );
}
function hp(e, t, n, r, l, o, i) {
  if (n)
    return t.flags & 256
      ? ((t.flags &= -257), (r = uo(Error(_(422)))), Ir(e, t, i, r))
      : t.memoizedState !== null
        ? ((t.child = e.child), (t.flags |= 128), null)
        : ((o = r.fallback),
          (l = t.mode),
          (r = Dl({ mode: "visible", children: r.children }, l, 0, null)),
          (o = Ht(o, l, i, null)),
          (o.flags |= 2),
          (r.return = t),
          (o.return = t),
          (r.sibling = o),
          (t.child = r),
          t.mode & 1 && _n(t, e.child, null, i),
          (t.child.memoizedState = bo(i)),
          (t.memoizedState = Zo),
          o);
  if (!(t.mode & 1)) return Ir(e, t, i, null);
  if (l.data === "$!") {
    if (((r = l.nextSibling && l.nextSibling.dataset), r)) var s = r.dgst;
    return ((r = s), (o = Error(_(419))), (r = uo(o, r, void 0)), Ir(e, t, i, r));
  }
  if (((s = (i & e.childLanes) !== 0), _e || s)) {
    if (((r = ie), r !== null)) {
      switch (i & -i) {
        case 4:
          l = 2;
          break;
        case 16:
          l = 8;
          break;
        case 64:
        case 128:
        case 256:
        case 512:
        case 1024:
        case 2048:
        case 4096:
        case 8192:
        case 16384:
        case 32768:
        case 65536:
        case 131072:
        case 262144:
        case 524288:
        case 1048576:
        case 2097152:
        case 4194304:
        case 8388608:
        case 16777216:
        case 33554432:
        case 67108864:
          l = 32;
          break;
        case 536870912:
          l = 268435456;
          break;
        default:
          l = 0;
      }
      ((l = l & (r.suspendedLanes | i) ? 0 : l),
        l !== 0 && l !== o.retryLane && ((o.retryLane = l), pt(e, l), Xe(r, e, l, -1)));
    }
    return (es(), (r = uo(Error(_(421)))), Ir(e, t, i, r));
  }
  return l.data === "$?"
    ? ((t.flags |= 128), (t.child = e.child), (t = Tp.bind(null, e)), (l._reactRetry = t), null)
    : ((e = o.treeContext),
      (ze = Nt(l.nextSibling)),
      (Le = t),
      (G = !0),
      (Ye = null),
      e !== null &&
        ((Oe[Fe++] = ut), (Oe[Fe++] = at), (Oe[Fe++] = Kt), (ut = e.id), (at = e.overflow), (Kt = t)),
      (t = Gi(t, r.children)),
      (t.flags |= 4096),
      t);
}
function au(e, t, n) {
  e.lanes |= t;
  var r = e.alternate;
  (r !== null && (r.lanes |= t), Ho(e.return, t, n));
}
function ao(e, t, n, r, l) {
  var o = e.memoizedState;
  o === null
    ? (e.memoizedState = {
        isBackwards: t,
        rendering: null,
        renderingStartTime: 0,
        last: r,
        tail: n,
        tailMode: l,
      })
    : ((o.isBackwards = t),
      (o.rendering = null),
      (o.renderingStartTime = 0),
      (o.last = r),
      (o.tail = n),
      (o.tailMode = l));
}
function zc(e, t, n) {
  var r = t.pendingProps,
    l = r.revealOrder,
    o = r.tail;
  if ((ge(e, t, r.children, n), (r = X.current), r & 2)) ((r = (r & 1) | 2), (t.flags |= 128));
  else {
    if (e !== null && e.flags & 128)
      e: for (e = t.child; e !== null;) {
        if (e.tag === 13) e.memoizedState !== null && au(e, n, t);
        else if (e.tag === 19) au(e, n, t);
        else if (e.child !== null) {
          ((e.child.return = e), (e = e.child));
          continue;
        }
        if (e === t) break e;
        for (; e.sibling === null;) {
          if (e.return === null || e.return === t) break e;
          e = e.return;
        }
        ((e.sibling.return = e.return), (e = e.sibling));
      }
    r &= 1;
  }
  if ((Q(X, r), !(t.mode & 1))) t.memoizedState = null;
  else
    switch (l) {
      case "forwards":
        for (n = t.child, l = null; n !== null;)
          ((e = n.alternate), e !== null && ml(e) === null && (l = n), (n = n.sibling));
        ((n = l),
          n === null ? ((l = t.child), (t.child = null)) : ((l = n.sibling), (n.sibling = null)),
          ao(t, !1, l, n, o));
        break;
      case "backwards":
        for (n = null, l = t.child, t.child = null; l !== null;) {
          if (((e = l.alternate), e !== null && ml(e) === null)) {
            t.child = l;
            break;
          }
          ((e = l.sibling), (l.sibling = n), (n = l), (l = e));
        }
        ao(t, !0, n, null, o);
        break;
      case "together":
        ao(t, !1, null, null, void 0);
        break;
      default:
        t.memoizedState = null;
    }
  return t.child;
}
function Gr(e, t) {
  !(t.mode & 1) && e !== null && ((e.alternate = null), (t.alternate = null), (t.flags |= 2));
}
function mt(e, t, n) {
  if ((e !== null && (t.dependencies = e.dependencies), (Gt |= t.lanes), !(n & t.childLanes))) return null;
  if (e !== null && t.child !== e.child) throw Error(_(153));
  if (t.child !== null) {
    for (e = t.child, n = Mt(e, e.pendingProps), t.child = n, n.return = t; e.sibling !== null;)
      ((e = e.sibling), (n = n.sibling = Mt(e, e.pendingProps)), (n.return = t));
    n.sibling = null;
  }
  return t.child;
}
function vp(e, t, n) {
  switch (t.tag) {
    case 3:
      (Pc(t), Sn());
      break;
    case 5:
      rc(t);
      break;
    case 1:
      je(t.type) && ul(t);
      break;
    case 4:
      Bi(t, t.stateNode.containerInfo);
      break;
    case 10:
      var r = t.type._context,
        l = t.memoizedProps.value;
      (Q(dl, r._currentValue), (r._currentValue = l));
      break;
    case 13:
      if (((r = t.memoizedState), r !== null))
        return r.dehydrated !== null
          ? (Q(X, X.current & 1), (t.flags |= 128), null)
          : n & t.child.childLanes
            ? Mc(e, t, n)
            : (Q(X, X.current & 1), (e = mt(e, t, n)), e !== null ? e.sibling : null);
      Q(X, X.current & 1);
      break;
    case 19:
      if (((r = (n & t.childLanes) !== 0), e.flags & 128)) {
        if (r) return zc(e, t, n);
        t.flags |= 128;
      }
      if (
        ((l = t.memoizedState),
        l !== null && ((l.rendering = null), (l.tail = null), (l.lastEffect = null)),
        Q(X, X.current),
        r)
      )
        break;
      return null;
    case 22:
    case 23:
      return ((t.lanes = 0), Cc(e, t, n));
  }
  return mt(e, t, n);
}
var Lc, Jo, Rc, Dc;
Lc = function (e, t) {
  for (var n = t.child; n !== null;) {
    if (n.tag === 5 || n.tag === 6) e.appendChild(n.stateNode);
    else if (n.tag !== 4 && n.child !== null) {
      ((n.child.return = n), (n = n.child));
      continue;
    }
    if (n === t) break;
    for (; n.sibling === null;) {
      if (n.return === null || n.return === t) return;
      n = n.return;
    }
    ((n.sibling.return = n.return), (n = n.sibling));
  }
};
Jo = function () {};
Rc = function (e, t, n, r) {
  var l = e.memoizedProps;
  if (l !== r) {
    ((e = t.stateNode), Ut(rt.current));
    var o = null;
    switch (n) {
      case "input":
        ((l = ko(e, l)), (r = ko(e, r)), (o = []));
        break;
      case "select":
        ((l = b({}, l, { value: void 0 })), (r = b({}, r, { value: void 0 })), (o = []));
        break;
      case "textarea":
        ((l = _o(e, l)), (r = _o(e, r)), (o = []));
        break;
      default:
        typeof l.onClick != "function" && typeof r.onClick == "function" && (e.onclick = il);
    }
    jo(n, r);
    var i;
    n = null;
    for (d in l)
      if (!r.hasOwnProperty(d) && l.hasOwnProperty(d) && l[d] != null)
        if (d === "style") {
          var s = l[d];
          for (i in s) s.hasOwnProperty(i) && (n || (n = {}), (n[i] = ""));
        } else
          d !== "dangerouslySetInnerHTML" &&
            d !== "children" &&
            d !== "suppressContentEditableWarning" &&
            d !== "suppressHydrationWarning" &&
            d !== "autoFocus" &&
            (qn.hasOwnProperty(d) ? o || (o = []) : (o = o || []).push(d, null));
    for (d in r) {
      var a = r[d];
      if (((s = l != null ? l[d] : void 0), r.hasOwnProperty(d) && a !== s && (a != null || s != null)))
        if (d === "style")
          if (s) {
            for (i in s) !s.hasOwnProperty(i) || (a && a.hasOwnProperty(i)) || (n || (n = {}), (n[i] = ""));
            for (i in a) a.hasOwnProperty(i) && s[i] !== a[i] && (n || (n = {}), (n[i] = a[i]));
          } else (n || (o || (o = []), o.push(d, n)), (n = a));
        else
          d === "dangerouslySetInnerHTML"
            ? ((a = a ? a.__html : void 0),
              (s = s ? s.__html : void 0),
              a != null && s !== a && (o = o || []).push(d, a))
            : d === "children"
              ? (typeof a != "string" && typeof a != "number") || (o = o || []).push(d, "" + a)
              : d !== "suppressContentEditableWarning" &&
                d !== "suppressHydrationWarning" &&
                (qn.hasOwnProperty(d)
                  ? (a != null && d === "onScroll" && K("scroll", e), o || s === a || (o = []))
                  : (o = o || []).push(d, a));
    }
    n && (o = o || []).push("style", n);
    var d = o;
    (t.updateQueue = d) && (t.flags |= 4);
  }
};
Dc = function (e, t, n, r) {
  n !== r && (t.flags |= 4);
};
function On(e, t) {
  if (!G)
    switch (e.tailMode) {
      case "hidden":
        t = e.tail;
        for (var n = null; t !== null;) (t.alternate !== null && (n = t), (t = t.sibling));
        n === null ? (e.tail = null) : (n.sibling = null);
        break;
      case "collapsed":
        n = e.tail;
        for (var r = null; n !== null;) (n.alternate !== null && (r = n), (n = n.sibling));
        r === null ? (t || e.tail === null ? (e.tail = null) : (e.tail.sibling = null)) : (r.sibling = null);
    }
}
function fe(e) {
  var t = e.alternate !== null && e.alternate.child === e.child,
    n = 0,
    r = 0;
  if (t)
    for (var l = e.child; l !== null;)
      ((n |= l.lanes | l.childLanes),
        (r |= l.subtreeFlags & 14680064),
        (r |= l.flags & 14680064),
        (l.return = e),
        (l = l.sibling));
  else
    for (l = e.child; l !== null;)
      ((n |= l.lanes | l.childLanes), (r |= l.subtreeFlags), (r |= l.flags), (l.return = e), (l = l.sibling));
  return ((e.subtreeFlags |= r), (e.childLanes = n), t);
}
function gp(e, t, n) {
  var r = t.pendingProps;
  switch ((Ri(t), t.tag)) {
    case 2:
    case 16:
    case 15:
    case 0:
    case 11:
    case 7:
    case 8:
    case 12:
    case 9:
    case 14:
      return (fe(t), null);
    case 1:
      return (je(t.type) && sl(), fe(t), null);
    case 3:
      return (
        (r = t.stateNode),
        En(),
        Y(Ee),
        Y(me),
        Ui(),
        r.pendingContext && ((r.context = r.pendingContext), (r.pendingContext = null)),
        (e === null || e.child === null) &&
          (Rr(t)
            ? (t.flags |= 4)
            : e === null ||
              (e.memoizedState.isDehydrated && !(t.flags & 256)) ||
              ((t.flags |= 1024), Ye !== null && (ii(Ye), (Ye = null)))),
        Jo(e, t),
        fe(t),
        null
      );
    case 5:
      Vi(t);
      var l = Ut(dr.current);
      if (((n = t.type), e !== null && t.stateNode != null))
        (Rc(e, t, n, r, l), e.ref !== t.ref && ((t.flags |= 512), (t.flags |= 2097152)));
      else {
        if (!r) {
          if (t.stateNode === null) throw Error(_(166));
          return (fe(t), null);
        }
        if (((e = Ut(rt.current)), Rr(t))) {
          ((r = t.stateNode), (n = t.type));
          var o = t.memoizedProps;
          switch (((r[tt] = t), (r[ar] = o), (e = (t.mode & 1) !== 0), n)) {
            case "dialog":
              (K("cancel", r), K("close", r));
              break;
            case "iframe":
            case "object":
            case "embed":
              K("load", r);
              break;
            case "video":
            case "audio":
              for (l = 0; l < Wn.length; l++) K(Wn[l], r);
              break;
            case "source":
              K("error", r);
              break;
            case "img":
            case "image":
            case "link":
              (K("error", r), K("load", r));
              break;
            case "details":
              K("toggle", r);
              break;
            case "input":
              (ys(r, o), K("invalid", r));
              break;
            case "select":
              ((r._wrapperState = { wasMultiple: !!o.multiple }), K("invalid", r));
              break;
            case "textarea":
              (ks(r, o), K("invalid", r));
          }
          (jo(n, o), (l = null));
          for (var i in o)
            if (o.hasOwnProperty(i)) {
              var s = o[i];
              i === "children"
                ? typeof s == "string"
                  ? r.textContent !== s &&
                    (o.suppressHydrationWarning !== !0 && Lr(r.textContent, s, e), (l = ["children", s]))
                  : typeof s == "number" &&
                    r.textContent !== "" + s &&
                    (o.suppressHydrationWarning !== !0 && Lr(r.textContent, s, e), (l = ["children", "" + s]))
                : qn.hasOwnProperty(i) && s != null && i === "onScroll" && K("scroll", r);
            }
          switch (n) {
            case "input":
              (Er(r), ws(r, o, !0));
              break;
            case "textarea":
              (Er(r), xs(r));
              break;
            case "select":
            case "option":
              break;
            default:
              typeof o.onClick == "function" && (r.onclick = il);
          }
          ((r = l), (t.updateQueue = r), r !== null && (t.flags |= 4));
        } else {
          ((i = l.nodeType === 9 ? l : l.ownerDocument),
            e === "http://www.w3.org/1999/xhtml" && (e = ua(n)),
            e === "http://www.w3.org/1999/xhtml"
              ? n === "script"
                ? ((e = i.createElement("div")),
                  (e.innerHTML = "<script><\/script>"),
                  (e = e.removeChild(e.firstChild)))
                : typeof r.is == "string"
                  ? (e = i.createElement(n, { is: r.is }))
                  : ((e = i.createElement(n)),
                    n === "select" && ((i = e), r.multiple ? (i.multiple = !0) : r.size && (i.size = r.size)))
              : (e = i.createElementNS(e, n)),
            (e[tt] = t),
            (e[ar] = r),
            Lc(e, t, !1, !1),
            (t.stateNode = e));
          e: {
            switch (((i = No(n, r)), n)) {
              case "dialog":
                (K("cancel", e), K("close", e), (l = r));
                break;
              case "iframe":
              case "object":
              case "embed":
                (K("load", e), (l = r));
                break;
              case "video":
              case "audio":
                for (l = 0; l < Wn.length; l++) K(Wn[l], e);
                l = r;
                break;
              case "source":
                (K("error", e), (l = r));
                break;
              case "img":
              case "image":
              case "link":
                (K("error", e), K("load", e), (l = r));
                break;
              case "details":
                (K("toggle", e), (l = r));
                break;
              case "input":
                (ys(e, r), (l = ko(e, r)), K("invalid", e));
                break;
              case "option":
                l = r;
                break;
              case "select":
                ((e._wrapperState = { wasMultiple: !!r.multiple }),
                  (l = b({}, r, { value: void 0 })),
                  K("invalid", e));
                break;
              case "textarea":
                (ks(e, r), (l = _o(e, r)), K("invalid", e));
                break;
              default:
                l = r;
            }
            (jo(n, l), (s = l));
            for (o in s)
              if (s.hasOwnProperty(o)) {
                var a = s[o];
                o === "style"
                  ? da(e, a)
                  : o === "dangerouslySetInnerHTML"
                    ? ((a = a ? a.__html : void 0), a != null && aa(e, a))
                    : o === "children"
                      ? typeof a == "string"
                        ? (n !== "textarea" || a !== "") && er(e, a)
                        : typeof a == "number" && er(e, "" + a)
                      : o !== "suppressContentEditableWarning" &&
                        o !== "suppressHydrationWarning" &&
                        o !== "autoFocus" &&
                        (qn.hasOwnProperty(o)
                          ? a != null && o === "onScroll" && K("scroll", e)
                          : a != null && yi(e, o, a, i));
              }
            switch (n) {
              case "input":
                (Er(e), ws(e, r, !1));
                break;
              case "textarea":
                (Er(e), xs(e));
                break;
              case "option":
                r.value != null && e.setAttribute("value", "" + zt(r.value));
                break;
              case "select":
                ((e.multiple = !!r.multiple),
                  (o = r.value),
                  o != null
                    ? mn(e, !!r.multiple, o, !1)
                    : r.defaultValue != null && mn(e, !!r.multiple, r.defaultValue, !0));
                break;
              default:
                typeof l.onClick == "function" && (e.onclick = il);
            }
            switch (n) {
              case "button":
              case "input":
              case "select":
              case "textarea":
                r = !!r.autoFocus;
                break e;
              case "img":
                r = !0;
                break e;
              default:
                r = !1;
            }
          }
          r && (t.flags |= 4);
        }
        t.ref !== null && ((t.flags |= 512), (t.flags |= 2097152));
      }
      return (fe(t), null);
    case 6:
      if (e && t.stateNode != null) Dc(e, t, e.memoizedProps, r);
      else {
        if (typeof r != "string" && t.stateNode === null) throw Error(_(166));
        if (((n = Ut(dr.current)), Ut(rt.current), Rr(t))) {
          if (
            ((r = t.stateNode),
            (n = t.memoizedProps),
            (r[tt] = t),
            (o = r.nodeValue !== n) && ((e = Le), e !== null))
          )
            switch (e.tag) {
              case 3:
                Lr(r.nodeValue, n, (e.mode & 1) !== 0);
                break;
              case 5:
                e.memoizedProps.suppressHydrationWarning !== !0 && Lr(r.nodeValue, n, (e.mode & 1) !== 0);
            }
          o && (t.flags |= 4);
        } else
          ((r = (n.nodeType === 9 ? n : n.ownerDocument).createTextNode(r)), (r[tt] = t), (t.stateNode = r));
      }
      return (fe(t), null);
    case 13:
      if (
        (Y(X),
        (r = t.memoizedState),
        e === null || (e.memoizedState !== null && e.memoizedState.dehydrated !== null))
      ) {
        if (G && ze !== null && t.mode & 1 && !(t.flags & 128)) (Ja(), Sn(), (t.flags |= 98560), (o = !1));
        else if (((o = Rr(t)), r !== null && r.dehydrated !== null)) {
          if (e === null) {
            if (!o) throw Error(_(318));
            if (((o = t.memoizedState), (o = o !== null ? o.dehydrated : null), !o)) throw Error(_(317));
            o[tt] = t;
          } else (Sn(), !(t.flags & 128) && (t.memoizedState = null), (t.flags |= 4));
          (fe(t), (o = !1));
        } else (Ye !== null && (ii(Ye), (Ye = null)), (o = !0));
        if (!o) return t.flags & 65536 ? t : null;
      }
      return t.flags & 128
        ? ((t.lanes = n), t)
        : ((r = r !== null),
          r !== (e !== null && e.memoizedState !== null) &&
            r &&
            ((t.child.flags |= 8192),
            t.mode & 1 && (e === null || X.current & 1 ? re === 0 && (re = 3) : es())),
          t.updateQueue !== null && (t.flags |= 4),
          fe(t),
          null);
    case 4:
      return (En(), Jo(e, t), e === null && sr(t.stateNode.containerInfo), fe(t), null);
    case 10:
      return (Fi(t.type._context), fe(t), null);
    case 17:
      return (je(t.type) && sl(), fe(t), null);
    case 19:
      if ((Y(X), (o = t.memoizedState), o === null)) return (fe(t), null);
      if (((r = (t.flags & 128) !== 0), (i = o.rendering), i === null))
        if (r) On(o, !1);
        else {
          if (re !== 0 || (e !== null && e.flags & 128))
            for (e = t.child; e !== null;) {
              if (((i = ml(e)), i !== null)) {
                for (
                  t.flags |= 128,
                    On(o, !1),
                    r = i.updateQueue,
                    r !== null && ((t.updateQueue = r), (t.flags |= 4)),
                    t.subtreeFlags = 0,
                    r = n,
                    n = t.child;
                  n !== null;
                )
                  ((o = n),
                    (e = r),
                    (o.flags &= 14680066),
                    (i = o.alternate),
                    i === null
                      ? ((o.childLanes = 0),
                        (o.lanes = e),
                        (o.child = null),
                        (o.subtreeFlags = 0),
                        (o.memoizedProps = null),
                        (o.memoizedState = null),
                        (o.updateQueue = null),
                        (o.dependencies = null),
                        (o.stateNode = null))
                      : ((o.childLanes = i.childLanes),
                        (o.lanes = i.lanes),
                        (o.child = i.child),
                        (o.subtreeFlags = 0),
                        (o.deletions = null),
                        (o.memoizedProps = i.memoizedProps),
                        (o.memoizedState = i.memoizedState),
                        (o.updateQueue = i.updateQueue),
                        (o.type = i.type),
                        (e = i.dependencies),
                        (o.dependencies =
                          e === null ? null : { lanes: e.lanes, firstContext: e.firstContext })),
                    (n = n.sibling));
                return (Q(X, (X.current & 1) | 2), t.child);
              }
              e = e.sibling;
            }
          o.tail !== null && ee() > Nn && ((t.flags |= 128), (r = !0), On(o, !1), (t.lanes = 4194304));
        }
      else {
        if (!r)
          if (((e = ml(i)), e !== null)) {
            if (
              ((t.flags |= 128),
              (r = !0),
              (n = e.updateQueue),
              n !== null && ((t.updateQueue = n), (t.flags |= 4)),
              On(o, !0),
              o.tail === null && o.tailMode === "hidden" && !i.alternate && !G)
            )
              return (fe(t), null);
          } else
            2 * ee() - o.renderingStartTime > Nn &&
              n !== 1073741824 &&
              ((t.flags |= 128), (r = !0), On(o, !1), (t.lanes = 4194304));
        o.isBackwards
          ? ((i.sibling = t.child), (t.child = i))
          : ((n = o.last), n !== null ? (n.sibling = i) : (t.child = i), (o.last = i));
      }
      return o.tail !== null
        ? ((t = o.tail),
          (o.rendering = t),
          (o.tail = t.sibling),
          (o.renderingStartTime = ee()),
          (t.sibling = null),
          (n = X.current),
          Q(X, r ? (n & 1) | 2 : n & 1),
          t)
        : (fe(t), null);
    case 22:
    case 23:
      return (
        qi(),
        (r = t.memoizedState !== null),
        e !== null && (e.memoizedState !== null) !== r && (t.flags |= 8192),
        r && t.mode & 1 ? Me & 1073741824 && (fe(t), t.subtreeFlags & 6 && (t.flags |= 8192)) : fe(t),
        null
      );
    case 24:
      return null;
    case 25:
      return null;
  }
  throw Error(_(156, t.tag));
}
function yp(e, t) {
  switch ((Ri(t), t.tag)) {
    case 1:
      return (je(t.type) && sl(), (e = t.flags), e & 65536 ? ((t.flags = (e & -65537) | 128), t) : null);
    case 3:
      return (
        En(),
        Y(Ee),
        Y(me),
        Ui(),
        (e = t.flags),
        e & 65536 && !(e & 128) ? ((t.flags = (e & -65537) | 128), t) : null
      );
    case 5:
      return (Vi(t), null);
    case 13:
      if ((Y(X), (e = t.memoizedState), e !== null && e.dehydrated !== null)) {
        if (t.alternate === null) throw Error(_(340));
        Sn();
      }
      return ((e = t.flags), e & 65536 ? ((t.flags = (e & -65537) | 128), t) : null);
    case 19:
      return (Y(X), null);
    case 4:
      return (En(), null);
    case 10:
      return (Fi(t.type._context), null);
    case 22:
    case 23:
      return (qi(), null);
    case 24:
      return null;
    default:
      return null;
  }
}
var Or = !1,
  pe = !1,
  wp = typeof WeakSet == "function" ? WeakSet : Set,
  R = null;
function fn(e, t) {
  var n = e.ref;
  if (n !== null)
    if (typeof n == "function")
      try {
        n(null);
      } catch (r) {
        J(e, t, r);
      }
    else n.current = null;
}
function qo(e, t, n) {
  try {
    n();
  } catch (r) {
    J(e, t, r);
  }
}
var cu = !1;
function kp(e, t) {
  if (((Oo = rl), (e = Aa()), zi(e))) {
    if ("selectionStart" in e) var n = { start: e.selectionStart, end: e.selectionEnd };
    else
      e: {
        n = ((n = e.ownerDocument) && n.defaultView) || window;
        var r = n.getSelection && n.getSelection();
        if (r && r.rangeCount !== 0) {
          n = r.anchorNode;
          var l = r.anchorOffset,
            o = r.focusNode;
          r = r.focusOffset;
          try {
            (n.nodeType, o.nodeType);
          } catch {
            n = null;
            break e;
          }
          var i = 0,
            s = -1,
            a = -1,
            d = 0,
            g = 0,
            v = e,
            m = null;
          t: for (;;) {
            for (
              var w;
              v !== n || (l !== 0 && v.nodeType !== 3) || (s = i + l),
                v !== o || (r !== 0 && v.nodeType !== 3) || (a = i + r),
                v.nodeType === 3 && (i += v.nodeValue.length),
                (w = v.firstChild) !== null;
            )
              ((m = v), (v = w));
            for (;;) {
              if (v === e) break t;
              if (
                (m === n && ++d === l && (s = i),
                m === o && ++g === r && (a = i),
                (w = v.nextSibling) !== null)
              )
                break;
              ((v = m), (m = v.parentNode));
            }
            v = w;
          }
          n = s === -1 || a === -1 ? null : { start: s, end: a };
        } else n = null;
      }
    n = n || { start: 0, end: 0 };
  } else n = null;
  for (Fo = { focusedElem: e, selectionRange: n }, rl = !1, R = t; R !== null;)
    if (((t = R), (e = t.child), (t.subtreeFlags & 1028) !== 0 && e !== null)) ((e.return = t), (R = e));
    else
      for (; R !== null;) {
        t = R;
        try {
          var y = t.alternate;
          if (t.flags & 1024)
            switch (t.tag) {
              case 0:
              case 11:
              case 15:
                break;
              case 1:
                if (y !== null) {
                  var k = y.memoizedProps,
                    L = y.memoizedState,
                    f = t.stateNode,
                    c = f.getSnapshotBeforeUpdate(t.elementType === t.type ? k : Qe(t.type, k), L);
                  f.__reactInternalSnapshotBeforeUpdate = c;
                }
                break;
              case 3:
                var p = t.stateNode.containerInfo;
                p.nodeType === 1
                  ? (p.textContent = "")
                  : p.nodeType === 9 && p.documentElement && p.removeChild(p.documentElement);
                break;
              case 5:
              case 6:
              case 4:
              case 17:
                break;
              default:
                throw Error(_(163));
            }
        } catch (h) {
          J(t, t.return, h);
        }
        if (((e = t.sibling), e !== null)) {
          ((e.return = t.return), (R = e));
          break;
        }
        R = t.return;
      }
  return ((y = cu), (cu = !1), y);
}
function Zn(e, t, n) {
  var r = t.updateQueue;
  if (((r = r !== null ? r.lastEffect : null), r !== null)) {
    var l = (r = r.next);
    do {
      if ((l.tag & e) === e) {
        var o = l.destroy;
        ((l.destroy = void 0), o !== void 0 && qo(t, n, o));
      }
      l = l.next;
    } while (l !== r);
  }
}
function Ll(e, t) {
  if (((t = t.updateQueue), (t = t !== null ? t.lastEffect : null), t !== null)) {
    var n = (t = t.next);
    do {
      if ((n.tag & e) === e) {
        var r = n.create;
        n.destroy = r();
      }
      n = n.next;
    } while (n !== t);
  }
}
function ei(e) {
  var t = e.ref;
  if (t !== null) {
    var n = e.stateNode;
    switch (e.tag) {
      case 5:
        e = n;
        break;
      default:
        e = n;
    }
    typeof t == "function" ? t(e) : (t.current = e);
  }
}
function Ic(e) {
  var t = e.alternate;
  (t !== null && ((e.alternate = null), Ic(t)),
    (e.child = null),
    (e.deletions = null),
    (e.sibling = null),
    e.tag === 5 &&
      ((t = e.stateNode),
      t !== null && (delete t[tt], delete t[ar], delete t[Bo], delete t[np], delete t[rp])),
    (e.stateNode = null),
    (e.return = null),
    (e.dependencies = null),
    (e.memoizedProps = null),
    (e.memoizedState = null),
    (e.pendingProps = null),
    (e.stateNode = null),
    (e.updateQueue = null));
}
function Oc(e) {
  return e.tag === 5 || e.tag === 3 || e.tag === 4;
}
function du(e) {
  e: for (;;) {
    for (; e.sibling === null;) {
      if (e.return === null || Oc(e.return)) return null;
      e = e.return;
    }
    for (e.sibling.return = e.return, e = e.sibling; e.tag !== 5 && e.tag !== 6 && e.tag !== 18;) {
      if (e.flags & 2 || e.child === null || e.tag === 4) continue e;
      ((e.child.return = e), (e = e.child));
    }
    if (!(e.flags & 2)) return e.stateNode;
  }
}
function ti(e, t, n) {
  var r = e.tag;
  if (r === 5 || r === 6)
    ((e = e.stateNode),
      t
        ? n.nodeType === 8
          ? n.parentNode.insertBefore(e, t)
          : n.insertBefore(e, t)
        : (n.nodeType === 8 ? ((t = n.parentNode), t.insertBefore(e, n)) : ((t = n), t.appendChild(e)),
          (n = n._reactRootContainer),
          n != null || t.onclick !== null || (t.onclick = il)));
  else if (r !== 4 && ((e = e.child), e !== null))
    for (ti(e, t, n), e = e.sibling; e !== null;) (ti(e, t, n), (e = e.sibling));
}
function ni(e, t, n) {
  var r = e.tag;
  if (r === 5 || r === 6) ((e = e.stateNode), t ? n.insertBefore(e, t) : n.appendChild(e));
  else if (r !== 4 && ((e = e.child), e !== null))
    for (ni(e, t, n), e = e.sibling; e !== null;) (ni(e, t, n), (e = e.sibling));
}
var ue = null,
  Ke = !1;
function vt(e, t, n) {
  for (n = n.child; n !== null;) (Fc(e, t, n), (n = n.sibling));
}
function Fc(e, t, n) {
  if (nt && typeof nt.onCommitFiberUnmount == "function")
    try {
      nt.onCommitFiberUnmount(El, n);
    } catch {}
  switch (n.tag) {
    case 5:
      pe || fn(n, t);
    case 6:
      var r = ue,
        l = Ke;
      ((ue = null),
        vt(e, t, n),
        (ue = r),
        (Ke = l),
        ue !== null &&
          (Ke
            ? ((e = ue), (n = n.stateNode), e.nodeType === 8 ? e.parentNode.removeChild(n) : e.removeChild(n))
            : ue.removeChild(n.stateNode)));
      break;
    case 18:
      ue !== null &&
        (Ke
          ? ((e = ue),
            (n = n.stateNode),
            e.nodeType === 8 ? no(e.parentNode, n) : e.nodeType === 1 && no(e, n),
            lr(e))
          : no(ue, n.stateNode));
      break;
    case 4:
      ((r = ue), (l = Ke), (ue = n.stateNode.containerInfo), (Ke = !0), vt(e, t, n), (ue = r), (Ke = l));
      break;
    case 0:
    case 11:
    case 14:
    case 15:
      if (!pe && ((r = n.updateQueue), r !== null && ((r = r.lastEffect), r !== null))) {
        l = r = r.next;
        do {
          var o = l,
            i = o.destroy;
          ((o = o.tag), i !== void 0 && (o & 2 || o & 4) && qo(n, t, i), (l = l.next));
        } while (l !== r);
      }
      vt(e, t, n);
      break;
    case 1:
      if (!pe && (fn(n, t), (r = n.stateNode), typeof r.componentWillUnmount == "function"))
        try {
          ((r.props = n.memoizedProps), (r.state = n.memoizedState), r.componentWillUnmount());
        } catch (s) {
          J(n, t, s);
        }
      vt(e, t, n);
      break;
    case 21:
      vt(e, t, n);
      break;
    case 22:
      n.mode & 1 ? ((pe = (r = pe) || n.memoizedState !== null), vt(e, t, n), (pe = r)) : vt(e, t, n);
      break;
    default:
      vt(e, t, n);
  }
}
function fu(e) {
  var t = e.updateQueue;
  if (t !== null) {
    e.updateQueue = null;
    var n = e.stateNode;
    (n === null && (n = e.stateNode = new wp()),
      t.forEach(function (r) {
        var l = Pp.bind(null, e, r);
        n.has(r) || (n.add(r), r.then(l, l));
      }));
  }
}
function He(e, t) {
  var n = t.deletions;
  if (n !== null)
    for (var r = 0; r < n.length; r++) {
      var l = n[r];
      try {
        var o = e,
          i = t,
          s = i;
        e: for (; s !== null;) {
          switch (s.tag) {
            case 5:
              ((ue = s.stateNode), (Ke = !1));
              break e;
            case 3:
              ((ue = s.stateNode.containerInfo), (Ke = !0));
              break e;
            case 4:
              ((ue = s.stateNode.containerInfo), (Ke = !0));
              break e;
          }
          s = s.return;
        }
        if (ue === null) throw Error(_(160));
        (Fc(o, i, l), (ue = null), (Ke = !1));
        var a = l.alternate;
        (a !== null && (a.return = null), (l.return = null));
      } catch (d) {
        J(l, t, d);
      }
    }
  if (t.subtreeFlags & 12854) for (t = t.child; t !== null;) ($c(t, e), (t = t.sibling));
}
function $c(e, t) {
  var n = e.alternate,
    r = e.flags;
  switch (e.tag) {
    case 0:
    case 11:
    case 14:
    case 15:
      if ((He(t, e), qe(e), r & 4)) {
        try {
          (Zn(3, e, e.return), Ll(3, e));
        } catch (k) {
          J(e, e.return, k);
        }
        try {
          Zn(5, e, e.return);
        } catch (k) {
          J(e, e.return, k);
        }
      }
      break;
    case 1:
      (He(t, e), qe(e), r & 512 && n !== null && fn(n, n.return));
      break;
    case 5:
      if ((He(t, e), qe(e), r & 512 && n !== null && fn(n, n.return), e.flags & 32)) {
        var l = e.stateNode;
        try {
          er(l, "");
        } catch (k) {
          J(e, e.return, k);
        }
      }
      if (r & 4 && ((l = e.stateNode), l != null)) {
        var o = e.memoizedProps,
          i = n !== null ? n.memoizedProps : o,
          s = e.type,
          a = e.updateQueue;
        if (((e.updateQueue = null), a !== null))
          try {
            (s === "input" && o.type === "radio" && o.name != null && ia(l, o), No(s, i));
            var d = No(s, o);
            for (i = 0; i < a.length; i += 2) {
              var g = a[i],
                v = a[i + 1];
              g === "style"
                ? da(l, v)
                : g === "dangerouslySetInnerHTML"
                  ? aa(l, v)
                  : g === "children"
                    ? er(l, v)
                    : yi(l, g, v, d);
            }
            switch (s) {
              case "input":
                xo(l, o);
                break;
              case "textarea":
                sa(l, o);
                break;
              case "select":
                var m = l._wrapperState.wasMultiple;
                l._wrapperState.wasMultiple = !!o.multiple;
                var w = o.value;
                w != null
                  ? mn(l, !!o.multiple, w, !1)
                  : m !== !!o.multiple &&
                    (o.defaultValue != null
                      ? mn(l, !!o.multiple, o.defaultValue, !0)
                      : mn(l, !!o.multiple, o.multiple ? [] : "", !1));
            }
            l[ar] = o;
          } catch (k) {
            J(e, e.return, k);
          }
      }
      break;
    case 6:
      if ((He(t, e), qe(e), r & 4)) {
        if (e.stateNode === null) throw Error(_(162));
        ((l = e.stateNode), (o = e.memoizedProps));
        try {
          l.nodeValue = o;
        } catch (k) {
          J(e, e.return, k);
        }
      }
      break;
    case 3:
      if ((He(t, e), qe(e), r & 4 && n !== null && n.memoizedState.isDehydrated))
        try {
          lr(t.containerInfo);
        } catch (k) {
          J(e, e.return, k);
        }
      break;
    case 4:
      (He(t, e), qe(e));
      break;
    case 13:
      (He(t, e),
        qe(e),
        (l = e.child),
        l.flags & 8192 &&
          ((o = l.memoizedState !== null),
          (l.stateNode.isHidden = o),
          !o || (l.alternate !== null && l.alternate.memoizedState !== null) || (bi = ee())),
        r & 4 && fu(e));
      break;
    case 22:
      if (
        ((g = n !== null && n.memoizedState !== null),
        e.mode & 1 ? ((pe = (d = pe) || g), He(t, e), (pe = d)) : He(t, e),
        qe(e),
        r & 8192)
      ) {
        if (((d = e.memoizedState !== null), (e.stateNode.isHidden = d) && !g && e.mode & 1))
          for (R = e, g = e.child; g !== null;) {
            for (v = R = g; R !== null;) {
              switch (((m = R), (w = m.child), m.tag)) {
                case 0:
                case 11:
                case 14:
                case 15:
                  Zn(4, m, m.return);
                  break;
                case 1:
                  fn(m, m.return);
                  var y = m.stateNode;
                  if (typeof y.componentWillUnmount == "function") {
                    ((r = m), (n = m.return));
                    try {
                      ((t = r),
                        (y.props = t.memoizedProps),
                        (y.state = t.memoizedState),
                        y.componentWillUnmount());
                    } catch (k) {
                      J(r, n, k);
                    }
                  }
                  break;
                case 5:
                  fn(m, m.return);
                  break;
                case 22:
                  if (m.memoizedState !== null) {
                    mu(v);
                    continue;
                  }
              }
              w !== null ? ((w.return = m), (R = w)) : mu(v);
            }
            g = g.sibling;
          }
        e: for (g = null, v = e; ;) {
          if (v.tag === 5) {
            if (g === null) {
              g = v;
              try {
                ((l = v.stateNode),
                  d
                    ? ((o = l.style),
                      typeof o.setProperty == "function"
                        ? o.setProperty("display", "none", "important")
                        : (o.display = "none"))
                    : ((s = v.stateNode),
                      (a = v.memoizedProps.style),
                      (i = a != null && a.hasOwnProperty("display") ? a.display : null),
                      (s.style.display = ca("display", i))));
              } catch (k) {
                J(e, e.return, k);
              }
            }
          } else if (v.tag === 6) {
            if (g === null)
              try {
                v.stateNode.nodeValue = d ? "" : v.memoizedProps;
              } catch (k) {
                J(e, e.return, k);
              }
          } else if (
            ((v.tag !== 22 && v.tag !== 23) || v.memoizedState === null || v === e) &&
            v.child !== null
          ) {
            ((v.child.return = v), (v = v.child));
            continue;
          }
          if (v === e) break e;
          for (; v.sibling === null;) {
            if (v.return === null || v.return === e) break e;
            (g === v && (g = null), (v = v.return));
          }
          (g === v && (g = null), (v.sibling.return = v.return), (v = v.sibling));
        }
      }
      break;
    case 19:
      (He(t, e), qe(e), r & 4 && fu(e));
      break;
    case 21:
      break;
    default:
      (He(t, e), qe(e));
  }
}
function qe(e) {
  var t = e.flags;
  if (t & 2) {
    try {
      e: {
        for (var n = e.return; n !== null;) {
          if (Oc(n)) {
            var r = n;
            break e;
          }
          n = n.return;
        }
        throw Error(_(160));
      }
      switch (r.tag) {
        case 5:
          var l = r.stateNode;
          r.flags & 32 && (er(l, ""), (r.flags &= -33));
          var o = du(e);
          ni(e, o, l);
          break;
        case 3:
        case 4:
          var i = r.stateNode.containerInfo,
            s = du(e);
          ti(e, s, i);
          break;
        default:
          throw Error(_(161));
      }
    } catch (a) {
      J(e, e.return, a);
    }
    e.flags &= -3;
  }
  t & 4096 && (e.flags &= -4097);
}
function xp(e, t, n) {
  ((R = e), Ac(e));
}
function Ac(e, t, n) {
  for (var r = (e.mode & 1) !== 0; R !== null;) {
    var l = R,
      o = l.child;
    if (l.tag === 22 && r) {
      var i = l.memoizedState !== null || Or;
      if (!i) {
        var s = l.alternate,
          a = (s !== null && s.memoizedState !== null) || pe;
        s = Or;
        var d = pe;
        if (((Or = i), (pe = a) && !d))
          for (R = l; R !== null;)
            ((i = R),
              (a = i.child),
              i.tag === 22 && i.memoizedState !== null
                ? hu(l)
                : a !== null
                  ? ((a.return = i), (R = a))
                  : hu(l));
        for (; o !== null;) ((R = o), Ac(o), (o = o.sibling));
        ((R = l), (Or = s), (pe = d));
      }
      pu(e);
    } else l.subtreeFlags & 8772 && o !== null ? ((o.return = l), (R = o)) : pu(e);
  }
}
function pu(e) {
  for (; R !== null;) {
    var t = R;
    if (t.flags & 8772) {
      var n = t.alternate;
      try {
        if (t.flags & 8772)
          switch (t.tag) {
            case 0:
            case 11:
            case 15:
              pe || Ll(5, t);
              break;
            case 1:
              var r = t.stateNode;
              if (t.flags & 4 && !pe)
                if (n === null) r.componentDidMount();
                else {
                  var l = t.elementType === t.type ? n.memoizedProps : Qe(t.type, n.memoizedProps);
                  r.componentDidUpdate(l, n.memoizedState, r.__reactInternalSnapshotBeforeUpdate);
                }
              var o = t.updateQueue;
              o !== null && bs(t, o, r);
              break;
            case 3:
              var i = t.updateQueue;
              if (i !== null) {
                if (((n = null), t.child !== null))
                  switch (t.child.tag) {
                    case 5:
                      n = t.child.stateNode;
                      break;
                    case 1:
                      n = t.child.stateNode;
                  }
                bs(t, i, n);
              }
              break;
            case 5:
              var s = t.stateNode;
              if (n === null && t.flags & 4) {
                n = s;
                var a = t.memoizedProps;
                switch (t.type) {
                  case "button":
                  case "input":
                  case "select":
                  case "textarea":
                    a.autoFocus && n.focus();
                    break;
                  case "img":
                    a.src && (n.src = a.src);
                }
              }
              break;
            case 6:
              break;
            case 4:
              break;
            case 12:
              break;
            case 13:
              if (t.memoizedState === null) {
                var d = t.alternate;
                if (d !== null) {
                  var g = d.memoizedState;
                  if (g !== null) {
                    var v = g.dehydrated;
                    v !== null && lr(v);
                  }
                }
              }
              break;
            case 19:
            case 17:
            case 21:
            case 22:
            case 23:
            case 25:
              break;
            default:
              throw Error(_(163));
          }
        pe || (t.flags & 512 && ei(t));
      } catch (m) {
        J(t, t.return, m);
      }
    }
    if (t === e) {
      R = null;
      break;
    }
    if (((n = t.sibling), n !== null)) {
      ((n.return = t.return), (R = n));
      break;
    }
    R = t.return;
  }
}
function mu(e) {
  for (; R !== null;) {
    var t = R;
    if (t === e) {
      R = null;
      break;
    }
    var n = t.sibling;
    if (n !== null) {
      ((n.return = t.return), (R = n));
      break;
    }
    R = t.return;
  }
}
function hu(e) {
  for (; R !== null;) {
    var t = R;
    try {
      switch (t.tag) {
        case 0:
        case 11:
        case 15:
          var n = t.return;
          try {
            Ll(4, t);
          } catch (a) {
            J(t, n, a);
          }
          break;
        case 1:
          var r = t.stateNode;
          if (typeof r.componentDidMount == "function") {
            var l = t.return;
            try {
              r.componentDidMount();
            } catch (a) {
              J(t, l, a);
            }
          }
          var o = t.return;
          try {
            ei(t);
          } catch (a) {
            J(t, o, a);
          }
          break;
        case 5:
          var i = t.return;
          try {
            ei(t);
          } catch (a) {
            J(t, i, a);
          }
      }
    } catch (a) {
      J(t, t.return, a);
    }
    if (t === e) {
      R = null;
      break;
    }
    var s = t.sibling;
    if (s !== null) {
      ((s.return = t.return), (R = s));
      break;
    }
    R = t.return;
  }
}
var Sp = Math.ceil,
  gl = ht.ReactCurrentDispatcher,
  Xi = ht.ReactCurrentOwner,
  Be = ht.ReactCurrentBatchConfig,
  A = 0,
  ie = null,
  te = null,
  ae = 0,
  Me = 0,
  pn = Dt(0),
  re = 0,
  hr = null,
  Gt = 0,
  Rl = 0,
  Zi = 0,
  bn = null,
  Se = null,
  bi = 0,
  Nn = 1 / 0,
  it = null,
  yl = !1,
  ri = null,
  Tt = null,
  Fr = !1,
  St = null,
  wl = 0,
  Jn = 0,
  li = null,
  Xr = -1,
  Zr = 0;
function ye() {
  return A & 6 ? ee() : Xr !== -1 ? Xr : (Xr = ee());
}
function Pt(e) {
  return e.mode & 1
    ? A & 2 && ae !== 0
      ? ae & -ae
      : op.transition !== null
        ? (Zr === 0 && (Zr = _a()), Zr)
        : ((e = V), e !== 0 || ((e = window.event), (e = e === void 0 ? 16 : Ma(e.type))), e)
    : 1;
}
function Xe(e, t, n, r) {
  if (50 < Jn) throw ((Jn = 0), (li = null), Error(_(185)));
  (gr(e, n, r),
    (!(A & 2) || e !== ie) &&
      (e === ie && (!(A & 2) && (Rl |= n), re === 4 && kt(e, ae)),
      Ne(e, r),
      n === 1 && A === 0 && !(t.mode & 1) && ((Nn = ee() + 500), Pl && It())));
}
function Ne(e, t) {
  var n = e.callbackNode;
  lf(e, t);
  var r = nl(e, e === ie ? ae : 0);
  if (r === 0) (n !== null && Es(n), (e.callbackNode = null), (e.callbackPriority = 0));
  else if (((t = r & -r), e.callbackPriority !== t)) {
    if ((n != null && Es(n), t === 1))
      (e.tag === 0 ? lp(vu.bind(null, e)) : Xa(vu.bind(null, e)),
        ep(function () {
          !(A & 6) && It();
        }),
        (n = null));
    else {
      switch (Ea(r)) {
        case 1:
          n = _i;
          break;
        case 4:
          n = xa;
          break;
        case 16:
          n = tl;
          break;
        case 536870912:
          n = Sa;
          break;
        default:
          n = tl;
      }
      n = Yc(n, Bc.bind(null, e));
    }
    ((e.callbackPriority = t), (e.callbackNode = n));
  }
}
function Bc(e, t) {
  if (((Xr = -1), (Zr = 0), A & 6)) throw Error(_(327));
  var n = e.callbackNode;
  if (wn() && e.callbackNode !== n) return null;
  var r = nl(e, e === ie ? ae : 0);
  if (r === 0) return null;
  if (r & 30 || r & e.expiredLanes || t) t = kl(e, r);
  else {
    t = r;
    var l = A;
    A |= 2;
    var o = Uc();
    (ie !== e || ae !== t) && ((it = null), (Nn = ee() + 500), Wt(e, t));
    do
      try {
        jp();
        break;
      } catch (s) {
        Vc(e, s);
      }
    while (!0);
    (Oi(), (gl.current = o), (A = l), te !== null ? (t = 0) : ((ie = null), (ae = 0), (t = re)));
  }
  if (t !== 0) {
    if ((t === 2 && ((l = zo(e)), l !== 0 && ((r = l), (t = oi(e, l)))), t === 1))
      throw ((n = hr), Wt(e, 0), kt(e, r), Ne(e, ee()), n);
    if (t === 6) kt(e, r);
    else {
      if (
        ((l = e.current.alternate),
        !(r & 30) &&
          !_p(l) &&
          ((t = kl(e, r)), t === 2 && ((o = zo(e)), o !== 0 && ((r = o), (t = oi(e, o)))), t === 1))
      )
        throw ((n = hr), Wt(e, 0), kt(e, r), Ne(e, ee()), n);
      switch (((e.finishedWork = l), (e.finishedLanes = r), t)) {
        case 0:
        case 1:
          throw Error(_(345));
        case 2:
          At(e, Se, it);
          break;
        case 3:
          if ((kt(e, r), (r & 130023424) === r && ((t = bi + 500 - ee()), 10 < t))) {
            if (nl(e, 0) !== 0) break;
            if (((l = e.suspendedLanes), (l & r) !== r)) {
              (ye(), (e.pingedLanes |= e.suspendedLanes & l));
              break;
            }
            e.timeoutHandle = Ao(At.bind(null, e, Se, it), t);
            break;
          }
          At(e, Se, it);
          break;
        case 4:
          if ((kt(e, r), (r & 4194240) === r)) break;
          for (t = e.eventTimes, l = -1; 0 < r;) {
            var i = 31 - Ge(r);
            ((o = 1 << i), (i = t[i]), i > l && (l = i), (r &= ~o));
          }
          if (
            ((r = l),
            (r = ee() - r),
            (r =
              (120 > r
                ? 120
                : 480 > r
                  ? 480
                  : 1080 > r
                    ? 1080
                    : 1920 > r
                      ? 1920
                      : 3e3 > r
                        ? 3e3
                        : 4320 > r
                          ? 4320
                          : 1960 * Sp(r / 1960)) - r),
            10 < r)
          ) {
            e.timeoutHandle = Ao(At.bind(null, e, Se, it), r);
            break;
          }
          At(e, Se, it);
          break;
        case 5:
          At(e, Se, it);
          break;
        default:
          throw Error(_(329));
      }
    }
  }
  return (Ne(e, ee()), e.callbackNode === n ? Bc.bind(null, e) : null);
}
function oi(e, t) {
  var n = bn;
  return (
    e.current.memoizedState.isDehydrated && (Wt(e, t).flags |= 256),
    (e = kl(e, t)),
    e !== 2 && ((t = Se), (Se = n), t !== null && ii(t)),
    e
  );
}
function ii(e) {
  Se === null ? (Se = e) : Se.push.apply(Se, e);
}
function _p(e) {
  for (var t = e; ;) {
    if (t.flags & 16384) {
      var n = t.updateQueue;
      if (n !== null && ((n = n.stores), n !== null))
        for (var r = 0; r < n.length; r++) {
          var l = n[r],
            o = l.getSnapshot;
          l = l.value;
          try {
            if (!Ze(o(), l)) return !1;
          } catch {
            return !1;
          }
        }
    }
    if (((n = t.child), t.subtreeFlags & 16384 && n !== null)) ((n.return = t), (t = n));
    else {
      if (t === e) break;
      for (; t.sibling === null;) {
        if (t.return === null || t.return === e) return !0;
        t = t.return;
      }
      ((t.sibling.return = t.return), (t = t.sibling));
    }
  }
  return !0;
}
function kt(e, t) {
  for (t &= ~Zi, t &= ~Rl, e.suspendedLanes |= t, e.pingedLanes &= ~t, e = e.expirationTimes; 0 < t;) {
    var n = 31 - Ge(t),
      r = 1 << n;
    ((e[n] = -1), (t &= ~r));
  }
}
function vu(e) {
  if (A & 6) throw Error(_(327));
  wn();
  var t = nl(e, 0);
  if (!(t & 1)) return (Ne(e, ee()), null);
  var n = kl(e, t);
  if (e.tag !== 0 && n === 2) {
    var r = zo(e);
    r !== 0 && ((t = r), (n = oi(e, r)));
  }
  if (n === 1) throw ((n = hr), Wt(e, 0), kt(e, t), Ne(e, ee()), n);
  if (n === 6) throw Error(_(345));
  return ((e.finishedWork = e.current.alternate), (e.finishedLanes = t), At(e, Se, it), Ne(e, ee()), null);
}
function Ji(e, t) {
  var n = A;
  A |= 1;
  try {
    return e(t);
  } finally {
    ((A = n), A === 0 && ((Nn = ee() + 500), Pl && It()));
  }
}
function Xt(e) {
  St !== null && St.tag === 0 && !(A & 6) && wn();
  var t = A;
  A |= 1;
  var n = Be.transition,
    r = V;
  try {
    if (((Be.transition = null), (V = 1), e)) return e();
  } finally {
    ((V = r), (Be.transition = n), (A = t), !(A & 6) && It());
  }
}
function qi() {
  ((Me = pn.current), Y(pn));
}
function Wt(e, t) {
  ((e.finishedWork = null), (e.finishedLanes = 0));
  var n = e.timeoutHandle;
  if ((n !== -1 && ((e.timeoutHandle = -1), qf(n)), te !== null))
    for (n = te.return; n !== null;) {
      var r = n;
      switch ((Ri(r), r.tag)) {
        case 1:
          ((r = r.type.childContextTypes), r != null && sl());
          break;
        case 3:
          (En(), Y(Ee), Y(me), Ui());
          break;
        case 5:
          Vi(r);
          break;
        case 4:
          En();
          break;
        case 13:
          Y(X);
          break;
        case 19:
          Y(X);
          break;
        case 10:
          Fi(r.type._context);
          break;
        case 22:
        case 23:
          qi();
      }
      n = n.return;
    }
  if (
    ((ie = e),
    (te = e = Mt(e.current, null)),
    (ae = Me = t),
    (re = 0),
    (hr = null),
    (Zi = Rl = Gt = 0),
    (Se = bn = null),
    Vt !== null)
  ) {
    for (t = 0; t < Vt.length; t++)
      if (((n = Vt[t]), (r = n.interleaved), r !== null)) {
        n.interleaved = null;
        var l = r.next,
          o = n.pending;
        if (o !== null) {
          var i = o.next;
          ((o.next = l), (r.next = i));
        }
        n.pending = r;
      }
    Vt = null;
  }
  return e;
}
function Vc(e, t) {
  do {
    var n = te;
    try {
      if ((Oi(), (Kr.current = vl), hl)) {
        for (var r = Z.memoizedState; r !== null;) {
          var l = r.queue;
          (l !== null && (l.pending = null), (r = r.next));
        }
        hl = !1;
      }
      if (
        ((Yt = 0),
        (oe = ne = Z = null),
        (Xn = !1),
        (fr = 0),
        (Xi.current = null),
        n === null || n.return === null)
      ) {
        ((re = 1), (hr = t), (te = null));
        break;
      }
      e: {
        var o = e,
          i = n.return,
          s = n,
          a = t;
        if (
          ((t = ae), (s.flags |= 32768), a !== null && typeof a == "object" && typeof a.then == "function")
        ) {
          var d = a,
            g = s,
            v = g.tag;
          if (!(g.mode & 1) && (v === 0 || v === 11 || v === 15)) {
            var m = g.alternate;
            m
              ? ((g.updateQueue = m.updateQueue), (g.memoizedState = m.memoizedState), (g.lanes = m.lanes))
              : ((g.updateQueue = null), (g.memoizedState = null));
          }
          var w = ru(i);
          if (w !== null) {
            ((w.flags &= -257), lu(w, i, s, o, t), w.mode & 1 && nu(o, d, t), (t = w), (a = d));
            var y = t.updateQueue;
            if (y === null) {
              var k = new Set();
              (k.add(a), (t.updateQueue = k));
            } else y.add(a);
            break e;
          } else {
            if (!(t & 1)) {
              (nu(o, d, t), es());
              break e;
            }
            a = Error(_(426));
          }
        } else if (G && s.mode & 1) {
          var L = ru(i);
          if (L !== null) {
            (!(L.flags & 65536) && (L.flags |= 256), lu(L, i, s, o, t), Di(jn(a, s)));
            break e;
          }
        }
        ((o = a = jn(a, s)), re !== 4 && (re = 2), bn === null ? (bn = [o]) : bn.push(o), (o = i));
        do {
          switch (o.tag) {
            case 3:
              ((o.flags |= 65536), (t &= -t), (o.lanes |= t));
              var f = Ec(o, a, t);
              Zs(o, f);
              break e;
            case 1:
              s = a;
              var c = o.type,
                p = o.stateNode;
              if (
                !(o.flags & 128) &&
                (typeof c.getDerivedStateFromError == "function" ||
                  (p !== null && typeof p.componentDidCatch == "function" && (Tt === null || !Tt.has(p))))
              ) {
                ((o.flags |= 65536), (t &= -t), (o.lanes |= t));
                var h = jc(o, s, t);
                Zs(o, h);
                break e;
              }
          }
          o = o.return;
        } while (o !== null);
      }
      Hc(n);
    } catch (E) {
      ((t = E), te === n && n !== null && (te = n = n.return));
      continue;
    }
    break;
  } while (!0);
}
function Uc() {
  var e = gl.current;
  return ((gl.current = vl), e === null ? vl : e);
}
function es() {
  ((re === 0 || re === 3 || re === 2) && (re = 4),
    ie === null || (!(Gt & 268435455) && !(Rl & 268435455)) || kt(ie, ae));
}
function kl(e, t) {
  var n = A;
  A |= 2;
  var r = Uc();
  (ie !== e || ae !== t) && ((it = null), Wt(e, t));
  do
    try {
      Ep();
      break;
    } catch (l) {
      Vc(e, l);
    }
  while (!0);
  if ((Oi(), (A = n), (gl.current = r), te !== null)) throw Error(_(261));
  return ((ie = null), (ae = 0), re);
}
function Ep() {
  for (; te !== null;) Wc(te);
}
function jp() {
  for (; te !== null && !Xd();) Wc(te);
}
function Wc(e) {
  var t = Kc(e.alternate, e, Me);
  ((e.memoizedProps = e.pendingProps), t === null ? Hc(e) : (te = t), (Xi.current = null));
}
function Hc(e) {
  var t = e;
  do {
    var n = t.alternate;
    if (((e = t.return), t.flags & 32768)) {
      if (((n = yp(n, t)), n !== null)) {
        ((n.flags &= 32767), (te = n));
        return;
      }
      if (e !== null) ((e.flags |= 32768), (e.subtreeFlags = 0), (e.deletions = null));
      else {
        ((re = 6), (te = null));
        return;
      }
    } else if (((n = gp(n, t, Me)), n !== null)) {
      te = n;
      return;
    }
    if (((t = t.sibling), t !== null)) {
      te = t;
      return;
    }
    te = t = e;
  } while (t !== null);
  re === 0 && (re = 5);
}
function At(e, t, n) {
  var r = V,
    l = Be.transition;
  try {
    ((Be.transition = null), (V = 1), Np(e, t, n, r));
  } finally {
    ((Be.transition = l), (V = r));
  }
  return null;
}
function Np(e, t, n, r) {
  do wn();
  while (St !== null);
  if (A & 6) throw Error(_(327));
  n = e.finishedWork;
  var l = e.finishedLanes;
  if (n === null) return null;
  if (((e.finishedWork = null), (e.finishedLanes = 0), n === e.current)) throw Error(_(177));
  ((e.callbackNode = null), (e.callbackPriority = 0));
  var o = n.lanes | n.childLanes;
  if (
    (of(e, o),
    e === ie && ((te = ie = null), (ae = 0)),
    (!(n.subtreeFlags & 2064) && !(n.flags & 2064)) ||
      Fr ||
      ((Fr = !0),
      Yc(tl, function () {
        return (wn(), null);
      })),
    (o = (n.flags & 15990) !== 0),
    n.subtreeFlags & 15990 || o)
  ) {
    ((o = Be.transition), (Be.transition = null));
    var i = V;
    V = 1;
    var s = A;
    ((A |= 4),
      (Xi.current = null),
      kp(e, n),
      $c(n, e),
      Kf(Fo),
      (rl = !!Oo),
      (Fo = Oo = null),
      (e.current = n),
      xp(n),
      Zd(),
      (A = s),
      (V = i),
      (Be.transition = o));
  } else e.current = n;
  if (
    (Fr && ((Fr = !1), (St = e), (wl = l)),
    (o = e.pendingLanes),
    o === 0 && (Tt = null),
    qd(n.stateNode),
    Ne(e, ee()),
    t !== null)
  )
    for (r = e.onRecoverableError, n = 0; n < t.length; n++)
      ((l = t[n]), r(l.value, { componentStack: l.stack, digest: l.digest }));
  if (yl) throw ((yl = !1), (e = ri), (ri = null), e);
  return (
    wl & 1 && e.tag !== 0 && wn(),
    (o = e.pendingLanes),
    o & 1 ? (e === li ? Jn++ : ((Jn = 0), (li = e))) : (Jn = 0),
    It(),
    null
  );
}
function wn() {
  if (St !== null) {
    var e = Ea(wl),
      t = Be.transition,
      n = V;
    try {
      if (((Be.transition = null), (V = 16 > e ? 16 : e), St === null)) var r = !1;
      else {
        if (((e = St), (St = null), (wl = 0), A & 6)) throw Error(_(331));
        var l = A;
        for (A |= 4, R = e.current; R !== null;) {
          var o = R,
            i = o.child;
          if (R.flags & 16) {
            var s = o.deletions;
            if (s !== null) {
              for (var a = 0; a < s.length; a++) {
                var d = s[a];
                for (R = d; R !== null;) {
                  var g = R;
                  switch (g.tag) {
                    case 0:
                    case 11:
                    case 15:
                      Zn(8, g, o);
                  }
                  var v = g.child;
                  if (v !== null) ((v.return = g), (R = v));
                  else
                    for (; R !== null;) {
                      g = R;
                      var m = g.sibling,
                        w = g.return;
                      if ((Ic(g), g === d)) {
                        R = null;
                        break;
                      }
                      if (m !== null) {
                        ((m.return = w), (R = m));
                        break;
                      }
                      R = w;
                    }
                }
              }
              var y = o.alternate;
              if (y !== null) {
                var k = y.child;
                if (k !== null) {
                  y.child = null;
                  do {
                    var L = k.sibling;
                    ((k.sibling = null), (k = L));
                  } while (k !== null);
                }
              }
              R = o;
            }
          }
          if (o.subtreeFlags & 2064 && i !== null) ((i.return = o), (R = i));
          else
            e: for (; R !== null;) {
              if (((o = R), o.flags & 2048))
                switch (o.tag) {
                  case 0:
                  case 11:
                  case 15:
                    Zn(9, o, o.return);
                }
              var f = o.sibling;
              if (f !== null) {
                ((f.return = o.return), (R = f));
                break e;
              }
              R = o.return;
            }
        }
        var c = e.current;
        for (R = c; R !== null;) {
          i = R;
          var p = i.child;
          if (i.subtreeFlags & 2064 && p !== null) ((p.return = i), (R = p));
          else
            e: for (i = c; R !== null;) {
              if (((s = R), s.flags & 2048))
                try {
                  switch (s.tag) {
                    case 0:
                    case 11:
                    case 15:
                      Ll(9, s);
                  }
                } catch (E) {
                  J(s, s.return, E);
                }
              if (s === i) {
                R = null;
                break e;
              }
              var h = s.sibling;
              if (h !== null) {
                ((h.return = s.return), (R = h));
                break e;
              }
              R = s.return;
            }
        }
        if (((A = l), It(), nt && typeof nt.onPostCommitFiberRoot == "function"))
          try {
            nt.onPostCommitFiberRoot(El, e);
          } catch {}
        r = !0;
      }
      return r;
    } finally {
      ((V = n), (Be.transition = t));
    }
  }
  return !1;
}
function gu(e, t, n) {
  ((t = jn(n, t)), (t = Ec(e, t, 1)), (e = Ct(e, t, 1)), (t = ye()), e !== null && (gr(e, 1, t), Ne(e, t)));
}
function J(e, t, n) {
  if (e.tag === 3) gu(e, e, n);
  else
    for (; t !== null;) {
      if (t.tag === 3) {
        gu(t, e, n);
        break;
      } else if (t.tag === 1) {
        var r = t.stateNode;
        if (
          typeof t.type.getDerivedStateFromError == "function" ||
          (typeof r.componentDidCatch == "function" && (Tt === null || !Tt.has(r)))
        ) {
          ((e = jn(n, e)),
            (e = jc(t, e, 1)),
            (t = Ct(t, e, 1)),
            (e = ye()),
            t !== null && (gr(t, 1, e), Ne(t, e)));
          break;
        }
      }
      t = t.return;
    }
}
function Cp(e, t, n) {
  var r = e.pingCache;
  (r !== null && r.delete(t),
    (t = ye()),
    (e.pingedLanes |= e.suspendedLanes & n),
    ie === e &&
      (ae & n) === n &&
      (re === 4 || (re === 3 && (ae & 130023424) === ae && 500 > ee() - bi) ? Wt(e, 0) : (Zi |= n)),
    Ne(e, t));
}
function Qc(e, t) {
  t === 0 && (e.mode & 1 ? ((t = Cr), (Cr <<= 1), !(Cr & 130023424) && (Cr = 4194304)) : (t = 1));
  var n = ye();
  ((e = pt(e, t)), e !== null && (gr(e, t, n), Ne(e, n)));
}
function Tp(e) {
  var t = e.memoizedState,
    n = 0;
  (t !== null && (n = t.retryLane), Qc(e, n));
}
function Pp(e, t) {
  var n = 0;
  switch (e.tag) {
    case 13:
      var r = e.stateNode,
        l = e.memoizedState;
      l !== null && (n = l.retryLane);
      break;
    case 19:
      r = e.stateNode;
      break;
    default:
      throw Error(_(314));
  }
  (r !== null && r.delete(t), Qc(e, n));
}
var Kc;
Kc = function (e, t, n) {
  if (e !== null)
    if (e.memoizedProps !== t.pendingProps || Ee.current) _e = !0;
    else {
      if (!(e.lanes & n) && !(t.flags & 128)) return ((_e = !1), vp(e, t, n));
      _e = !!(e.flags & 131072);
    }
  else ((_e = !1), G && t.flags & 1048576 && Za(t, cl, t.index));
  switch (((t.lanes = 0), t.tag)) {
    case 2:
      var r = t.type;
      (Gr(e, t), (e = t.pendingProps));
      var l = xn(t, me.current);
      (yn(t, n), (l = Hi(null, t, r, e, l, n)));
      var o = Qi();
      return (
        (t.flags |= 1),
        typeof l == "object" && l !== null && typeof l.render == "function" && l.$$typeof === void 0
          ? ((t.tag = 1),
            (t.memoizedState = null),
            (t.updateQueue = null),
            je(r) ? ((o = !0), ul(t)) : (o = !1),
            (t.memoizedState = l.state !== null && l.state !== void 0 ? l.state : null),
            Ai(t),
            (l.updater = zl),
            (t.stateNode = l),
            (l._reactInternals = t),
            Ko(t, r, e, n),
            (t = Xo(null, t, r, !0, o, n)))
          : ((t.tag = 0), G && o && Li(t), ge(null, t, l, n), (t = t.child)),
        t
      );
    case 16:
      r = t.elementType;
      e: {
        switch (
          (Gr(e, t),
          (e = t.pendingProps),
          (l = r._init),
          (r = l(r._payload)),
          (t.type = r),
          (l = t.tag = zp(r)),
          (e = Qe(r, e)),
          l)
        ) {
          case 0:
            t = Go(null, t, r, e, n);
            break e;
          case 1:
            t = su(null, t, r, e, n);
            break e;
          case 11:
            t = ou(null, t, r, e, n);
            break e;
          case 14:
            t = iu(null, t, r, Qe(r.type, e), n);
            break e;
        }
        throw Error(_(306, r, ""));
      }
      return t;
    case 0:
      return (
        (r = t.type),
        (l = t.pendingProps),
        (l = t.elementType === r ? l : Qe(r, l)),
        Go(e, t, r, l, n)
      );
    case 1:
      return (
        (r = t.type),
        (l = t.pendingProps),
        (l = t.elementType === r ? l : Qe(r, l)),
        su(e, t, r, l, n)
      );
    case 3:
      e: {
        if ((Pc(t), e === null)) throw Error(_(387));
        ((r = t.pendingProps), (o = t.memoizedState), (l = o.element), nc(e, t), pl(t, r, null, n));
        var i = t.memoizedState;
        if (((r = i.element), o.isDehydrated))
          if (
            ((o = {
              element: r,
              isDehydrated: !1,
              cache: i.cache,
              pendingSuspenseBoundaries: i.pendingSuspenseBoundaries,
              transitions: i.transitions,
            }),
            (t.updateQueue.baseState = o),
            (t.memoizedState = o),
            t.flags & 256)
          ) {
            ((l = jn(Error(_(423)), t)), (t = uu(e, t, r, n, l)));
            break e;
          } else if (r !== l) {
            ((l = jn(Error(_(424)), t)), (t = uu(e, t, r, n, l)));
            break e;
          } else
            for (
              ze = Nt(t.stateNode.containerInfo.firstChild),
                Le = t,
                G = !0,
                Ye = null,
                n = ec(t, null, r, n),
                t.child = n;
              n;
            )
              ((n.flags = (n.flags & -3) | 4096), (n = n.sibling));
        else {
          if ((Sn(), r === l)) {
            t = mt(e, t, n);
            break e;
          }
          ge(e, t, r, n);
        }
        t = t.child;
      }
      return t;
    case 5:
      return (
        rc(t),
        e === null && Wo(t),
        (r = t.type),
        (l = t.pendingProps),
        (o = e !== null ? e.memoizedProps : null),
        (i = l.children),
        $o(r, l) ? (i = null) : o !== null && $o(r, o) && (t.flags |= 32),
        Tc(e, t),
        ge(e, t, i, n),
        t.child
      );
    case 6:
      return (e === null && Wo(t), null);
    case 13:
      return Mc(e, t, n);
    case 4:
      return (
        Bi(t, t.stateNode.containerInfo),
        (r = t.pendingProps),
        e === null ? (t.child = _n(t, null, r, n)) : ge(e, t, r, n),
        t.child
      );
    case 11:
      return (
        (r = t.type),
        (l = t.pendingProps),
        (l = t.elementType === r ? l : Qe(r, l)),
        ou(e, t, r, l, n)
      );
    case 7:
      return (ge(e, t, t.pendingProps, n), t.child);
    case 8:
      return (ge(e, t, t.pendingProps.children, n), t.child);
    case 12:
      return (ge(e, t, t.pendingProps.children, n), t.child);
    case 10:
      e: {
        if (
          ((r = t.type._context),
          (l = t.pendingProps),
          (o = t.memoizedProps),
          (i = l.value),
          Q(dl, r._currentValue),
          (r._currentValue = i),
          o !== null)
        )
          if (Ze(o.value, i)) {
            if (o.children === l.children && !Ee.current) {
              t = mt(e, t, n);
              break e;
            }
          } else
            for (o = t.child, o !== null && (o.return = t); o !== null;) {
              var s = o.dependencies;
              if (s !== null) {
                i = o.child;
                for (var a = s.firstContext; a !== null;) {
                  if (a.context === r) {
                    if (o.tag === 1) {
                      ((a = ct(-1, n & -n)), (a.tag = 2));
                      var d = o.updateQueue;
                      if (d !== null) {
                        d = d.shared;
                        var g = d.pending;
                        (g === null ? (a.next = a) : ((a.next = g.next), (g.next = a)), (d.pending = a));
                      }
                    }
                    ((o.lanes |= n),
                      (a = o.alternate),
                      a !== null && (a.lanes |= n),
                      Ho(o.return, n, t),
                      (s.lanes |= n));
                    break;
                  }
                  a = a.next;
                }
              } else if (o.tag === 10) i = o.type === t.type ? null : o.child;
              else if (o.tag === 18) {
                if (((i = o.return), i === null)) throw Error(_(341));
                ((i.lanes |= n),
                  (s = i.alternate),
                  s !== null && (s.lanes |= n),
                  Ho(i, n, t),
                  (i = o.sibling));
              } else i = o.child;
              if (i !== null) i.return = o;
              else
                for (i = o; i !== null;) {
                  if (i === t) {
                    i = null;
                    break;
                  }
                  if (((o = i.sibling), o !== null)) {
                    ((o.return = i.return), (i = o));
                    break;
                  }
                  i = i.return;
                }
              o = i;
            }
        (ge(e, t, l.children, n), (t = t.child));
      }
      return t;
    case 9:
      return (
        (l = t.type),
        (r = t.pendingProps.children),
        yn(t, n),
        (l = Ve(l)),
        (r = r(l)),
        (t.flags |= 1),
        ge(e, t, r, n),
        t.child
      );
    case 14:
      return ((r = t.type), (l = Qe(r, t.pendingProps)), (l = Qe(r.type, l)), iu(e, t, r, l, n));
    case 15:
      return Nc(e, t, t.type, t.pendingProps, n);
    case 17:
      return (
        (r = t.type),
        (l = t.pendingProps),
        (l = t.elementType === r ? l : Qe(r, l)),
        Gr(e, t),
        (t.tag = 1),
        je(r) ? ((e = !0), ul(t)) : (e = !1),
        yn(t, n),
        _c(t, r, l),
        Ko(t, r, l, n),
        Xo(null, t, r, !0, e, n)
      );
    case 19:
      return zc(e, t, n);
    case 22:
      return Cc(e, t, n);
  }
  throw Error(_(156, t.tag));
};
function Yc(e, t) {
  return ka(e, t);
}
function Mp(e, t, n, r) {
  ((this.tag = e),
    (this.key = n),
    (this.sibling = this.child = this.return = this.stateNode = this.type = this.elementType = null),
    (this.index = 0),
    (this.ref = null),
    (this.pendingProps = t),
    (this.dependencies = this.memoizedState = this.updateQueue = this.memoizedProps = null),
    (this.mode = r),
    (this.subtreeFlags = this.flags = 0),
    (this.deletions = null),
    (this.childLanes = this.lanes = 0),
    (this.alternate = null));
}
function Ae(e, t, n, r) {
  return new Mp(e, t, n, r);
}
function ts(e) {
  return ((e = e.prototype), !(!e || !e.isReactComponent));
}
function zp(e) {
  if (typeof e == "function") return ts(e) ? 1 : 0;
  if (e != null) {
    if (((e = e.$$typeof), e === ki)) return 11;
    if (e === xi) return 14;
  }
  return 2;
}
function Mt(e, t) {
  var n = e.alternate;
  return (
    n === null
      ? ((n = Ae(e.tag, t, e.key, e.mode)),
        (n.elementType = e.elementType),
        (n.type = e.type),
        (n.stateNode = e.stateNode),
        (n.alternate = e),
        (e.alternate = n))
      : ((n.pendingProps = t), (n.type = e.type), (n.flags = 0), (n.subtreeFlags = 0), (n.deletions = null)),
    (n.flags = e.flags & 14680064),
    (n.childLanes = e.childLanes),
    (n.lanes = e.lanes),
    (n.child = e.child),
    (n.memoizedProps = e.memoizedProps),
    (n.memoizedState = e.memoizedState),
    (n.updateQueue = e.updateQueue),
    (t = e.dependencies),
    (n.dependencies = t === null ? null : { lanes: t.lanes, firstContext: t.firstContext }),
    (n.sibling = e.sibling),
    (n.index = e.index),
    (n.ref = e.ref),
    n
  );
}
function br(e, t, n, r, l, o) {
  var i = 2;
  if (((r = e), typeof e == "function")) ts(e) && (i = 1);
  else if (typeof e == "string") i = 5;
  else
    e: switch (e) {
      case nn:
        return Ht(n.children, l, o, t);
      case wi:
        ((i = 8), (l |= 8));
        break;
      case vo:
        return ((e = Ae(12, n, t, l | 2)), (e.elementType = vo), (e.lanes = o), e);
      case go:
        return ((e = Ae(13, n, t, l)), (e.elementType = go), (e.lanes = o), e);
      case yo:
        return ((e = Ae(19, n, t, l)), (e.elementType = yo), (e.lanes = o), e);
      case ra:
        return Dl(n, l, o, t);
      default:
        if (typeof e == "object" && e !== null)
          switch (e.$$typeof) {
            case ta:
              i = 10;
              break e;
            case na:
              i = 9;
              break e;
            case ki:
              i = 11;
              break e;
            case xi:
              i = 14;
              break e;
            case gt:
              ((i = 16), (r = null));
              break e;
          }
        throw Error(_(130, e == null ? e : typeof e, ""));
    }
  return ((t = Ae(i, n, t, l)), (t.elementType = e), (t.type = r), (t.lanes = o), t);
}
function Ht(e, t, n, r) {
  return ((e = Ae(7, e, r, t)), (e.lanes = n), e);
}
function Dl(e, t, n, r) {
  return ((e = Ae(22, e, r, t)), (e.elementType = ra), (e.lanes = n), (e.stateNode = { isHidden: !1 }), e);
}
function co(e, t, n) {
  return ((e = Ae(6, e, null, t)), (e.lanes = n), e);
}
function fo(e, t, n) {
  return (
    (t = Ae(4, e.children !== null ? e.children : [], e.key, t)),
    (t.lanes = n),
    (t.stateNode = {
      containerInfo: e.containerInfo,
      pendingChildren: null,
      implementation: e.implementation,
    }),
    t
  );
}
function Lp(e, t, n, r, l) {
  ((this.tag = t),
    (this.containerInfo = e),
    (this.finishedWork = this.pingCache = this.current = this.pendingChildren = null),
    (this.timeoutHandle = -1),
    (this.callbackNode = this.pendingContext = this.context = null),
    (this.callbackPriority = 0),
    (this.eventTimes = Ql(0)),
    (this.expirationTimes = Ql(-1)),
    (this.entangledLanes =
      this.finishedLanes =
      this.mutableReadLanes =
      this.expiredLanes =
      this.pingedLanes =
      this.suspendedLanes =
      this.pendingLanes =
        0),
    (this.entanglements = Ql(0)),
    (this.identifierPrefix = r),
    (this.onRecoverableError = l),
    (this.mutableSourceEagerHydrationData = null));
}
function ns(e, t, n, r, l, o, i, s, a) {
  return (
    (e = new Lp(e, t, n, s, a)),
    t === 1 ? ((t = 1), o === !0 && (t |= 8)) : (t = 0),
    (o = Ae(3, null, null, t)),
    (e.current = o),
    (o.stateNode = e),
    (o.memoizedState = {
      element: r,
      isDehydrated: n,
      cache: null,
      transitions: null,
      pendingSuspenseBoundaries: null,
    }),
    Ai(o),
    e
  );
}
function Rp(e, t, n) {
  var r = 3 < arguments.length && arguments[3] !== void 0 ? arguments[3] : null;
  return { $$typeof: tn, key: r == null ? null : "" + r, children: e, containerInfo: t, implementation: n };
}
function Gc(e) {
  if (!e) return Lt;
  e = e._reactInternals;
  e: {
    if (bt(e) !== e || e.tag !== 1) throw Error(_(170));
    var t = e;
    do {
      switch (t.tag) {
        case 3:
          t = t.stateNode.context;
          break e;
        case 1:
          if (je(t.type)) {
            t = t.stateNode.__reactInternalMemoizedMergedChildContext;
            break e;
          }
      }
      t = t.return;
    } while (t !== null);
    throw Error(_(171));
  }
  if (e.tag === 1) {
    var n = e.type;
    if (je(n)) return Ga(e, n, t);
  }
  return t;
}
function Xc(e, t, n, r, l, o, i, s, a) {
  return (
    (e = ns(n, r, !0, e, l, o, i, s, a)),
    (e.context = Gc(null)),
    (n = e.current),
    (r = ye()),
    (l = Pt(n)),
    (o = ct(r, l)),
    (o.callback = t ?? null),
    Ct(n, o, l),
    (e.current.lanes = l),
    gr(e, l, r),
    Ne(e, r),
    e
  );
}
function Il(e, t, n, r) {
  var l = t.current,
    o = ye(),
    i = Pt(l);
  return (
    (n = Gc(n)),
    t.context === null ? (t.context = n) : (t.pendingContext = n),
    (t = ct(o, i)),
    (t.payload = { element: e }),
    (r = r === void 0 ? null : r),
    r !== null && (t.callback = r),
    (e = Ct(l, t, i)),
    e !== null && (Xe(e, l, i, o), Qr(e, l, i)),
    i
  );
}
function xl(e) {
  if (((e = e.current), !e.child)) return null;
  switch (e.child.tag) {
    case 5:
      return e.child.stateNode;
    default:
      return e.child.stateNode;
  }
}
function yu(e, t) {
  if (((e = e.memoizedState), e !== null && e.dehydrated !== null)) {
    var n = e.retryLane;
    e.retryLane = n !== 0 && n < t ? n : t;
  }
}
function rs(e, t) {
  (yu(e, t), (e = e.alternate) && yu(e, t));
}
function Dp() {
  return null;
}
var Zc =
  typeof reportError == "function"
    ? reportError
    : function (e) {
        console.error(e);
      };
function ls(e) {
  this._internalRoot = e;
}
Ol.prototype.render = ls.prototype.render = function (e) {
  var t = this._internalRoot;
  if (t === null) throw Error(_(409));
  Il(e, t, null, null);
};
Ol.prototype.unmount = ls.prototype.unmount = function () {
  var e = this._internalRoot;
  if (e !== null) {
    this._internalRoot = null;
    var t = e.containerInfo;
    (Xt(function () {
      Il(null, e, null, null);
    }),
      (t[ft] = null));
  }
};
function Ol(e) {
  this._internalRoot = e;
}
Ol.prototype.unstable_scheduleHydration = function (e) {
  if (e) {
    var t = Ca();
    e = { blockedOn: null, target: e, priority: t };
    for (var n = 0; n < wt.length && t !== 0 && t < wt[n].priority; n++);
    (wt.splice(n, 0, e), n === 0 && Pa(e));
  }
};
function os(e) {
  return !(!e || (e.nodeType !== 1 && e.nodeType !== 9 && e.nodeType !== 11));
}
function Fl(e) {
  return !(
    !e ||
    (e.nodeType !== 1 &&
      e.nodeType !== 9 &&
      e.nodeType !== 11 &&
      (e.nodeType !== 8 || e.nodeValue !== " react-mount-point-unstable "))
  );
}
function wu() {}
function Ip(e, t, n, r, l) {
  if (l) {
    if (typeof r == "function") {
      var o = r;
      r = function () {
        var d = xl(i);
        o.call(d);
      };
    }
    var i = Xc(t, r, e, 0, null, !1, !1, "", wu);
    return (
      (e._reactRootContainer = i),
      (e[ft] = i.current),
      sr(e.nodeType === 8 ? e.parentNode : e),
      Xt(),
      i
    );
  }
  for (; (l = e.lastChild);) e.removeChild(l);
  if (typeof r == "function") {
    var s = r;
    r = function () {
      var d = xl(a);
      s.call(d);
    };
  }
  var a = ns(e, 0, !1, null, null, !1, !1, "", wu);
  return (
    (e._reactRootContainer = a),
    (e[ft] = a.current),
    sr(e.nodeType === 8 ? e.parentNode : e),
    Xt(function () {
      Il(t, a, n, r);
    }),
    a
  );
}
function $l(e, t, n, r, l) {
  var o = n._reactRootContainer;
  if (o) {
    var i = o;
    if (typeof l == "function") {
      var s = l;
      l = function () {
        var a = xl(i);
        s.call(a);
      };
    }
    Il(t, i, e, l);
  } else i = Ip(n, t, e, l, r);
  return xl(i);
}
ja = function (e) {
  switch (e.tag) {
    case 3:
      var t = e.stateNode;
      if (t.current.memoizedState.isDehydrated) {
        var n = Un(t.pendingLanes);
        n !== 0 && (Ei(t, n | 1), Ne(t, ee()), !(A & 6) && ((Nn = ee() + 500), It()));
      }
      break;
    case 13:
      (Xt(function () {
        var r = pt(e, 1);
        if (r !== null) {
          var l = ye();
          Xe(r, e, 1, l);
        }
      }),
        rs(e, 1));
  }
};
ji = function (e) {
  if (e.tag === 13) {
    var t = pt(e, 134217728);
    if (t !== null) {
      var n = ye();
      Xe(t, e, 134217728, n);
    }
    rs(e, 134217728);
  }
};
Na = function (e) {
  if (e.tag === 13) {
    var t = Pt(e),
      n = pt(e, t);
    if (n !== null) {
      var r = ye();
      Xe(n, e, t, r);
    }
    rs(e, t);
  }
};
Ca = function () {
  return V;
};
Ta = function (e, t) {
  var n = V;
  try {
    return ((V = e), t());
  } finally {
    V = n;
  }
};
To = function (e, t, n) {
  switch (t) {
    case "input":
      if ((xo(e, n), (t = n.name), n.type === "radio" && t != null)) {
        for (n = e; n.parentNode;) n = n.parentNode;
        for (
          n = n.querySelectorAll("input[name=" + JSON.stringify("" + t) + '][type="radio"]'), t = 0;
          t < n.length;
          t++
        ) {
          var r = n[t];
          if (r !== e && r.form === e.form) {
            var l = Tl(r);
            if (!l) throw Error(_(90));
            (oa(r), xo(r, l));
          }
        }
      }
      break;
    case "textarea":
      sa(e, n);
      break;
    case "select":
      ((t = n.value), t != null && mn(e, !!n.multiple, t, !1));
  }
};
ma = Ji;
ha = Xt;
var Op = { usingClientEntryPoint: !1, Events: [wr, sn, Tl, fa, pa, Ji] },
  Fn = { findFiberByHostInstance: Bt, bundleType: 0, version: "18.3.1", rendererPackageName: "react-dom" },
  Fp = {
    bundleType: Fn.bundleType,
    version: Fn.version,
    rendererPackageName: Fn.rendererPackageName,
    rendererConfig: Fn.rendererConfig,
    overrideHookState: null,
    overrideHookStateDeletePath: null,
    overrideHookStateRenamePath: null,
    overrideProps: null,
    overridePropsDeletePath: null,
    overridePropsRenamePath: null,
    setErrorHandler: null,
    setSuspenseHandler: null,
    scheduleUpdate: null,
    currentDispatcherRef: ht.ReactCurrentDispatcher,
    findHostInstanceByFiber: function (e) {
      return ((e = ya(e)), e === null ? null : e.stateNode);
    },
    findFiberByHostInstance: Fn.findFiberByHostInstance || Dp,
    findHostInstancesForRefresh: null,
    scheduleRefresh: null,
    scheduleRoot: null,
    setRefreshHandler: null,
    getCurrentFiber: null,
    reconcilerVersion: "18.3.1-next-f1338f8080-20240426",
  };
if (typeof __REACT_DEVTOOLS_GLOBAL_HOOK__ < "u") {
  var $r = __REACT_DEVTOOLS_GLOBAL_HOOK__;
  if (!$r.isDisabled && $r.supportsFiber)
    try {
      ((El = $r.inject(Fp)), (nt = $r));
    } catch {}
}
De.__SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED = Op;
De.createPortal = function (e, t) {
  var n = 2 < arguments.length && arguments[2] !== void 0 ? arguments[2] : null;
  if (!os(t)) throw Error(_(200));
  return Rp(e, t, null, n);
};
De.createRoot = function (e, t) {
  if (!os(e)) throw Error(_(299));
  var n = !1,
    r = "",
    l = Zc;
  return (
    t != null &&
      (t.unstable_strictMode === !0 && (n = !0),
      t.identifierPrefix !== void 0 && (r = t.identifierPrefix),
      t.onRecoverableError !== void 0 && (l = t.onRecoverableError)),
    (t = ns(e, 1, !1, null, null, n, !1, r, l)),
    (e[ft] = t.current),
    sr(e.nodeType === 8 ? e.parentNode : e),
    new ls(t)
  );
};
De.findDOMNode = function (e) {
  if (e == null) return null;
  if (e.nodeType === 1) return e;
  var t = e._reactInternals;
  if (t === void 0)
    throw typeof e.render == "function" ? Error(_(188)) : ((e = Object.keys(e).join(",")), Error(_(268, e)));
  return ((e = ya(t)), (e = e === null ? null : e.stateNode), e);
};
De.flushSync = function (e) {
  return Xt(e);
};
De.hydrate = function (e, t, n) {
  if (!Fl(t)) throw Error(_(200));
  return $l(null, e, t, !0, n);
};
De.hydrateRoot = function (e, t, n) {
  if (!os(e)) throw Error(_(405));
  var r = (n != null && n.hydratedSources) || null,
    l = !1,
    o = "",
    i = Zc;
  if (
    (n != null &&
      (n.unstable_strictMode === !0 && (l = !0),
      n.identifierPrefix !== void 0 && (o = n.identifierPrefix),
      n.onRecoverableError !== void 0 && (i = n.onRecoverableError)),
    (t = Xc(t, null, e, 1, n ?? null, l, !1, o, i)),
    (e[ft] = t.current),
    sr(e),
    r)
  )
    for (e = 0; e < r.length; e++)
      ((n = r[e]),
        (l = n._getVersion),
        (l = l(n._source)),
        t.mutableSourceEagerHydrationData == null
          ? (t.mutableSourceEagerHydrationData = [n, l])
          : t.mutableSourceEagerHydrationData.push(n, l));
  return new Ol(t);
};
De.render = function (e, t, n) {
  if (!Fl(t)) throw Error(_(200));
  return $l(null, e, t, !1, n);
};
De.unmountComponentAtNode = function (e) {
  if (!Fl(e)) throw Error(_(40));
  return e._reactRootContainer
    ? (Xt(function () {
        $l(null, null, e, !1, function () {
          ((e._reactRootContainer = null), (e[ft] = null));
        });
      }),
      !0)
    : !1;
};
De.unstable_batchedUpdates = Ji;
De.unstable_renderSubtreeIntoContainer = function (e, t, n, r) {
  if (!Fl(n)) throw Error(_(200));
  if (e == null || e._reactInternals === void 0) throw Error(_(38));
  return $l(e, t, n, !1, r);
};
De.version = "18.3.1-next-f1338f8080-20240426";
function bc() {
  if (!(
    typeof __REACT_DEVTOOLS_GLOBAL_HOOK__ > "u" ||
    typeof __REACT_DEVTOOLS_GLOBAL_HOOK__.checkDCE != "function"
  ))
    try {
      __REACT_DEVTOOLS_GLOBAL_HOOK__.checkDCE(bc);
    } catch (e) {
      console.error(e);
    }
}
(bc(), (bu.exports = De));
var $p = bu.exports,
  ku = $p;
((mo.createRoot = ku.createRoot), (mo.hydrateRoot = ku.hydrateRoot));
const Ap = [
    "home",
    "datasets",
    "tokenizers",
    "evaluation",
    "metrics",
    "results",
    "explorer",
  ],
  Bp = new Set(Ap);
function Vp(e) {
  let t = (e || "").replace(/^#/, "").trim().toLowerCase();
  if (((t = t.replace(/[?=&/].*$/, "")), !t)) return { section: "home", rest: "" };
  const n = t.indexOf("-"),
    r = n === -1 ? t : t.slice(0, n),
    l = n === -1 ? "" : t.slice(n + 1);
  // "#tokenizers-playground" is another name for the bottleneck playground.
  if (r === "tokenizers" && l === "playground") return { section: "tokenizers", rest: "bottlenecks" };
  // The WanNeural family is merged into Conv-VAE: its old address opens the Conv-VAE family.
  if (r === "tokenizers" && l === "wanneural") return { section: "tokenizers", rest: "conv-vae" };
  // The earlier result browser is retired: its old addresses open the explorer.
  if (r === "explorer" && (l === "legacy" || l === "browser")) return { section: "explorer", rest: "" };
  // The Overview page is retired: its evaluation text and desiderata map now open the Evaluation page.
  if (r === "overview") return { section: "evaluation", rest: "" };
  // The Compute page is retired.
  if (r === "results" && l === "compute") return { section: "results", rest: "" };
  return Bp.has(r) ? { section: r, rest: l } : { section: "home", rest: "" };
}
function B(e, t) {
  return t ? `#${e}-${t}` : `#${e}`;
}
function Rh(e) {
  const t = e.startsWith("#") ? e : `#${e}`;
  if (location.hash === t) {
    window.dispatchEvent(new HashChangeEvent("hashchange"));
    return;
  }
  location.hash = t;
}
function xu() {
  return Vp(typeof location < "u" ? location.hash : "");
}
function Up() {
  const [e, t] = x.useState(() => xu());
  return (
    x.useEffect(() => {
      const n = () => t(xu());
      return (window.addEventListener("hashchange", n), () => window.removeEventListener("hashchange", n));
    }, []),
    e
  );
}
function Wp(e) {
  return e
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}
function Dh(e) {
  x.useEffect(() => {
    e && (document.title = `${e} · NTT`);
  }, [e]);
}
const Su = (e) => {
    let t;
    const n = new Set(),
      r = (d, g) => {
        const v = typeof d == "function" ? d(t) : d;
        if (!Object.is(v, t)) {
          const m = t;
          ((t = (g ?? (typeof v != "object" || v === null)) ? v : Object.assign({}, t, v)),
            n.forEach((w) => w(t, m)));
        }
      },
      l = () => t,
      s = {
        setState: r,
        getState: l,
        getInitialState: () => a,
        subscribe: (d) => (n.add(d), () => n.delete(d)),
      },
      a = (t = e(r, l, s));
    return s;
  },
  Hp = (e) => (e ? Su(e) : Su),
  Qp = (e) => e;
function Kp(e, t = Qp) {
  const n = An.useSyncExternalStore(
    e.subscribe,
    An.useCallback(() => t(e.getState()), [e, t]),
    An.useCallback(() => t(e.getInitialState()), [e, t]),
  );
  return (An.useDebugValue(n), n);
}
const _u = (e) => {
    const t = Hp(e),
      n = (r) => Kp(t, r);
    return (Object.assign(n, t), n);
  },
  Yp = (e) => (e ? _u(e) : _u),
  Jc = "nt-theme";
function Gp() {
  try {
    const e = localStorage.getItem(Jc);
    if (e === "light" || e === "dark" || e === "system") return e;
  } catch {}
  return "system";
}
function qc(e) {
  const t = document.documentElement;
  e === "system" ? t.removeAttribute("data-theme") : t.setAttribute("data-theme", e);
}
const si = Yp((e, t) => ({
  pref: "system",
  setPref: (n) => {
    qc(n);
    try {
      localStorage.setItem(Jc, n);
    } catch {}
    e({ pref: n });
  },
  cycle: () => {
    const n = ["system", "light", "dark"],
      r = n[(n.indexOf(t().pref) + 1) % n.length];
    t().setPref(r);
  },
}));
function Xp() {
  const e = Gp();
  (qc(e), si.setState({ pref: e }));
}
function ui() {
  var t;
  const e = document.documentElement.getAttribute("data-theme");
  return e === "dark" || e === "light"
    ? e
    : (t = window.matchMedia) != null && t.call(window, "(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
}
function Zp(e) {
  var o, i;
  let t = ui();
  const n = () => {
      const s = ui();
      s !== t && ((t = s), e(s));
    },
    r = new MutationObserver(n);
  r.observe(document.documentElement, { attributes: !0, attributeFilter: ["data-theme"] });
  const l = (o = window.matchMedia) == null ? void 0 : o.call(window, "(prefers-color-scheme: dark)");
  return (
    (i = l == null ? void 0 : l.addEventListener) == null || i.call(l, "change", n),
    () => {
      var s;
      (r.disconnect(), (s = l == null ? void 0 : l.removeEventListener) == null || s.call(l, "change", n));
    }
  );
}
function is() {
  const [e, t] = x.useState(() => (typeof document > "u" ? "light" : ui()));
  return (x.useEffect(() => Zp(t), []), e);
}
function ed() {
  const [e, t] = x.useState(() => {
    var n;
    return (
      ((n = window.matchMedia) == null
        ? void 0
        : n.call(window, "(prefers-reduced-motion: reduce)").matches) ?? !1
    );
  });
  return (
    x.useEffect(() => {
      var l, o;
      const n = (l = window.matchMedia) == null ? void 0 : l.call(window, "(prefers-reduced-motion: reduce)");
      if (!n) return;
      const r = () => t(n.matches);
      return (
        (o = n.addEventListener) == null || o.call(n, "change", r),
        () => {
          var i;
          return (i = n.removeEventListener) == null ? void 0 : i.call(n, "change", r);
        }
      );
    }, []),
    e
  );
}
function bp(e, t) {
  const [n, r] = x.useState([]),
    [l, o] = x.useState(null);
  return (
    x.useEffect(() => {
      const i = e.current;
      if (!i) return;
      let s = 0;
      const a = () => {
          const g = new Set(),
            m = Array.from(i.querySelectorAll("h2, h3"))
              .filter((w) => {
                var y;
                return !w.closest(".cf, .no-toc") && ((y = w.textContent) == null ? void 0 : y.trim());
              })
              .map((w) => {
                var f;
                let y = w.id || Wp(w.textContent ?? ""),
                  k = y,
                  L = 2;
                for (; g.has(y);) y = `${k}-${L++}`;
                return (
                  g.add(y),
                  w.id !== y && (w.id = y),
                  {
                    id: y,
                    text: ((f = w.textContent) == null ? void 0 : f.trim()) ?? "",
                    level: w.tagName === "H2" ? 2 : 3,
                  }
                );
              });
          r((w) =>
            w.length === m.length &&
            w.every((y, k) => {
              var L, f;
              return (
                y.id === ((L = m[k]) == null ? void 0 : L.id) &&
                y.text === ((f = m[k]) == null ? void 0 : f.text)
              );
            })
              ? w
              : m,
          );
        },
        d = new MutationObserver(() => {
          (cancelAnimationFrame(s), (s = requestAnimationFrame(a)));
        });
      return (
        d.observe(i, { childList: !0, subtree: !0, characterData: !0 }),
        a(),
        () => {
          (d.disconnect(), cancelAnimationFrame(s));
        }
      );
    }, [e, t]),
    x.useEffect(() => {
      if (!n.length) {
        o(null);
        return;
      }
      const i = parseInt(getComputedStyle(document.documentElement).getPropertyValue("--nav-h")) || 56;
      let s = 0;
      const a = () => {
          var v;
          s = 0;
          let g = ((v = n[0]) == null ? void 0 : v.id) ?? null;
          for (const m of n) {
            const w = document.getElementById(m.id);
            if (w)
              if (w.getBoundingClientRect().top - i - 24 <= 0) g = m.id;
              else break;
          }
          o(g);
        },
        d = () => {
          s || (s = requestAnimationFrame(a));
        };
      return (
        window.addEventListener("scroll", d, { passive: !0 }),
        window.addEventListener("resize", d),
        a(),
        () => {
          (window.removeEventListener("scroll", d),
            window.removeEventListener("resize", d),
            cancelAnimationFrame(s));
        }
      );
    }, [n]),
    { items: n, active: l }
  );
}
function Eu(e) {
  var r;
  const t = document.getElementById(e);
  if (!t) return;
  const n =
    (r = window.matchMedia) == null ? void 0 : r.call(window, "(prefers-reduced-motion: reduce)").matches;
  (t.scrollIntoView({ behavior: n ? "auto" : "smooth", block: "start" }),
    t.setAttribute("tabindex", "-1"),
    t.focus({ preventScroll: !0 }));
}
const ju = [
    { label: "Home", section: "home" },
    { label: "Datasets", section: "datasets" },
    { label: "Tokenizers", section: "tokenizers" },
    { label: "Evaluation", section: "evaluation", also: ["metrics"] },
    { label: "Results", section: "results" },
    { label: "Explorer", section: "explorer" },
  ],
  Nu = [],
  Ar = { system: "System", light: "Light", dark: "Dark" };
function Jp({ pref: e }) {
  return e === "light"
    ? u.jsxs("svg", {
        width: "14",
        height: "14",
        viewBox: "0 0 14 14",
        "aria-hidden": "true",
        children: [
          u.jsx("circle", {
            cx: "7",
            cy: "7",
            r: "3",
            fill: "none",
            stroke: "currentColor",
            strokeWidth: "1.4",
          }),
          u.jsx("path", {
            d: "M7 .8v1.6M7 11.6v1.6M.8 7h1.6M11.6 7h1.6M2.6 2.6l1.1 1.1M10.3 10.3l1.1 1.1M2.6 11.4l1.1-1.1M10.3 3.7l1.1-1.1",
            stroke: "currentColor",
            strokeWidth: "1.3",
            strokeLinecap: "round",
          }),
        ],
      })
    : e === "dark"
      ? u.jsx("svg", {
          width: "14",
          height: "14",
          viewBox: "0 0 14 14",
          "aria-hidden": "true",
          children: u.jsx("path", {
            d: "M11.5 8.6A5 5 0 0 1 5.4 2.5a5 5 0 1 0 6.1 6.1z",
            fill: "none",
            stroke: "currentColor",
            strokeWidth: "1.4",
            strokeLinejoin: "round",
          }),
        })
      : u.jsxs("svg", {
          width: "14",
          height: "14",
          viewBox: "0 0 14 14",
          "aria-hidden": "true",
          children: [
            u.jsx("circle", {
              cx: "7",
              cy: "7",
              r: "5.5",
              fill: "none",
              stroke: "currentColor",
              strokeWidth: "1.4",
            }),
            u.jsx("path", { d: "M7 1.5v11A5.5 5.5 0 0 0 7 1.5z", fill: "currentColor" }),
          ],
        });
}
/* ============================================================================================
   NTT shell: one top bar, one sidebar, footer.
   Written with React.createElement (nttEl) rather than the compiled jsx() calls used elsewhere,
   so it stays readable. Hooks used from the app core: Up (route), bp (page headings + active id),
   Eu (scroll to heading), B (href builder), xr (JSON hook), si (theme store), is (resolved theme).
   ============================================================================================ */
const nttEl = (...a) => x.createElement(...a);
const nttSearchPalette = x.lazy(() => import("./ntt-search.js"));
const NTT_AXIS_SHORT = {
  single_neuron_recon: "Single-neuron reconstruction",
  population_stats: "Population statistics",
  downstream_decoding: "Downstream decoding",
  downstream_encoding: "Downstream encoding",
  latent_robustness: "Latent structure and robustness",
  generalization: "Generalization",
  compression: "Compression",
};
const NTT_RESULT_TABS = {
  reconstruction: "Reconstruction",
  generalization: "Generalization",
  decoding: "Decoding",
  encoding: "Encoding",
  latent: "Latent space",
  compression: "Compression",
};
/* Sidebar model: the pages of a section, or null for a section without sub-pages.
   { label, href, groupsLabel?, collapse?, items: [{ label, title?, href, rest, group? }] }
   Items without a group come first. Items that share a group are listed under the group name.
   With collapse, groups are disclosures and only the group of the current page is open.
   title is the longer name used by the previous / next links when the label alone is ambiguous.
   Results and Tokenizers are single pages whose parts are disclosures, so they have no sub-pages. */
function nttSubnavModel(section, datasets, metrics) {
  if (section === "datasets")
    return {
      label: "Datasets",
      href: B("datasets"),
      items: [
        { label: "Overview", title: "Datasets overview", rest: "", href: B("datasets") },
        ...((datasets && datasets.datasets) || []).map((d) => ({
          label: d.display_name || d.short_label || d.id,
          rest: String(d.id).toLowerCase(),
          href: B("datasets", d.id),
          group: "Datasets",
        })),
      ],
    };
  if (section === "evaluation" || section === "metrics") {
    const list = (metrics && metrics.metrics) || [],
      axes = (metrics && metrics.axes) || [],
      composite = (m) => m.code_category === "composite" || m.id === m.axis,
      axisName = (m) => NTT_AXIS_SHORT[m.axis] ?? m.axis,
      ordered = [];
    for (const a of axes) {
      for (const m of list) if (m.axis === a && composite(m)) ordered.push(m);
      for (const m of list) if (m.axis === a && !composite(m)) ordered.push(m);
    }
    for (const m of list) if (!axes.includes(m.axis)) ordered.push(m);
    return {
      label: "Evaluation",
      href: B("evaluation"),
      groupsLabel: "Metrics",
      collapse: !0,
      items: [
        { label: "Overview", title: "Evaluation overview", rest: "", href: B("evaluation") },
        ...ordered.map((m) => ({
          label: composite(m) ? "Composite score" : m.display_name || m.id,
          title: composite(m) ? `${axisName(m)}: composite score` : void 0,
          rest: String(m.id).toLowerCase(),
          href: B("metrics", m.id),
          group: axisName(m),
          axis: m.axis,
        })),
      ],
    };
  }
  return null;
}
function nttUseSubnav(route) {
  const sec = route.section,
    { data: ds } = xr(sec === "datasets" ? "datasets.json" : null),
    { data: ms } = xr(sec === "evaluation" || sec === "metrics" ? "metrics.json" : null);
  return x.useMemo(() => nttSubnavModel(sec, ds, ms), [sec, ds, ms]);
}
function nttIsCurrentPage(route, it) {
  return route.section === "evaluation" ? it.rest === "" : it.rest === (route.rest || "").toLowerCase();
}
function NttBrandMark() {
  /* The tiny version of the NTT logo (ntt-logo.js): its three letters only. The cells of the n are two thick
     spikes each, the boxes of the first t keep two spikes, the second t is solid tokens. */
  const spike = (x, y, w, h, key) => nttEl("rect", { key, x, y, width: w, height: h, rx: "1.5", fill: "var(--ink)" });
  return nttEl(
    "svg",
    { className: "brand-logo", width: "44", height: "28", viewBox: NTT_MARK_VIEWBOX, "aria-hidden": "true" },
    NTT_MARK_N.map(([cx, cy], i) => nttEl("g", { key: `n${i}` }, spike(cx + 3, cy, 5.5, 38, "a"), spike(cx + 11.5, cy, 5.5, 38, "b"))),
    NTT_MARK_BOXES.map(([cx, cy], i) =>
      nttEl(
        "g",
        { key: `b${i}` },
        nttEl("rect", { x: cx, y: cy, width: "19.5", height: "38", rx: "4", fill: "var(--royal-soft)" }),
        spike(cx + 4.5, cy + 5, 4, 28, "a"),
        spike(cx + 11, cy + 5, 4, 28, "b"),
      ),
    ),
    NTT_MARK_TOKENS.map(([cx, cy, fill], i) => nttEl("rect", { key: `t${i}`, x: cx, y: cy, width: "19.5", height: "38", rx: "4", fill })),
  );
}
/* The sidebar's content: the pages of the section (if it has sub-pages) and, under the current page,
   that page's h2 headings. On a page without sub-pages: only the headings. */
function NttSideNav({ model, route, toc, active, onJump, label = !0 }) {
  const pal = Nm();
  const [open, setOpen] = x.useState({});
  x.useEffect(() => {
    setOpen({});
  }, [route.section, route.rest]);
  const tocList =
    toc.length >= 2
      ? nttEl(
          "ol",
          { className: "side-toc" },
          toc.map((h) =>
            nttEl(
              "li",
              { key: h.id, className: active === h.id ? "is-active" : void 0 },
              nttEl(
                "button",
                { type: "button", onClick: () => onJump(h.id), "aria-current": active === h.id ? "location" : void 0 },
                h.text,
              ),
            ),
          ),
        )
      : null;
  if (!model)
    return tocList
      ? nttEl(x.Fragment, null, label ? nttEl("div", { className: "side-label" }, "On this page") : null, tocList)
      : null;
  const pageRow = (it) => {
      const current = nttIsCurrentPage(route, it);
      return nttEl(
        "li",
        { key: it.href, className: current ? "is-current" : void 0 },
        nttEl(
          "a",
          { href: it.href, "aria-current": current ? "page" : void 0 },
          /* family pages carry the family mark (round, as in the charts) */
          it.group === "Families" ? nttEl("span", { className: "swatch", style: { background: Qh(it.rest, pal) }, "aria-hidden": "true" }) : null,
          it.label,
        ),
        current ? tocList : null,
      );
    },
    items = model.items,
    rows = [];
  let i = 0,
    labelled = !1;
  for (; i < items.length;) {
    const it = items[i];
    if (!it.group) {
      (rows.push(pageRow(it)), i++);
      continue;
    }
    const g = it.group,
      members = [];
    for (; i < items.length && items[i].group === g;) members.push(items[i++]);
    if (model.collapse) {
      const isOpen = open[g] ?? members.some((m) => nttIsCurrentPage(route, m));
      if (model.groupsLabel && !labelled) {
        labelled = !0;
        rows.push(nttEl("li", { key: "groups-label", className: "side-label" }, model.groupsLabel));
      }
      rows.push(
        nttEl(
          "li",
          { key: `g-${g}`, className: "side-group", "data-axis": members[0].axis },
          nttEl(
            "button",
            {
              type: "button",
              className: "side-group-btn",
              "aria-expanded": isOpen,
              onClick: () => setOpen((o) => ({ ...o, [g]: !isOpen })),
            },
            nttEl("span", null, g),
            nttEl(
              "svg",
              { width: "10", height: "10", viewBox: "0 0 10 10", "aria-hidden": "true" },
              nttEl("path", {
                d: "M3.5 2 6.5 5l-3 3",
                fill: "none",
                stroke: "currentColor",
                strokeWidth: "1.4",
                strokeLinecap: "round",
                strokeLinejoin: "round",
              }),
            ),
          ),
          isOpen ? nttEl("ul", null, members.map(pageRow)) : null,
        ),
      );
    } else
      rows.push(
        nttEl(
          "li",
          { key: `g-${g}`, className: "side-group" },
          nttEl("div", { className: "side-label" }, g),
          nttEl("ul", null, members.map(pageRow)),
        ),
      );
  }
  return nttEl("ul", { className: "side-list" }, rows);
}
function qp({ route: e, title: t, toc: n = !0, children: r }) {
  const pref = si((h) => h.pref),
    cycle = si((h) => h.cycle),
    resolved = is(),
    [drawer, setDrawer] = x.useState(!1),
    [search, setSearch] = x.useState(!1),
    mainRef = x.useRef(null),
    mobileRef = x.useRef(null),
    key = `${e.section}-${e.rest}`,
    { items: heads, active: headActive } = bp(mainRef, key),
    subnav = nttUseSubnav(e),
    toc = x.useMemo(() => (n ? heads.filter((h) => h.level === 2) : []), [n, heads]),
    hasSide = !!subnav || n,
    showSide = !!subnav || toc.length >= 2;
  /* the sidebar lists h2 only: mark the h2 that contains the heading in view */
  let tocActive = null;
  if (headActive)
    for (const h of heads) {
      if (h.level === 2) tocActive = h.id;
      if (h.id === headActive) break;
    }
  x.useEffect(() => {
    (setDrawer(!1), setSearch(!1));
  }, [key]);
  /* search: Cmd/Ctrl+K anywhere, "/" when not typing */
  x.useEffect(() => {
    const onKey = (ev) => {
      const tag = (ev.target && ev.target.tagName) || "",
        typing = /^(INPUT|TEXTAREA|SELECT)$/.test(tag) || (ev.target && ev.target.isContentEditable);
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
        (ev.preventDefault(), setSearch((v) => !v));
      } else if (ev.key === "/" && !typing && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
        (ev.preventDefault(), setSearch(!0));
      }
    };
    return (document.addEventListener("keydown", onKey), () => document.removeEventListener("keydown", onKey));
  }, []);
  /* keep the painted part of every range slider (--fill) in step with its value, site-wide */
  x.useEffect(() => {
    const sync = (el) => {
        const min = +el.min || 0,
          max = el.max === "" ? 100 : +el.max,
          v = +el.value,
          pct = (max > min ? Math.min(1, Math.max(0, (v - min) / (max - min))) * 100 : 0).toFixed(2) + "%";
        el.__nttFill !== pct && ((el.__nttFill = pct), el.style.setProperty("--fill", pct));
      },
      all = () => document.querySelectorAll('input[type="range"]').forEach(sync),
      onInput = (ev) => {
        ev.target && ev.target.type === "range" && sync(ev.target);
      };
    document.addEventListener("input", onInput, !0);
    const timer = setInterval(all, 150);
    return (
      all(),
      () => {
        (document.removeEventListener("input", onInput, !0), clearInterval(timer));
      }
    );
  }, []);
  /* keep the current entry visible when the sidebar itself scrolls */
  x.useEffect(() => {
    const box = document.querySelector(".side");
    if (!box || box.scrollHeight <= box.clientHeight) return;
    const el = box.querySelector(".side-toc li.is-active") || box.querySelector("li.is-current > a");
    if (!el) return;
    const r1 = el.getBoundingClientRect(),
      r2 = box.getBoundingClientRect();
    (r1.top < r2.top + 8 || r1.bottom > r2.bottom - 8) &&
      box.scrollTo({ top: box.scrollTop + (r1.top - r2.top) - box.clientHeight / 2, behavior: "auto" });
  }, [tocActive, key, subnav]);
  const isCurrent = (h) => e.section === h.section || (h.also ? h.also.includes(e.section) : !1),
    nextPref = pref === "system" ? "light" : pref === "light" ? "dark" : "system",
    link = (h) =>
      nttEl(
        "li",
        { key: h.section },
        nttEl("a", { href: B(h.section), "aria-current": isCurrent(h) ? "page" : void 0 }, h.label),
      ),
    sideLabel = subnav ? `${subnav.label} pages` : "On this page",
    idx = subnav ? subnav.items.findIndex((it) => nttIsCurrentPage(e, it)) : -1,
    prev = idx > 0 ? subnav.items[idx - 1] : null,
    next = idx >= 0 && idx < subnav.items.length - 1 ? subnav.items[idx + 1] : null,
    jump = (id) => {
      (mobileRef.current && mobileRef.current.removeAttribute("open"), Eu(id));
    };
  return nttEl(
    "div",
    { className: "shell", "data-section": e.section },
    nttEl(
      "button",
      {
        type: "button",
        className: "skip",
        onClick: () => {
          mainRef.current && mainRef.current.focus();
        },
      },
      "Skip to content",
    ),
    nttEl(
      "header",
      { className: "topbar" },
      nttEl(
        "div",
        { className: "container topbar-inner" },
        nttEl(
          "a",
          { className: "brand", href: B("home"), "aria-label": "NTT: Neurons to Tokens, home" },
          /* the logo alone: the link's label names the site */
          nttEl("span", { className: "brand-mark" }, nttEl(NttBrandMark)),
        ),
        nttEl("nav", { className: "nav", "aria-label": "Primary" }, nttEl("ul", null, ju.map((h) => link(h)))),
        nttEl(
          "div",
          { className: "util" },
          /* quick links: project code and model weights */
          nttEl(
            "a",
            { className: "icon-btn quick-link", href: "https://github.com/enigma-brain/ntt", target: "_blank", rel: "noopener", "aria-label": "Code on GitHub", title: "GitHub" },
            nttEl(
              "svg",
              { width: "17", height: "17", viewBox: "0 0 16 16", "aria-hidden": "true" },
              nttEl("path", { fill: "currentColor", d: "M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z" }),
            ),
          ),
          nttEl(
            "a",
            { className: "icon-btn quick-link", href: "https://huggingface.co/the-enigma-project/ntt-tokenizers", target: "_blank", rel: "noopener", "aria-label": "Models on Hugging Face", title: "Hugging Face" },
            nttEl("span", { className: "quick-link-hf", "aria-hidden": "true" }),
          ),
          nttEl("span", { className: "util-sep", "aria-hidden": "true" }),
          nttEl(
            "button",
            {
              type: "button",
              className: "search-trigger",
              onClick: () => setSearch(!0),
              "aria-label": "Search the site",
              "aria-haspopup": "dialog",
              title: "Search",
            },
            nttEl(
              "svg",
              { width: "15", height: "15", viewBox: "0 0 15 15", "aria-hidden": "true" },
              nttEl("circle", { cx: "6.5", cy: "6.5", r: "4.5", fill: "none", stroke: "currentColor", strokeWidth: "1.4" }),
              nttEl("path", { d: "M10 10l3.5 3.5", stroke: "currentColor", strokeWidth: "1.4", strokeLinecap: "round" }),
            ),
            nttEl("span", { className: "search-trigger-label" }, "Search"),
          ),
          nttEl(
            "button",
            {
              type: "button",
              className: "icon-btn theme-toggle",
              onClick: cycle,
              "aria-label": `Theme: ${Ar[pref]}${pref === "system" ? ` (${resolved})` : ""}. Switch to ${Ar[nextPref].toLowerCase()}`,
              title: `Theme: ${Ar[pref]}`,
            },
            nttEl(Jp, { pref }),
          ),
          nttEl(
            "button",
            {
              type: "button",
              className: "icon-btn menu-toggle",
              "aria-expanded": drawer,
              "aria-controls": "drawer",
              "aria-label": "Menu",
              onClick: () => setDrawer((v) => !v),
            },
            nttEl(
              "svg",
              { width: "16", height: "14", viewBox: "0 0 16 14", "aria-hidden": "true" },
              nttEl("path", { d: "M1 2h14M1 7h14M1 12h14", stroke: "currentColor", strokeWidth: "1.5", strokeLinecap: "round" }),
            ),
          ),
        ),
      ),
      drawer
        ? nttEl(
            "nav",
            { id: "drawer", className: "drawer", "aria-label": "All sections" },
            nttEl("div", { className: "container" }, nttEl("ul", null, ju.map((h) => link(h)))),
          )
        : null,
    ),
    nttEl(
      "div",
      { className: `container page ${hasSide ? "page-with-side" : ""}` },
      hasSide
        ? nttEl(
            "aside",
            { className: "side-col" },
            showSide
              ? nttEl(
                  "nav",
                  { className: "side", "aria-label": sideLabel },
                  nttEl(NttSideNav, { model: subnav, route: e, toc, active: tocActive, onJump: jump }),
                )
              : null,
          )
        : null,
      nttEl(
        "div",
        { className: "page-col" },
        showSide
          ? nttEl(
              "details",
              { className: "side-mobile", key: `m-${key}`, ref: mobileRef },
              nttEl("summary", null, subnav ? "In this section" : "On this page"),
              nttEl(
                "nav",
                { "aria-label": sideLabel },
                nttEl(NttSideNav, { model: subnav, route: e, toc, active: tocActive, onJump: jump, label: !1 }),
              ),
            )
          : null,
        nttEl("main", { ref: mainRef, id: "main", className: "main", tabIndex: -1, "aria-label": t }, r),
        prev || next
          ? nttEl(
              "nav",
              { className: "pager", "aria-label": "Previous and next page" },
              prev
                ? nttEl("a", { className: "pager-prev", href: prev.href, rel: "prev" }, "← ", prev.title || prev.label)
                : nttEl("span"),
              next
                ? nttEl("a", { className: "pager-next", href: next.href, rel: "next" }, next.title || next.label, " →")
                : null,
            )
          : null,
      ),
    ),
    nttEl(
      "footer",
      { className: "footer" },
      nttEl(
        "div",
        { className: "container footer-inner" },
        nttEl(
          "p",
          { className: "footer-note" },
          nttEl("span", { className: "footer-brand" }, "NTT: Neurons to Tokens."),
          " Interactive companion to the paper “Evaluating Neural Data Tokenizers”.",
        ),
        nttEl(
          "ul",
          { className: "footer-links" },
          nttEl(
            "li",
            { key: "arxiv" },
            nttEl("a", { href: "https://arxiv.org/abs/2611.38540", target: "_blank", rel: "noopener" }, "arXiv"),
          ),
          nttEl(
            "li",
            { key: "code" },
            nttEl("a", { href: "https://github.com/enigma-brain/ntt", target: "_blank", rel: "noopener" }, "Code"),
          ),
          nttEl(
            "li",
            { key: "huggingface" },
            nttEl(
              "a",
              { href: "https://huggingface.co/the-enigma-project/ntt-tokenizers", target: "_blank", rel: "noopener" },
              "Hugging Face",
            ),
          ),
        ),
      ),
    ),
    search
      ? nttEl(x.Suspense, { fallback: null }, nttEl(nttSearchPalette, { open: !0, onClose: () => setSearch(!1) }))
      : null,
  );
}


const em = {
  synthetic: "Simulated data",
  pending: "Not yet available",
};
/* Callout: plain indented text with a hairline at the left. Only "synthetic" and "pending" carry a default
   title; other kinds show a title only when one is passed. */
function tm({ kind: e = "note", title: t, children: n, className: r }) {
  const l = t ?? em[e];
  return u.jsxs("aside", {
    className: `callout callout-${e} ${r ?? ""}`,
    role: "note",
    children: [
      l ? u.jsx("div", { className: "callout-title", children: l }) : null,
      u.jsx("div", { className: "callout-body", children: n }),
    ],
  });
}
function nm({ rest: e }) {
  return u.jsxs("article", {
    className: "prose",
    children: [
      u.jsx("p", { className: "eyebrow", children: "Not found" }),
      u.jsx("h1", { children: "No page at this address" }),
      u.jsxs("p", {
        className: "muted",
        children: ["The route ", u.jsxs("code", { children: ["#", e] }), " does not match any section."],
      }),
      u.jsx("p", {
        children: u.jsx("a", {
          className: "btn btn-primary",
          href: B("home"),
          children: "Go to the home page",
        }),
      }),
    ],
  });
}
class rm extends x.Component {
  constructor() {
    super(...arguments);
    ds(this, "state", { error: null });
  }
  static getDerivedStateFromError(n) {
    return { error: n };
  }
  componentDidCatch(n, r) {
    console.error("Page render error", n, r.componentStack);
  }
  componentDidUpdate(n) {
    n.resetKey !== this.props.resetKey && this.state.error && this.setState({ error: null });
  }
  render() {
    return this.state.error
      ? u.jsx("div", {
          className: "prose",
          children: u.jsxs("div", {
            className: "card",
            role: "alert",
            style: { padding: "16px 20px", margin: "24px 0" },
            children: [
              u.jsx("h2", { style: { marginTop: 0 }, children: "This page failed to render" }),
              u.jsxs("p", {
                className: "small muted",
                children: [
                  "The rest of the site still works. Error: ",
                  u.jsx("code", { children: this.state.error.message }),
                ],
              }),
              u.jsx("p", {
                className: "small",
                children: u.jsx("a", { href: "#home", children: "Back to the home page" }),
              }),
            ],
          }),
        })
      : this.props.children;
  }
}
const Cu = new Map(),
  Sl = new Map();
function lm(e) {
  const t = "./";
  return `${t}${t.endsWith("/") ? "" : "/"}data/${e.replace(/^\/+/, "")}`;
}
/* Data files load with cache "no-cache": the browser may keep a copy but checks it with the server on
   every page load, so an edit under data/ shows at once. ("force-cache" kept showing a stored copy.) */
function ai(e) {
  let t = Cu.get(e);
  return (
    t ||
      ((t = fetch(lm(e), { cache: "no-cache" })
        .then(async (n) => {
          if (!n.ok) throw new Error(`${n.status} ${n.statusText} for data/${e}`);
          return await n.json();
        })
        .then((n) => (Sl.set(e, { data: n }), n))
        .catch((n) => {
          const r = n instanceof Error ? n : new Error(String(n));
          throw (Sl.set(e, { error: r }), r);
        })),
      Cu.set(e, t)),
    t
  );
}
function xr(e) {
  const [t, n] = x.useState(() => {
    if (!e) return { data: null, error: null, loading: !1 };
    const r = Sl.get(e);
    return (r == null ? void 0 : r.data) !== void 0
      ? { data: r.data, error: null, loading: !1 }
      : r != null && r.error
        ? { data: null, error: r.error, loading: !1 }
        : { data: null, error: null, loading: !0 };
  });
  return (
    x.useEffect(() => {
      if (!e) {
        n({ data: null, error: null, loading: !1 });
        return;
      }
      let r = !0;
      const l = Sl.get(e);
      if ((l == null ? void 0 : l.data) !== void 0) {
        n({ data: l.data, error: null, loading: !1 });
        return;
      }
      if (l != null && l.error) {
        n({ data: null, error: l.error, loading: !1 });
        return;
      }
      return (
        n({ data: null, error: null, loading: !0 }),
        ai(e).then(
          (o) => {
            r && n({ data: o, error: null, loading: !1 });
          },
          (o) => {
            r && n({ data: null, error: o, loading: !1 });
          },
        ),
        () => {
          r = !1;
        }
      );
    }, [e]),
    t
  );
}
const td = "summary.json";
function nd(e) {
  return !!e && typeof e == "object" && "value" in e;
}
function om(e) {
  if (!e) return {};
  const t = e.entries;
  if (t && typeof t == "object") return t;
  const n = {};
  for (const [r, l] of Object.entries(e)) r !== "_provenance" && nd(l) && (n[r] = l);
  return n;
}
function im(e) {
  const { data: t, loading: n } = xr(td),
    [r, l] = x.useState({ entry: null, loading: !0, missing: !1 });
  return (
    x.useEffect(() => {
      if (n) {
        l({ entry: null, loading: !0, missing: !1 });
        return;
      }
      const o = om(t)[e];
      nd(o) ? l({ entry: o, loading: !1, missing: !1 }) : l({ entry: null, loading: !1, missing: !0 });
    }, [t, n, e]),
    r
  );
}
function sm() {
  return xr(td);
}
const um = [
  { v: 1e12, s: "T" },
  { v: 1e9, s: "B" },
  { v: 1e6, s: "M" },
  { v: 1e3, s: "k" },
];
function ci(e, t = {}) {
  const { digits: n, format: r = "plain" } = t;
  if (e == null) return "—";
  if (typeof e == "string") return e;
  if (Array.isArray(e)) return e.map((i) => ci(i, t)).join(", ");
  if (typeof e != "number")
    return Object.entries(e)
      .map(([i, s]) => `${i} ${ci(s, t)}`)
      .join(" · ");
  if (!Number.isFinite(e)) return "—";
  if (r === "percent")
    return `${(e * 100).toLocaleString("en-US", { minimumFractionDigits: n ?? 0, maximumFractionDigits: n ?? 1 })}%`;
  if (r === "si" || r === "compact") {
    const i = Math.abs(e);
    for (const { v: s, s: a } of um)
      if (i >= s) {
        const d = e / s,
          g = n ?? (d >= 100 ? 0 : d >= 10 ? 1 : 2);
        return `${d.toLocaleString("en-US", { minimumFractionDigits: g, maximumFractionDigits: g })}${r === "si" ? " " : ""}${a}`.replace(
          /\s$/,
          "",
        );
      }
  }
  const l = Number.isInteger(e),
    o = n ?? (l ? 0 : Math.abs(e) < 1 ? 3 : 2);
  return e.toLocaleString("en-US", {
    minimumFractionDigits: l && n === void 0 ? 0 : o,
    maximumFractionDigits: o,
  });
}
function $e({ id: e, digits: t, format: n = "plain", unit: r, fallback: l = "—", className: o }) {
  const { entry: i, loading: s, missing: a } = im(e);
  if (s)
    return u.jsx("span", {
      className: `num num-loading ${o ?? ""}`,
      "aria-busy": "true",
      "data-num-id": e,
      children: "···",
    });
  if (a || !i)
    return u.jsx("span", {
      className: `num num-missing ${o ?? ""}`,
      "data-num-id": e,
      title: `not in summary.json: ${e}`,
      children: l,
    });
  const d =
    i.value === null || i.value === void 0
      ? l
      : (i.display ?? ci(i.value, { digits: t ?? i.digits, format: n }));
  return u.jsxs("span", {
    className: `num ${o ?? ""}`,
    "data-num-id": e,
    title: i.source,
    children: [d, r && i.unit ? u.jsxs("span", { className: "num-unit", children: [" ", i.unit] }) : null],
  });
}
function am({ trigger: e, children: t, label: n, align: r = "start", className: l, hover: o }) {
  const [i, s] = x.useState(!1),
    a = x.useId(),
    d = x.useRef(null),
    g = x.useRef(null),
    v = x.useRef(null);
  x.useEffect(() => {
    if (!i) return;
    const w = (k) => {
        var L;
        k.key === "Escape" && (s(!1), (L = g.current) == null || L.focus());
      },
      y = (k) => {
        d.current && !d.current.contains(k.target) && s(!1);
      };
    return (
      document.addEventListener("keydown", w),
      document.addEventListener("mousedown", y),
      () => {
        (document.removeEventListener("keydown", w), document.removeEventListener("mousedown", y));
      }
    );
  }, [i]);
  const m = o
    ? {
        onMouseEnter: () => {
          (v.current && window.clearTimeout(v.current), s(!0));
        },
        onMouseLeave: () => {
          v.current = window.setTimeout(() => s(!1), 120);
        },
        onFocus: () => s(!0),
        onBlur: (w) => {
          var y;
          ((y = d.current) != null && y.contains(w.relatedTarget)) || s(!1);
        },
      }
    : {};
  return u.jsxs("span", {
    ref: d,
    className: `pop-wrap ${l ?? ""}`,
    ...m,
    children: [
      e({ onClick: () => s((w) => !w), "aria-expanded": i, "aria-controls": a, ref: g }),
      i && u.jsx("div", { id: a, role: "dialog", "aria-label": n, className: `pop pop-${r}`, children: t }),
    ],
  });
}
const rd = {
  final: "Final export",
  partial: "Partial export",
  paper_table: "Paper table",
  synthetic: "Simulated data",
  pending: "Pending data",
};
/* Status badges, paper badges and provenance popovers are no longer shown anywhere.
   The components stay as exports that render nothing, so pages that still call them keep working. */
function ss() {
  return null;
}
const ld = {
  final: "Values come from the final result export.",
  partial: "Values come from an export that does not yet cover every run or session.",
  paper_table: "Values were transcribed from a table in the paper draft, not from a result export.",
  synthetic: "Illustrative data generated to match the paper’s stated ranges; not a measurement.",
  pending: "The data file for this view has not been exported yet.",
};
function fm() {
  return null;
}
function Tu(e, t = 3) {
  return e == null
    ? "—"
    : typeof e == "number"
      ? Number.isFinite(e)
        ? Number.isInteger(e)
          ? e.toLocaleString("en-US")
          : e.toLocaleString("en-US", { minimumFractionDigits: t, maximumFractionDigits: t })
        : "—"
      : typeof e == "string" && /^https:\/\/[^\s]+$/.test(e)
        ? u.jsx("a", {
            href: e,
            target: "_blank",
            rel: "noopener noreferrer",
            className: "tv-link",
            children: e.replace(/^https:\/\/(www\.)?/, "").replace(/^huggingface\.co\/the-enigma-project\/ntt-tokenizers\/tree\/main\//, "Hugging Face · "),
          })
        : e;
}
function pm({ table: e, caption: t, digits: n = 3, maxRows: r = 40, className: l, keyColumns: o = [0] }) {
  const [i, s] = x.useState(null),
    [a, d] = x.useState(!1),
    g = x.useMemo(
      () =>
        e.columns.map(
          (y, k) =>
            e.rows.some((L) => typeof L[k] == "number") && !e.rows.some((L) => typeof L[k] == "string"),
        ),
      [e],
    ),
    v = x.useMemo(() => {
      if (!i) return e.rows;
      const { col: y, dir: k } = i;
      return [...e.rows].sort((L, f) => {
        const c = L[y],
          p = f[y];
        return c == null
          ? 1
          : p == null
            ? -1
            : typeof c == "number" && typeof p == "number"
              ? (c - p) * k
              : String(c).localeCompare(String(p), "en", { numeric: !0 }) * k;
      });
    }, [e, i]),
    m = a ? v : v.slice(0, r),
    w = (y) => s((k) => (k && k.col === y ? (k.dir === 1 ? { col: y, dir: -1 } : null) : { col: y, dir: 1 }));
  return u.jsxs("div", {
    className: `tv ${l ?? ""}`,
    children: [
      u.jsx("div", {
        className: "tv-scroll",
        role: "region",
        "aria-label": t ?? "Data table",
        tabIndex: 0,
        children: u.jsxs("table", {
          className: "tv-table",
          children: [
            t ? u.jsx("caption", { className: "sr-only", children: t }) : null,
            u.jsx("thead", {
              children: u.jsx("tr", {
                children: e.columns.map((y, k) => {
                  const L = (i == null ? void 0 : i.col) === k;
                  return u.jsx(
                    "th",
                    {
                      scope: "col",
                      className: `${g[k] ? "num" : ""} ${o.includes(k) ? "tv-key" : ""}`,
                      "aria-sort": L ? (i.dir === 1 ? "ascending" : "descending") : "none",
                      children: u.jsxs("button", {
                        type: "button",
                        className: "tv-sort",
                        onClick: () => w(k),
                        title: `Sort by ${y}`,
                        children: [
                          u.jsx("span", { children: y }),
                          u.jsx("span", {
                            className: "tv-sort-ind",
                            "aria-hidden": "true",
                            children: L ? (i.dir === 1 ? "↑" : "↓") : "↕",
                          }),
                        ],
                      }),
                    },
                    k,
                  );
                }),
              }),
            }),
            u.jsxs("tbody", {
              children: [
                m.map((y, k) =>
                  u.jsx(
                    "tr",
                    {
                      children: y.map((L, f) =>
                        o.includes(f)
                          ? u.jsx("th", { scope: "row", className: "tv-key", children: Tu(L, n) }, f)
                          : u.jsx("td", { className: g[f] ? "num" : "", children: Tu(L, n) }, f),
                      ),
                    },
                    k,
                  ),
                ),
                m.length === 0
                  ? u.jsx("tr", {
                      children: u.jsx("td", {
                        colSpan: e.columns.length,
                        className: "muted",
                        children: "No rows.",
                      }),
                    })
                  : null,
              ],
            }),
          ],
        }),
      }),
      v.length > r
        ? u.jsxs("div", {
            className: "tv-foot",
            children: [
              u.jsxs("span", {
                className: "xs muted num",
                children: [a ? v.length : `${Math.min(r, v.length)} of ${v.length}`, " rows"],
              }),
              u.jsx("button", {
                type: "button",
                className: "btn btn-ghost btn-sm",
                onClick: () => d((y) => !y),
                children: a ? "Show fewer" : "Show all",
              }),
            ],
          })
        : null,
    ],
  });
}
function Pu(e) {
  const t = (n) => {
    if (n == null) return "";
    const r = typeof n == "number" ? String(n) : n;
    return /[",\n\r]/.test(r) ? `"${r.replace(/"/g, '""')}"` : r;
  };
  return [e.columns.map(t).join(","), ...e.rows.map((n) => n.map(t).join(","))].join(`
`);
}
function nttFlatText(n) {
  return n == null || typeof n == "boolean"
    ? ""
    : typeof n == "string" || typeof n == "number"
      ? String(n)
      : Array.isArray(n)
        ? n.map(nttFlatText).join("")
        : n.props
          ? nttFlatText(n.props.children)
          : "";
}
/* Figure frame (.cf): an optional short title, optional controls, the graphic, an optional caption.
   Nothing else is drawn: no id, no badges, no provenance, no footer.
   Props that do something:
     title      short plain title above the graphic
     caption    one or two sentences under the graphic (the old name "takeaway" still works)
     controls   quiet controls, directly above the graphic
     children   the graphic
     height     min-height of the graphic
     className  extra class on the <figure>
     table + tools   retired: the "Table" and "Copy CSV" links are no longer drawn on any page
     id         never shown; kept as data-viz-id so a search result can scroll to the figure
     status     only "synthetic" matters: the caption then ends with "Simulated data." unless the title or
                caption already says simulated, synthetic, schematic or illustrative
   Accepted and ignored (old props): paperRef, paper, data, methodsHref, note. */
function mm({
  id: e,
  title: t,
  takeaway: n,
  caption: r,
  status: i,
  table: a,
  children: d,
  height: g,
  controls: v,
  className: w,
  tools: l = !1,
}) {
  const [y, k] = x.useState("chart"),
    [L, f] = x.useState("idle"),
    c = x.useRef(null),
    p = x.useId(),
    o = !1,
    s = r ?? n ?? null,
    m =
      i === "synthetic" && !/simulated|synthetic|schematic|illustrat/i.test(`${nttFlatText(t)} ${nttFlatText(s)}`);
  (x.useEffect(() => {
    if (L === "copied" || L === "failed") {
      const S = window.setTimeout(() => f("idle"), 1800);
      return () => window.clearTimeout(S);
    }
  }, [L]),
    x.useEffect(() => {
      L === "fallback" && c.current && (c.current.focus(), c.current.select());
    }, [L]));
  const E = () => {
      var D;
      if (!a) return;
      const S = Pu(a),
        N = typeof navigator < "u" ? navigator : null;
      (D = N == null ? void 0 : N.clipboard) != null && D.writeText
        ? N.clipboard.writeText(S).then(
            () => f("copied"),
            () => f("fallback"),
          )
        : f("fallback");
    },
    j = o && y === "table";
  return u.jsxs("figure", {
    className: `cf ${w ?? ""}`,
    "data-viz-id": e || void 0,
    "aria-labelledby": t ? p : void 0,
    children: [
      t || v
        ? u.jsxs("div", {
            className: "cf-head",
            children: [
              t ? u.jsx("h4", { id: p, className: "cf-title", children: t }) : null,
              v ? u.jsx("div", { className: "cf-controls", children: v }) : null,
            ],
          })
        : null,
      u.jsx("div", {
        className: `cf-body ${j ? "cf-body-table" : ""}`,
        style: g ? { minHeight: g } : void 0,
        children: j ? u.jsx(pm, { table: a, caption: t ? `${nttFlatText(t)} (table view)` : "Table view" }) : d,
      }),
      s || m
        ? u.jsxs("figcaption", {
            className: "cf-caption",
            children: [s, s && m ? " " : null, m ? "Simulated data." : null],
          })
        : null,
      o
        ? u.jsxs("div", {
            className: "cf-tools",
            children: [
              u.jsx("button", {
                type: "button",
                "aria-pressed": y === "table",
                onClick: () => k((S) => (S === "chart" ? "table" : "chart")),
                children: y === "table" ? "Chart" : "Table",
              }),
              u.jsx("button", {
                type: "button",
                onClick: E,
                "aria-live": "polite",
                children: L === "copied" ? "Copied" : L === "failed" ? "Copy failed" : "Copy CSV",
              }),
            ],
          })
        : null,
      o && L === "fallback"
        ? u.jsxs("div", {
            className: "cf-fallback",
            children: [
              u.jsx("label", {
                className: "xs muted",
                htmlFor: `${p}-csv`,
                children: "Clipboard unavailable. The CSV is selected below: copy it from there.",
              }),
              u.jsx("textarea", {
                id: `${p}-csv`,
                ref: c,
                readOnly: !0,
                rows: 4,
                value: Pu(a),
                className: "mono xs",
                onBlur: () => f("idle"),
              }),
            ],
          })
        : null,
    ],
  });
}
const hm = 56,
  vm = 22;
function en(e, t) {
  return getComputedStyle(document.documentElement).getPropertyValue(e).trim() || t;
}
function gm(e) {
  const t = e / 5,
    n = 10 ** Math.floor(Math.log10(t)),
    r = t / n;
  return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * n;
}
function Mu({
  spikes: e,
  window: t,
  highlightUnit: n = null,
  cursor: r = null,
  color: l,
  height: o = 240,
  rowHeight: i,
  onHoverUnit: s,
  onHoverTime: a,
  onClickTime: d,
  showAxis: g = !0,
  showLabels: v = !1,
  axisUnit: m = "ms",
  ariaLabel: w,
  className: y,
}) {
  const k = x.useRef(null),
    L = x.useRef(null),
    f = x.useRef(null),
    c = is(),
    p = ed(),
    h = x.useRef({ w: 0, h: o }),
    E = x.useRef(-1),
    j = e.unitIds.length,
    S = v ? hm : 0,
    D = Math.max(0, o - (g ? vm : 0)),
    M = i ?? (j ? D / j : D),
    [O, H] = t,
    q = x.useCallback((P, T) => S + ((P - O) / (H - O)) * (T - S), [S, O, H]),
    be = x.useCallback(() => {
      const P = L.current;
      if (!P) return;
      const { w: T } = h.current;
      if (T <= 0) return;
      const I = Math.min(window.devicePixelRatio || 1, 3);
      ((P.width = Math.round(T * I)),
        (P.height = Math.round(o * I)),
        (P.style.width = `${T}px`),
        (P.style.height = `${o}px`));
      const C = P.getContext("2d");
      if (!C) return;
      (C.setTransform(I, 0, 0, I, 0, 0), C.clearRect(0, 0, T, o));
      const W = l ?? en("--data", "#2b4872"),
        he = en("--ink-muted", "#737a88"),
        We = en("--grid", "#dfe3ea"),
        lt = en("--line", "#cbd1db"),
        Ot = en("--font-mono", "monospace");
      ((C.strokeStyle = We), (C.lineWidth = 1));
      for (let Te = 5; Te < j; Te += 5) {
        const se = Math.round(Te * M) + 0.5;
        (C.beginPath(), C.moveTo(S, se), C.lineTo(T, se), C.stroke());
      }
      C.fillStyle = W;
      const us = Math.max(1, M - Math.min(2, M * 0.3)),
        as = M >= 6 ? 1.25 : 1;
      for (let Te = 0; Te < j; Te++) {
        const se = e.times[Te] ?? [],
          Je = Te * M + (M - us) / 2;
        for (let ot = 0; ot < se.length; ot++) {
          const Jt = se[ot];
          Jt < O || Jt > H || C.fillRect(q(Jt, T) - as / 2, Je, as, us);
        }
      }
      if (v) {
        ((C.fillStyle = he), (C.font = `10px ${Ot}`), (C.textAlign = "right"), (C.textBaseline = "middle"));
        const Te = M >= 11 ? 1 : Math.ceil(11 / M);
        for (let se = 0; se < j; se += Te) C.fillText(e.unitIds[se] ?? String(se), S - 6, se * M + M / 2);
      }
      if (g) {
        const Te = D + 0.5;
        ((C.strokeStyle = lt),
          C.beginPath(),
          C.moveTo(S, Te),
          C.lineTo(T, Te),
          C.stroke(),
          (C.fillStyle = he),
          (C.font = `11px ${en("--font-body", "sans-serif")}`),
          (C.textAlign = "center"),
          (C.textBaseline = "top"));
        const se = gm(H - O);
        for (let Je = Math.ceil(O / se) * se; Je <= H + 1e-6; Je += se) {
          const ot = Math.round(q(Je, T)) + 0.5;
          (C.beginPath(), C.moveTo(ot, D), C.lineTo(ot, D + 4), C.stroke());
          const Jt = Number.isInteger(Je) ? String(Je) : Je.toFixed(1),
            Al = Je + se > H + 1e-6,
            cs = Je - se < O - 1e-6;
          ((C.textAlign = Al ? "right" : cs ? "left" : "center"),
            C.fillText(Al ? `${Jt} ${m}` : Jt, Al ? ot + 1 : cs ? ot - 1 : ot, D + 7));
        }
      }
    }, [e, j, M, o, D, S, O, H, l, v, g, m, q]),
    le = x.useCallback(() => {
      const P = f.current;
      if (!P) return;
      const { w: T } = h.current;
      if (T <= 0) return;
      const I = Math.min(window.devicePixelRatio || 1, 3);
      P.width !== Math.round(T * I) &&
        ((P.width = Math.round(T * I)),
        (P.height = Math.round(o * I)),
        (P.style.width = `${T}px`),
        (P.style.height = `${o}px`));
      const C = P.getContext("2d");
      if (!C) return;
      (C.setTransform(I, 0, 0, I, 0, 0), C.clearRect(0, 0, T, o));
      const W = en("--accent", "#2457d6"),
        he = n ? e.unitIds.indexOf(n) : -1;
      if (
        (he >= 0 &&
          ((C.fillStyle = W), (C.globalAlpha = 0.14), C.fillRect(S, he * M, T - S, M), (C.globalAlpha = 1)),
        r !== null && r >= O && r <= H)
      ) {
        const We = Math.round(q(r, T)) + 0.5;
        ((C.strokeStyle = W),
          (C.lineWidth = p ? 1 : 1.5),
          C.beginPath(),
          C.moveTo(We, 0),
          C.lineTo(We, D),
          C.stroke(),
          p || ((C.globalAlpha = 0.18), (C.fillStyle = W), C.fillRect(We - 6, 0, 6, D), (C.globalAlpha = 1)));
      }
    }, [n, r, e.unitIds, M, o, D, S, O, H, p, q]);
  (x.useEffect(() => {
    const P = k.current;
    if (!P) return;
    const T = new ResizeObserver((I) => {
      var W;
      const C = Math.floor(((W = I[0]) == null ? void 0 : W.contentRect.width) ?? P.clientWidth);
      C !== h.current.w && ((h.current = { w: C, h: o }), be(), le());
    });
    return (
      T.observe(P),
      (h.current = { w: Math.floor(P.clientWidth), h: o }),
      be(),
      le(),
      () => T.disconnect()
    );
  }, [be, le, o, c]),
    x.useEffect(() => {
      le();
    }, [le]));
  const Ce = (P) => {
      const T = P.currentTarget.getBoundingClientRect(),
        I = P.clientY - T.top,
        C = P.clientX - T.left,
        W = I < D ? Math.floor(I / M) : -1;
      if (
        (W !== E.current &&
          ((E.current = W), s == null || s(W >= 0 && W < j ? (e.unitIds[W] ?? null) : null, W)),
        a)
      ) {
        const he = h.current.w,
          We = C < S ? null : O + ((C - S) / (he - S)) * (H - O);
        a(We);
      }
    },
    xe = () => {
      ((E.current = -1), s == null || s(null, -1), a == null || a(null));
    },
    z = (P) => {
      if (!d) return;
      const T = P.currentTarget.getBoundingClientRect(),
        I = P.clientX - T.left,
        C = h.current.w;
      I >= S && d(O + ((I - S) / (C - S)) * (H - O));
    };
  return u.jsxs("div", {
    ref: k,
    className: `raster ${y ?? ""}`,
    style: { height: o },
    role: "img",
    "aria-label": w ?? `Spike raster of ${j} units over ${H - O} ms`,
    onMouseMove: s || a ? Ce : void 0,
    onMouseLeave: s || a ? xe : void 0,
    onClick: d ? z : void 0,
    children: [
      u.jsx("canvas", { ref: L, className: "raster-base", "aria-hidden": "true" }),
      u.jsx("canvas", { ref: f, className: "raster-over", "aria-hidden": "true" }),
    ],
  });
}
const $ = (e, t) => ({ light: e, dark: t }),
  /* family order of every legend and list: similar families (which share a hue in ntt-palette.js) sit together */
  ym = [
    "conv-vae",
    "conv-discrete",
    "transformer-vq",
    "ldns",
    "perceiver-ldns",
    "wavelet-fsq",
    "pca",
    "compressed-sensing",
    "poisson-baseline",
  ],
  zu = {
    "conv-vae": "Conv-VAE",
    "conv-discrete": "Conv-discrete",
    "transformer-vq": "Transformer-VQ",
    "perceiver-ldns": "LDNS-Perceiver",
    "wavelet-fsq": "Wavelet-FSQ",
    ldns: "LDNS",
    pca: "PCA",
    "compressed-sensing": "Compressed Sensing",
    "poisson-baseline": "Poisson baseline",
  },
  od = {
    "conv-vae": "conv-vae",
    "conv-mmd-vae": "conv-vae",
    "conv-dprior": "conv-vae",
    "conv-bsq": "conv-discrete",
    "conv-fsq": "conv-discrete",
    "conv-vq": "conv-discrete",
    wavelet: "wavelet-fsq",
    "transformer-vq": "transformer-vq",
    cs: "compressed-sensing",
    pca: "pca",
    ldns: "ldns",
    "ldns-perceiver": "perceiver-ldns",
  },
  Ih = { xT: "Held-out time", xS: "Held-out session", xSub: "Held-out subject", xSrc: "Held-out source" };
function $n(e, t) {
  const n = {};
  for (const r of Object.keys(e)) n[r] = e[r][t];
  return n;
}
const Lu = {};
function id(e) {
  const t = Lu[e];
  if (t) return t;
  const n = {
    theme: e,
    tokenizerFamilies: $n(NP.tokenizerFamilies, e),
    bottleneck: $n(NP.bottleneck, e),
    datasets: $n(NP.datasets, e),
    tiers: $n(NP.tiers, e),
    reference: $n(NP.reference, e),
    sequential: NP.sequential[e],
    diverging: NP.diverging[e],
    status: { good: NP.status.good[e], warn: NP.status.warn[e], bad: NP.status.bad[e] },
  };
  /* A palette group that does not exist answers with neutral colours instead of throwing, so a page that still
     asks for a removed group keeps rendering until its owner drops the call. */
  const o = new Proxy(
      {},
      { get: (i, s) => (typeof s == "string" ? (n.reference[s] ?? n.tokenizerFamilies["poisson-baseline"]) : void 0) },
    ),
    l = new Proxy(n, { get: (i, s) => (s in i || typeof s != "string" ? i[s] : o) });
  return ((Lu[e] = l), l);
}
function Nm() {
  const e = is();
  return id(e);
}
function $h(e, t) {
  const n = id(t).tokenizerFamilies;
  if (e in n) return n[e];
  const r = od[e];
  return r ? n[r] : n["poisson-baseline"];
}
function Cm(e, t) {
  const n = Math.min(1, Math.max(0, t)) * (e.length - 1),
    r = Math.floor(n),
    l = n - r;
  return l === 0 || r >= e.length - 1 ? e[Math.min(r, e.length - 1)] : Tm(e[r], e[r + 1], l);
}
function Tm(e, t, n) {
  const r = di(e),
    l = di(t);
  return `#${r
    .map((i, s) => Math.round(i + (l[s] - i) * n))
    .map((i) => i.toString(16).padStart(2, "0"))
    .join("")}`;
}
function di(e) {
  const t = e.replace("#", "");
  return [parseInt(t.slice(0, 2), 16), parseInt(t.slice(2, 4), 16), parseInt(t.slice(4, 6), 16)];
}
function Ah(e, t) {
  const [n, r, l] = di(e);
  return `rgba(${n},${r},${l},${t})`;
}
/* A linked number tile. No page uses it any more; the export stays so that an old import keeps loading. */
function Im({ t: e }) {
  return u.jsxs("a", {
    className: "stat",
    href: e.href,
    children: [
      u.jsx("span", { className: "stat-label", children: e.label }),
      u.jsx("span", {
        className: "stat-value",
        children: u.jsx($e, { id: e.id, format: e.format ?? "plain", digits: e.digits }),
      }),
      e.sub ? u.jsx("span", { className: "stat-sub xs muted", children: e.sub }) : null,
      u.jsxs("span", { className: "stat-link xs", children: [e.linkLabel, " →"] }),
    ],
  });
}
/* Shown only if the Home module fails to load. */
function Bm() {
  return u.jsxs("article", {
    className: "prose",
    children: [
      u.jsx("h1", { children: "NTT: Neurons to Tokens" }),
      u.jsx("p", { className: "lede", children: "A framework for evaluating neural data tokenizers." }),
      u.jsx("p", { children: u.jsx("a", { href: B("evaluation"), children: "Read about the evaluation framework" }) }),
    ],
  });
}
const nttHome = x.lazy(() => import("./ntt-home.js").catch(() => ({ default: Bm }))),
  Vm = [{ section: "home", title: "Home", component: nttHome, toc: !1 }],
  Um = "modulepreload",
  Wm = function (e, t) {
    return new URL(e, t).href;
  },
  Ou = {},
  U = function (t, n, r) {
    let l = Promise.resolve();
    if (n && n.length > 0) {
      const i = document.getElementsByTagName("link"),
        s = document.querySelector("meta[property=csp-nonce]"),
        a = (s == null ? void 0 : s.nonce) || (s == null ? void 0 : s.getAttribute("nonce"));
      l = Promise.allSettled(
        n.map((d) => {
          if (((d = Wm(d, r)), d in Ou)) return;
          Ou[d] = !0;
          const g = d.endsWith(".css"),
            v = g ? '[rel="stylesheet"]' : "";
          if (!!r)
            for (let y = i.length - 1; y >= 0; y--) {
              const k = i[y];
              if (k.href === d && (!g || k.rel === "stylesheet")) return;
            }
          else if (document.querySelector(`link[href="${d}"]${v}`)) return;
          const w = document.createElement("link");
          if (
            ((w.rel = g ? "stylesheet" : Um),
            g || (w.as = "script"),
            (w.crossOrigin = ""),
            (w.href = d),
            a && w.setAttribute("nonce", a),
            document.head.appendChild(w),
            g)
          )
            return new Promise((y, k) => {
              (w.addEventListener("load", y),
                w.addEventListener("error", () => k(new Error(`Unable to preload CSS for ${d}`))));
            });
        }),
      );
    }
    function o(i) {
      const s = new Event("vite:preloadError", { cancelable: !0 });
      if (((s.payload = i), window.dispatchEvent(s), !s.defaultPrevented)) throw i;
    }
    return l.then((i) => {
      for (const s of i || []) s.status === "rejected" && o(s.reason);
      return t().catch(o);
    });
  },
  Km = x.lazy(() =>
    U(
      () => import("./DatasetsPage-BydPM_-W.js").then((e) => e.D),
      __vite__mapDeps([3, 1, 4, 5]),
      import.meta.url,
    ),
  ),
  Ym = x.lazy(() =>
    U(() => import("./DatasetCardPage-j_8xXGwT.js"), __vite__mapDeps([6, 1, 3, 4, 5]), import.meta.url),
  ),
  Gm = [
    { section: "datasets", match: (e) => e === "", title: "Datasets", component: Km },
    { section: "datasets", match: (e) => e !== "", title: "Dataset", component: Ym },
  ];
function Xm() {
  return xr("tokenizers.json");
}
function Zm() {
  return xr("results_runs.json");
}
const bm = "./figures/index.json";
let Fu = null;
function Bh() {
  const [e, t] = x.useState(null);
  return (
    x.useEffect(() => {
      let n = !0;
      return (
        Fu ??
          (Fu = fetch(bm).then((r) => {
            if (!r.ok) throw new Error(String(r.status));
            return r.json();
          })),
        Fu.then((r) => {
          n && t(r);
        }).catch(() => {
          n && t(null);
        }),
        () => {
          n = !1;
        }
      );
    }, []),
    e
  );
}
function Vh(e) {
  return `./figures/${e}`;
}
function Uh(e, t) {
  var n;
  return (
    ((n = e == null ? void 0 : e.figures.find((r) => r.file === t)) == null ? void 0 : n.caption) ?? null
  );
}
const sd = [...ym],
  ud = "bottlenecks";
function Wh(e) {
  return sd.includes(e);
}
function Hh(e) {
  return e in zu ? zu[e] : e === "nuclr" ? "NuCLR embeddings" : e === ud ? "Bottleneck playground" : e;
}
function Qh(e, t) {
  const n = t.tokenizerFamilies;
  return n[e] ?? n["poisson-baseline"];
}
function Kh(e) {
  return B("tokenizers", e);
}
function Jm(e) {
  return e.family_slug ?? od[e.family] ?? null;
}
function Yh(e, t) {
  return e.find((n) => n.run_names.includes(t)) ?? null;
}
function Gh(e) {
  const { data: t } = Xm();
  return x.useMemo(
    () => ((t == null ? void 0 : t.tokenizers) ?? []).filter((n) => n.family_slug === e),
    [t, e],
  );
}
function Xh(e) {
  const { data: t } = Zm();
  return x.useMemo(() => ((t == null ? void 0 : t.rows) ?? []).filter((n) => Jm(n) === e), [t, e]);
}
const Zh = { single_neuron: "Single neuron", population: "Population" },
  bh = { continuous: "Continuous", discrete: "Discrete", mixed: "Continuous or discrete" };
function Jh(e) {
  const t = e.replace(/^tokenizer:/, ""),
    n = {
      T2: B("results"),
      S2: B("results", "latent"),
      S3: B("results", "reconstruction"),
      S4: B("results", "decoding"),
      S5: B("results", "encoding"),
      S6: B("results", "reconstruction"),
      S7: B("results", "reconstruction"),
    };
  /* appendix tables are cited by their caption, not by an S number */
  const names = {
    S2: "Latent-metrics table",
    S3: "Population-reconstruction table",
    S4: "Decoding table",
    S5: "Encoding table",
    S6: "Reconstruction-regimes table",
  };
  return { label: t === "T2" ? "Table 2" : (names[t] ?? "Appendix table"), href: n[t] ?? B("results") };
}
function qh(e, t = 2) {
  return e == null || !Number.isFinite(e)
    ? "n/a"
    : e >= 100
      ? `${e.toFixed(0)}×`
      : e >= 10
        ? `${e.toFixed(1)}×`
        : `${e.toFixed(t)}×`;
}
function ev(e) {
  return e == null ? "n/a" : e >= 1e3 ? `${e / 1e3} s` : `${e} ms`;
}
function tv(e, t = 3) {
  return e == null || !Number.isFinite(e) ? "—" : e.toFixed(t);
}
function nv(e) {
  return typeof e == "string" ? e : "";
}
function rv(e) {
  const t = Math.max(1, e.windowMs / Math.max(e.binMs, 1e-9)),
    n = e.units * t * Math.log2(e.binMs + 1),
    r = e.mode === "continuous" ? e.bitsPerLatent * e.latentDim : Math.log2(Math.max(2, e.vocab)),
    l = Math.max(1e-9, e.tokens * r),
    o = e.windowMs / 1e3;
  return { bins: t, inputBits: n, outputBits: l, ratio: n / l, inputBitsPerS: n / o, outputBitsPerS: l / o };
}
const qm = {
  conv_vae_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "continuous",
    latentDim: 16,
    note: "16 × 16 bits per 100 ms token; matches the value of the result export.",
  },
  conv_vae_1000: {
    units: 1,
    binMs: 1,
    windowMs: 1e3,
    tokens: 1,
    mode: "continuous",
    latentDim: 32,
    note: "32 × 16 bits per 1 s token; matches the value of the result export.",
  },
  conv_rfsq_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 4,
    mode: "discrete",
    vocab: 1e3,
    note: "Counted as 4 residual codes of log2(1000) bits per 100 ms, which reproduces the value of the result export.",
  },
  transformer_vq_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "discrete",
    vocab: 2048,
    note: "log2(2048) = 11 bits per 100 ms token reproduces the value of the result export; the shipped config has a 256-code codebook, which would compress more.",
  },
  compressed_sensing_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "continuous",
    latentDim: 20,
    note: "20 measurements × 16 bits reproduces the value of the result export; the shipped config uses 10 measurements, which doubles the ratio.",
  },
  pca_k10: {
    units: 1,
    binMs: 1,
    windowMs: 1e3,
    tokens: 1,
    mode: "continuous",
    latentDim: 10,
    note: "Matches the value of the result export.",
  },
  pca_k1: {
    units: 1,
    binMs: 1,
    windowMs: 1e3,
    tokens: 1,
    mode: "continuous",
    latentDim: 1,
    note: "Matches the value of the result export.",
  },
  wavelet_fsq: {
    units: 32,
    binMs: 1,
    windowMs: 1e3,
    tokens: 500,
    mode: "discrete",
    vocab: 1024,
    note: "Single-stage FSQ with levels [32, 32]: 1,024 codes, 10 bits per latent position; 500 positions × 10 bits = 5,000 bits per 1 s window of 32 neurons. Table 2 reports 3.2× (export 3.181); the appendix's 500 positions × 10 bits arithmetic gives ~6.4×.",
  },
  ldns: {
    units: 128,
    binMs: 10,
    windowMs: 2500,
    tokens: 250,
    mode: "continuous",
    latentDim: 32,
    note: "Paper parameters (128 neurons, 10 ms bins, 2.5 s windows, 32 latent channels per bin) give a value below 1×, as in the result export.",
  },
  perceiver_ldns: {
    units: 100,
    binMs: 10,
    windowMs: 4e3,
    tokens: 400,
    mode: "continuous",
    latentDim: 64,
    note: "Depends on the neuron count U (set to 100 here).",
  },
  poisson_10ms: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 10,
    mode: "continuous",
    latentDim: 1,
    note: "One 16-bit rate per 10 ms; the baseline is not a compressor.",
  },
  conv_mmd_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "continuous",
    latentDim: 32,
    note: "z32 variants (the composite score uses the z32 value); z16 variants double the ratio.",
  },
  conv_bsq_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "discrete",
    vocab: 2 ** 16,
    note: "BSQ with 16 bits per token (z16); the z8 and z32 variants double and halve the ratio.",
  },
  conv_fsq_100: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 16,
    mode: "discrete",
    vocab: 2 ** 16,
    note: "Levels [8,8,8,5,5,5] (64K codes) counted per latent dimension; matches the result-export composite.",
  },
  poisson_100ms: {
    units: 1,
    binMs: 1,
    windowMs: 100,
    tokens: 1,
    mode: "continuous",
    latentDim: 1,
    note: "One 16-bit rate per 100 ms (latent-metrics appendix table row); not a compressor in the paper's sense.",
  },
  conv_vae_kind: {
    units: 1,
    binMs: 5,
    windowMs: 500,
    tokens: 1,
    mode: "continuous",
    latentDim: 16,
    note: "Reference implementation with 5 ms input bins (config conv_vae.yaml); not in the paper.",
  },
  frequency_based_lut: {
    units: 1,
    binMs: 1,
    windowMs: 1e3,
    tokens: 1,
    mode: "discrete",
    vocab: 65536,
    note: "Non-learned lookup table indexing a 1 s window as one 16-bit code; not in the paper.",
  },
};
function lv(e) {
  const t = qm[e.id],
    r = {
      units: e.scope === "single_neuron" ? 1 : 32,
      binMs: 1,
      windowMs: e.window_ms ?? e.token_bin_ms ?? 100,
      tokens: e.window_ms && e.token_bin_ms ? Math.max(1, Math.round(e.window_ms / e.token_bin_ms)) : 1,
      mode: e.latent_type === "discrete" ? "discrete" : "continuous",
      latentDim: e.latent_dim ?? 16,
      bitsPerLatent: 16,
      vocab: e.vocab_size ?? 1024,
    };
  return e.family_slug === "nuclr" ||
    (!t &&
      (e.window_ms === null || e.token_bin_ms === null || (e.latent_dim === null && e.vocab_size === null)))
    ? null
    : { id: e.id, label: e.paper_label, ...r, ...t };
}
function ov(e) {
  let t = e >>> 0;
  return () => {
    t = (t + 1831565813) >>> 0;
    let n = t;
    return (
      (n = Math.imul(n ^ (n >>> 15), n | 1)),
      (n ^= n + Math.imul(n ^ (n >>> 7), n | 61)),
      ((n ^ (n >>> 14)) >>> 0) / 4294967296
    );
  };
}
function eh(e) {
  const t = Math.max(e(), 1e-12),
    n = e();
  return Math.sqrt(-2 * Math.log(t)) * Math.cos(2 * Math.PI * n);
}
function iv(e, t) {
  if (t <= 0) return 0;
  if (t > 30) return Math.max(0, Math.round(t + Math.sqrt(t) * eh(e)));
  const n = Math.exp(-t);
  let r = 0,
    l = 1;
  do (r++, (l *= e()));
  while (l > n);
  return r - 1;
}
function sv(e = 720) {
  const [t, n] = x.useState(() => (typeof window < "u" ? window.innerWidth <= e : !1));
  return (
    x.useEffect(() => {
      var o;
      const r = window.matchMedia(`(max-width: ${e}px)`),
        l = () => n(r.matches);
      return (
        l(),
        (o = r.addEventListener) == null || o.call(r, "change", l),
        () => {
          var i;
          return (i = r.removeEventListener) == null ? void 0 : i.call(r, "change", l);
        }
      );
    }, [e]),
    t
  );
}
const th = x.lazy(() =>
    U(() => import("./TokenizersPage-DIVeHw3a.js"), __vite__mapDeps([7, 1, 4, 8, 9]), import.meta.url),
  ),
  lh = x.lazy(() =>
    U(
      () => import("./FamilyPage-xTLGp8g0.js"),
      __vite__mapDeps([10, 11, 12, 13, 14, 1, 8, 9]),
      import.meta.url,
    ).then((e) => ({ default: e.TokenizerNotFound })),
  ),
  oh = new Set(sd),
  ih = [
    /* one page: #tokenizers-<family> and #tokenizers-bottlenecks open the disclosure with id "sec-<rest>" */
    { section: "tokenizers", match: (e) => e === "" || e === ud || oh.has(e), title: "Tokenizers", component: th },
    { section: "tokenizers", title: "Tokenizer not found", component: lh },
  ],
  $u = x.lazy(() =>
    U(
      () => import("./EvaluationPage-XDnkLqn8.js"),
      __vite__mapDeps([16, 17, 1, 18, 19, 20, 12, 13, 14, 21]),
      import.meta.url,
    ),
  ),
  sh = x.lazy(() =>
    U(
      () => import("./MetricPage-BwRxHIAB.js"),
      __vite__mapDeps([22, 12, 13, 14, 17, 1, 18, 4]),
      import.meta.url,
    ),
  ),
  uh = [
    { section: "evaluation", title: "Evaluation framework", component: $u },
    { section: "metrics", match: (e) => e !== "", title: "Metric", component: sh },
    { section: "metrics", match: (e) => e === "", title: "Evaluation framework", component: $u },
  ],
  ah = ["reconstruction", "generalization", "decoding", "encoding", "latent", "compression"],
  ch = x.lazy(() =>
    U(() => import("./ResultsHubPage-Ch2bXOvs.js"), __vite__mapDeps([23, 1, 24, 25, 26, 4]), import.meta.url),
  ),
  /* one page: #results-<part> opens the disclosure with id "sec-<part>" */
  ph = [{ section: "results", match: (e) => e === "" || ah.includes(e), title: "Results", component: ch }],
  mh = x.lazy(() =>
    U(() => import("./ExplorerPage-Bi2YFtfo.js"), __vite__mapDeps([34, 19, 20, 4, 1, 35]), import.meta.url),
  ),
  vh = [
    { section: "explorer", title: "Explorer", component: mh, toc: !1 },
  ],
  Au = "NTT: Neurons to Tokens",
  Th = [...Vm, ...Gm, ...ih, ...uh, ...ph, ...vh];
function Ph(e, t) {
  for (const n of Th) if (n.section === e && (!n.match || n.match(t))) return n;
  return null;
}
function Mh() {
  return u.jsxs("div", {
    className: "prose",
    "aria-busy": "true",
    "aria-live": "polite",
    children: [
      u.jsx("div", { className: "chart-skeleton", style: { height: 28, width: "40%", marginBottom: 16 } }),
      u.jsx("div", { className: "chart-skeleton", style: { height: 14, width: "90%", marginBottom: 8 } }),
      u.jsx("div", { className: "chart-skeleton", style: { height: 14, width: "70%" } }),
    ],
  });
}
function zh() {
  const e = Up(),
    t = Ph(e.section, e.rest),
    /* a part of a single page (Results, Tokenizers): the page stays mounted and opens the disclosure itself */
    part = (e.section === "results" && ah.includes(e.rest)) || (e.section === "tokenizers" && (e.rest === ud || oh.has(e.rest))),
    n = part ? `${e.section}-` : `${e.section}-${e.rest}`,
    r = (t == null ? void 0 : t.title) ?? "Not found";
  (x.useLayoutEffect(() => {
    document.title = r === "Home" ? Au : `${r} · ${Au}`;
  }, [r, n]),
    x.useEffect(() => {
      // #results-<part> and #tokenizers-<part> scroll to the disclosure "sec-<part>" once the page has drawn it
      if (part) {
        let tries = 0;
        const timer = setInterval(() => {
          const el = document.getElementById(`sec-${e.rest}`);
          if (el) {
            (clearInterval(timer), el.scrollIntoView({ block: "start", behavior: "auto" }));
          } else ++tries > 40 && clearInterval(timer);
        }, 100);
        return () => clearInterval(timer);
      }
      window.scrollTo({ top: 0, left: 0, behavior: "auto" });
    }, [`${e.section}-${e.rest}`]));
  const l = t == null ? void 0 : t.component;
  return u.jsx(qp, {
    route: e,
    title: r,
    toc: (t == null ? void 0 : t.toc) ?? !0,
    children: u.jsx(rm, {
      resetKey: n,
      children: u.jsx(x.Suspense, {
        fallback: u.jsx(Mh, {}),
        children: l ? u.jsx(l, { rest: e.rest }) : u.jsx(nm, { rest: n }),
      }),
    }),
  });
}
Xp();
mo.createRoot(document.getElementById("root")).render(u.jsx(An.StrictMode, { children: u.jsx(zh, {}) }));
export {
  Tm as $,
  Yh as A,
  nv as B,
  mm as C,
  tv as D,
  Rh as E,
  zu as F,
  Bh as G,
  Uh as H,
  Vh as I,
  sd as J,
  Wh as K,
  bh as L,
  sv as M,
  $e as N,
  Gh as O,
  ud as P,
  Xh as Q,
  Mu as R,
  ss as S,
  Ih as T,
  lv as U,
  rv as V,
  pm as W,
  eh as X,
  ov as Y,
  id as Z,
  U as _,
  ed as a,
  ah as a0,
  im as a1,
  Cm as a2,
  di as a3,
  Yp as a4,
  Pu as a5,
  $p as a6,
  am as a8,
  ld as ac,
  rd as ad,
  Zp as ae,
  ui as af,
  iv as ag,
  xr as b,
  sm as c,
  ci as d,
  Dh as e,
  $h as f,
  tm as g,
  B as h,
  is as i,
  u as j,
  Xm as k,
  Zm as l,
  ym as m,
  Zh as n,
  Hh as o,
  Jh as p,
  Qh as q,
  x as r,
  om as s,
  ev as t,
  Nm as u,
  od as v,
  Ah as w,
  qh as x,
  Kh as y,
  Jm as z,
  fm as nttPaperBadge,
  Th as nttRoutes,
  ju as nttNavMain,
  Nu as nttNavMore,
  Vp as nttParseHash,
  si as nttThemeStore,
  ai as nttLoadJson,
  nttSubnavModel,
};
