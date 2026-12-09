// Interactive explorations of the Gauss–Kuzmin problem for the GKW operator.
// Used by docs/src/explore.md.  Reads the low-precision TSV files in
// assets/gkw-data/ (copied from data/web/ by docs/make.jl) and evaluates
//   F_n(x) = ∫_0^x L^n 1 = Σ_j λ_j^n ℓ_j(1) ∫_0^x v_j + R_N(n)
// in double precision.  Nothing computed here is certified.
(function () {
  "use strict";

  const PLOTLY_URL = window.GKW_PLOTLY_URL || "https://cdn.plot.ly/plotly-2.35.2.min.js";
  const COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
  const COLORS_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
  const LN2 = Math.LN2;

  // ------------------------------------------------------------------ loading

  function dataBase() {
    const base = (typeof window.documenterBaseURL === "string") ? window.documenterBaseURL : ".";
    return base.replace(/\/$/, "") + "/assets/gkw-data/";
  }

  function parseTSV(text) {
    const comments = [];
    const lines = [];
    for (const raw of text.split(/\r?\n/)) {
      if (raw.startsWith("#")) comments.push(raw.slice(1).trim());
      else if (raw.trim() !== "") lines.push(raw.split("\t"));
    }
    return { comments: comments, header: lines[0], rows: lines.slice(1) };
  }

  async function fetchTSV(name, optional) {
    const r = await fetch(dataBase() + name);
    if (!r.ok) {
      if (optional) return null;
      throw new Error("could not load " + name + " (HTTP " + r.status + ")");
    }
    return parseTSV(await r.text());
  }

  function loadPlotly() {
    if (window.Plotly) return Promise.resolve(window.Plotly);
    return new Promise(function (resolve, reject) {
      // Documenter pages load RequireJS, and Plotly's UMD wrapper registers an
      // anonymous AMD module when `define` exists.  Load it through RequireJS
      // then; never hide `define`, or KaTeX (also loaded through RequireJS by
      // Documenter) fails to register and no math on the page is typeset.
      if (typeof window.requirejs === "function" && typeof window.define === "function" && window.define.amd) {
        window.requirejs.config({ paths: { "gkw-plotly": PLOTLY_URL.replace(/\.js$/, "") } });
        window.requirejs(["gkw-plotly"], function (P) { window.Plotly = window.Plotly || P; resolve(window.Plotly); },
          function (err) { reject(new Error("could not load Plotly from " + PLOTLY_URL + ": " + err)); });
        return;
      }
      const s = document.createElement("script");
      s.src = PLOTLY_URL;
      s.onload = function () { resolve(window.Plotly); };
      s.onerror = function () { reject(new Error("could not load Plotly from " + PLOTLY_URL)); };
      document.head.appendChild(s);
    });
  }

  // ------------------------------------------------------------------ model

  function buildModel(ev, ef, tail) {
    const col = function (t, name) {
      const i = t.header.indexOf(name);
      if (i < 0) throw new Error("column " + name + " missing");
      return t.rows.map(function (r) { return r[i]; });
    };
    const lambda = col(ev, "lambda").map(Number);
    const ell = col(ev, "ell1").map(Number);
    const N = lambda.length;
    const optCol = function (name) { return ev.header.indexOf(name) >= 0 ? col(ev, name) : null; };
    const m = {
      N: N, lambda: lambda, ell: ell,
      lambdaRadius: col(ev, "lambda_radius"), ellRadius: col(ev, "ell1_radius"),
      circleRadius: optCol("circle_radius"), alpha: optCol("alpha"),
      comments: ev.comments,
    };
    // V[j][k]: coefficient of (x-1)^k in v_j.
    const K = ef.rows.length;
    m.V = [];
    for (let j = 0; j < N; j++) {
      const c = new Float64Array(K);
      for (let k = 0; k < K; k++) c[k] = Number(ef.rows[k][j + 1]);
      m.V.push(c);
    }
    // W[j]: coefficients of ∫_0^x v_j in powers of y = x-1, using
    // ∫_0^x (t-1)^k dt = (y^{k+1} - (-1)^{k+1}) / (k+1).
    m.W = m.V.map(function (c) {
      const w = new Float64Array(K + 1);
      let c0 = 0;
      for (let k = 0; k < K; k++) {
        w[k + 1] = c[k] / (k + 1);
        c0 -= ((k % 2 === 0) ? -1 : 1) * c[k] / (k + 1);
      }
      w[0] = c0;
      return w;
    });
    m.tail = {};
    for (const r of tail.rows) m.tail[r[0]] = Number(r[1]);
    return m;
  }

  function horner(c, y) {
    let s = 0;
    for (let k = c.length - 1; k >= 0; k--) s = s * y + c[k];
    return s;
  }

  // λ^n for integer n ≥ 0 (Math.pow is fine; λ_1 is stored as exactly 1).
  function pw(l, n) { return n === 0 ? 1 : Math.pow(l, n); }

  // Σ_{j ≥ j0} λ_j^n ℓ_j ∫_0^x v_j  (j0 is 1-based).
  function partialF(m, n, x, j0) {
    const y = x - 1;
    let s = 0;
    for (let j = j0 - 1; j < m.N; j++) {
      const a = pw(m.lambda[j], n) * m.ell[j];
      if (a === 0) continue;
      s += a * horner(m.W[j], y);
    }
    return s;
  }

  // Σ_{j ≥ j0} λ_j^n ℓ_j v_j(x), the density L^n 1 with the first modes removed.
  function partialDensity(m, n, x, j0) {
    const y = x - 1;
    let s = 0;
    for (let j = j0 - 1; j < m.N; j++) {
      const a = pw(m.lambda[j], n) * m.ell[j];
      if (a === 0) continue;
      s += a * horner(m.V[j], y);
    }
    return s;
  }

  // The j = 1 term is ℓ_1 v_1 = 1/(ln 2 (1+x)) exactly; use the closed form so
  // that F_n - log2(1+x) is computed without cancellation.
  const log2p1 = function (x) { return Math.log1p(x) / LN2; };
  const devF = function (m, n, x) { return partialF(m, n, x, 2); };
  const F = function (m, n, x) { return log2p1(x) + devF(m, n, x); };
  const density = function (m, n, x) { return 1 / (LN2 * (1 + x)) + partialDensity(m, n, x, 2); };

  // Coefficients of F_n in powers of (x-1).  The j = 1 term is log2(1+x), whose
  // Taylor series at x = 1 is 1 + Σ_{k≥1} (-1)^{k+1} (x-1)^k / (k 2^k ln 2);
  // the terms j ≥ 2 come from the data.  Each ∫v_j is a power series (stored to
  // the degree in eigenfunctions.tsv), so F_n is not a polynomial of degree N: N is the number of modes.
  function log2Series(K) {
    const c = new Float64Array(K);
    c[0] = 1;
    let h = 1;
    for (let k = 1; k < K; k++) { h /= 2; c[k] = (k % 2 ? 1 : -1) * h / (k * LN2); }
    return c;
  }
  function polyCoeffs(m, n) {
    const K = m.W[0].length;
    const c = log2Series(K);
    for (let j = 1; j < m.N; j++) {
      const a = pw(m.lambda[j], n) * m.ell[j];
      if (a === 0) continue;
      const w = m.W[j];
      for (let k = 0; k < K; k++) c[k] += a * w[k];
    }
    return c;
  }

  // log10 of the sup-norm bound sqrt(pi) · prefactor · rho^(n+1) on F_n.
  function log10TailBound(m, n) {
    return Math.log10(Math.sqrt(Math.PI) * m.tail.prefactor) + (n + 1) * Math.log10(m.tail.rho);
  }

  // ------------------------------------------------------------------ formatting

  function sci(x, d) {
    if (x === 0) return "0";
    if (!isFinite(x)) return String(x);
    const a = Math.abs(x);
    if (a >= 1e-3 && a < 1e4) return x.toPrecision(d || 16).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
    return x.toExponential((d || 16) - 1);
  }
  function pow10str(l10) {
    const e = Math.floor(l10);
    const mant = Math.pow(10, l10 - e);
    return mant.toFixed(2) + "e" + (e >= 0 ? "+" : "") + e;
  }
  function parseX(s) {
    s = String(s).trim();
    const f = s.match(/^(-?\d+(?:\.\d*)?)\s*\/\s*(\d+(?:\.\d*)?)$/);
    const v = f ? Number(f[1]) / Number(f[2]) : Number(s);
    return v;
  }
  function parseList(s, lo, hi) {
    const out = [];
    for (const part of String(s).split(",")) {
      const r = part.trim().match(/^(\d+)\s*(?:-|\.\.|:)\s*(\d+)$/);
      if (r) { for (let i = Number(r[1]); i <= Number(r[2]); i++) out.push(i); }
      else if (part.trim() !== "") out.push(Number(part.trim()));
    }
    return out.filter(function (v) { return Number.isInteger(v) && v >= lo && v <= hi; }).slice(0, 12);
  }
  function clampInt(v, lo, hi, dflt) {
    v = Math.round(Number(v));
    if (!isFinite(v)) return dflt;
    return Math.min(hi, Math.max(lo, v));
  }
  function grid(a, b, n) {
    const xs = new Array(n);
    for (let i = 0; i < n; i++) xs[i] = a + (b - a) * i / (n - 1);
    return xs;
  }
  function $(id) { return document.getElementById(id); }
  function esc(s) { return String(s).replace(/[&<>]/g, function (c) { return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]; }); }

  // ------------------------------------------------------------------ plotting

  function isDark() {
    const c = document.documentElement.className;
    return /theme--(documenter-dark|catppuccin-(frappe|macchiato|mocha))/.test(c);
  }
  function palette() { return isDark() ? COLORS_DARK : COLORS; }
  function layoutBase(extra) {
    const fg = getComputedStyle(document.body).color || "#222";
    const gridc = isDark() ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.10)";
    const ax = { gridcolor: gridc, zerolinecolor: gridc, linecolor: gridc, automargin: true };
    const base = {
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: fg, size: 13 },
      margin: { l: 70, r: 20, t: 30, b: 50 },
      xaxis: Object.assign({}, ax), yaxis: Object.assign({}, ax),
      legend: { orientation: "h", y: -0.2 },
      hovermode: "closest", height: 420,
    };
    for (const k in extra) {
      if (k === "xaxis" || k === "yaxis") base[k] = Object.assign({}, base[k], extra[k]);
      else base[k] = extra[k];
    }
    return base;
  }
  function plot(div, traces, layout) {
    window.Plotly.react(div, traces, layoutBase(layout), { responsive: true, displaylogo: false });
  }
  function markovLines(kmax) {
    const shapes = [];
    for (let k = 2; k <= kmax; k++) {
      shapes.push({ type: "line", xref: "x", yref: "paper", x0: 1 / k, x1: 1 / k, y0: 0, y1: 1,
        line: { width: 1, dash: "dot", color: isDark() ? "rgba(255,255,255,0.25)" : "rgba(0,0,0,0.2)" } });
    }
    return shapes;
  }

  // ------------------------------------------------------------------ panels

  const renderers = [];
  function panel(fn) { renderers.push(fn); fn(); }
  function bind(ids, fn) {
    for (const id of ids) {
      const el = $(id);
      if (!el) continue;
      el.addEventListener(el.tagName === "SELECT" || el.type === "checkbox" || el.type === "range" ? "input" : "change", fn);
    }
  }
  const XS = grid(0, 1, 401);

  function calculatorPanel(m) {
    if (!$("gkw-calc-out")) return;
    const run = function () {
      const n = clampInt($("gkw-calc-n").value, 0, 1000, 1);
      const x = parseX($("gkw-calc-x").value);
      const out = $("gkw-calc-out");
      if (!(x >= 0 && x <= 1)) { out.textContent = "x must be a number or fraction in [0, 1]."; return; }
      const d = devF(m, n, x);
      const fn = log2p1(x) + d;
      const tb = log10TailBound(m, n);
      const rows = [
        ["F<sub>" + n + "</sub>(x)", sci(fn, 17)],
        ["log<sub>2</sub>(1+x)", sci(log2p1(x), 17)],
        ["F<sub>" + n + "</sub>(x) − log<sub>2</sub>(1+x)", sci(d, 16)],
        ["density L<sup>" + n + "</sup>1(x)", sci(density(m, n, x), 17)],
        ["tail bound on |R<sub>" + m.N + "</sub>| (sup over x)", pow10str(tb)],
      ];
      out.innerHTML = "<table><tbody>" + rows.map(function (r) {
        return "<tr><td>" + r[0] + "</td><td><code>" + r[1] + "</code></td></tr>";
      }).join("") + "</tbody></table>" +
        "<p class=\"gkw-note\">Computed in double precision: digits beyond about 1e-16 (absolute) are rounding noise" +
        (tb > -16 ? ", and for this n the truncation bound is larger than that." : ".") + "</p>";
    };
    bind(["gkw-calc-n", "gkw-calc-x"], run);
    run();
  }

  function fnPlotPanel(m) {
    if (!$("gkw-fn-plot")) return;
    panel(function () {
      const ns = parseList($("gkw-fn-ns").value, 0, 200);
      const mode = $("gkw-fn-mode").value;
      const col = palette();
      const traces = ns.map(function (n, i) {
        let ys;
        if (mode === "F") ys = XS.map(function (x) { return F(m, n, x); });
        else if (mode === "dev") ys = XS.map(function (x) { return devF(m, n, x); });
        else if (mode === "scaled") ys = XS.map(function (x) { return devF(m, n, x) / pw(m.lambda[1], n); });
        else ys = XS.map(function (x) { return density(m, n, x); });
        return { x: XS, y: ys, mode: "lines", name: "n = " + n, line: { width: 2, color: col[i % col.length] } };
      });
      if (mode === "F") traces.push({ x: XS, y: XS.map(log2p1), mode: "lines", name: "log₂(1+x)", line: { width: 2, dash: "dash", color: getComputedStyle(document.body).color } });
      if (mode === "density") traces.push({ x: XS, y: XS.map(function (x) { return 1 / (LN2 * (1 + x)); }), mode: "lines", name: "1/(ln 2 (1+x))", line: { width: 2, dash: "dash", color: getComputedStyle(document.body).color } });
      if (mode === "scaled") traces.push({ x: XS, y: XS.map(function (x) { return m.ell[1] * horner(m.W[1], x - 1); }), mode: "lines", name: "ℓ₂(1)∫₀ˣv₂", line: { width: 2, dash: "dash", color: getComputedStyle(document.body).color } });
      const ytitle = { F: "F_n(x)", dev: "F_n(x) − log₂(1+x)", scaled: "(F_n(x) − log₂(1+x)) / λ₂ⁿ", density: "Lⁿ1(x)" }[mode];
      plot("gkw-fn-plot", traces, { xaxis: { title: "x", range: [0, 1] }, yaxis: { title: ytitle, exponentformat: "e" }, shapes: $("gkw-fn-markov").checked ? markovLines(8) : [] });
    });
    bind(["gkw-fn-ns", "gkw-fn-mode", "gkw-fn-markov"], renderers[renderers.length - 1]);
  }

  function digitsPanel(m) {
    if (!$("gkw-digits-plot")) return;
    panel(function () {
      const n = clampInt($("gkw-digits-n").value, 0, 1000, 1);
      const kmax = clampInt($("gkw-digits-kmax").value, 2, 200, 12);
      const ks = [], p = [], gk = [];
      for (let k = 1; k <= kmax; k++) {
        ks.push(k);
        // P(a_{n+1} = k) = F_n(1/k) - F_n(1/(k+1)); the log2 parts give the Gauss–Kuzmin law.
        const g = Math.log1p(1 / (k * (k + 2))) / LN2;
        gk.push(g);
        p.push(g + devF(m, n, 1 / k) - devF(m, n, 1 / (k + 1)));
      }
      const col = palette();
      const rel = $("gkw-digits-rel").checked;
      const traces = rel ? [
        { x: ks, y: p.map(function (v, i) { return (v - gk[i]) / gk[i]; }), type: "bar", name: "(P − GK)/GK", marker: { color: col[0] },
          hovertemplate: "k = %{x}<br>relative deviation %{y:.6e}<extra></extra>" },
      ] : [
        { x: ks, y: p, type: "bar", name: "P(a" + (n + 1) + " = k)", marker: { color: col[0] },
          hovertemplate: "k = %{x}<br>P = %{y:.15f}<extra></extra>" },
        { x: ks, y: gk, mode: "markers", name: "Gauss–Kuzmin log₂(1 + 1/(k(k+2)))", marker: { size: 9, symbol: "diamond", color: col[1], line: { width: 2, color: getComputedStyle(document.body).backgroundColor || "#fff" } },
          hovertemplate: "k = %{x}<br>GK = %{y:.15f}<extra></extra>" },
      ];
      plot("gkw-digits-plot", traces, {
        xaxis: { title: "k", dtick: kmax <= 20 ? 1 : undefined },
        yaxis: { title: rel ? "relative deviation from Gauss–Kuzmin" : "probability", type: (!rel && $("gkw-digits-log").checked) ? "log" : "linear", exponentformat: "e" },
        bargap: 0.25,
      });
      let html = "<table><thead><tr><th>k</th><th>P(a<sub>" + (n + 1) + "</sub> = k)</th><th>Gauss–Kuzmin</th><th>difference</th></tr></thead><tbody>";
      for (let i = 0; i < ks.length; i++) html += "<tr><td>" + ks[i] + "</td><td><code>" + sci(p[i], 16) + "</code></td><td><code>" + sci(gk[i], 16) + "</code></td><td><code>" + sci(p[i] - gk[i], 6) + "</code></td></tr>";
      $("gkw-digits-table").innerHTML = html + "</tbody></table>";
    });
    bind(["gkw-digits-n", "gkw-digits-kmax", "gkw-digits-log", "gkw-digits-rel"], renderers[renderers.length - 1]);
  }

  function texNum(v, d) {
    const s = Math.abs(v).toExponential(d - 1).split("e");
    const e = Number(s[1]);
    return e === 0 ? s[0] : (e >= -3 && e <= 0 ? Math.abs(v).toPrecision(d) : s[0] + "\\cdot 10^{" + e + "}");
  }
  function texPoly(n, c, shown) {
    const last = c.length - 1;
    const parts = [];
    const term = function (k, first) {
      const v = c[k];
      const mon = k === 0 ? "" : (k === 1 ? "(x-1)" : "(x-1)^{" + k + "}");
      const sign = v < 0 ? "-" : (first ? "" : "+");
      return sign + " " + texNum(v, 8) + mon;
    };
    for (let k = 0; k <= Math.min(shown - 1, last); k++) parts.push(term(k, k === 0));
    if (last >= shown) {
      if (last > shown) parts.push("+ \\cdots");
      parts.push(term(last, false));
    }
    // Three terms per line.
    const lines = [];
    for (let i = 0; i < parts.length; i += 3) lines.push((i === 0 ? "F_{" + n + "}(x) &\\approx " : "&\\quad ") + parts.slice(i, i + 3).join(" "));
    return "\\begin{aligned}" + lines.join(" \\\\ ") + "\\end{aligned}";
  }
  // Typeset with the KaTeX that Documenter loads through RequireJS; fall back to text.
  function renderTeX(el, tex) {
    if (!el) return;
    el.textContent = tex;
    if (typeof window.require === "function" && window.require.defined && window.requirejs) {
      try {
        window.require(["katex"], function (katex) { katex.render(tex, el, { displayMode: true, throwOnError: false }); }, function () {});
      } catch (e) { /* keep text */ }
    }
  }

  function polyPanel(m) {
    if (!$("gkw-poly-out")) return;
    let last = null;
    const run = function () {
      const n = clampInt($("gkw-poly-n").value, 0, 1000, 1);
      const tol = Number($("gkw-poly-tol").value) || 1e-16;
      const c = polyCoeffs(m, n);
      // Smallest degree whose dropped terms add up to at most tol on [0,1] (|x-1| ≤ 1).
      let deg = c.length - 1, acc = 0;
      for (let k = c.length - 1; k >= 1; k--) {
        if (acc + Math.abs(c[k]) > tol) break;
        acc += Math.abs(c[k]);
        deg = k - 1;
      }
      const cc = Array.from(c.slice(0, deg + 1));
      last = { n: n, c: cc };
      // Truncation error of the displayed polynomial on [0,1] (|x-1| ≤ 1): Σ_{k>deg} |c_k|.
      let rest = 0;
      for (let k = deg + 1; k < c.length; k++) rest += Math.abs(c[k]);
      $("gkw-poly-deg").textContent = deg;
      let html = "<p>Degree " + deg + ": the dropped terms change F<sub>" + n + "</sub> by at most <code>" + sci(rest, 3) + "</code> on [0, 1].</p>";
      html += "<table><thead><tr><th>k</th><th>c<sub>k</sub></th></tr></thead><tbody>";
      for (let k = 0; k <= deg; k++) html += "<tr><td>" + k + "</td><td><code>" + sci(cc[k], 17) + "</code></td></tr>";
      $("gkw-poly-out").innerHTML = html + "</tbody></table>";
      const pr = $("gkw-poly-plot");
      if (pr) {
        const col = palette();
        plot(pr, [{ x: cc.map(function (_, k) { return k; }), y: cc.map(Math.abs), mode: "lines+markers", name: "|c_k|", line: { width: 2, color: col[0] }, marker: { size: 8, color: col[0] },
          hovertemplate: "k = %{x}<br>|c_k| = %{y:.6e}<extra></extra>" }],
          { xaxis: { title: "k" }, yaxis: { title: "|c_k|", type: "log", exponentformat: "e" }, height: 320, showlegend: false });
      }
      renderTeX($("gkw-poly-tex"), texPoly(n, cc, 6));
    };
    const fmtCopy = function (lang) {
      if (!last) return "";
      const c = last.c.map(function (v) { return v.toPrecision(17); });
      if (lang === "julia") return "# F_" + last.n + "(x) ≈ evalpoly(x - 1, c)\nc = [" + c.join(", ") + "]\nF(x) = evalpoly(x - 1, c)\n";
      if (lang === "python") return "# F_" + last.n + "(x) ≈ sum(c[k] * (x - 1)**k)\nc = [" + c.join(", ") + "]\ndef F(x):\n    y, s = x - 1, 0.0\n    for ck in reversed(c):\n        s = s * y + ck\n    return s\n";
      return "F_{" + last.n + "}(x) \\approx " + last.c.map(function (v, k) {
        const s = v.toPrecision(8).replace(/e([+-]\d+)/, "\\cdot 10^{$1}");
        const t = k === 0 ? "" : (k === 1 ? "(x-1)" : "(x-1)^{" + k + "}");
        return (k > 0 && v >= 0 ? "+ " : "") + s + t;
      }).join(" ") + "\n";
    };
    for (const lang of ["julia", "python", "latex"]) {
      const b = $("gkw-poly-copy-" + lang);
      if (!b) continue;
      b.addEventListener("click", function () {
        const text = fmtCopy(lang);
        $("gkw-poly-code").textContent = text;
        if (navigator.clipboard) navigator.clipboard.writeText(text).then(function () { b.textContent = "copied"; setTimeout(function () { b.textContent = b.dataset.label; }, 1200); }, function () {});
      });
      b.dataset.label = b.textContent;
    }
    renderers.push(run);
    bind(["gkw-poly-n", "gkw-poly-tol"], run);
    run();
  }

  function convergencePanel(m) {
    if (!$("gkw-conv-plot")) return;
    panel(function () {
      const nmax = clampInt($("gkw-conv-nmax").value, 2, 400, 40);
      const ns = [], sup = [], lead = [], bound = [];
      const xs = grid(0, 1, 201);
      let w2 = 0;
      for (const x of xs) w2 = Math.max(w2, Math.abs(m.ell[1] * horner(m.W[1], x - 1)));
      for (let n = 0; n <= nmax; n++) {
        ns.push(n);
        let s = 0;
        for (const x of xs) s = Math.max(s, Math.abs(devF(m, n, x)));
        sup.push(s);
        lead.push(Math.abs(pw(m.lambda[1], n)) * w2);
        const tb = log10TailBound(m, n);
        bound.push(tb < -300 ? null : Math.pow(10, tb));
      }
      const col = palette();
      plot("gkw-conv-plot", [
        { x: ns, y: sup, mode: "lines+markers", name: "sup |F_n − log₂(1+x)| (grid of 201 points)", line: { width: 2, color: col[0] }, marker: { size: 8, color: col[0] } },
        { x: ns, y: lead, mode: "lines", name: "|λ₂|ⁿ · sup |ℓ₂(1)∫₀ˣv₂|", line: { width: 2, dash: "dash", color: col[1] } },
        { x: ns, y: bound, mode: "lines", name: "tail bound √π·C·ρⁿ⁺¹", line: { width: 2, dash: "dot", color: col[2] } },
      ], { xaxis: { title: "n" }, yaxis: { title: "sup-norm", type: "log", exponentformat: "e", range: [Math.min(-20, Math.log10(sup[nmax] || 1e-300) - 2), 1.5] } });
    });
    bind(["gkw-conv-nmax"], renderers[renderers.length - 1]);
  }

  function eigenvaluePanel(m) {
    if (!$("gkw-eig-plot")) return;
    panel(function () {
      const col = palette();
      const js = m.lambda.map(function (_, i) { return i + 1; });
      const hover = js.map(function (j) {
        const i = j - 1;
        return "j = " + j + "<br>λ = " + sci(m.lambda[i], 17) + "<br>radius ≤ " + m.lambdaRadius[i] +
          "<br>ℓ(1) = " + sci(m.ell[i], 17) + "<br>radius ≤ " + m.ellRadius[i];
      });
      const sel = function (pos) { return js.filter(function (j) { return (m.lambda[j - 1] > 0) === pos; }); };
      const mk = function (pos, c, name, sym) {
        const s = sel(pos);
        return { x: s, y: s.map(function (j) { return Math.abs(m.lambda[j - 1]); }), mode: "markers", name: name,
          text: s.map(function (j) { return hover[j - 1]; }), hovertemplate: "%{text}<extra></extra>",
          marker: { size: 9, color: c, symbol: sym, line: { width: 1.5, color: getComputedStyle(document.body).backgroundColor || "#fff" } } };
      };
      const phi2 = Math.pow((1 + Math.sqrt(5)) / 2, -2);
      const showAsym = $("gkw-eig-asym") && $("gkw-eig-asym").checked;
      const traces = [mk(true, col[0], "λ_j > 0", "circle"), mk(false, col[1], "λ_j < 0", "diamond")];
      if (showAsym) traces.push({ x: js, y: js.map(function (j) { return Math.pow(phi2, j - 1); }), mode: "lines", name: "φ^(−2(j−1))", line: { width: 1.5, dash: "dot", color: col[2] } });
      plot("gkw-eig-plot", traces, { xaxis: { title: "j" }, yaxis: { title: "|λ_j|", type: "log", exponentformat: "e" } });
      if ($("gkw-ratio-plot")) {
        const rj = js.slice(0, -1);
        plot("gkw-ratio-plot", [
          { x: rj, y: rj.map(function (j) { return m.lambda[j] / m.lambda[j - 1]; }), mode: "lines+markers", name: "λ_{j+1}/λ_j", line: { width: 2, color: col[0] }, marker: { size: 8, color: col[0] },
            hovertemplate: "j = %{x}<br>ratio = %{y:.12f}<extra></extra>" },
          { x: [1, rj.length], y: [-phi2, -phi2], mode: "lines", name: "−1/φ² ≈ −0.381966", line: { width: 1.5, dash: "dash", color: col[1] } },
        ], { xaxis: { title: "j" }, yaxis: { title: "λ_{j+1} / λ_j" }, height: 320 });
      }
    });
    bind(["gkw-eig-asym"], renderers[renderers.length - 1]);
  }

  function eigenfunctionPanel(m) {
    if (!$("gkw-ef-plot")) return;
    panel(function () {
      const js = parseList($("gkw-ef-js").value, 1, m.N);
      const norm = $("gkw-ef-norm").checked;
      const col = palette();
      const traces = js.map(function (j, i) {
        let ys = XS.map(function (x) { return horner(m.V[j - 1], x - 1); });
        if (norm) { const s = Math.max.apply(null, ys.map(Math.abs)); ys = ys.map(function (v) { return v / s; }); }
        return { x: XS, y: ys, mode: "lines", name: "v_" + j, line: { width: 2, color: col[i % col.length] } };
      });
      plot("gkw-ef-plot", traces, { xaxis: { title: "x", range: [0, 1] }, yaxis: { title: norm ? "v_j(x) / sup|v_j|" : "v_j(x)" }, shapes: markovLines(8) });
    });
    bind(["gkw-ef-js", "gkw-ef-norm"], renderers[renderers.length - 1]);
  }

  function removalPanel(m) {
    if (!$("gkw-rm-plot")) return;
    panel(function () {
      const j0 = clampInt($("gkw-rm-j0").value, 2, m.N, 2);
      $("gkw-rm-j0-val").textContent = j0;
      const ns = parseList($("gkw-rm-ns").value, 0, 200);
      const col = palette();
      const scale = $("gkw-rm-scale").checked;
      const traces = ns.map(function (n, i) {
        const sc = scale ? pw(m.lambda[j0 - 1], n) : 1;
        return { x: XS, y: XS.map(function (x) { return partialF(m, n, x, j0) / sc; }), mode: "lines", name: "n = " + n, line: { width: 2, color: col[i % col.length] } };
      });
      plot("gkw-rm-plot", traces, { xaxis: { title: "x", range: [0, 1] }, yaxis: { title: scale ? "F_n^(" + j0 + ")(x) / λ_" + j0 + "ⁿ" : "F_n^(" + j0 + ")(x)", exponentformat: "e" }, shapes: markovLines(10) });
    });
    bind(["gkw-rm-j0", "gkw-rm-ns", "gkw-rm-scale"], renderers[renderers.length - 1]);
  }

  // ---------------------------------------------------------------- other initial densities
  // L^n f = Σ_j λ_j^n ℓ_j(f) v_j + tail, with ℓ_j(f) = Σ_k u_{j,k} f_k, where
  // f = Σ_k f_k (x-1)^k and u_{j,k} = ℓ_j((x-1)^k) comes from duals.tsv.
  // Only densities analytic on D_1 have such an expansion; compactly supported
  // bumps are handled by Monte Carlo only.

  function simpson(fn, a, b, n) {
    const h = (b - a) / n;
    let s = fn(a) + fn(b);
    for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * fn(a + i * h);
    return s * h / 3;
  }
  function binom(n, k) { let r = 1; for (let i = 1; i <= k; i++) r = r * (n - k + i) / i; return r; }

  // Returns { f(x), name, taylor: Float64Array | null (normalised so ∫_0^1 f = 1) }.
  function makeDensity(kind, p, K) {
    if (kind === "gauss") {
      const c = p.c, s = p.s, d = 1 - c;
      const raw = function (x) { return Math.exp(-(x - c) * (x - c) / (2 * s * s)); };
      const Z = simpson(raw, 0, 1, 2000);
      // g = exp(h), h' = -(d + y)/s^2  =>  (k+1) g_{k+1} = -(d g_k + g_{k-1}) / s^2.
      const g = new Float64Array(K);
      g[0] = Math.exp(-d * d / (2 * s * s));
      for (let k = 0; k + 1 < K; k++) g[k + 1] = -(d * g[k] + (k > 0 ? g[k - 1] : 0)) / (s * s * (k + 1));
      for (let k = 0; k < K; k++) g[k] /= Z;
      return { f: function (x) { return raw(x) / Z; }, taylor: g, name: "Gaussian bump, c = " + c + ", s = " + s };
    }
    if (kind === "beta") {
      const a = p.a, b = p.b;
      // B(a+1, b+1) = a! b! / (a+b+1)!
      let B = 1 / (a + b + 1);
      for (let i = 1; i <= b; i++) B *= i / (a + i);
      const g = new Float64Array(K);
      // x^a (1-x)^b = (1+y)^a (-y)^b
      for (let i = 0; i <= a && i + b < K; i++) g[i + b] = binom(a, i) * (b % 2 ? -1 : 1) / B;
      return { f: function (x) { return Math.pow(x, a) * Math.pow(1 - x, b) / B; }, taylor: g, name: "x^" + a + "(1−x)^" + b + " / B(" + (a + 1) + "," + (b + 1) + ")" };
    }
    if (kind === "compact" || kind === "indicator") {
      const c = p.c, s = p.s, lo = Math.max(0, c - s), hi = Math.min(1, c + s);
      const base = kind === "compact"
        ? function (x) { const t = (x - c) / s; return Math.abs(t) < 1 ? Math.exp(-1 / (1 - t * t)) : 0; }
        : function (x) { return (x >= lo && x <= hi) ? 1 : 0; };
      const bmax = kind === "compact" ? Math.exp(-1) : 1;
      const label = (kind === "compact" ? "C^∞ bump" : "indicator") + " of [" + lo.toFixed(3) + ", " + hi.toFixed(3) + "]";
      if (p.sigma > 0) return mollify(base, bmax, lo, hi, p.sigma, K, label);
      const Z = simpson(base, lo, hi, 2000);
      return { f: function (x) { return base(x) / Z; }, taylor: null, name: label, analytic: false,
        sample: function () { let t; do { t = lo + (hi - lo) * Math.random(); } while (Math.random() * bmax > base(t)); return t; } };
    }
    const g = new Float64Array(K); g[0] = 1;
    return { f: function () { return 1; }, taylor: g, name: "Lebesgue (f = 1)" };
  }

  // f = (b * φ_σ) restricted to [0,1] and normalised there, where φ_σ is the
  // Gaussian of width σ.  f is entire, so it is in H²(D₁).  Its Taylor
  // coefficients at 1 are ∫ b(t) g_k(t) dt with g_k those of φ_σ(· − t),
  // computed by Simpson's rule in t.
  function mollify(base, bmax, lo, hi, sigma, K, label) {
    const M = 800, h = (hi - lo) / M, ts = [], ws = [];
    for (let i = 0; i <= M; i++) {
      const t = lo + i * h;
      const w = base(t) * h / 3 * (i === 0 || i === M ? 1 : (i % 2 ? 4 : 2));
      if (w !== 0) { ts.push(t); ws.push(w); }
    }
    const s2 = sigma * sigma;
    const raw = function (x) {
      let v = 0;
      for (let i = 0; i < ts.length; i++) { const d = x - ts[i]; v += ws[i] * Math.exp(-d * d / (2 * s2)); }
      return v;
    };
    const Z = simpson(raw, 0, 1, 1000);
    const g = new Float64Array(K), gi = new Float64Array(K);
    for (let i = 0; i < ts.length; i++) {
      const d = 1 - ts[i];
      gi[0] = Math.exp(-d * d / (2 * s2));
      for (let k = 0; k + 1 < K; k++) gi[k + 1] = -(d * gi[k] + (k > 0 ? gi[k - 1] : 0)) / (s2 * (k + 1));
      for (let k = 0; k < K; k++) g[k] += ws[i] * gi[k];
    }
    for (let k = 0; k < K; k++) g[k] /= Z;
    return {
      f: function (x) { return raw(x) / Z; }, taylor: g, analytic: true,
      name: label + " convolved with a Gaussian of width σ = " + sigma,
      sample: function () {
        for (;;) {
          let t; do { t = lo + (hi - lo) * Math.random(); } while (Math.random() * bmax > base(t));
          const u = 1 - Math.random(), v = Math.random();
          const x = t + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
          if (x > 0 && x < 1) return x;
        }
      },
    };
  }

  function monteCarloDigits(dens, n, kmax, samples) {
    if (dens.sample) {
      const counts = new Float64Array(kmax + 2);
      let got = 0;
      while (got < samples) {
        let x = dens.sample(), ok = true;
        for (let i = 0; i < n; i++) {
          if (x === 0) { ok = false; break; }
          const u = 1 / x;
          x = u - Math.floor(u);
        }
        if (!ok || x === 0) continue;
        const a = Math.floor(1 / x);
        counts[a <= kmax ? a : kmax + 1]++;
        got++;
      }
      const p = [], e = [];
      for (let k = 1; k <= kmax; k++) { const q = counts[k] / got; p.push(q); e.push(2 * Math.sqrt(q * (1 - q) / got)); }
      return { p: p, err: e, samples: got };
    }
    let fmax = 0;
    for (let i = 0; i <= 2000; i++) fmax = Math.max(fmax, dens.f(i / 2000));
    fmax *= 1.05;
    const counts = new Float64Array(kmax + 2);
    let got = 0, tries = 0;
    while (got < samples && tries < 200 * samples) {
      tries++;
      const x0 = Math.random();
      if (Math.random() * fmax > dens.f(x0)) continue;
      let x = x0, ok = true;
      for (let i = 0; i < n; i++) {
        if (x === 0) { ok = false; break; }
        const u = 1 / x;
        x = u - Math.floor(u);
      }
      if (!ok || x === 0) continue;
      const a = Math.floor(1 / x);
      counts[a <= kmax ? a : kmax + 1]++;
      got++;
    }
    const p = [], e = [];
    for (let k = 1; k <= kmax; k++) {
      const q = counts[k] / got;
      p.push(q); e.push(2 * Math.sqrt(q * (1 - q) / got));
    }
    return { p: p, err: e, samples: got };
  }

  function densityPanel(m, duals) {
    if (!$("gkw-dens-plot")) return;
    const Nd = duals ? duals.header.length - 1 : 0;
    const K = duals ? duals.rows.length : 0;
    const U = [];
    for (let j = 0; j < Nd; j++) {
      const c = new Float64Array(K);
      for (let k = 0; k < K; k++) c[k] = Number(duals.rows[k][j + 1]);
      U.push(c);
    }
    let mc = null, mcKey = "";
    const run = function (withMC) {
      const kind = $("gkw-dens-kind").value;
      const moll = (kind === "compact" || kind === "indicator") && $("gkw-dens-moll").checked;
      const p = { c: Number($("gkw-dens-c").value), s: Number($("gkw-dens-s").value),
                  sigma: moll ? Number($("gkw-dens-sigma").value) : 0,
                  a: clampInt($("gkw-dens-a").value, 0, 40, 2), b: clampInt($("gkw-dens-b").value, 0, 40, 2) };
      for (const id of ["gkw-dens-cs", "gkw-dens-ab"]) $(id).style.display = "none";
      $("gkw-dens-mollctl").style.display = (kind === "compact" || kind === "indicator") ? "" : "none";
      $(kind === "beta" ? "gkw-dens-ab" : "gkw-dens-cs").style.display = (kind === "uniform") ? "none" : "";
      if (!(p.s > 0) || !(p.c >= 0 && p.c <= 1)) { $("gkw-dens-info").textContent = "Need 0 ≤ c ≤ 1 and s > 0."; return; }
      const n = clampInt($("gkw-dens-n").value, 0, 1000, 1);
      const kmax = clampInt($("gkw-dens-kmax").value, 2, 60, 10);
      const dens = makeDensity(kind, p, K || 1);
      const col = palette();
      const info = [];
      // Spectral coefficients ℓ_j(f).
      let ellf = null;
      if (dens.taylor && Nd > 0) {
        let tmax = 0;
        for (let k = 0; k < K; k++) tmax = Math.max(tmax, Math.abs(dens.taylor[k]));
        ellf = U.map(function (u) { let s = 0; for (let k = 0; k < K; k++) s += u[k] * dens.taylor[k]; return s; });
        let rec = 0;
        for (let i = 0; i <= 200; i++) {
          const x = i / 200;
          let s = 0;
          for (let j = 0; j < Nd; j++) s += ellf[j] * horner(m.V[j], x - 1);
          rec = Math.max(rec, Math.abs(s - dens.f(x)));
        }
        // ℓ_1(f) v_1 = (∫f) · invariant density, so ℓ_1(f) / ℓ_1(1) = ∫f = 1.
        info.push("Check: ℓ₁(f)/ℓ₁(1) − 1 = " + sci(ellf[0] / m.ell[0] - 1, 3) + " (should be 0). " +
          "Reconstruction error sup|Σ_{j≤" + Nd + "} ℓ_j(f) v_j − f| = " + sci(rec, 3) + " at n = 0; it shrinks roughly like |λ_" + (Nd + 1) + "|ⁿ. " +
          "Largest Taylor coefficient at 1: " + sci(tmax, 3) + ", so about " + Math.max(0, Math.round(Math.log10(tmax))) + " of the 16 digits are lost to cancellation.");
        if (!(Math.abs(ellf[0] / m.ell[0] - 1) < 1e-6) || tmax > 1e12) {
          info.push("The expansion is not reliable for this density in double precision (it is too narrow), so the spectral values are hidden: use Monte Carlo.");
          ellf = null;
        }
      } else if (dens.taylor) {
        info.push("The dual functionals ℓ_j((x−1)^k) are not exported yet (data/web/duals.tsv), so only the Monte Carlo estimate is shown.");
      } else {
        info.push("This density is not analytic, so it is not in H²(D₁) and has no spectral expansion there: Monte Carlo only. Convolve it with a Gaussian to get an entire function.");
      }
      const Lnf = function (x) {
        let s = 0;
        for (let j = 0; j < Nd; j++) s += pw(m.lambda[j], n) * ellf[j] * horner(m.V[j], x - 1);
        return s;
      };
      const tr = [{ x: XS, y: XS.map(dens.f), mode: "lines", name: "f", line: { width: 2, color: col[0] } }];
      if (ellf) tr.push({ x: XS, y: XS.map(Lnf), mode: "lines", name: "Lⁿf, n = " + n + " (spectral)", line: { width: 2, color: col[1] } });
      tr.push({ x: XS, y: XS.map(function (x) { return 1 / (LN2 * (1 + x)); }), mode: "lines", name: "1/(ln 2 (1+x))", line: { width: 2, dash: "dash", color: getComputedStyle(document.body).color } });
      plot("gkw-dens-plot", tr, { xaxis: { title: "x", range: [0, 1] }, yaxis: { title: "density" }, height: 340 });

      const ks = [], gk = [];
      for (let k = 1; k <= kmax; k++) { ks.push(k); gk.push(Math.log1p(1 / (k * (k + 2))) / LN2); }
      const traces = [];
      if (ellf) {
        const sp = ks.map(function (k) {
          let s = 0;
          for (let j = 0; j < Nd; j++) {
            const w = m.W[j];
            s += pw(m.lambda[j], n) * ellf[j] * (horner(w, 1 / k - 1) - horner(w, 1 / (k + 1) - 1));
          }
          return s;
        });
        traces.push({ x: ks, y: sp, type: "bar", name: "spectral", marker: { color: col[1] }, hovertemplate: "k = %{x}<br>P = %{y:.12f}<extra>spectral</extra>" });
      }
      const key = JSON.stringify([kind, p, n, kmax, dens.name]);
      if (withMC || (mc && mcKey !== key)) mc = null;
      if (withMC) { mc = monteCarloDigits(dens, n, kmax, clampInt($("gkw-dens-samples").value, 1000, 5000000, 200000)); mcKey = key; }
      if (mc && mcKey === key) {
        traces.push({ x: ks, y: mc.p, type: "bar", name: "Monte Carlo (" + mc.samples + " samples, ±2σ)", marker: { color: col[0] },
          error_y: { type: "data", array: mc.err, visible: true, color: getComputedStyle(document.body).color, thickness: 1.5 },
          hovertemplate: "k = %{x}<br>P = %{y:.5f}<extra>Monte Carlo</extra>" });
      }
      traces.push({ x: ks, y: gk, mode: "markers", name: "Gauss–Kuzmin", marker: { size: 9, symbol: "diamond", color: col[2] } });
      plot("gkw-dens-digits", traces, { barmode: "group", xaxis: { title: "k", dtick: 1 }, yaxis: { title: "P(a" + (n + 1) + " = k)", type: $("gkw-dens-log").checked ? "log" : "linear", exponentformat: "e" }, bargap: 0.2 });
      $("gkw-dens-info").textContent = dens.name + ". " + info.join(" ");
    };
    renderers.push(function () { run(false); });
    bind(["gkw-dens-kind", "gkw-dens-c", "gkw-dens-s", "gkw-dens-a", "gkw-dens-b", "gkw-dens-n", "gkw-dens-kmax", "gkw-dens-log", "gkw-dens-moll", "gkw-dens-sigma"], function () { run(false); });
    $("gkw-dens-mc").addEventListener("click", function () { run(true); });
    run(false);
  }

  // Pseudospectra of L_K, if the driver has exported them (data/web/pseudospectra*.tsv).
  async function pseudospectraPanel(m) {
    if (!$("gkw-ps-plot")) return;
    const regions = await fetchTSV("pseudospectra_regions.tsv", true);
    const pts = regions ? await fetchTSV("pseudospectra.tsv", true) : null;
    if (!regions || !pts) {
      $("gkw-ps-controls").style.display = "none";
      $("gkw-ps-plot").innerHTML = "<p class=\"gkw-note\">The pseudospectra data have not been exported yet. " +
        "They will appear here once <code>data/web/pseudospectra.tsv</code> is in the repository.</p>";
      return;
    }
    const rh = regions.header, ph = pts.header;
    const ri = function (n) { return rh.indexOf(n); }, pi = function (n) { return ph.indexOf(n); };
    const byRegion = {};
    for (const r of pts.rows) (byRegion[r[pi("region")]] = byRegion[r[pi("region")]] || []).push(r);
    const sel = $("gkw-ps-region");
    sel.innerHTML = regions.rows.map(function (r) {
      const id = r[ri("region")];
      const label = id === "0" ? "Global view" : "Zoom around λ_" + id;
      return "<option value=\"" + esc(id) + "\">" + esc(label) + "</option>";
    }).join("");
    const epsK = m.tail.eps_K;
    panel(function () {
      const id = sel.value;
      const reg = regions.rows.find(function (r) { return r[ri("region")] === id; });
      const rows = byRegion[id] || [];
      // Build the grid; only Im ≥ 0 is stored (L_K is real), mirror it.
      const I = rows.map(function (r) { return Number(r[pi("i")]); }), Kk = rows.map(function (r) { return Number(r[pi("k")]); });
      const nx = Math.max.apply(null, I) + 1, ny = Math.max.apply(null, Kk) + 1;
      const xs = new Array(nx), ys = new Array(ny), z = [];
      for (let k = 0; k < ny; k++) z.push(new Array(nx).fill(null));
      const hi = [];
      for (let k = 0; k < ny; k++) hi.push(new Array(nx).fill(null));
      // Plot in local coordinates around the centre, so zooms near 1e-21 stay readable.
      const cre = Number(reg[ri("center_re")]), cim = Number(reg[ri("center_im")]);
      for (const r of rows) {
        const i = Number(r[pi("i")]), k = Number(r[pi("k")]);
        xs[i] = Number(r[pi("re")]) - cre;
        ys[k] = Number(r[pi("im")]) - cim;
        z[k][i] = Math.log10(Number(r[pi("smin_lo")]));
        hi[k][i] = r[pi("smin_lo")] + " ≤ σ_min ≤ " + r[pi("smin_hi")];
      }
      const mirror = ys[0] >= 0 && cim === 0;
      let Y = ys, Z = z, H = hi;
      if (mirror) {
        const start = ys[0] === 0 ? 1 : 0;
        Y = ys.slice(start).map(function (v) { return -v; }).reverse().concat(ys);
        Z = z.slice(start).reverse().concat(z);
        H = hi.slice(start).reverse().concat(hi);
      }
      const col = palette();
      const traces = [{
        type: "contour", x: xs, y: Y, z: Z, text: H, colorscale: isDark() ? "Blues" : "Blues", reversescale: !isDark(),
        contours: { coloring: "heatmap", showlines: true, start: Math.floor(Math.min.apply(null, Z.flat().filter(isFinite))), end: 0, size: 1 },
        line: { width: 1 }, colorbar: { title: "log₁₀ σ_min" },
        hovertemplate: "Re z − c = %{x:.4e}<br>Im z = %{y:.4e}<br>%{text}<extra></extra>",
      }];
      if (isFinite(epsK) && $("gkw-ps-epsk").checked) {
        traces.push({ type: "contour", x: xs, y: Y, z: Z, showscale: false, hoverinfo: "skip", name: "σ_min = ε_K",
          contours: { coloring: "none", start: Math.log10(epsK), end: Math.log10(epsK), size: 1 }, line: { width: 3, color: col[1] } });
      }
      const shapes = [];
      const ex = [], ey = [], et = [];
      const xr = [xs[0], xs[nx - 1]];
      for (let j = 0; j < m.N; j++) {
        const dx = m.lambda[j] - cre;
        if (dx < xr[0] || dx > xr[1]) continue;
        ex.push(dx); ey.push(0);
        et.push("λ_" + (j + 1) + " = " + sci(m.lambda[j], 17) + "<br>enclosure radius ≤ " + m.lambdaRadius[j] +
          (m.circleRadius ? "<br>excluding circle r = " + m.circleRadius[j] : "") + (m.alpha ? "<br>α = " + m.alpha[j] : ""));
        if (m.circleRadius) {
          const r = Number(m.circleRadius[j]);
          shapes.push({ type: "circle", xref: "x", yref: "y", x0: dx - r, x1: dx + r, y0: -r, y1: r, line: { width: 2, color: col[2] } });
        }
      }
      traces.push({ x: ex, y: ey, mode: "markers", name: "λ_j", text: et, hovertemplate: "%{text}<extra></extra>",
        marker: { size: 10, symbol: "x", color: col[1], line: { width: 1 } } });
      const note = reg[ri("note")] || "";
      $("gkw-ps-info").innerHTML = "Centre c = " + esc(reg[ri("center_re")]) + (cim ? " + " + esc(reg[ri("center_im")]) + "i" : "") +
        "; K = " + esc(reg[ri("K")]) + ", " + esc(reg[ri("precision_bits")]) + " bits. " + esc(note);
      plot("gkw-ps-plot", traces, { xaxis: { title: "Re z − c", exponentformat: "e" }, yaxis: { title: "Im z", exponentformat: "e", scaleanchor: "x" }, shapes: shapes, height: 520, showlegend: false });
    });
    bind(["gkw-ps-region", "gkw-ps-epsk"], renderers[renderers.length - 1]);
  }

  // ------------------------------------------------------------------ main

  async function main() {
    const root = $("gkw-explore");
    if (!root) return;
    const status = $("gkw-status");
    document.querySelectorAll("a[data-gkw-file]").forEach(function (a) { a.href = dataBase() + a.dataset.gkwFile; });
    try {
      const loaded = await Promise.all([
        fetchTSV("eigenvalues.tsv"), fetchTSV("eigenfunctions.tsv"), fetchTSV("tail.tsv"), loadPlotly(),
      ]);
      const m = buildModel(loaded[0], loaded[1], loaded[2]);
      window.GKW = { model: m, F: function (n, x) { return F(m, n, x); }, devF: function (n, x) { return devF(m, n, x); }, polyCoeffs: function (n) { return polyCoeffs(m, n); } };
      if (status) status.innerHTML = "Loaded " + m.N + " eigenvalues and " + m.V[0].length + " coefficients per eigenfunction. " +
        "<span class=\"gkw-note\">" + esc(m.comments[0] || "") + "</span>";
      calculatorPanel(m);
      fnPlotPanel(m);
      digitsPanel(m);
      polyPanel(m);
      convergencePanel(m);
      eigenvaluePanel(m);
      eigenfunctionPanel(m);
      removalPanel(m);
      densityPanel(m, await fetchTSV("duals.tsv", true));
      await pseudospectraPanel(m);
      new MutationObserver(function () { renderers.forEach(function (f) { f(); }); })
        .observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    } catch (e) {
      if (status) status.textContent = "Error: " + e.message;
      console.error(e);
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", main);
  else main();
})();
