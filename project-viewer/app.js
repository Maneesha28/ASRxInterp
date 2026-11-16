/* Project viewer: tabs, diagrams and small interactive demos. No dependencies. */
(function () {
  "use strict";

  // ------------------------------------------------------------------ helpers
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);

  function svg(tag, attrs, parent, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function html(tag, attrs, parent, text) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) {
      if (k === "class") e.className = attrs[k];
      else e.setAttribute(k, attrs[k]);
    }
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }

  function rng(seed) {  // small deterministic PRNG
    let s = seed >>> 0;
    return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }

  function gauss(r) {
    const u = Math.max(r(), 1e-9), v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function normCdf(x) {  // Abramowitz-Stegun approximation
    const t = 1 / (1 + 0.2316419 * Math.abs(x));
    const d = 0.3989423 * Math.exp(-x * x / 2);
    const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return x > 0 ? 1 - p : p;
  }

  // ------------------------------------------------------------------ tabs
  const tabs = Array.from(document.querySelectorAll("#tabs button"));
  const ids = tabs.map((b) => b.dataset.tab);

  function show(id) {
    if (!ids.includes(id)) id = "overview";
    tabs.forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === id ? "true" : "false"));
    document.querySelectorAll("section.tab").forEach((s) => s.classList.toggle("active", s.id === id));
    const i = ids.indexOf(id);
    $("prevBtn").disabled = i === 0;
    $("nextBtn").disabled = i === ids.length - 1;
    $("prevBtn").textContent = i > 0 ? "← " + tabs[i - 1].textContent : "";
    $("nextBtn").textContent = i < ids.length - 1 ? tabs[i + 1].textContent + " →" : "";
    const active = tabs[i];
    if (active && active.scrollIntoView) active.scrollIntoView({ block: "nearest", inline: "nearest" });
  }

  tabs.forEach((b) => b.addEventListener("click", () => { location.hash = b.dataset.tab; }));
  window.addEventListener("hashchange", () => { show(location.hash.slice(1)); window.scrollTo(0, 0); });
  $("prevBtn").addEventListener("click", () => { location.hash = ids[Math.max(0, ids.indexOf(location.hash.slice(1) || "overview") - 1)]; });
  $("nextBtn").addEventListener("click", () => { location.hash = ids[Math.min(ids.length - 1, ids.indexOf(location.hash.slice(1) || "overview") + 1)]; });

  // theme toggle
  $("themeBtn").addEventListener("click", () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("aes-theme", root.dataset.theme); } catch (e) { /* storage unavailable */ }
  });
  try {
    const t = localStorage.getItem("aes-theme");
    if (t) document.documentElement.dataset.theme = t;
  } catch (e) { /* storage unavailable */ }

  // ------------------------------------------------------------------ token example (real smoke-test output)
  const TOKS = [
    ["<|startoftranscript|>", -1], ["<|en|>", -1], ["<|transcribe|>", -1], ["<|notimestamps|>", -1],
    ["ĠThe", 0], ["Ġauthor", 1], ["Ġof", 2], ["Ġthe", 3], ["Ġdanger", 4], ["Ġtrail", 5], [",", 5],
    ["ĠPhilip", 6], ["ĠSt", 7], ["ee", 7], ["le", 7], ["'s", 7], [",", 7], ["Ġetc", 8], [".", 8],
    ["<|endoftext|>", -1],
  ];
  const WORDS = [
    { raw: "The", norm: "the", type: "ins" }, { raw: "author", norm: "author", type: "hit" },
    { raw: "of", norm: "of", type: "hit" }, { raw: "the", norm: "the", type: "hit" },
    { raw: "danger", norm: "danger", type: "hit" }, { raw: "trail,", norm: "trail", type: "hit" },
    { raw: "Philip", norm: "philip", type: "hit" }, { raw: "Steele's,", norm: "steele's", type: "sub", ref: "steels" },
    { raw: "etc.", norm: "etc", type: "hit" },
  ];
  WORDS.forEach((w, i) => {
    const pos = TOKS.map((t, p) => (t[1] === i ? p : -1)).filter((p) => p >= 0);
    w.start = pos[0];
    w.end = pos[pos.length - 1];
  });
  const shortTok = (s) => s.replace(/^<\|(.*)\|>$/, "‹$1›");

  function tokenStrip(container, onToken) {
    clear(container);
    return TOKS.map((t, p) => {
      const d = html("div", { class: "tok" + (t[1] < 0 ? " special" : " w" + (t[1] % 2)) }, container);
      html("span", {}, d, shortTok(t[0]));
      html("small", {}, d, String(p));
      if (onToken) {
        d.addEventListener("mouseenter", () => onToken(p, t));
        d.addEventListener("click", () => onToken(p, t));
      }
      return d;
    });
  }

  (function tokWords() {
    const info = $("tokWordInfo");
    const els = tokenStrip($("tokWords"), (p, t) => {
      els.forEach((e) => e.classList.remove("hl"));
      if (t[1] < 0) {
        info.textContent = `position ${p}: special token, dropped from words (its position is kept)`;
        return;
      }
      const w = WORDS[t[1]];
      for (let q = w.start; q <= w.end; q++) els[q].classList.add("hl");
      info.textContent = `word ${t[1]} "${w.raw}" → normalized "${w.norm}"  tok_start=${w.start}  tok_end=${w.end}  n_tokens=${w.end - w.start + 1}`;
    });
  })();

  (function alignDemo() {
    const row = $("alignDemo");
    const add = (top, ref, type) => {
      const d = html("div", { class: "aw " + type }, row);
      html("span", {}, d, top);
      html("span", { class: "r" }, d, ref);
      html("span", { class: "lab" }, d, type.toUpperCase());
    };
    WORDS.forEach((w) => {
      const ref = w.type === "hit" ? w.norm : w.type === "sub" ? w.ref : "—";
      add(w.norm, ref, w.type);
      if (w.norm === "trail") add("—", "dark", "del");
    });
    const leg = html("p", { class: "illus" }, row.parentNode);
    leg.textContent = "Top line: hypothesis word. Second line: reference word it aligns to.";
    row.parentNode.insertBefore(leg, row.nextSibling);
  })();

  (function confBars() {
    const g = $("confBars");
    const toks = [["ĠSt", 0.92], ["ee", 0.41], ["le", 0.88], ["'s", 0.35], [",", 0.97]];
    const x0 = 60, w = 90, gap = 22, H = 120, y0 = 150;
    svg("line", { x1: x0 - 10, y1: y0, x2: x0 + toks.length * (w + gap), y2: y0, class: "grid-line" }, g);
    [0, 0.5, 1].forEach((v) => {
      const y = y0 - v * H;
      svg("line", { x1: x0 - 10, y1: y, x2: x0 + toks.length * (w + gap), y2: y, class: "grid-line", "stroke-dasharray": "3 3" }, g);
      svg("text", { x: x0 - 16, y: y + 4, "text-anchor": "end", "font-size": 11, class: "muted" }, g, v.toFixed(1));
    });
    const min = Math.min(...toks.map((t) => t[1]));
    toks.forEach((t, i) => {
      const x = x0 + i * (w + gap), h = t[1] * H;
      svg("rect", { x, y: y0 - h, width: w, height: h, rx: 4, class: t[1] === min ? "badf" : "acc" }, g);
      svg("text", { x: x + w / 2, y: y0 - h - 6, "text-anchor": "middle", "font-size": 12 }, g, t[1].toFixed(2));
      svg("text", { x: x + w / 2, y: y0 + 18, "text-anchor": "middle", "font-size": 13, "font-family": "monospace" }, g, t[0]);
    });
    svg("text", { x: 10, y: 14, "font-size": 12, class: "muted" }, g, "P(token)");
    const ps = toks.map((t) => t[1]);
    $("cMin").textContent = min.toFixed(2);
    $("cMean").textContent = (ps.reduce((a, b) => a + b, 0) / ps.length).toFixed(2);
    $("cProd").textContent = ps.reduce((a, b) => a * b, 1).toFixed(2);
    $("cLast").textContent = ps[ps.length - 1].toFixed(2);
  })();

  // ------------------------------------------------------------------ stage 2: pre / post
  (function prePost() {
    const info = $("prePostInfo");
    const els = tokenStrip($("prePost"), (p, t) => {
      els.forEach((e) => e.classList.remove("pre", "post", "hl"));
      if (t[1] < 0) { info.textContent = "Special token: pick a word token."; return; }
      const w = WORDS[t[1]];
      for (let q = w.start; q <= w.end; q++) els[q].classList.add("hl");
      els[w.start - 1].classList.add("pre");
      els[w.end].classList.add("post");
      info.textContent = `"${w.raw}": tokens ${w.start}–${w.end}.  pre = state at ${w.start - 1} (predicts "${shortTok(TOKS[w.start][0])}").  post = state at ${w.end}.`;
    });
    els[13].dispatchEvent(new Event("click"));
  })();

  (function layerViz() {
    const g = $("layerViz");
    const L = 12, fixed = [3, 5, 6, 8, 9, 11, 12];
    const w = 44, gap = 6, x0 = 20;
    for (let k = 0; k <= L; k++) {
      const x = x0 + k * (w + gap);
      const on = fixed.includes(k);
      svg("rect", { x, y: 30, width: w, height: 56, rx: 6, class: on ? "acc" : "box2" }, g);
      svg("text", { x: x + w / 2, y: 63, "text-anchor": "middle", "font-size": 13, "font-weight": on ? 700 : 400 }, g, String(k));
    }
    svg("text", { x: x0, y: 20, "font-size": 12, class: "muted" }, g, "embeddings");
    svg("text", { x: x0 + L * (w + gap) + w, y: 20, "font-size": 12, class: "muted", "text-anchor": "end" }, g, "final (layer-normed)");
    fixed.forEach((k, i) => {
      const x = x0 + k * (w + gap) + w / 2;
      svg("text", { x, y: 106, "text-anchor": "middle", "font-size": 10, class: "muted" }, g,
        ["25%", "37.5%", "50%", "62.5%", "75%", "87.5%", "100%"][i]);
    });
    svg("text", { x: x0, y: 136, "font-size": 12 }, g, "Highlighted = stored for every word (both pre and post). All 13 stored for the 10% sweep subset.");
  })();

  (function ablViz() {
    const g = $("ablViz");
    const cands = ["God", "Gad", "Dad", "Good"];
    const real = [0.55, 0.30, 0.06, 0.04];
    const none = [0.20, 0.001, 0.05, 0.12];
    const panel = (x0, title, vals, cls) => {
      svg("text", { x: x0, y: 18, "font-size": 13, "font-weight": 700 }, g, title);
      vals.forEach((v, i) => {
        const y = 32 + i * 36, w = v * 380;
        svg("text", { x: x0, y: y + 17, "font-size": 13, "font-family": "monospace" }, g, cands[i]);
        svg("rect", { x: x0 + 52, y, width: Math.max(w, 1.5), height: 24, rx: 4, class: i === 0 ? "badf" : cls }, g);
        svg("text", { x: x0 + 58 + Math.max(w, 1.5), y: y + 17, "font-size": 12, class: "muted" }, g, v.toFixed(3));
      });
    };
    panel(10, "with real audio", real, "acc");
    panel(350, "audio removed (silence)", none, "box2");
    svg("text", { x: 10, y: 190, "font-size": 12, class: "muted" }, g,
      "prior_support = log P(God | no audio) − log P(Gad | no audio) = log(0.20 / 0.001) ≈ +5.3");
  })();

  // ------------------------------------------------------------------ stage 3: AUROC demo
  (function aucDemo() {
    const dens = $("aucDens"), roc = $("aucRoc"), sl = $("aucSep");
    const pdf = (x, m) => Math.exp(-0.5 * (x - m) * (x - m)) / Math.sqrt(2 * Math.PI);
    function draw() {
      const d = parseFloat(sl.value);
      clear(dens); clear(roc);
      const X = (v) => 20 + (v + 3.5) / 8 * 320, Y = (p) => 170 - p * 330;
      svg("line", { x1: 20, y1: 170, x2: 340, y2: 170, class: "grid-line" }, dens);
      for (const [m, cls, lab] of [[0, "okline", "correct words"], [d, "badline", "wrong words"]]) {
        let path = "";
        for (let i = 0; i <= 120; i++) {
          const v = -3.5 + i * 8 / 120;
          path += (i ? "L" : "M") + X(v).toFixed(1) + "," + Y(pdf(v, m)).toFixed(1);
        }
        svg("path", { d: path, class: cls, "stroke-width": 2.5 }, dens);
        svg("text", { x: X(m), y: Y(pdf(m, m)) - 8, "text-anchor": "middle", "font-size": 12 }, dens, lab);
      }
      svg("text", { x: 180, y: 192, "text-anchor": "middle", "font-size": 11, class: "muted" }, dens, "probe score (higher = more likely wrong)");
      // ROC
      const R = (v) => 30 + v * 170, RY = (v) => 180 - v * 170;
      svg("rect", { x: 30, y: 10, width: 170, height: 170, class: "box" }, roc);
      svg("line", { x1: R(0), y1: RY(0), x2: R(1), y2: RY(1), class: "grid-line", "stroke-dasharray": "4 3" }, roc);
      let path = "", area = `M${R(0)},${RY(0)}`;
      for (let i = 0; i <= 80; i++) {
        const thr = 5 - i * 10 / 80;
        const fpr = 1 - normCdf(thr), tpr = 1 - normCdf(thr - d);
        path += (i ? "L" : "M") + R(fpr).toFixed(1) + "," + RY(tpr).toFixed(1);
        area += "L" + R(fpr).toFixed(1) + "," + RY(tpr).toFixed(1);
      }
      area += `L${R(1)},${RY(0)}Z`;
      svg("path", { d: area, class: "acc", "stroke-width": 0, opacity: 0.6 }, roc);
      svg("path", { d: path, class: "accline", "stroke-width": 2.5 }, roc);
      svg("text", { x: 115, y: 198, "text-anchor": "middle", "font-size": 10, class: "muted" }, roc, "false-positive rate");
      svg("text", { x: 12, y: 95, "font-size": 10, class: "muted", transform: "rotate(-90 12 95)", "text-anchor": "middle" }, roc, "errors caught");
      $("aucVal").textContent = normCdf(d / Math.SQRT2).toFixed(3);
    }
    sl.addEventListener("input", draw);
    draw();
  })();

  (function sweepViz() {
    const g = $("sweepViz");
    const L = 12, x0 = 50, y0 = 190, W = 560, H = 160;
    const X = (k) => x0 + k / L * W, Y = (a) => y0 - (a - 0.5) / 0.4 * H;
    [0.5, 0.6, 0.7, 0.8, 0.9].forEach((a) => {
      svg("line", { x1: x0, y1: Y(a), x2: x0 + W, y2: Y(a), class: "grid-line" }, g);
      svg("text", { x: x0 - 8, y: Y(a) + 4, "text-anchor": "end", "font-size": 11, class: "muted" }, g, a.toFixed(1));
    });
    for (let k = 0; k <= L; k += 2) svg("text", { x: X(k), y: y0 + 18, "text-anchor": "middle", "font-size": 11, class: "muted" }, g, String(k));
    const curve = (f, cls, lab, dy) => {
      let p = "";
      for (let k = 0; k <= L; k++) p += (k ? "L" : "M") + X(k) + "," + Y(f(k));
      svg("path", { d: p, class: cls, "stroke-width": 2.5 }, g);
      for (let k = 0; k <= L; k++) svg("circle", { cx: X(k), cy: Y(f(k)), r: 3, class: cls === "accline" ? "accfill" : "okfill" }, g);
      svg("text", { x: X(L) + 6, y: Y(f(L)) + dy, "font-size": 12 }, g, lab);
    };
    curve((k) => 0.62 + 0.2 * Math.sin(Math.PI * Math.min(k / 9, 1) / 2) - 0.012 * Math.max(0, k - 9), "accline", "post", 4);
    curve((k) => 0.6 + 0.16 * Math.sin(Math.PI * Math.min(k / 8, 1) / 2) - 0.01 * Math.max(0, k - 8), "okline", "pre", 4);
    svg("text", { x: x0, y: 16, "font-size": 12, class: "muted" }, g, "development AUROC (5-fold speaker CV)");
    svg("text", { x: x0 + W / 2, y: y0 + 36, "text-anchor": "middle", "font-size": 11, class: "muted" }, g, "decoder hidden-state index");
  })();

  // ------------------------------------------------------------------ stage 4: N / R
  (function nrDemo() {
    const ids4 = ["t00", "t01", "t10", "t11"];
    const out = $("nrOut");
    function bar(label, v, max, cls) {
      const row = html("div", { style: "display:flex;align-items:center;gap:8px;margin:4px 0" }, out);
      html("span", { style: "width:110px;font-size:.85rem" }, row, label);
      const track = html("div", { style: "flex:1;height:14px;background:var(--surface-2);border-radius:4px;position:relative" }, row);
      const w = Math.min(Math.abs(v) / max, 1) * 100;
      html("div", { style: `position:absolute;left:0;top:0;bottom:0;width:${w}%;border-radius:4px;background:var(${cls})` }, track);
      html("span", { class: "mono", style: "width:64px;text-align:right" }, row, (v >= 0 ? "+" : "") + v.toFixed(3));
    }
    function calc() {
      const [a, b, c, d] = ids4.map((i) => parseFloat($(i).value) || 0);
      clear(out);
      const dir = (title, Tii, Tjj, Tij) => {
        html("div", { style: "font-weight:700;margin-top:8px" }, out, title);
        const N = Tii - Tjj, R = Tjj - Tij;
        bar("gap (home − away)", Tii - Tij, 0.2, "--muted");
        bar("noise N", N, 0.2, "--warn");
        bar("rotation R", R, 0.2, "--bad");
      };
      dir("native probe → non-native speakers", a, d, b);
      dir("non-native probe → native speakers", d, a, c);
      const p = html("p", { style: "font-size:.85rem;color:var(--muted);margin-top:8px" }, out);
      p.textContent = "N + R always equals the gap. Negative N means the target group's own signal is actually stronger.";
    }
    ids4.forEach((i) => $(i).addEventListener("input", calc));
    calc();
  })();

  (function geoViz() {
    const g = $("geoViz");
    const ox = 120, oy = 170, r = 140;
    const arrow = (ang, cls, lab) => {
      const x = ox + r * Math.cos(ang), y = oy - r * Math.sin(ang);
      svg("line", { x1: ox, y1: oy, x2: x, y2: y, class: cls, "stroke-width": 3 }, g);
      svg("circle", { cx: x, cy: y, r: 5, class: cls === "accline" ? "accfill" : cls === "okline" ? "okfill" : "badfill" }, g);
      svg("text", { x: x + 8, y: y - 4, "font-size": 12 }, g, lab);
    };
    arrow(Math.PI * 0.42, "okline", "native probe w");
    arrow(Math.PI * 0.36, "okline", "");
    arrow(Math.PI * 0.18, "badline", "non-native probe w");
    svg("path", { d: `M ${ox + 60 * Math.cos(Math.PI * 0.18)} ${oy - 60 * Math.sin(Math.PI * 0.18)} A 60 60 0 0 0 ${ox + 60 * Math.cos(Math.PI * 0.42)} ${oy - 60 * Math.sin(Math.PI * 0.42)}`, class: "line", "stroke-dasharray": "3 3" }, g);
    svg("text", { x: ox + 66, y: oy - 50, "font-size": 11, class: "muted" }, g, "cos ≈ 0.67");
    svg("text", { x: ox + 6, y: oy - 132, "font-size": 11, class: "muted" }, g, "split-half: cos ≈ 0.98");
    const tx = 340;
    svg("text", { x: tx, y: 40, "font-size": 13, "font-weight": 700 }, g, "How to read it");
    ["Two green arrows: probes from two halves", "of the native speakers (the ceiling).",
     "Orange: the non-native probe.", "Gap well below the ceiling = rotation:", "the groups' error signals differ in direction."]
      .forEach((t, i) => svg("text", { x: tx, y: 66 + i * 20, "font-size": 12 }, g, t));
    svg("text", { x: tx, y: 180, "font-size": 11, class: "muted" }, g, "Illustrative angles.");
  })();

  // ------------------------------------------------------------------ stage 5
  (function forcedDemo() {
    const c = $("forcedDemo");
    const seq = [["‹prefix ×4›", "special"], ["Ġfor"], ["Ġthe"], ["Ġ20"], ["th"], ["Ġtime"], ["Ġthat"], ["Ġevening"],
      ["Ġthe"], ["Ġtwo"], ["Ġmen", "target"], ["Ġshook"], ["Ġhands"], ["."]];
    seq.forEach((t, i) => {
      const d = html("div", { class: "tok" + (t[1] === "special" ? " special" : "") + (t[1] === "target" ? " hl" : "") + (i === 9 ? " pre" : "") }, c);
      html("span", {}, d, t[0]);
      html("small", {}, d, t[1] === "target" ? "C[k]" : i === 9 ? "t = k−1" : "");
    });
    const p = html("div", { class: "readout", style: "margin:8px 0" }, c.parentNode);
    p.textContent = "At t: speaker A → top choice \"Ġmen\" (p = 0.91): right.  Speaker B → top choice \"Ġman\": wrong.";
    c.parentNode.insertBefore(p, c.nextSibling);
  })();

  (function residViz() {
    const g = $("residViz");
    const lanes = [{ y: 70, name: "Speaker A run (right)", cls: "okline" }, { y: 220, name: "Speaker B run (wrong) + patch", cls: "badline" }];
    const layers = ["layer 1", "layer 2", "…", "layer L"];
    const x0 = 130, lw = 120;
    lanes.forEach((ln) => {
      svg("text", { x: 10, y: ln.y - 46, "font-size": 13, "font-weight": 700 }, g, ln.name);
      svg("line", { x1: 20, y1: ln.y, x2: 700, y2: ln.y, class: ln.cls, "stroke-width": 3 }, g);
      svg("text", { x: 20, y: ln.y + 20, "font-size": 11, class: "muted" }, g, "residual stream");
      layers.forEach((L, i) => {
        const x = x0 + i * lw;
        if (L === "…") { svg("text", { x: x + 50, y: ln.y + 5, "font-size": 18, class: "muted" }, g, "…"); return; }
        svg("text", { x: x + 55, y: ln.y - 32, "text-anchor": "middle", "font-size": 11, class: "muted" }, g, L);
        [["SA", "box2"], ["CA", "acc"], ["FF", "box2"]].forEach((c, j) => {
          const bx = x + j * 38;
          svg("rect", { x: bx, y: ln.y - 22, width: 32, height: 22, rx: 4, class: c[1] }, g);
          svg("text", { x: bx + 16, y: ln.y - 7, "text-anchor": "middle", "font-size": 11 }, g, c[0]);
          svg("line", { x1: bx + 16, y1: ln.y, x2: bx + 16, y2: ln.y - 0.5, class: "line" }, g);
        });
      });
      svg("rect", { x: 640, y: ln.y - 20, width: 60, height: 40, rx: 6, class: "box" }, g);
      svg("text", { x: 670, y: ln.y + 5, "text-anchor": "middle", "font-size": 12, "font-family": "monospace" }, g,
        ln.y < 100 ? "men" : "men?");
    });
    // patch arrow from A's CA in layer 2 to B's CA in layer 2
    const ax = x0 + lw + 38 + 16;
    svg("defs", {}, g).innerHTML = '<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--accent)"/></marker>';
    svg("path", { d: `M ${ax} ${lanes[0].y + 4} C ${ax + 40} 140, ${ax + 40} 160, ${ax} ${lanes[1].y - 24}`, class: "accline", "stroke-width": 2.5, "marker-end": "url(#arr)" }, g);
    svg("text", { x: ax + 46, y: 150, "font-size": 12, "font-weight": 700 }, g, "patch: copy A's cross-attention output");
    svg("text", { x: ax + 46, y: 166, "font-size": 11, class: "muted" }, g, "at layer 2, position t, into B's run");
    svg("text", { x: 10, y: 290, "font-size": 11, class: "muted" }, g,
      "SA = self-attention (reads earlier text)   CA = cross-attention (reads audio)   FF = feed-forward");
  })();

  (function restoration() {
    const vz = $("restViz"), out = $("restOut");
    function draw() {
      const A = parseFloat($("ldA").value), B = parseFloat($("ldB").value), P = parseFloat($("ldP").value);
      clear(vz);
      const lo = Math.min(-4, B, P) - 0.5, hi = Math.max(6, A, P) + 0.5;
      const X = (v) => 20 + (v - lo) / (hi - lo) * 600;
      svg("line", { x1: 20, y1: 45, x2: 620, y2: 45, class: "grid-line", "stroke-width": 2 }, vz);
      svg("line", { x1: X(0), y1: 30, x2: X(0), y2: 60, class: "line", "stroke-dasharray": "3 3" }, vz);
      svg("text", { x: X(0), y: 78, "text-anchor": "middle", "font-size": 10, class: "muted" }, vz, "LD = 0 (tie between c and b)");
      svg("rect", { x: Math.min(X(A), X(B)), y: 38, width: Math.abs(X(A) - X(B)), height: 14, class: "acc", opacity: 0.6 }, vz);
      const mark = (v, lab, cls) => {
        svg("circle", { cx: X(v), cy: 45, r: 7, class: cls }, vz);
        svg("text", { x: X(v), y: 22, "text-anchor": "middle", "font-size": 12 }, vz, lab);
      };
      mark(B, "B", "badfill");
      mark(A, "A", "okfill");
      mark(P, "patched", "accfill");
      const gap = A - B;
      const r = gap !== 0 ? (P - B) / gap : NaN;
      out.textContent = `restoration = (${P.toFixed(1)} − (${B.toFixed(1)})) / (${A.toFixed(1)} − (${B.toFixed(1)})) = ${r.toFixed(2)}` +
        (gap < 1 ? "   (gap < 1 logit: this pair would be excluded)" : "") + (P > 0 ? "   → top choice flips to the correct token" : "");
    }
    ["ldA", "ldB", "ldP"].forEach((i) => $(i).addEventListener("input", draw));
    draw();
  })();

  (function regimeViz() {
    const g = $("regimeViz");
    const x0 = 60, y0 = 250, W = 500, H = 220, med = 0.45;
    const X = (v) => x0 + v * W, Y = (v) => y0 - (v + 3) / 7 * H;
    svg("rect", { x: X(0), y: Y(4), width: X(med) - X(0), height: Y(0) - Y(4), class: "warnf", opacity: 0.5 }, g);
    svg("rect", { x: x0, y: Y(4), width: W, height: H, class: "box", "fill-opacity": 0 }, g);
    svg("line", { x1: x0, y1: Y(0), x2: x0 + W, y2: Y(0), class: "line" }, g);
    svg("line", { x1: X(med), y1: Y(4), x2: X(med), y2: y0, class: "line", "stroke-dasharray": "4 3" }, g);
    const r = rng(7);
    for (let i = 0; i < 140; i++) {
      const pc = r() < 0.4;
      const ad = pc ? r() * 0.4 : 0.2 + r() * 0.78;
      const ps = pc ? 0.3 + Math.abs(gauss(r)) * 1.3 : gauss(r) * 1.2 - 0.3;
      const inQ = ps > 0 && ad < med;
      svg("circle", { cx: X(Math.min(ad, 0.99)), cy: Y(Math.max(-2.9, Math.min(3.9, ps))), r: 3.5, class: inQ ? "badfill" : "accfill", opacity: 0.75 }, g);
    }
    svg("text", { x: X(0.02), y: Y(3.5), "font-size": 12, "font-weight": 700 }, g, "prior-completed");
    svg("text", { x: X(med + 0.02), y: Y(3.5), "font-size": 12, "font-weight": 700 }, g, "evidence-limited");
    svg("text", { x: X(0.02), y: Y(-2.5), "font-size": 12, "font-weight": 700 }, g, "evidence-limited");
    svg("text", { x: X(med) + 4, y: y0 - 6, "font-size": 10, class: "muted" }, g, "dev median");
    svg("text", { x: x0 + W / 2, y: y0 + 22, "text-anchor": "middle", "font-size": 12, class: "muted" }, g, "audio_dep → (how much the audio moved the prediction)");
    svg("text", { x: 18, y: Y(0.5), "font-size": 12, class: "muted", transform: `rotate(-90 18 ${Y(0.5)})`, "text-anchor": "middle" }, g, "prior_support →");
  })();

  // ------------------------------------------------------------------ stage 6
  (function droDemo() {
    const vz = $("droViz");
    function draw() {
      const eta = parseFloat($("droEta").value), gap = parseFloat($("droGap").value);
      $("droEtaVal").textContent = "η = " + eta.toFixed(3);
      clear(vz);
      const T = 300, x0 = 50, y0 = 190, W = 560, H = 160;
      const X = (t) => x0 + t / T * W, Y = (q) => y0 - q * H;
      [0, 0.25, 0.5, 0.75, 1].forEach((q) => {
        svg("line", { x1: x0, y1: Y(q), x2: x0 + W, y2: Y(q), class: "grid-line" }, vz);
        svg("text", { x: x0 - 8, y: Y(q) + 4, "text-anchor": "end", "font-size": 11, class: "muted" }, vz, q.toFixed(2));
      });
      const losses = [0.4, 0.4 + gap];
      let q = [0.5, 0.5];
      const pts = [[], []];
      for (let t = 0; t <= T; t++) {
        pts[0].push([X(t), Y(q[0])]);
        pts[1].push([X(t), Y(q[1])]);
        q = q.map((v, i) => v * Math.exp(eta * losses[i]));
        const s = q[0] + q[1];
        q = q.map((v) => v / s);
      }
      [["okline", "well-served group (loss 0.40)"], ["badline", `worst group (loss ${(0.4 + gap).toFixed(2)})`]].forEach((c, i) => {
        svg("path", { d: pts[i].map((p, j) => (j ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join(""), class: c[0], "stroke-width": 2.5 }, vz);
        svg("text", { x: x0 + 10, y: 16 + i * 16, "font-size": 12 }, vz, c[1]);
      });
      svg("rect", { x: x0, y: 6, width: 4, height: 12, class: "okfill" }, vz);
      svg("rect", { x: x0, y: 22, width: 4, height: 12, class: "badfill" }, vz);
      svg("text", { x: x0 + W / 2, y: y0 + 22, "text-anchor": "middle", "font-size": 11, class: "muted" }, vz, "iteration");
      svg("text", { x: 12, y: 100, "font-size": 11, class: "muted", transform: "rotate(-90 12 100)", "text-anchor": "middle" }, vz, "group weight q");
    }
    ["droEta", "droGap"].forEach((i) => $(i).addEventListener("input", draw));
    draw();
  })();

  (function catchViz() {
    const g = $("catchViz");
    const groups = ["Southern", "Western", "Midland", "LatinX", "Asian"];
    const s1 = [0.58, 0.62, 0.60, 0.41, 0.36], s6 = [0.55, 0.57, 0.56, 0.51, 0.49];
    const x0 = 50, y0 = 190, H = 160, bw = 34, gw = 110;
    [0, 0.25, 0.5, 0.75].forEach((v) => {
      svg("line", { x1: x0, y1: y0 - v * H / 0.75, x2: x0 + groups.length * gw, y2: y0 - v * H / 0.75, class: "grid-line" }, g);
      svg("text", { x: x0 - 8, y: y0 - v * H / 0.75 + 4, "text-anchor": "end", "font-size": 11, class: "muted" }, g, Math.round(v * 100) + "%");
    });
    groups.forEach((gr, i) => {
      const x = x0 + 14 + i * gw;
      [[s1[i], "box2"], [s6[i], "acc"]].forEach((b, j) => {
        const h = b[0] / 0.75 * H;
        svg("rect", { x: x + j * (bw + 4), y: y0 - h, width: bw, height: h, rx: 3, class: b[1] }, g);
        svg("text", { x: x + j * (bw + 4) + bw / 2, y: y0 - h - 5, "text-anchor": "middle", "font-size": 10 }, g, Math.round(b[0] * 100));
      });
      svg("text", { x: x + bw + 2, y: y0 + 16, "text-anchor": "middle", "font-size": 11 }, g, gr);
    });
    svg("rect", { x: 420, y: 6, width: 12, height: 12, class: "box2" }, g);
    svg("text", { x: 438, y: 16, "font-size": 11 }, g, "S1 (conf_min): catch range 26 pts");
    svg("rect", { x: 420, y: 24, width: 12, height: 12, class: "acc" }, g);
    svg("text", { x: 438, y: 34, "font-size": 11 }, g, "S6 (worst-group probe): range 8 pts");
    svg("text", { x: x0, y: 16, "font-size": 11, class: "muted" }, g, "share of each group's errors flagged");
  })();

  // ------------------------------------------------------------------ rigor
  (function bootViz() {
    const g = $("bootViz");
    const cols = ["var(--accent)", "var(--ok)", "var(--bad)", "var(--warn)", "var(--conf)", "var(--muted)"];
    svg("text", { x: 10, y: 20, "font-size": 12, "font-weight": 700 }, g, "Original: 6 speakers");
    for (let i = 0; i < 6; i++) {
      svg("circle", { cx: 40 + i * 52, cy: 50, r: 16, style: `fill:${cols[i]};opacity:.85` }, g);
      svg("text", { x: 40 + i * 52, y: 55, "text-anchor": "middle", "font-size": 12, style: "fill:#fff;font-weight:700" }, g, "S" + (i + 1));
    }
    svg("text", { x: 10, y: 110, "font-size": 12, "font-weight": 700 }, g, "Resample 1 (with replacement)");
    [1, 1, 3, 4, 4, 5].forEach((k, i) => {
      svg("circle", { cx: 40 + i * 52, cy: 140, r: 16, style: `fill:${cols[k]};opacity:.85` }, g);
      svg("text", { x: 40 + i * 52, y: 145, "text-anchor": "middle", "font-size": 12, style: "fill:#fff;font-weight:700" }, g, "S" + (k + 1));
    });
    svg("text", { x: 10, y: 190, "font-size": 11, class: "muted" }, g, "S2 and S5 twice; S1 and S3 absent. Recompute AUROC.");
    svg("text", { x: 10, y: 210, "font-size": 11, class: "muted" }, g, "Repeat 1,000× → 2.5th–97.5th percentile = 95% interval.");
  })();

  (function testsTable() {
    const t = $("testsTable");
    const rows = [
      ["Split overlap", "0", "No speaker in two splits", "pass", ""],
      ["A1", "1", "large-v3 WER near published values", "n/a", "thresholds apply to large-v3 only"],
      ["A2", "1", "Table counts = jiwer totals", "pass", ""],
      ["A3", "1", "Word spans cover every token once", "pass", "280/280"],
      ["A4 / A5", "1", "Review file; group WER table", "written", "human review"],
      ["Normalizer check", "1", "Whisper normalizer WER within 1 point", "fail", "number words (issue 2)"],
      ["B1", "2", "Replay reproduces decoding ≥ 99.9%", "pass", "100%"],
      ["B2", "2", "Replay log-probs match generation", "pass", "max diff 2e-5"],
      ["B3", "2", "Stored rows = word rows", "pass", ""],
      ["B4", "2", "Ablation lowers log-probs", "pass", "−0.45 → −5.3"],
      ["C1", "3", "Speaker-disjoint train/test in every fit", "pass", "asserted"],
      ["C2", "3", "Control task AUROC ≈ 0.5", "fail", "design issue 1; within-type 0.506"],
      ["C3", "3", "Same seed reproduces metrics", "pass", ""],
      ["G1", "3", "Hidden state adds to B-out", "pass", "smoke only"],
      ["D1", "4", "Equal training sizes across groups", "pass", ""],
      ["D2", "4", "T[i,i] agrees with Stage 3", "pass", ""],
      ["D3", "4", "Random groups give N, R ≈ 0", "fail", "tiny fake groups (issue 4)"],
      ["E1", "5", "Full ceiling restoration = 1", "pass", "1e-5"],
      ["E2", "5", "Self-patch restoration = 0", "pass", "2e-5"],
      ["E3", "5", "Placebo and random ≈ 0", "fail", "placebo −0.31 (issue 3); random ok"],
      ["E4", "5", "Hooks removed after every pair", "pass", "exact"],
      ["G2", "5", "Cross-attention beats placebo", "pass", "smoke only"],
      ["F1 / F2", "6", "No external data / no group columns in training", "pass", "asserted"],
      ["F3", "6", "S6 with one group = S4", "pass", "ΔAUROC 1e-4"],
    ];
    rows.forEach((r) => {
      const tr = html("tr", {}, t);
      html("td", {}, tr, r[0]);
      html("td", {}, tr, r[1]);
      html("td", {}, tr, r[2]);
      const td = html("td", {}, tr);
      const cls = { pass: "ok", fail: "bad", "n/a": "", written: "" }[r[3]];
      html("span", { class: "pill " + cls }, td, r[3]);
      if (r[4]) html("span", { class: "illus", style: "margin-left:6px" }, td, r[4]);
    });
  })();

  show(location.hash.slice(1) || "overview");
})();
