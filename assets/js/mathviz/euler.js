/* Interactive figures for "The Essence of Euler Integrals: the Gamma and Beta Functions". */
(function () {
  "use strict";
  const { C, T, rgba, fmt, Plot, controls, slider, segmented, button, readout, rng, register } = window.MV;

  /* ---------- numerics ---------- */
  const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  function lnGamma(x) { // x > 0 (Lanczos, g = 7)
    if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lnGamma(1 - x);
    x -= 1;
    let a = LG[0];
    const t = x + 7.5;
    for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  const gamma = (x) => Math.exp(lnGamma(x));
  function trigamma(x) { // ψ'(x), x > 0
    let s = 0;
    while (x < 6) { s += 1 / (x * x); x += 1; }
    const x2 = 1 / (x * x);
    return s + 1 / x + x2 / 2 + (x2 / x) * (1 / 6 - x2 * (1 / 30 - x2 * (1 / 42 - x2 / 30)));
  }
  const isInt = (s) => Math.abs(s - Math.round(s)) < 1e-9;
  function sci(lnv, digits = 4) {
    const e = Math.floor(lnv / Math.LN10), m = Math.exp(lnv - e * Math.LN10);
    if (e < 6) return Math.exp(lnv).toPrecision(digits + 1).replace(/\.?0+$/, "");
    return `${m.toFixed(digits)} × 10<sup>${e}</sup>`;
  }

  function xTicks(p, ticks, y, labelFn, o = {}) {
    const ctx = p.ctx;
    ctx.save(); ctx.strokeStyle = C.axis; ctx.lineWidth = 1;
    for (const t of ticks) {
      ctx.beginPath(); ctx.moveTo(p.X(t), p.Y(y)); ctx.lineTo(p.X(t), p.Y(y) + 4); ctx.stroke();
      p.text(labelFn ? labelFn(t) : String(t).replace("-", "−"), p.X(t), p.Y(y) + 6, { px: true, size: o.size || 12, align: "center", base: "top", color: C.muted });
    }
    ctx.restore();
  }
  function curve(p, f, x0, x1, n, color, width, dash, clip) {
    const pts = [];
    let seg = [];
    for (let i = 0; i <= n; i++) {
      const x = x0 + (x1 - x0) * i / n, y = f(x);
      if (!isFinite(y) || (clip && (y > clip[1] || y < clip[0]))) {
        if (isFinite(y) && clip) seg.push([x, Math.max(clip[0], Math.min(clip[1], y))]);
        if (seg.length > 1) pts.push(seg);
        seg = [];
        continue;
      }
      seg.push([x, y]);
    }
    if (seg.length > 1) pts.push(seg);
    for (const s of pts) p.path(s, color, width, dash);
    return pts;
  }

  /* ---------- 1. Γ(s) as an integral over scales ---------- */
  register("gamma-integrand", (root) => {
    let s = 2.5, mode = "log";
    const p = Plot(root, { aspect: 0.5, xmin: -7, xmax: 4.2, ymin: -0.16, ymax: 1.08, pad: { l: 10, r: 10, t: 8, b: 8 } });
    const ctl = controls(root);
    slider(ctl, { label: "s", min: 0.2, max: 12, step: 0.05, value: s, fmt: (v) => v.toFixed(2) }, (v) => { s = v; update(); });
    segmented(ctl, [["log", T("axis: ln t  (measure dt/t)", "横轴 ln t（测度 dt/t）")], ["lin", T("axis: t  (measure dt)", "横轴 t（测度 dt）")]], mode, (k) => { mode = k; update(); });
    const out = readout(root);

    p.draw = () => {
      const ctx = p.ctx;
      let f, x0, x1, peak, peakLabel, ticks, tickLab, top;
      if (mode === "log") {
        // integrand of ∫ e^{su − e^u} du, u = ln t
        x0 = -7; x1 = 4.2;
        f = (u) => Math.exp(s * u - Math.exp(u));
        peak = Math.log(s); top = Math.exp(s * Math.log(s) - s);
        peakLabel = "t = s";
        ticks = [0.01, 0.1, 1, 10, 50].map(Math.log);
        tickLab = (u) => { const t = Math.exp(u); return "t=" + (t < 1 ? t.toPrecision(1) : Math.round(t)); };
      } else {
        x0 = 0; x1 = Math.max(8, s + 4 * Math.sqrt(s) + 2);
        f = (t) => (t <= 0 ? (s < 1 ? Infinity : s === 1 ? 1 : 0) : Math.exp((s - 1) * Math.log(t) - t));
        peak = s > 1 ? s - 1 : null; peakLabel = "t = s − 1";
        top = s > 1.05 ? Math.exp((s - 1) * Math.log(s - 1) - (s - 1)) : f(x1 * 0.03);
        const step = x1 > 20 ? 5 : x1 > 10 ? 2 : 1;
        ticks = []; for (let t = 0; t <= x1; t += step) ticks.push(t);
        tickLab = (t) => (t === 0 ? "0" : String(t));
      }
      p.setRange({ xmin: x0, xmax: x1, ymin: -0.16 * top, ymax: 1.1 * top });
      // area
      const n = 500, pts = [[x0, 0]];
      for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; pts.push([x, Math.min(f(x), 1.1 * top)]); }
      pts.push([x1, 0]);
      p.fillPoly(pts, rgba(C.field, 0.16));
      curve(p, f, x0, x1, n, C.field, 2.4, null, [0, 1.1 * top]);
      ctx.save(); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(p.X(x0), p.Y(0)); ctx.lineTo(p.X(x1), p.Y(0)); ctx.stroke(); ctx.restore();
      xTicks(p, ticks, 0, tickLab);
      if (peak !== null && peak > x0 && peak < x1) {
        p.path([[peak, 0], [peak, top]], C.gold, 1.6, [5, 4]);
        p.text(peakLabel, p.X(peak) + 7, p.Y(0.55 * top), { px: true, size: 13, color: C.gold });
      }
    };
    function update() {
      const G = gamma(s);
      let html = `<b>Γ(${s.toFixed(2)}) = <span class="field">${G < 1e6 ? G.toPrecision(6) : sci(lnGamma(s))}</span></b>`;
      if (isInt(s)) html += ` &nbsp;=&nbsp; (${Math.round(s) - 1})!`;
      html += `<br><span class="muted">${mode === "log"
        ? T("Shaded area = Γ(s). With the scale-invariant measure dt/t = d(ln t), the integrand tˢe⁻ᵗ peaks exactly at t = s: Γ(s) mostly looks at scales near s. As u = ln t → −∞ the integrand decays like eˢᵘ, which is why s > 0 is needed.",
          "阴影面积 = Γ(s)。用尺度不变的测度 dt/t = d(ln t)，被积函数 tˢe⁻ᵗ 的峰恰好在 t = s：Γ(s) 主要看的是 s 附近的尺度。当 u = ln t → −∞ 时被积函数像 eˢᵘ 一样衰减，这就是需要 s > 0 的原因。")
        : T("Same area, ordinary measure dt. Now the peak of tˢ⁻¹e⁻ᵗ sits at t = s − 1, and for s < 1 the integrand blows up at 0 (the area stays finite). The “−1” is the 1/t of dt/t hiding inside dt.",
          "同一块面积，换成普通测度 dt。此时 tˢ⁻¹e⁻ᵗ 的峰在 t = s − 1；s < 1 时被积函数在 0 附近趋于无穷（面积仍有限）。那个“−1”就是 dt/t 里的 1/t 藏进了 dt。")}</span>`;
      out.set(html);
      p.redraw();
    }
    update();
  });

  /* ---------- 2. impostors: f(x) = Γ(x)·e^{a sin 2πx} ---------- */
  register("gamma-impostor", (root) => {
    let a = 0.006;
    const top = Plot(root, { aspect: 0.36, xmin: 0.3, xmax: 4.8, ymin: -0.9, ymax: 7.2, pad: { l: 8, r: 8, t: 6, b: 4 } });
    const bot = Plot(root, { aspect: 0.36, xmin: 0.3, xmax: 16.3, ymin: -3.4, ymax: 5.2, pad: { l: 8, r: 8, t: 10, b: 4 } });
    const ctl = controls(root);
    slider(ctl, { label: "a", min: 0, max: 0.06, step: 0.001, value: a, fmt: (v) => v.toFixed(3) }, (v) => { a = v; update(); });
    const out = readout(root);
    const f = (x) => gamma(x) * Math.exp(a * Math.sin(2 * Math.PI * x));
    const curv = (x) => trigamma(x) - 4 * Math.PI * Math.PI * a * Math.sin(2 * Math.PI * x);

    top.draw = () => {
      const ctx = top.ctx;
      ctx.save(); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(top.X(0.3), top.Y(0)); ctx.lineTo(top.X(4.8), top.Y(0)); ctx.stroke(); ctx.restore();
      xTicks(top, [1, 2, 3, 4], 0);
      curve(top, gamma, 0.3, 4.8, 400, C.field, 2.4, null, [-1, 7.2]);
      if (a > 0) curve(top, f, 0.3, 4.8, 400, C.pos, 2, null, [-1, 7.2]);
      [[1, 1], [2, 1], [3, 2], [4, 6]].forEach(([x, y]) => top.dot(x, y, 4.5, C.ink));
      top.text("Γ(x)", top.X(0.4), top.Y(5.4), { px: true, size: 14, color: C.field });
      if (a > 0) top.text("f(x) = Γ(x)·exp(a sin 2πx)", top.X(0.4), top.Y(6.4), { px: true, size: 14, color: C.pos });
      top.text(T("dots: (n, (n−1)!)", "点：(n, (n−1)!)"), top.X(4.75), top.Y(0.5), { px: true, size: 12, color: C.muted, align: "right" });
    };
    bot.draw = () => {
      const ctx = bot.ctx, x0 = 0.5, x1 = 16.3, n = 1600;
      const amp = 4 * Math.PI * Math.PI * a, lo = -Math.max(0.25, 1.15 * amp), hi = Math.max(0.9, 1.7 * amp);
      bot.setRange({ ymin: lo, ymax: hi });
      // shade where (ln f)'' < 0
      for (let i = 0; i < n; i++) {
        const x = x0 + (x1 - x0) * (i + 0.5) / n, c = curv(x);
        if (c < 0) {
          ctx.fillStyle = rgba(C.neg, 0.22);
          ctx.fillRect(bot.X(x0 + (x1 - x0) * i / n), bot.Y(0), bot.X(x0 + (x1 - x0) * (i + 1) / n) - bot.X(x0 + (x1 - x0) * i / n) + 0.5, bot.Y(Math.max(c, lo)) - bot.Y(0));
        }
      }
      ctx.save(); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(bot.X(0.3), bot.Y(0)); ctx.lineTo(bot.X(16.3), bot.Y(0)); ctx.stroke(); ctx.restore();
      xTicks(bot, [1, 2, 4, 6, 8, 10, 12, 14, 16], 0);
      curve(bot, trigamma, x0, x1, 600, C.field, 1.6, [5, 4], [lo, hi]);
      if (a > 0) curve(bot, curv, x0, x1, n, C.pos, 1.8, null, [lo, hi]);
      bot.text("(ln f)''", bot.X(15.9), bot.Y(0.7 * hi), { px: true, size: 14, color: C.pos, align: "right" });
      bot.text("(ln Γ)'' = ψ'  (- - -)", bot.X(15.9), bot.Y(0.9 * hi), { px: true, size: 14, color: C.field, align: "right" });
    };
    function update() {
      let first = null;
      if (a > 0) for (let x = 0.5; x < 200; x += 0.002) if (curv(x) < 0) { first = x; break; }
      const html = a === 0
        ? T("a = 0 gives Γ itself: (ln Γ)'' = ψ'(x) > 0 everywhere, so Γ is log-convex.", "a = 0 就是 Γ 本身：处处 (ln Γ)'' = ψ'(x) > 0，Γ 是对数凸的。")
        : T(`For every a, f(1) = 1 and f(x + 1) = x f(x), so f passes through every factorial. But (ln f)'' first turns negative at x ≈ ${first.toFixed(2)}; however small a is, the wiggle 4π²a·sin 2πx eventually beats ψ'(x) ≈ 1/x.`,
          `对每个 a，都有 f(1) = 1、f(x + 1) = x f(x)，f 经过所有的阶乘。但 (ln f)'' 在 x ≈ ${first.toFixed(2)} 处第一次变负；a 再小，抖动项 4π²a·sin 2πx 迟早会压过 ψ'(x) ≈ 1/x。`);
      out.set(`<span class="muted">${html}</span>`);
      top.redraw(); bot.redraw();
    }
    update();
  });

  /* ---------- 3. total and share: Gamma(p) + Gamma(q) ---------- */
  register("gamma-beta", (root) => {
    let pp = 2, qq = 3, seed = 7;
    const Npts = 1500;
    const p = Plot(root, { aspect: 0.56, xmin: 0, xmax: 100, ymin: 0, ymax: 56 });
    const ctl = controls(root);
    slider(ctl, { label: "p", min: 0.3, max: 6, step: 0.1, value: pp, fmt: (v) => v.toFixed(1) }, (v) => { pp = v; resample(false); });
    slider(ctl, { label: "q", min: 0.3, max: 6, step: 0.1, value: qq, fmt: (v) => v.toFixed(1) }, (v) => { qq = v; resample(false); });
    button(ctl, T("resample", "重新抽样"), () => { seed += 1; resample(true); });
    const out = readout(root);
    let S = [];

    function sampler(rand) {
      let spare = null;
      const normal = () => {
        if (spare !== null) { const z = spare; spare = null; return z; }
        let u = 0; while (u === 0) u = rand();
        const v = rand(), r = Math.sqrt(-2 * Math.log(u));
        spare = r * Math.sin(2 * Math.PI * v);
        return r * Math.cos(2 * Math.PI * v);
      };
      const g = (k) => { // Marsaglia–Tsang
        if (k < 1) { let u = 0; while (u === 0) u = rand(); return g(k + 1) * Math.pow(u, 1 / k); }
        const d = k - 1 / 3, c = 1 / Math.sqrt(9 * d);
        for (;;) {
          let x, v;
          do { x = normal(); v = 1 + c * x; } while (v <= 0);
          v = v * v * v;
          const u = rand();
          if (u < 1 - 0.0331 * x * x * x * x) return d * v;
          if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
        }
      };
      return g;
    }
    function resample() {
      const g = sampler(rng(seed * 7919 + 13));
      S = [];
      for (let i = 0; i < Npts; i++) { const u = g(pp), v = g(qq); S.push([u, v, u + v, u / (u + v)]); }
      update();
    }
    const mix = (x, alpha = 1) => { // color of a share x ∈ (0,1): blue → rust
      const a = [0x3d, 0x6b, 0x99], b = [0xb0, 0x53, 0x2c];
      return `rgba(${a.map((c, i) => Math.round(c + (b[i] - c) * x)).join(",")},${alpha})`;
    };
    p.draw = () => {
      const ctx = p.ctx, k = pp + qq, M = k + 3.2 * Math.sqrt(k) + 1;
      // left panel: the quadrant (u, v); world box [6, 52] × [6, 52]
      const L0 = 6, L1 = 52, sc = (L1 - L0) / M;
      const U = (u) => L0 + u * sc, V = (v) => L0 + v * sc;
      p.path([[L0, L1], [L0, L0], [L1, L0]], C.axis, 1);
      for (let r = 1; r <= 4; r++) { const R = M * r / 4; p.path([[U(R), V(0)], [U(0), V(R)]], rgba(C.gold, 0.55), 1, [4, 4]); }
      for (const x of [0.2, 0.4, 0.6, 0.8]) { const R = M; p.path([[U(0), V(0)], [U(R * x), V(R * (1 - x))]], rgba(C.field, 0.3), 1); }
      for (const [u, v, , x] of S) {
        if (u > M || v > M) continue;
        ctx.fillStyle = mix(x); ctx.globalAlpha = 0.6;
        ctx.beginPath(); ctx.arc(p.X(U(u)), p.Y(V(v)), 1.7, 0, 2 * Math.PI); ctx.fill();
      }
      ctx.globalAlpha = 1;
      p.text("u ~ Gamma(p)", p.X(L1), p.Y(L0) + 14, { px: true, size: 12, align: "right", color: C.muted });
      p.text("v ~ Gamma(q)", p.X(L0) + 6, p.Y(L1) + 4, { px: true, size: 12, color: C.muted, base: "top" });
      p.text("u + v = R", p.X(U(M * 0.5)) + 4, p.Y(V(M * 0.5)) - 4, { px: true, size: 12, color: C.gold, base: "bottom" });

      // right panels: histograms
      function hist(vals, lo, hi, bins, box, dens, colorFn, label) {
        const [x0, y0, x1, y1] = box, cnt = new Array(bins).fill(0), w = (hi - lo) / bins;
        for (const v of vals) { const b = Math.floor((v - lo) / w); if (b >= 0 && b < bins) cnt[b]++; }
        const d = cnt.map((c) => c / (vals.length * w));
        let ymax = Math.max(...d) * 1.25;
        for (let i = 0; i <= 80; i++) { const t = lo + (hi - lo) * (i + 0.5) / 81; const yv = dens(t); if (isFinite(yv)) ymax = Math.max(ymax, Math.min(yv, Math.max(...d) * 1.6)); }
        const X = (t) => x0 + (t - lo) / (hi - lo) * (x1 - x0), Y = (yv) => y0 + Math.min(yv, ymax) / ymax * (y1 - y0);
        for (let b = 0; b < bins; b++) p.fillPoly([[X(lo + b * w), Y(0)], [X(lo + (b + 1) * w) - 0.15, Y(0)], [X(lo + (b + 1) * w) - 0.15, Y(d[b])], [X(lo + b * w), Y(d[b])]], colorFn(lo + (b + 0.5) * w));
        const pts = [];
        for (let i = 1; i < 200; i++) { const t = lo + (hi - lo) * i / 200, yv = dens(t); if (isFinite(yv)) pts.push([X(t), Y(yv)]); }
        p.path(pts, C.gold, 2);
        p.path([[x0, y0], [x1, y0]], C.axis, 1);
        p.text(label, p.X(x1), p.Y(y1) + 2, { px: true, size: 12, align: "right", color: C.ink, base: "top" });
      }
      const B = Math.exp(lnGamma(pp) + lnGamma(qq) - lnGamma(pp + qq));
      hist(S.map((s) => s[2]), 0, M, 32, [60, 33, 97, 53],
        (r) => Math.exp((k - 1) * Math.log(r) - r - lnGamma(k)), () => rgba(C.field, 0.35), `R = u + v  ·  Gamma(p+q)`);
      hist(S.map((s) => s[3]), 0, 1, 25, [60, 5, 97, 25],
        (x) => Math.exp((pp - 1) * Math.log(x) + (qq - 1) * Math.log(1 - x)) / B, (x) => mix(x, 0.5), `X = u/(u+v)  ·  Beta(p, q)`);
    };
    function update() {
      const n = S.length, mR = S.reduce((s, x) => s + x[2], 0) / n, mX = S.reduce((s, x) => s + x[3], 0) / n;
      let cov = 0, vR = 0, vX = 0;
      for (const s of S) { cov += (s[2] - mR) * (s[3] - mX); vR += (s[2] - mR) ** 2; vX += (s[3] - mX) ** 2; }
      const corr = cov / Math.sqrt(vR * vX);
      const B = Math.exp(lnGamma(pp) + lnGamma(qq) - lnGamma(pp + qq));
      out.set(`<b>corr(R, X) = ${fmt(corr, 3)}</b> &nbsp;·&nbsp; ${T("mean of X", "X 的均值")} = ${fmt(mX, 3)} &nbsp;(p/(p+q) = ${fmt(pp / (pp + qq), 3)}) &nbsp;·&nbsp; B(p, q) = Γ(p)Γ(q)/Γ(p+q) = ${B.toPrecision(4)}` +
        `<br><span class="muted">${T("Each dot is a pair of independent Gamma variables, colored by its share X (blue → rust). At every distance from the corner the colors are mixed in the same proportions: the total R and the share X are independent. The gold curves are the Gamma(p+q) and Beta(p, q) densities.",
          "每个点是一对独立的 Gamma 变量，颜色表示比例 X（蓝 → 橙）。离原点多远，颜色的配比都一样：总量 R 和比例 X 相互独立。金色曲线是 Gamma(p+q) 和 Beta(p, q) 的密度。")}</span>`);
      p.redraw();
    }
    resample();
  });

  /* ---------- 4. Stirling: one Gaussian peak ---------- */
  register("stirling", (root) => {
    let n = 5;
    const p = Plot(root, { aspect: 0.46, xmin: -4.2, xmax: 4.2, ymin: -0.16, ymax: 1.12, pad: { l: 8, r: 8, t: 8, b: 6 } });
    const ctl = controls(root);
    slider(ctl, { label: "n", min: 1, max: 100, step: 1, value: n, fmt: (v) => String(v) }, (v) => { n = v; update(); });
    const out = readout(root);
    const phi = (z) => { const t = n + z * Math.sqrt(n); return t <= 0 ? 0 : Math.exp(n * Math.log(t / n) - (t - n)); };
    p.draw = () => {
      const ctx = p.ctx, pts = [[-4.2, 0]];
      for (let i = 0; i <= 400; i++) { const z = -4.2 + 8.4 * i / 400; pts.push([z, phi(z)]); }
      pts.push([4.2, 0]);
      p.fillPoly(pts, rgba(C.field, 0.16));
      ctx.save(); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(p.X(-4.2), p.Y(0)); ctx.lineTo(p.X(4.2), p.Y(0)); ctx.stroke(); ctx.restore();
      xTicks(p, [-3, -2, -1, 0, 1, 2, 3], 0);
      curve(p, phi, -4.2, 4.2, 400, C.field, 2.4);
      curve(p, (z) => Math.exp(-z * z / 2), -4.2, 4.2, 300, C.gold, 2, [6, 4]);
      p.text("tⁿe⁻ᵗ / (nⁿe⁻ⁿ)", p.X(-4.0), p.Y(1.02), { px: true, size: 14, color: C.field });
      p.text("exp(−z²/2)", p.X(4.0), p.Y(1.02), { px: true, size: 14, color: C.gold, align: "right" });
      p.text("z = (t − n)/√n", p.X(4.0), p.Y(0.9), { px: true, size: 12, color: C.muted, align: "right" });
    };
    function update() {
      const lnF = lnGamma(n + 1), lnS = 0.5 * Math.log(2 * Math.PI * n) + n * Math.log(n / Math.E);
      const ratio = Math.exp(lnF - lnS);
      out.set(`<b>${n}! = ${sci(lnF)}</b> &nbsp;·&nbsp; <span class="gold">√(2πn)(n/e)ⁿ = ${sci(lnS)}</span> &nbsp;·&nbsp; ${T("ratio", "比值")} = ${ratio.toFixed(6)} &nbsp;<span class="muted">(1 + 1/(12n) = ${(1 + 1 / (12 * n)).toFixed(6)})</span>` +
        `<br><span class="muted">${T("After rescaling the height by nⁿe⁻ⁿ and the width by √n, the integrand of n! = ∫ tⁿe⁻ᵗ dt approaches the standard Gaussian bump, whose area is √(2π).",
          "把高度除以 nⁿe⁻ⁿ、宽度按 √n 缩放后，n! = ∫ tⁿe⁻ᵗ dt 的被积函数越来越接近标准 Gauss 峰，而后者的面积是 √(2π)。")}</span>`);
      p.redraw();
    }
    update();
  });

  window.MV.init();
})();
