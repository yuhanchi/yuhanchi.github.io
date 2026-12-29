/* Interactive figures for the post on Euler integrals (_posts/2026-12-28-euler-integrals.md). */
(function () {
  "use strict";
  const { C, T, rgba, fmt, Plot, controls, slider, button, readout, rng, register } = window.MV;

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

  /* ---------- 1. the length of a Gaussian vector in R^n: a thin shell ---------- */
  function sciL(lnv, digits = 4) { // a positive number given by its logarithm
    const e = Math.floor(lnv / Math.LN10);
    if (e >= -3 && e < 6) return Math.exp(lnv).toPrecision(digits);
    return `${Math.exp(lnv - e * Math.LN10).toFixed(digits - 1)} × 10<sup>${String(e).replace("-", "−")}</sup>`;
  }
  function lnLowerGammaReg(a, x) { // ln P(a, x) = ln[γ(a, x)/Γ(a)], series, fine for x = 1
    let term = 1 / a, sum = term;
    for (let k = 1; k < 200; k++) { term *= x / (a + k); sum += term; if (term < sum * 1e-15) break; }
    return a * Math.log(x) - x - lnGamma(a) + Math.log(sum);
  }
  register("gaussian-shell", (root) => {
    let n = 3;
    const R1 = 8.6;
    const p = Plot(root, { aspect: 0.46, xmin: 0, xmax: R1, ymin: -0.16, ymax: 1.25, pad: { l: 8, r: 8, t: 8, b: 6 } });
    const ctl = controls(root);
    slider(ctl, { label: T("dimension n", "维数 n"), min: 1, max: 100, step: 0.5, value: n, fmt: (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1)) }, (v) => { n = v; update(); });
    const out = readout(root);
    const dens = (r) => (r <= 0 ? (n === 1 ? 2 / Math.sqrt(Math.PI) : 0) : Math.exp(Math.LN2 + (n - 1) * Math.log(r) - r * r - lnGamma(n / 2)));

    p.draw = () => {
      const ctx = p.ctx, N = 600, pts = [[0, 0]];
      for (let i = 0; i <= N; i++) { const r = R1 * i / N; pts.push([r, Math.min(dens(r), 1.25)]); }
      pts.push([R1, 0]);
      p.fillPoly(pts, rgba(C.field, 0.16));
      curve(p, dens, 0, R1, N, C.field, 2.4, null, [0, 1.25]);
      ctx.save(); ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(p.X(0), p.Y(0)); ctx.lineTo(p.X(R1), p.Y(0)); ctx.stroke(); ctx.restore();
      xTicks(p, [0, 1, 2, 3, 4, 5, 6, 7, 8], 0);
      p.path([[1, 0], [1, 1.12]], C.gold, 1.6, [5, 4]);
      p.text(T("unit sphere, r = 1", "单位球面 r = 1"), p.X(1) + 6, p.Y(1.12), { px: true, size: 12, color: C.gold });
      const pk = Math.sqrt(n / 2);
      p.path([[pk, 0], [pk, 0.98]], C.muted, 1.2, [2, 4]);
      p.text("√(n/2)", p.X(pk) + 5, p.Y(0.98), { px: true, size: 12, color: C.muted });
      p.text("r = |G|", p.X(R1) - 4, p.Y(0.9), { px: true, size: 12, color: C.muted, align: "right" });
    };
    function update() {
      const lnS = Math.LN2 + (n / 2) * Math.log(Math.PI) - lnGamma(n / 2);
      const lnB = (n / 2) * Math.log(Math.PI) - lnGamma(n / 2 + 1);
      const lnP = lnLowerGammaReg(n / 2, 1);
      out.set(`<b>Γ(n/2) = <span class="field">${sciL(lnGamma(n / 2))}</span></b> &nbsp;·&nbsp; |S<sup>n−1</sup>| = 2π<sup>n/2</sup>/Γ(n/2) = ${sciL(lnS)}` +
        ` &nbsp;·&nbsp; |B<sup>n</sup>| = ${sciL(lnB)} &nbsp;·&nbsp; P(|G| ≤ 1) = ${sciL(lnP)}` +
        `<br><span class="muted">${T("Density of the length |G| when G has density π^(−n/2) e^(−|x|²) on ℝⁿ, namely 2rⁿ⁻¹e^(−r²)/Γ(n/2). As n grows, the peak moves out like √(n/2) while the width stays about the same (the standard deviation of |G| tends to 1/2), and the mass inside the unit ball vanishes. Non-integer n uses the same formula.",
          "G 在 ℝⁿ 上的密度为 π^(−n/2) e^(−|x|²) 时，长度 |G| 的密度 2rⁿ⁻¹e^(−r²)/Γ(n/2)。n 增大时，峰像 √(n/2) 一样往外移，宽度却几乎不变（|G| 的标准差趋于 1/2），单位球内的质量趋于零。n 取非整数时公式照用。")}</span>`);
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

  register("disk-projection", (root) => {
    let k = 2, ring = 9;
    const bar = controls(root);
    MV.segmented(bar, [1, 2, 3, 6].map(n => [n, "k = " + n]), k, n => { k = n; p.redraw(); });
    slider(bar, {label: T("Ring", "圆环"), min: 1, max: 10, step: 1, value: ring},
      n => { ring = n; p.redraw(); });
    const p = new Plot(root, {xmin: -1.1, xmax: 3.6, ymin: -1.32, ymax: 1.22, equal: true, aspect: .56});
    const out = readout(root);
    const circle = r => Array.from({length: 121}, (_, i) =>
      [r * Math.cos(i * Math.PI / 60), r * Math.sin(i * Math.PI / 60)]);
    p.draw = () => {
      const rand = rng(321), counts = Array(10).fill(0), N = 3000;
      const hi = ring / 10, lo = (ring - 1) / 10;
      p.fillPoly(circle(Math.sqrt(hi)), rgba(C.gold, .28));
      p.fillPoly(circle(Math.sqrt(lo)), C.bg);
      for (let j = 1; j <= 10; j++) p.path(circle(Math.sqrt(j / 10)), C.grid, 1);
      for (let i = 0; i < N; i++) {
        // Normalize a Gaussian direction, keeping the first two coordinates.
        const r2 = -2 * Math.log(1 - rand()), angle = 2 * Math.PI * rand();
        let total = r2;
        for (let j = 0; j < 6; j++) {
          const z = Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
          if (j < k) total += z * z;
        }
        const x = r2 / total, bin = Math.floor(10 * x);
        counts[bin]++;
        p.dot(Math.sqrt(x) * Math.cos(angle), Math.sqrt(x) * Math.sin(angle),
          p.w < 420 ? .85 : 1.25, rgba(bin === ring - 1 ? C.pos : C.field, .56));
      }
      for (const x of [lo, hi]) p.path(circle(Math.sqrt(x)), C.gold, 1.5);
      const tail = x => Math.pow(1 - x, k / 2);
      const y = prob => 6 * prob - 1;
      for (let j = 0; j < 10; j++) {
        const l = 1.35 + .21 * j, r = l + .18, top = y(counts[j] / N);
        p.fillPoly([[l,-1],[l,top],[r,top],[r,-1]], rgba(j === ring - 1 ? C.pos : C.field, .78));
        const exact = y(tail(j / 10) - tail((j + 1) / 10));
        p.path([[l,exact],[r,exact]], C.gold, 2.5);
      }
      p.path([[1.31,-.4],[3.47,-.4]], C.ink, 1, [3,3]);
      const label = {align: "center", size: p.w < 430 ? 12 : 15};
      p.text(T("Equal areas", "等面积圆环"), 0, -1.2, label);
      p.text(T("Center → rim", "圆心 → 边缘"), 2.4, -1.2, label);
      p.text(T("Mass per ring", "每环概率"), 2.4, 1.1, label);
      const pct = x => fmt(x * 100, 1) + "%";
      out.set("r² ∈ [" + fmt(lo,1) + ", " + fmt(hi,1) + "] · " +
        T("sample ", "样本 ") + pct(counts[ring-1] / N) + " · " +
        T("exact ", "理论 ") + pct(tail(lo) - tail(hi)));
    };
    p.redraw();
  });
})();
