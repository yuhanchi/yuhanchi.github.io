/* Interactive figures for "The Essence of Second-Kind Integrals and Stokes' Theorem". */
(function () {
  "use strict";
  const { C, T, rgba, fmt, Plot, drag, controls, slider, segmented, button, checkbox, readout, GL, register } = window.MV;
  const TAU = 2 * Math.PI;

  /* faint arrows of a planar field on a grid */
  function fieldArrows(p, F, step, color, maxLen) {
    const v = p.visible();
    let big = 1e-9;
    const pts = [];
    for (let x = Math.ceil(v.xmin / step) * step; x <= v.xmax; x += step)
      for (let y = Math.ceil(v.ymin / step) * step; y <= v.ymax; y += step) {
        const f = F(x, y), m = Math.hypot(f[0], f[1]);
        if (!isFinite(m)) continue;
        pts.push([x, y, f, m]); big = Math.max(big, m);
      }
    for (const [x, y, f, m] of pts) {
      const s = (maxLen * step) * Math.min(1, m / big) / (m || 1);
      const L = Math.min(m * s, maxLen * step);
      if (L < 0.02 * step) continue;
      const ux = f[0] / m, uy = f[1] / m;
      p.arrow(x - ux * L / 2, y - uy * L / 2, x + ux * L / 2, y + uy * L / 2, color, 1.2, 5);
    }
  }

  /* marching squares: contour segments of g at the given levels */
  function contours(p, g, levels, nx, color) {
    const v = p.visible();
    const ny = Math.round(nx * (v.ymax - v.ymin) / (v.xmax - v.xmin));
    const hx = (v.xmax - v.xmin) / nx, hy = (v.ymax - v.ymin) / ny;
    const val = [];
    for (let j = 0; j <= ny; j++) { val.push([]); for (let i = 0; i <= nx; i++) val[j].push(g(v.xmin + i * hx, v.ymin + j * hy)); }
    const ctx = p.ctx;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1;
    ctx.beginPath();
    for (const c of levels) {
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const x0 = v.xmin + i * hx, y0 = v.ymin + j * hy;
        const q = [[x0, y0, val[j][i]], [x0 + hx, y0, val[j][i + 1]], [x0 + hx, y0 + hy, val[j + 1][i + 1]], [x0, y0 + hy, val[j + 1][i]]];
        const cross = [];
        for (let k = 0; k < 4; k++) {
          const a = q[k], b = q[(k + 1) % 4];
          if ((a[2] - c) * (b[2] - c) < 0) {
            const t = (c - a[2]) / (b[2] - a[2]);
            cross.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
          }
        }
        for (let k = 0; k + 1 < cross.length; k += 2) {
          ctx.moveTo(p.X(cross[k][0]), p.Y(cross[k][1]));
          ctx.lineTo(p.X(cross[k + 1][0]), p.Y(cross[k + 1][1]));
        }
      }
    }
    ctx.stroke(); ctx.restore();
  }

  function bezier(P, t) {
    const s = 1 - t;
    return [
      s * s * s * P[0].x + 3 * s * s * t * P[1].x + 3 * s * t * t * P[2].x + t * t * t * P[3].x,
      s * s * s * P[0].y + 3 * s * s * t * P[1].y + 3 * s * t * t * P[2].y + t * t * t * P[3].y,
    ];
  }

  /* ---------- 1. work along a path; gradient vs rotational field ---------- */
  register("line-integral", (root) => {
    const fields = {
      grad: {
        f: (x, y) => 0.6 * Math.sin(1.3 * x) + 0.4 * x * y,
        F: (x, y) => [0.78 * Math.cos(1.3 * x) + 0.4 * y, 0.4 * x],
      },
      rot: { F: (x, y) => [-0.55 * y, 0.55 * x] },
    };
    let mode = "grad", reversed = false;
    const H = [{ x: -2.0, y: -1.1 }, { x: -1.0, y: 1.3 }, { x: 0.9, y: -1.4 }, { x: 2.0, y: 0.9 }];
    const p = Plot(root, { aspect: 0.66, xmin: -2.6, xmax: 2.6, ymin: -1.75, ymax: 1.75, equal: true });
    const ctl = controls(root);
    segmented(ctl, [["grad", T("gradient field F = ∇f", "梯度场 F = ∇f")], ["rot", T("rotating field F = ½(−y, x)", "旋转场 F = ½(−y, x)")]], mode,
      (k) => { mode = k; update(); });
    button(ctl, T("reverse direction", "反向"), () => { reversed = !reversed; update(); });
    const out = readout(root);

    function samples() {
      const n = 360, pts = [];
      for (let i = 0; i <= n; i++) pts.push(bezier(H, i / n));
      if (reversed) pts.reverse();
      return pts;
    }
    function work(F, pts) {
      let W = 0;
      for (let i = 0; i + 1 < pts.length; i++) {
        const a = pts[i], b = pts[i + 1], m = F((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
        W += m[0] * (b[0] - a[0]) + m[1] * (b[1] - a[1]);
      }
      return W;
    }
    p.draw = () => {
      const fld = fields[mode];
      if (fld.f) {
        const lv = []; for (let c = -3; c <= 3.001; c += 0.2) lv.push(+c.toFixed(2) + 1e-7);
        contours(p, fld.f, lv, 110, rgba(C.field, 0.28));
      }
      fieldArrows(p, fld.F, 0.42, rgba(C.field, 0.55), 0.8);
      p.path([[H[0].x, H[0].y], [H[1].x, H[1].y]], C.axis, 1, [3, 4]);
      p.path([[H[3].x, H[3].y], [H[2].x, H[2].y]], C.axis, 1, [3, 4]);
      const pts = samples();
      for (let i = 0; i + 1 < pts.length; i++) {
        const a = pts[i], b = pts[i + 1], m = fld.F((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
        const c = m[0] * (b[0] - a[0]) + m[1] * (b[1] - a[1]);
        p.path([a, b], c >= 0 ? C.pos : C.neg, 3.6);
      }
      for (const t of [0.3, 0.62, 0.97]) {
        const i = Math.floor(t * (pts.length - 2)), a = pts[i], b = pts[i + 1];
        const ax = p.X(a[0]), ay = p.Y(a[1]), bx = p.X(b[0]), by = p.Y(b[1]);
        const L = Math.hypot(bx - ax, by - ay) || 1;
        p.arrowPx(bx - (bx - ax) / L * 4, by - (by - ay) / L * 4, bx + (bx - ax) / L * 12, by + (by - ay) / L * 12, C.ink, 2.4, 14);
      }
      H.forEach((h, i) => p.dot(h.x, h.y, i === 0 || i === 3 ? 6 : 5, i === 0 || i === 3 ? C.ink : "#fff", C.ink));
      const s = reversed ? H[3] : H[0], e = reversed ? H[0] : H[3];
      p.text(T("start", "起点"), s.x, s.y - 0.22, { size: 13, align: "center", color: C.muted });
      p.text(T("end", "终点"), e.x, e.y - 0.22, { size: 13, align: "center", color: C.muted });
    };
    function update() {
      const fld = fields[mode], W = work(fld.F, samples());
      let html = `<b>∫<sub>C</sub> F·dr = <span class="${W >= 0 ? "pos" : "neg"}">${fmt(W)}</span></b>`;
      if (fld.f) {
        const s = reversed ? H[3] : H[0], e = reversed ? H[0] : H[3];
        html += ` &nbsp;·&nbsp; f(${T("end", "终点")}) − f(${T("start", "起点")}) = ${fmt(fld.f(e.x, e.y) - fld.f(s.x, s.y))}` +
          `<br><span class="muted">${T("Only the endpoints matter: the path crosses the contour lines of f, and each crossing counts with a sign.",
            "只与端点有关：路径穿过 f 的等值线，每穿过一条按方向计正负。")}</span>`;
      } else {
        html += `<br><span class="muted">${T("Move the middle points: the endpoints stay put, but the integral changes. There is no f with F = ∇f here.",
          "拖动中间两个点：端点不变，积分却变了。这里不存在 f 使 F = ∇f。")}</span>`;
      }
      out.set(html);
      p.redraw();
    }
    drag(p, H, update);
    update();
  });

  /* ---------- 2. the wedge: signed area of a parallelogram ---------- */
  register("wedge", (root) => {
    const U = { x: 1.6, y: 0.35 }, V = { x: 0.55, y: 1.25 };
    const p = Plot(root, { aspect: 0.6, xmin: -2.4, xmax: 2.4, ymin: -1.45, ymax: 1.6, equal: true });
    const out = readout(root);
    p.draw = () => {
      p.grid(0.5);
      const det = U.x * V.y - U.y * V.x;
      const col = Math.abs(det) < 0.02 ? C.axis : det > 0 ? C.pos : C.neg;
      p.fillPoly([[0, 0], [U.x, U.y], [U.x + V.x, U.y + V.y], [V.x, V.y]], rgba(col, 0.18));
      p.path([[U.x, U.y], [U.x + V.x, U.y + V.y], [V.x, V.y]], rgba(col, 0.6), 1.2, [4, 4]);
      // turning arrow from u to v
      const a0 = Math.atan2(U.y, U.x);
      let da = Math.atan2(V.y, V.x) - a0;
      while (da > Math.PI) da -= TAU;
      while (da < -Math.PI) da += TAU;
      const r = 0.42, ctx = p.ctx;
      if (Math.abs(da) > 0.08) {
        ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.arc(p.X(0), p.Y(0), r * p.sx, -a0, -(a0 + da * 0.85), da > 0); ctx.stroke(); ctx.restore();
        const e1 = a0 + da * 0.8, e2 = a0 + da * 0.93;
        p.arrow(r * Math.cos(e1), r * Math.sin(e1), r * Math.cos(e2), r * Math.sin(e2), col, 1.8, 8);
      }
      p.arrow(0, 0, U.x, U.y, C.ink, 2.4, 11);
      p.arrow(0, 0, V.x, V.y, C.field, 2.4, 11);
      p.text("u", U.x + 0.1, U.y + 0.05, { size: 17, style: "italic", color: C.ink });
      p.text("v", V.x + 0.1, V.y + 0.08, { size: 17, style: "italic", color: C.field });
      p.dot(U.x, U.y, 5, "#fff", C.ink); p.dot(V.x, V.y, 5, "#fff", C.field);
    };
    function update() {
      const det = U.x * V.y - U.y * V.x;
      const cls = Math.abs(det) < 0.02 ? "muted" : det > 0 ? "pos" : "neg";
      const note = Math.abs(det) < 0.02
        ? T("u and v are parallel: the parallelogram is flat, so the value is 0.", "u 与 v 共线：平行四边形压扁了，值为 0。")
        : det > 0 ? T("v is counterclockwise from u: positive.", "从 u 逆时针转到 v：为正。")
          : T("v is clockwise from u: negative.", "从 u 顺时针转到 v：为负。");
      out.set(`<b>dx∧dy(u, v) = u₁v₂ − u₂v₁ = (${fmt(U.x, 2)})(${fmt(V.y, 2)}) − (${fmt(U.y, 2)})(${fmt(V.x, 2)}) = <span class="${cls}">${fmt(det)}</span></b>` +
        ` &nbsp;·&nbsp; dx∧dy(v, u) = ${fmt(-det)}<br><span class="muted">${note}</span>`);
      p.redraw();
    }
    drag(p, [U, V], update);
    update();
  });

  /* ---------- 3. cut into cells: interior edges cancel ---------- */
  register("stokes-cells", (root) => {
    // the square is offset so that the origin never lies on a grid line
    const X0 = -1.37, Y0 = -1.43, L = 3;
    const fields = {
      smooth: {
        F: (x, y) => [0.7 * Math.sin(1.4 * y) + 0.2 * x, 0.6 * Math.sin(1.2 * x) + 0.3 * x],
        curl: (x, y) => 0.72 * Math.cos(1.2 * x) + 0.3 - 0.98 * Math.cos(1.4 * y),
      },
      vortex: {
        F: (x, y) => { const r = x * x + y * y; return [-y / r, x / r]; },
        curl: () => 0,
        // ∫ dθ along a segment is the angle it subtends at the origin
        seg: (a, b) => Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]),
      },
    };
    let mode = "smooth", N = 3, arrows = true;
    const p = Plot(root, { aspect: 0.74, xmin: X0 - 0.45, xmax: X0 + L + 0.45, ymin: Y0 - 0.3, ymax: Y0 + L + 0.3, equal: true });
    const ctl = controls(root);
    slider(ctl, { label: "N", min: 1, max: 24, step: 1, value: N, fmt: (v) => `${v}×${v}` }, (v) => { N = v; update(); });
    segmented(ctl, [["smooth", T("smooth field", "光滑场")], ["vortex", T("vortex dθ (hole at 0)", "涡旋 dθ（原点是洞）")]], mode, (k) => { mode = k; update(); });
    checkbox(ctl, T("edge arrows", "边上的箭头"), arrows, (v) => { arrows = v; update(); });
    const out = readout(root);

    function segInt(fld, a, b) {
      if (fld.seg) return fld.seg(a, b);
      let s = 0;
      for (const [t, w] of GL) {
        const x = a[0] + t * (b[0] - a[0]), y = a[1] + t * (b[1] - a[1]), f = fld.F(x, y);
        s += w * (f[0] * (b[0] - a[0]) + f[1] * (b[1] - a[1]));
      }
      return s;
    }
    function cellCirc(fld, x, y, h) {
      const c = [[x, y], [x + h, y], [x + h, y + h], [x, y + h]];
      let s = 0;
      for (let k = 0; k < 4; k++) s += segInt(fld, c[k], c[(k + 1) % 4]);
      return s;
    }
    let ref = null;
    function curlIntegral(fld) {
      if (fld.seg) return 0;
      if (ref !== null) return ref;
      const M = 300, h = L / M;
      let s = 0;
      for (let i = 0; i < M; i++) for (let j = 0; j < M; j++) s += fld.curl(X0 + (i + 0.5) * h, Y0 + (j + 0.5) * h);
      return (ref = s * h * h);
    }
    let cells = [];
    function compute() {
      const fld = fields[mode], h = L / N;
      cells = [];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const x = X0 + i * h, y = Y0 + j * h;
        cells.push({ x, y, h, circ: cellCirc(fld, x, y, h), approx: fld.curl(x + h / 2, y + h / 2) * h * h });
      }
      // outer boundary, integrated on a much finer subdivision than the cells
      const corners = [[X0, Y0], [X0 + L, Y0], [X0 + L, Y0 + L], [X0, Y0 + L]];
      let bnd = 0;
      const sub = 64;
      for (let k = 0; k < 4; k++) {
        const a = corners[k], b = corners[(k + 1) % 4];
        for (let m = 0; m < sub; m++) {
          const s0 = m / sub, s1 = (m + 1) / sub;
          bnd += segInt(fld, [a[0] + s0 * (b[0] - a[0]), a[1] + s0 * (b[1] - a[1])], [a[0] + s1 * (b[0] - a[0]), a[1] + s1 * (b[1] - a[1])]);
        }
      }
      return bnd;
    }
    p.draw = () => {
      const fld = fields[mode];
      let big = 1e-12;
      for (const c of cells) big = Math.max(big, Math.abs(c.circ / (c.h * c.h)));
      for (const c of cells) {
        const dens = c.circ / (c.h * c.h), a = Math.min(1, Math.abs(dens) / big);
        if (a < 1e-6) continue;
        p.fillPoly([[c.x, c.y], [c.x + c.h, c.y], [c.x + c.h, c.y + c.h], [c.x, c.y + c.h]], rgba(dens > 0 ? C.pos : C.neg, 0.06 + 0.4 * a));
      }
      fieldArrows(p, fld.F, L / 12, rgba(C.field, 0.45), 0.75);
      // grid
      const h = L / N, ctx = p.ctx;
      ctx.save(); ctx.strokeStyle = rgba(C.ink, 0.25); ctx.lineWidth = 1; ctx.beginPath();
      for (let i = 1; i < N; i++) {
        ctx.moveTo(p.X(X0 + i * h), p.Y(Y0)); ctx.lineTo(p.X(X0 + i * h), p.Y(Y0 + L));
        ctx.moveTo(p.X(X0), p.Y(Y0 + i * h)); ctx.lineTo(p.X(X0 + L), p.Y(Y0 + i * h));
      }
      ctx.stroke(); ctx.restore();
      // per-cell counterclockwise arrows, slightly inset: interior pairs point opposite ways
      const hp = h * p.sx;
      if (arrows && hp > 34) {
        const g = 0.2 * h, o = Math.min(0.07 * h, 6 / p.sx);
        for (const c of cells) {
          const e = [[[c.x, c.y], [c.x + c.h, c.y]], [[c.x + c.h, c.y], [c.x + c.h, c.y + c.h]],
            [[c.x + c.h, c.y + c.h], [c.x, c.y + c.h]], [[c.x, c.y + c.h], [c.x, c.y]]];
          for (const [a, b] of e) {
            const dx = (b[0] - a[0]) / c.h, dy = (b[1] - a[1]) / c.h;
            const outer = (dx === 0 && (Math.abs(a[0] - X0) < 1e-9 || Math.abs(a[0] - X0 - L) < 1e-9)) ||
              (dy === 0 && (Math.abs(a[1] - Y0) < 1e-9 || Math.abs(a[1] - Y0 - L) < 1e-9));
            if (outer) continue;
            const nx = -dy * o, ny = dx * o;
            p.arrow(a[0] + dx * g + nx, a[1] + dy * g + ny, b[0] - dx * g + nx, b[1] - dy * g + ny, rgba(C.ink, 0.45), 1.2, 6);
          }
        }
      }
      // the outer boundary with its orientation
      const B = [[X0, Y0], [X0 + L, Y0], [X0 + L, Y0 + L], [X0, Y0 + L], [X0, Y0]];
      p.path(B, C.pos, 2.6);
      for (let k = 0; k < 4; k++) {
        const a = B[k], b = B[k + 1];
        for (const t of [0.5]) {
          const mx = a[0] + t * (b[0] - a[0]), my = a[1] + t * (b[1] - a[1]);
          p.arrow(mx - (b[0] - a[0]) * 0.04, my - (b[1] - a[1]) * 0.04, mx + (b[0] - a[0]) * 0.04, my + (b[1] - a[1]) * 0.04, C.pos, 2.6, 12);
        }
      }
      if (mode === "vortex") p.dot(0, 0, 4.5, "#fff", C.ink);
    };
    function update() {
      ref = mode === "smooth" ? ref : null;
      const fld = fields[mode];
      const bnd = compute();
      const sum = cells.reduce((s, c) => s + c.circ, 0);
      const approx = cells.reduce((s, c) => s + c.approx, 0);
      const I = curlIntegral(fld);
      let html = `<b>Σ<sub>j</sub> ∮<sub>∂C<sub>j</sub></sub> ω = ${fmt(sum, 4)}</b> &nbsp;=&nbsp; <b class="pos">∮<sub>∂M</sub> ω = ${fmt(bnd, 4)}</b>` +
        ` &nbsp;·&nbsp; <span class="gold">Σ<sub>j</sub> (Q<sub>x</sub> − P<sub>y</sub>)(${T("center", "中心")})·ε² = ${fmt(approx, 4)}</span>`;
      if (mode === "smooth") {
        html += `<br><span class="muted">${T(`The first equality holds for every N: each interior edge is walked twice, in opposite directions. The gold sum is a Riemann sum of ∬ dω = ${fmt(I, 4)}; it converges as N grows.`,
          `无论 N 是多少，第一个等号都精确成立：每条内部的边被走了两次，方向相反。金色的和是 ∬ dω = ${fmt(I, 4)} 的 Riemann 和，N 越大越接近。`)}</span>`;
      } else {
        html += `<br><span class="muted">${T("dω = 0 at every cell center, so the gold sum is 0, yet the boundary integral is 2π. The whole 2π sits in the one cell that contains the hole.",
          "每个格子中心处 dω = 0，所以金色的和是 0，边界积分却是 2π。这 2π 全部来自包含原点（洞）的那一个格子。")}</span>`;
      }
      out.set(html);
      p.redraw();
    }
    update();
  });

  /* ---------- 4. a loop around a hole: ∮ dθ = 2π × winding number ---------- */
  register("winding", (root) => {
    const K = 7, H = [];
    for (let k = 0; k < K; k++) {
      const a = TAU * k / K + 0.3, r = 1.15 + 0.25 * Math.sin(3 * a);
      H.push({ x: 0.35 + r * Math.cos(a), y: 0.1 + 0.8 * r * Math.sin(a) });
    }
    const p = Plot(root, { aspect: 0.62, xmin: -2.6, xmax: 2.6, ymin: -1.6, ymax: 1.6, equal: true });
    const ctl = controls(root);
    const playBtn = button(ctl, T("walk around once", "沿曲线走一圈"), () => play());
    const out = readout(root);
    let anim = null; // progress in [0, 1] while walking

    function curve() {
      // closed Catmull–Rom spline through the handles
      const pts = [], m = 50;
      for (let k = 0; k < K; k++) {
        const P0 = H[(k - 1 + K) % K], P1 = H[k], P2 = H[(k + 1) % K], P3 = H[(k + 2) % K];
        for (let i = 0; i < m; i++) {
          const t = i / m, t2 = t * t, t3 = t2 * t;
          const f = (a, b, c, d) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
          pts.push([f(P0.x, P1.x, P2.x, P3.x), f(P0.y, P1.y, P2.y, P3.y)]);
        }
      }
      pts.push(pts[0]);
      return pts;
    }
    const dth = (a, b) => Math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]);

    p.draw = () => {
      // the level lines of θ: rays from the hole, spaced 2π/16 apart
      const v = p.visible(), R = Math.hypot(v.xmax - v.xmin, v.ymax - v.ymin);
      for (let k = 0; k < 16; k++) {
        const a = TAU * k / 16;
        p.path([[0, 0], [R * Math.cos(a), R * Math.sin(a)]], rgba(C.field, k === 0 ? 0.55 : 0.22), k === 0 ? 1.4 : 1, k === 0 ? [5, 4] : null);
      }
      const pts = curve();
      for (let i = 0; i + 1 < pts.length; i++) p.path([pts[i], pts[i + 1]], dth(pts[i], pts[i + 1]) >= 0 ? C.pos : C.neg, 3.2);
      const n = pts.length - 1;
      for (const t of [0.12, 0.45, 0.78]) {
        const i = Math.floor(t * n), a = pts[i], b = pts[i + 1];
        const ax = p.X(a[0]), ay = p.Y(a[1]), bx = p.X(b[0]), by = p.Y(b[1]), L = Math.hypot(bx - ax, by - ay) || 1;
        p.arrowPx(bx - (bx - ax) / L * 4, by - (by - ay) / L * 4, bx + (bx - ax) / L * 12, by + (by - ay) / L * 12, C.ink, 2.4, 14);
      }
      if (anim !== null) {
        const upto = Math.max(1, Math.floor(anim * n));
        let acc = 0;
        for (let i = 0; i < upto; i++) acc += dth(pts[i], pts[i + 1]);
        const q = pts[upto];
        p.path([[0, 0], q], C.gold, 2);
        p.dot(q[0], q[1], 6, C.gold, "#fff");
        p.text(`θ ${T("accumulated", "累计")} = ${fmt(acc, 2)}`, 12, 16, { px: true, size: 14, color: C.ink });
      }
      H.forEach((h) => p.dot(h.x, h.y, 5, "#fff", C.ink));
      p.ctx.save(); p.ctx.setLineDash([2, 2]);
      p.dot(0, 0, 7, rgba(C.bg, 1), C.ink); p.ctx.restore();
      p.text(T("hole", "洞"), 0.14, -0.2, { size: 13, color: C.muted });
    };
    function update() {
      const pts = curve();
      let I = 0;
      for (let i = 0; i + 1 < pts.length; i++) I += dth(pts[i], pts[i + 1]);
      const w = Math.round(I / TAU);
      out.set(`<b>∮ ω = ∮ (−y dx + x dy)/(x² + y²) = ${fmt(I, 3)} = 2π × ${w}</b><br><span class="muted">${T(
        "Drag the points. The value only jumps when the curve is pulled across the hole. It counts the signed crossings of the rays, which are the level lines of θ.",
        "拖动曲线上的点。只有把曲线拉过洞时，积分值才会跳变。它在数射线（θ 的等值线）被有符号地穿过了几次。")}</span>`);
      p.redraw();
    }
    function play() {
      if (anim !== null) return;
      const t0 = performance.now(), dur = 4200;
      playBtn.disabled = true;
      const step = (now) => {
        anim = Math.min(1, (now - t0) / dur);
        p.redrawNow();
        if (anim < 1) requestAnimationFrame(step);
        else setTimeout(() => { anim = null; playBtn.disabled = false; p.redraw(); }, 1200);
      };
      requestAnimationFrame(step);
    }
    drag(p, H, update);
    update();
  });

  window.MV.init();
})();
