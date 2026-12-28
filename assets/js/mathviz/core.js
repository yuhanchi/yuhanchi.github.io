/* Shared kit for the interactive figures in math posts.
 *
 * Figure convention (shared with the static figures, whose generator mirrors MV.C):
 *   ink   – text, axes, neutral curves        field – fields, forms, the main function (teal)
 *   pos   – positive / oriented path (rust)    neg   – negative / reversed orientation (blue)
 *   gold  – reference curves, approximations   grid  – grid lines
 *   solid lines = exact quantities, dashed lines = approximations or references.
 *
 * A post opts in with <div class="mv" data-mv="name"></div>; each post script calls
 * MV.register(name, initFn). Labels switch on <html lang> (zh-* → Chinese).
 */
(function () {
  "use strict";

  const C = {
    ink: "#232f30", muted: "#5b6b6a", grid: "#e3e8e5", axis: "#9aa7a3",
    field: "#28575b", pos: "#b0532c", neg: "#3d6b99", gold: "#b58a2a", bg: "#fcfbf8",
  };
  const zh = /^zh/i.test(document.documentElement.lang || "");
  const T = (en, zhText) => (zh ? zhText : en);
  const registry = {};

  function el(tag, cls, parent, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    if (parent) parent.appendChild(e);
    return e;
  }

  function rgba(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }

  const fmt = (x, d = 3) => {
    if (!isFinite(x)) return "∞";
    const r = Math.abs(x) < 0.5 * Math.pow(10, -d) ? 0 : x;
    return r.toFixed(d).replace("-", "−");
  };

  /* ---------- a responsive canvas with a world-coordinate view ---------- */
  function Plot(parent, opts) {
    const cv = el("canvas", "mv-canvas", parent);
    const ctx = cv.getContext("2d");
    const p = { cv, ctx, opts, w: 0, h: 0, draw: null };
    const font = getComputedStyle(document.body).fontFamily || "serif";
    p.font = (px, style = "") => `${style} ${px}px ${font}`;

    function setView() {
      const pad = Object.assign({ l: 6, r: 6, t: 6, b: 6 }, opts.pad || {});
      const { xmin, xmax, ymin, ymax } = opts;
      const W = p.w - pad.l - pad.r, H = p.h - pad.t - pad.b;
      let sx = W / (xmax - xmin), sy = H / (ymax - ymin);
      if (opts.equal) sx = sy = Math.min(sx, sy);
      const ox = pad.l + (W - sx * (xmax - xmin)) / 2;
      const oy = pad.t + (H - sy * (ymax - ymin)) / 2;
      p.X = (x) => ox + (x - xmin) * sx;
      p.Y = (y) => oy + (ymax - y) * sy;
      p.iX = (px) => xmin + (px - ox) / sx;
      p.iY = (py) => ymax - (py - oy) / sy;
      p.sx = sx; p.sy = sy;
    }
    p.setRange = (r) => { Object.assign(opts, r); setView(); };

    let lastW = -1;
    function resize() {
      const w = Math.max(240, Math.floor(parent.clientWidth));
      if (w === lastW) return;
      lastW = w;
      const h = Math.round(w * opts.aspect);
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      cv.style.height = h + "px";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      p.w = w; p.h = h;
      setView();
      if (p.draw) p.redraw();
    }
    let queued = false;
    p.redraw = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(() => { queued = false; ctx.clearRect(0, 0, p.w, p.h); p.draw && p.draw(); });
    };
    p.redrawNow = () => { ctx.clearRect(0, 0, p.w, p.h); p.draw && p.draw(); };
    if (window.ResizeObserver) new ResizeObserver(resize).observe(parent);
    else window.addEventListener("resize", resize);
    resize();

    /* drawing helpers, all in world coordinates unless noted */
    p.path = (pts, color, width = 2, dash = null, alpha = 1) => {
      if (pts.length < 2) return;
      ctx.save(); ctx.globalAlpha = alpha;
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.lineCap = "round";
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(p.X(pts[0][0]), p.Y(pts[0][1]));
      for (let i = 1; i < pts.length; i++) ctx.lineTo(p.X(pts[i][0]), p.Y(pts[i][1]));
      ctx.stroke(); ctx.restore();
    };
    p.fillPoly = (pts, color) => {
      ctx.fillStyle = color; ctx.beginPath();
      ctx.moveTo(p.X(pts[0][0]), p.Y(pts[0][1]));
      for (let i = 1; i < pts.length; i++) ctx.lineTo(p.X(pts[i][0]), p.Y(pts[i][1]));
      ctx.closePath(); ctx.fill();
    };
    /* arrow in pixel coordinates */
    p.arrowPx = (x1, y1, x2, y2, color, width = 2, head = 8) => {
      const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy);
      if (L < 1e-6) return;
      const ux = dx / L, uy = dy / L, hh = Math.min(head, L * 0.6);
      ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2 - ux * hh * 0.7, y2 - uy * hh * 0.7); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - ux * hh - uy * hh * 0.45, y2 - uy * hh + ux * hh * 0.45);
      ctx.lineTo(x2 - ux * hh + uy * hh * 0.45, y2 - uy * hh - ux * hh * 0.45);
      ctx.closePath(); ctx.fill(); ctx.restore();
    };
    p.arrow = (x1, y1, x2, y2, color, width, head) =>
      p.arrowPx(p.X(x1), p.Y(y1), p.X(x2), p.Y(y2), color, width, head);
    p.dot = (x, y, r, color, ring = null) => {
      ctx.beginPath(); ctx.arc(p.X(x), p.Y(y), r, 0, 2 * Math.PI);
      ctx.fillStyle = color; ctx.fill();
      if (ring) { ctx.lineWidth = 1.5; ctx.strokeStyle = ring; ctx.stroke(); }
    };
    p.text = (s, x, y, o = {}) => {
      ctx.save();
      ctx.font = p.font(o.size || 14, o.style || "");
      ctx.fillStyle = o.color || C.ink;
      ctx.textAlign = o.align || "left"; ctx.textBaseline = o.base || "middle";
      ctx.fillText(s, o.px ? x : p.X(x), o.px ? y : p.Y(y));
      ctx.restore();
    };
    /* light grid and axes through the origin */
    p.grid = (step = 1, axes = true) => {
      const { xmin, xmax, ymin, ymax } = p.visible();
      ctx.save(); ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = Math.ceil(xmin / step) * step; x <= xmax; x += step) { ctx.moveTo(p.X(x), p.Y(ymin)); ctx.lineTo(p.X(x), p.Y(ymax)); }
      for (let y = Math.ceil(ymin / step) * step; y <= ymax; y += step) { ctx.moveTo(p.X(xmin), p.Y(y)); ctx.lineTo(p.X(xmax), p.Y(y)); }
      ctx.stroke();
      if (axes) {
        ctx.strokeStyle = C.axis; ctx.beginPath();
        ctx.moveTo(p.X(xmin), p.Y(0)); ctx.lineTo(p.X(xmax), p.Y(0));
        ctx.moveTo(p.X(0), p.Y(ymin)); ctx.lineTo(p.X(0), p.Y(ymax));
        ctx.stroke();
      }
      ctx.restore();
    };
    /* world rectangle actually visible on the canvas */
    p.visible = () => ({ xmin: p.iX(0), xmax: p.iX(p.w), ymin: p.iY(p.h), ymax: p.iY(0) });
    return p;
  }

  /* ---------- dragging handles: handles = [{x, y}], mutated in place ---------- */
  function drag(p, handles, onChange, opts = {}) {
    const R = opts.radius || 16;
    p.cv.classList.add("mv-drag");
    let active = null;
    const pos = (e) => {
      const r = p.cv.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    };
    const pick = (px, py) => {
      let best = null, bd = R;
      for (const h of handles) {
        const d = Math.hypot(p.X(h.x) - px, p.Y(h.y) - py);
        if (d < bd) { bd = d; best = h; }
      }
      return best;
    };
    p.cv.addEventListener("pointerdown", (e) => {
      const [px, py] = pos(e);
      active = pick(px, py);
      if (active) { p.cv.setPointerCapture(e.pointerId); p.cv.classList.add("mv-grabbing"); e.preventDefault(); }
    });
    p.cv.addEventListener("pointermove", (e) => {
      const [px, py] = pos(e);
      if (!active) { p.cv.style.cursor = pick(px, py) ? "grab" : "default"; return; }
      const v = p.visible(), m = 0.04 * (v.xmax - v.xmin);
      active.x = Math.min(v.xmax - m, Math.max(v.xmin + m, p.iX(px)));
      active.y = Math.min(v.ymax - m, Math.max(v.ymin + m, p.iY(py)));
      if (opts.constrain) opts.constrain(active);
      onChange(active);
    });
    const end = () => { active = null; p.cv.classList.remove("mv-grabbing"); };
    p.cv.addEventListener("pointerup", end);
    p.cv.addEventListener("pointercancel", end);
  }

  /* ---------- controls ---------- */
  function controls(parent) { return el("div", "mv-controls", parent); }

  function slider(parent, o, oninput) {
    const wrap = el("label", "mv-slider", parent);
    el("span", "mv-label", wrap, o.label);
    const input = el("input", null, wrap);
    Object.assign(input, { type: "range", min: o.min, max: o.max, step: o.step, value: o.value });
    const out = el("span", "mv-val", wrap);
    const show = () => { out.textContent = (o.fmt || ((v) => v))(parseFloat(input.value)); };
    input.addEventListener("input", () => { show(); oninput(parseFloat(input.value)); });
    show();
    return { input, set: (v) => { input.value = v; show(); } };
  }

  function segmented(parent, options, value, onchange) {
    const wrap = el("span", "mv-seg", parent);
    wrap.setAttribute("role", "group");
    const btns = options.map(([key, label]) => {
      const b = el("button", null, wrap, label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(key === value));
      b.addEventListener("click", () => {
        btns.forEach((x) => x.setAttribute("aria-pressed", "false"));
        b.setAttribute("aria-pressed", "true");
        onchange(key);
      });
      return b;
    });
    return wrap;
  }

  function button(parent, label, onclick) {
    const b = el("button", "mv-btn", parent, label);
    b.type = "button";
    b.addEventListener("click", onclick);
    return b;
  }

  function checkbox(parent, label, value, onchange) {
    const wrap = el("label", "mv-check", parent);
    const input = el("input", null, wrap);
    input.type = "checkbox"; input.checked = value;
    el("span", null, wrap, label);
    input.addEventListener("change", () => onchange(input.checked));
    return input;
  }

  function readout(parent) {
    const r = el("div", "mv-readout", parent);
    r.setAttribute("aria-live", "polite");
    return { el: r, set: (html) => { r.innerHTML = html; } };
  }

  /* ---------- small numerics ---------- */
  /* 6-point Gauss–Legendre on [0, 1] */
  const GL = (() => {
    const x = [-0.9324695142, -0.6612093865, -0.2386191861, 0.2386191861, 0.6612093865, 0.9324695142];
    const w = [0.1713244924, 0.3607615730, 0.4679139346, 0.4679139346, 0.3607615730, 0.1713244924];
    return x.map((xi, i) => [(xi + 1) / 2, w[i] / 2]);
  })();

  /* seeded RNG so that resampled pictures are reproducible */
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function register(name, fn) { registry[name] = fn; }

  function init() {
    document.querySelectorAll(".mv[data-mv]").forEach((node) => {
      const fn = registry[node.dataset.mv];
      if (!fn || node.dataset.mvReady) return;
      node.dataset.mvReady = "1";
      try { fn(node); } catch (err) { console.error("mathviz:", node.dataset.mv, err); }
    });
  }
  /* deferred post scripts run before DOMContentLoaded, so every widget is registered by then */
  if (document.readyState !== "complete") document.addEventListener("DOMContentLoaded", init);
  else setTimeout(init, 0);

  window.MV = { C, T, zh, el, rgba, fmt, Plot, drag, controls, slider, segmented, button, checkbox, readout, GL, rng, register, init };
})();
