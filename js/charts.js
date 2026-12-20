/* LEOFormer website: small SVG line charts and heat maps with a hover readout, shared by the simulator and the results.
   A chart host is <div class="chart"><div class="legend"></div><div class="plot"><svg></svg><div class="tip" hidden></div></div></div>. */
const Charts = (() => {
  'use strict';
  const esc = (v) => String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const fin = (v) => typeof v === 'number' && Number.isFinite(v);
  const minus = (v) => (v < 0 ? '−' : '') + Math.abs(v).toLocaleString('en-US');
  const sup = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
  const pow10 = (v) => { const e = Math.round(Math.log10(v)); return `10${String(e).split('').map((c) => sup[c]).join('')}`; };
  const sci = (v) => { if (!fin(v) || v <= 0) return '–'; const e = Math.floor(Math.log10(v)), m = v / 10 ** e; return `${m.toFixed(m < 9.95 ? 1 : 0)}×${pow10(10 ** e)}`; };

  function niceTicks(lo, hi, n = 5) {
    const span = hi - lo, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
    const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag, out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toPrecision(12));
    return out;
  }
  function scale(a, p0, p1) {
    const tf = a.log ? Math.log10 : (v) => v, t0 = tf(a.min), t1 = tf(a.max);
    const f = (v) => p0 + (tf(Math.min(Math.max(v, a.min), a.max)) - t0) / (t1 - t0) * (p1 - p0);
    f.inv = (px) => { const t = t0 + (px - p0) / (p1 - p0) * (t1 - t0); return a.log ? 10 ** t : t; };
    f.ticks = a.ticks || (a.log ? Array.from({ length: Math.floor(t1) - Math.ceil(t0) + 1 }, (_, i) => 10 ** (Math.ceil(t0) + i)) : niceTicks(a.min, a.max));
    f.fmt = a.fmt || (a.log ? pow10 : minus);
    return f;
  }
  const dash = (d) => (d === 'd' ? '6 4' : d === 'dt' ? '0.1 4.5' : d === 'dd' ? '8 3.5 1.5 3.5' : '');
  function mark(kind, x, y, c, r = 3.6) {
    if (!kind) return '';
    const X = x.toFixed(1), Y = y.toFixed(1);
    if (kind === 'x') return `<path class="mk cross" style="stroke:${c}" d="M${x - r} ${y - r}L${x + r} ${y + r}M${x - r} ${y + r}L${x + r} ${y - r}"/>`;
    if (kind === 'sq') return `<rect class="mk" style="fill:${c}" x="${(x - r).toFixed(1)}" y="${(y - r).toFixed(1)}" width="${2 * r}" height="${2 * r}"/>`;
    if (kind === 'tri') return `<path class="mk" style="fill:${c}" d="M${X} ${(y - r * 1.2).toFixed(1)}L${(x + r * 1.1).toFixed(1)} ${(y + r * 0.8).toFixed(1)}L${(x - r * 1.1).toFixed(1)} ${(y + r * 0.8).toFixed(1)}Z"/>`;
    if (kind === 'ring') return `<circle class="mk hollow" style="stroke:${c}" cx="${X}" cy="${Y}" r="${r}"/>`;
    return `<circle class="mk" style="fill:${c}" cx="${X}" cy="${Y}" r="${r}"/>`;
  }
  function swatch(se) {
    const line = se.noLine ? '' : `<line x1="1" x2="21" y1="6" y2="6" style="stroke:${se.c};stroke-width:${se.w || 2};stroke-dasharray:${dash(se.dash)}"/>`;
    return `<svg width="22" height="12" aria-hidden="true">${line}${mark(se.mk, 11, 6, se.c, 3.2)}</svg>`;
  }

  /** a line chart. cfg: {x, y: axes {min, max, log, ticks, fmt, label, tip}, series: [{name, c, xs, ys, dash, mk, w}], shade: [[x0, x1, label]], hline: [{y, label}], tall} */
  function line(host, cfg) {
    host._cfg = cfg;
    const lg = host.querySelector('.legend');
    if (lg) lg.innerHTML = cfg.series.filter((s) => !s.hideLegend).map((s) => `<span>${swatch(s)}${esc(s.name)}</span>`).join('');
    draw(host);
    if (!host._wired) {
      host._wired = true;
      const svg = host.querySelector('.plot > svg');
      new ResizeObserver(() => draw(host)).observe(svg);
      svg.addEventListener('pointermove', (e) => hover(host, e));
      svg.addEventListener('pointerleave', () => unhover(host));
    }
  }
  function draw(host) {
    const cfg = host._cfg, svg = host.querySelector('.plot > svg');
    if (!cfg || !svg) return;
    const W = svg.clientWidth || 600, H = svg.clientHeight || 300;
    const m = { l: 58, r: 14, t: 10, b: 46 };
    const X = scale(cfg.x, m.l, W - m.r), Y = scale(cfg.y, H - m.b, m.t);
    host._geo = { X, Y, m, W, H };
    let s = '';
    for (const [a, b] of cfg.shade || []) s += `<rect x="${X(a).toFixed(1)}" y="${m.t}" width="${(X(b) - X(a)).toFixed(1)}" height="${H - m.b - m.t}" style="fill:var(--well)"/>`;
    for (const t of Y.ticks) s += `<line class="gl" x1="${m.l}" x2="${W - m.r}" y1="${Y(t).toFixed(1)}" y2="${Y(t).toFixed(1)}"/><text class="t" x="${m.l - 8}" y="${(Y(t) + 4).toFixed(1)}" text-anchor="end">${Y.fmt(t)}</text>`;
    const nx = X.ticks.length, every = W < 420 && nx > 6 ? 2 : 1;
    X.ticks.forEach((t, i) => { s += `<line class="axis" x1="${X(t).toFixed(1)}" x2="${X(t).toFixed(1)}" y1="${H - m.b}" y2="${H - m.b + 5}"/>`; if (i % every === 0) s += `<text class="t" x="${X(t).toFixed(1)}" y="${H - m.b + 19}" text-anchor="middle">${X.fmt(t)}</text>`; });
    s += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
    s += `<text class="t" x="${((m.l + W - m.r) / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle">${esc(cfg.x.label || '')}</text>`;
    s += `<text class="t" transform="translate(13 ${((m.t + H - m.b) / 2).toFixed(1)}) rotate(-90)" text-anchor="middle">${esc(cfg.y.label || '')}</text>`;
    for (const h of cfg.hline || []) s += `<line class="ref" x1="${m.l}" x2="${W - m.r}" y1="${Y(h.y).toFixed(1)}" y2="${Y(h.y).toFixed(1)}"/>${h.label ? `<text class="t" x="${h.left ? m.l + 6 : W - m.r - 4}" y="${(Y(h.y) - 6).toFixed(1)}" text-anchor="${h.left ? 'start' : 'end'}">${esc(h.label)}</text>` : ''}`;
    for (const se of cfg.series) {
      const pts = se.xs.map((x, i) => [x, se.ys[i]]).filter(([x, y]) => fin(x) && fin(y));
      if (!pts.length) continue;
      if (!se.noLine) s += `<path class="ln" style="stroke:${se.c};stroke-width:${se.w || 2};stroke-dasharray:${dash(se.dash)}" d="${pts.map(([x, y], i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join('')}"/>`;
      if (se.mk) s += pts.map(([x, y]) => mark(se.mk, X(x), Y(y), se.c)).join('');
    }
    s += '<g class="hov"></g>';
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.innerHTML = s;
  }
  function unhover(host) { const g = host.querySelector('.hov'), tip = host.querySelector('.tip'); if (g) g.innerHTML = ''; if (tip) tip.hidden = true; }
  function hover(host, e) {
    const cfg = host._cfg, geo = host._geo, svg = host.querySelector('.plot > svg'), tip = host.querySelector('.tip');
    if (!cfg || !geo || !tip) return;
    const r = svg.getBoundingClientRect(), px = (e.clientX - r.left) * geo.W / r.width;
    if (px < geo.m.l - 10 || px > geo.W - geo.m.r + 10) { unhover(host); return; }
    // nearest x among all series
    let best = null;
    for (const se of cfg.series) se.xs.forEach((x) => { if (fin(x)) { const d = Math.abs(geo.X(x) - px); if (!best || d < best.d) best = { d, x }; } });
    if (!best) return;
    const x = best.x, X0 = geo.X(x);
    let g = `<line class="cross" x1="${X0.toFixed(1)}" x2="${X0.toFixed(1)}" y1="${geo.m.t}" y2="${geo.H - geo.m.b}"/>`;
    const rows = [];
    for (const se of cfg.series) {
      const i = se.xs.findIndex((v) => Math.abs(v - x) <= Math.abs(x) * 1e-9 + 1e-12);
      if (i < 0 || !fin(se.ys[i])) continue;
      g += `<circle cx="${X0.toFixed(1)}" cy="${geo.Y(se.ys[i]).toFixed(1)}" r="4.5" style="fill:${se.c};stroke:var(--card);stroke-width:2"/>`;
      if (!se.noTip) rows.push([se.ys[i], `${swatch(se)}${esc(se.name)}: <b>${(cfg.y.tip || cfg.y.fmt || minus)(se.ys[i])}</b>`]);
    }
    rows.sort((a, b) => b[0] - a[0]);
    host.querySelector('.hov').innerHTML = g;
    tip.innerHTML = `<b>${(cfg.x.tip || cfg.x.fmt || minus)(x)}</b><br>${rows.map((r2) => r2[1]).join('<br>')}`;
    tip.hidden = false;
    const tw = tip.offsetWidth, sxp = X0 * r.width / geo.W;
    tip.style.left = `${Math.max(0, Math.min(r.width - tw, sxp + (sxp > r.width / 2 ? -tw - 14 : 14)))}px`;
  }

  /** a heat map. cfg: {xs, ys, v(i, j), color(v), fmt(v), xlabel, ylabel, xfmt, yfmt, legend: {min, max, color, fmt, label}} */
  function heat(host, cfg) {
    host._hcfg = cfg;
    const render = () => {
      const c = host._hcfg, svg = host.querySelector('.plot > svg');
      const W = svg.clientWidth || 500, H = svg.clientHeight || 300, m = { l: 58, r: 12, t: 8, b: 46 };
      const nx = c.xs.length, ny = c.ys.length, cw = (W - m.l - m.r) / nx, ch = (H - m.t - m.b) / ny;
      let s = '';
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const v = c.v(i, j), x = m.l + i * cw, y = H - m.b - (j + 1) * ch, col = c.color(v);
        s += `<rect x="${(x + 1).toFixed(1)}" y="${(y + 1).toFixed(1)}" width="${(cw - 2).toFixed(1)}" height="${(ch - 2).toFixed(1)}" rx="5" style="fill:${col.bg}"/>`;
        if (c.ring && c.ring(i, j)) s += `<circle cx="${(x + cw / 2).toFixed(1)}" cy="${(y + ch / 2).toFixed(1)}" r="${(Math.min(cw, ch) / 2 - 4).toFixed(1)}" style="fill:none;stroke:${col.fg};stroke-width:1.4;stroke-opacity:0.7"/>`;
        if (cw > 34) s += `<text x="${(x + cw / 2).toFixed(1)}" y="${(y + ch / 2 + 4.5).toFixed(1)}" text-anchor="middle" style="fill:${col.fg};font:600 ${cw > 60 ? 13 : 11.5}px var(--font);font-variant-numeric:tabular-nums">${c.fmt(v)}</text>`;
      }
      c.xs.forEach((v, i) => { s += `<text class="t" x="${(m.l + (i + 0.5) * cw).toFixed(1)}" y="${H - m.b + 18}" text-anchor="middle">${c.xfmt ? c.xfmt(v) : v}</text>`; });
      c.ys.forEach((v, j) => { s += `<text class="t" x="${m.l - 8}" y="${(H - m.b - (j + 0.5) * ch + 4).toFixed(1)}" text-anchor="end">${c.yfmt ? c.yfmt(v) : v}</text>`; });
      s += `<text class="t" x="${((m.l + W - m.r) / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle">${esc(c.xlabel)}</text>`;
      s += `<text class="t" transform="translate(13 ${((m.t + H - m.b) / 2).toFixed(1)}) rotate(-90)" text-anchor="middle">${esc(c.ylabel)}</text>`;
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      svg.innerHTML = s;
    };
    render();
    if (!host._hwired) { host._hwired = true; new ResizeObserver(render).observe(host.querySelector('.plot > svg')); }
    const lg = host.querySelector('.legend');
    if (lg && cfg.legend) {
      const L = cfg.legend, stops = Array.from({ length: 11 }, (_, i) => `${cfg.color(L.min + (L.max - L.min) * i / 10).bg} ${i * 10}%`).join(',');
      lg.innerHTML = `<span>${esc(L.label)}</span><span class="ramp"><b>${L.fmt(L.min)}</b><i style="background:linear-gradient(90deg,${stops})"></i><b>${L.fmt(L.max)}</b></span>`;
    }
  }

  /** a plain table: heads [..], rows [[..]], numeric columns right-aligned */
  function table(el, heads, rows, cls = '') {
    el.innerHTML = `<table class="tbl ${cls}"><thead><tr>${heads.map((h, i) => `<th${i ? ' class="num"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr${r.cls ? ` class="${r.cls}"` : ''}>${r.map((c, i) => `<td${i ? ' class="num"' : ''}>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  }

  return { line, heat, table, esc, fin, minus, sci, pow10, swatch, niceTicks };
})();
