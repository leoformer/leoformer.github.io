/* LEOFormer website: the results of the letter, drawn from data/results.js (the data tables of the paper's figures),
   the "All results" tabs, and the copy buttons. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const D = window.LEO_RESULTS;
  if (!D) return;
  const fmtR = (v) => `${v.toFixed(1)} bit/s/Hz`;
  const rateAxis = (lo, hi, label = 'Sum rate [bit/s/Hz]') => ({ min: lo, max: hi, label, fmt: (v) => Math.round(v).toLocaleString('en-US'), tip: fmtR });
  const pctAxis = (lo, hi, label) => ({ min: lo, max: hi, label, fmt: (v) => `${v > 0 ? '+' : ''}${Charts.minus(v)}%`, tip: (v) => `${v > 0 ? '+' : ''}${Charts.minus(+v.toFixed(1))}%` });
  const dBm = { fmt: (v) => String(v), tip: (v) => `${v} dBm` };
  // one style per scheme, used in every chart
  const ST = {
    LF: { name: 'LEOFormer, L = 4', c: 'var(--s1)', mk: 'o', w: 2.8 },
    LF0: { name: 'LEOFormer, L = 0', c: 'var(--s7)', mk: 'ring', dash: 'd' },
    GNN: { name: 'GNN', c: 'var(--s6)', mk: 'tri' },
    GNN4: { name: 'GNN, L = 4', c: 'var(--s5)', mk: 'tri', dash: 'd' },
    UNF: { name: 'Unfolded only', c: 'var(--s4)', mk: 'sq', dash: 'dd' },
    SWMMSE: { name: 'S-WMMSE', c: 'var(--s2)', mk: 'x', w: 2.2 },
    SRZF: { name: 'S-RZF', c: 'var(--s3)', mk: 'sq' },
    SMRT: { name: 'S-MRT', c: 'var(--s8)', mk: 'x', dash: 'd' },
    CB: { name: 'Codebook beams', c: 'var(--ink2)', dash: 'dt' },
  };
  const ser = (id, xs, ys, extra = {}) => ({ ...ST[id], xs, ys, ...extra });
  const tbl = (el, heads, rows) => Charts.table(el, heads, rows);

  // ------------------------------------------------------------------ Figure 2: power sweep
  const p = D.psweep;
  Charts.line($('#pp-rate'), {
    x: { min: 5, max: 45, ticks: p.P, label: 'Power per satellite [dBm]', ...dBm },
    y: rateAxis(0, 1100),
    series: ['SMRT', 'SRZF', 'UNF', 'GNN', 'GNN4', 'SWMMSE', 'LF0', 'LF'].map((id) => ser(id, p.P, p[id])),
  });
  const rel = (a, b) => a.map((v, i) => 100 * (v / b[i] - 1));
  Charts.line($('#pp-gap'), {
    x: { min: 5, max: 45, ticks: p.P, label: 'Power per satellite [dBm]', ...dBm },
    y: pctAxis(-30, 30, 'Relative to S-WMMSE'),
    series: ['SRZF', 'UNF', 'GNN', 'GNN4', 'LF0', 'LF'].map((id) => ser(id, p.P, rel(p[id], p.SWMMSE))),
    hline: [{ y: 0, label: 'S-WMMSE, 200 iterations' }],
  });
  tbl($('#pp-table .scroll'), ['Power [dBm]', ...['CB', 'SMRT', 'SRZF', 'UNF', 'GNN', 'GNN4', 'SWMMSE', 'LF0', 'LF'].map((id) => ST[id].name)],
    p.P.map((P, i) => [P, ...['CB', 'SMRT', 'SRZF', 'UNF', 'GNN', 'GNN4', 'SWMMSE', 'LF0', 'LF'].map((id) => p[id][i].toFixed(1))]));

  // ------------------------------------------------------------------ Figure 3: phase errors
  const h = D.heat, Z = [...new Set(h.z2)], PW = [...new Set(h.P)];
  const at = (col, z, P) => { const i = h.z2.findIndex((v, j) => v === z && h.P[j] === P); return h[col][i]; };
  const PC = ['var(--o1)', 'var(--o2)', 'var(--o3)', 'var(--o4)'];
  Charts.line($('#x-sync'), {
    x: { min: 0, max: 1.2, ticks: Z, label: 'Phase error variance [rad²]', fmt: (v) => v.toFixed(1), tip: (v) => `${v.toFixed(1)} rad²` },
    y: rateAxis(0, 950),
    series: PW.flatMap((P, i) => [
      { name: `LEOFormer, ${P} dBm`, c: PC[i], mk: 'o', w: 2.4, xs: Z, ys: Z.map((z) => at('LF', z, P)) },
      { name: `S-WMMSE, ${P} dBm`, c: PC[i], mk: 'x', dash: 'd', xs: Z, ys: Z.map((z) => at('WM', z, P)), hideLegend: true },
    ]),
  });
  $('#x-sync .legend').insertAdjacentHTML('beforeend', '<span><svg width="22" height="12"><line x1="1" x2="21" y1="6" y2="6" style="stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4"/></svg>S-WMMSE (dashed)</span>');
  // diverging blue-white-red, like the letter
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const ramp = (stops, t) => { t = Math.max(0, Math.min(1, t)); const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n)); return mix(stops[i], stops[i + 1], t * n - i); };
  const rgb = (c) => `rgb(${c.join(',')})`;
  const lum = (c) => (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255;
  const DIV = [[40, 90, 180], [150, 185, 230], [246, 246, 246], [245, 160, 120], [200, 30, 45]];
  const SEQ = [[230, 245, 255], [160, 205, 245], [80, 150, 225], [30, 90, 180], [10, 40, 110]];
  const col = (stops, t) => { const c = ramp(stops, t); return { bg: rgb(c), fg: lum(c) > 0.55 ? '#1d1d1f' : '#fff' }; };
  const pct = (v) => `${v > 0 ? '+' : ''}${Charts.minus(+v.toFixed(1))}%`;
  Charts.heat($('#x-gain'), {
    xs: Z, ys: PW, v: (i, j) => at('gain', Z[i], PW[j]), color: (v) => col(DIV, (v + 19.5) / 39), fmt: pct,
    ring: (i, j) => D.heat_ns.z2.some((z, n) => z === Z[i] && D.heat_ns.P[n] === PW[j]),
    xlabel: 'Phase error variance [rad²]', ylabel: 'Power per satellite [dBm]', xfmt: (v) => v.toFixed(1),
    legend: { min: -19.5, max: 19.5, fmt: pct, label: 'Gain over S-WMMSE' },
  });
  tbl($('#t-sync .scroll'), ['Phase error [rad²]', 'Power [dBm]', 'LEOFormer', 'S-WMMSE', 'S-RZF', 'Gain over S-WMMSE', '95% interval', 'η LEOFormer', 'η S-WMMSE'],
    h.z2.map((z, i) => [z.toFixed(1), h.P[i], h.LF[i].toFixed(1), h.WM[i].toFixed(1), h.RZF[i].toFixed(1), pct(h.gain[i]), `${pct(h.glo[i])} to ${pct(h.ghi[i])}`, h.eta[i].toFixed(3), h.etaWM[i].toFixed(3)]));

  // coherence index
  const cis = h.eta, cmin = Math.min(...cis), cmax = Math.max(...cis);
  Charts.heat($('#x-chi'), {
    xs: Z, ys: PW, v: (i, j) => at('eta', Z[i], PW[j]), color: (v) => col(SEQ, (v - cmin) / (cmax - cmin)), fmt: (v) => v.toFixed(2),
    xlabel: 'Phase error variance [rad²]', ylabel: 'Power per satellite [dBm]', xfmt: (v) => v.toFixed(1),
    legend: { min: cmin, max: cmax, fmt: (v) => v.toFixed(2), label: 'Cross-satellite share η' },
  });
  Charts.line($('#x-chil'), {
    x: { min: 0, max: 1.2, ticks: Z, label: 'Phase error variance [rad²]', fmt: (v) => v.toFixed(1), tip: (v) => `${v.toFixed(1)} rad²` },
    y: { min: 0, max: 0.2, label: 'Cross-satellite share η', fmt: (v) => v.toFixed(2), tip: (v) => v.toFixed(3), ticks: [0, 0.05, 0.1, 0.15, 0.2] },
    series: PW.flatMap((P, i) => [
      { name: `LEOFormer, ${P} dBm`, c: PC[i], mk: 'o', xs: Z, ys: Z.map((z) => at('eta', z, P)) },
      { name: `S-WMMSE, ${P} dBm`, c: PC[i], mk: 'x', dash: 'd', xs: Z, ys: Z.map((z) => at('etaWM', z, P)), hideLegend: true },
    ]),
  });
  $('#x-chil .legend').insertAdjacentHTML('beforeend', '<span><svg width="22" height="12"><line x1="1" x2="21" y1="6" y2="6" style="stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4"/></svg>S-WMMSE (dashed)</span>');

  // ------------------------------------------------------------------ Figure 4(a): complexity
  const c = D.cplx;
  const mult = { log: true, min: 2e6, max: 2e10, label: 'Complex multiplications per snapshot', tip: (v) => Charts.sci(v) };
  Charts.line($('#x-cost'), {
    x: mult, y: rateAxis(380, 540),
    series: [
      { ...ST.SWMMSE, name: 'S-WMMSE, 0 to 2,000 iterations', xs: c.wm.f, ys: c.wm.r, mk: 'x' },
      { ...ST.UNF, name: 'Unfolded only, 0 to 8 layers', xs: c.unf.f, ys: c.unf.r },
      { ...ST.LF, name: 'LEOFormer, 0 to 8 layers', xs: c.lf.f, ys: c.lf.r },
    ],
    hline: [{ y: c.wm.r[c.wm.r.length - 1], label: 'S-WMMSE after 2,000 iterations' }],
  });
  tbl($('#t-cost .scroll'), ['Scheme', 'Layers or iterations', 'Complex multiplications', 'Sum rate [bit/s/Hz]'], [
    ...c.lf.L.map((L, i) => ['LEOFormer', L, Charts.sci(c.lf.f[i]), c.lf.r[i].toFixed(1)]),
    ...c.unf.L.map((L, i) => ['Unfolded only', L, Charts.sci(c.unf.f[i]), c.unf.r[i].toFixed(1)]),
    ...c.wm.it.map((n, i) => ['S-WMMSE', n, Charts.sci(c.wm.f[i]), c.wm.r[i].toFixed(1)]),
  ]);
  // S-WMMSE budget
  Charts.line($('#x-budget'), {
    x: { log: true, min: 1, max: 2000, ticks: [1, 3, 10, 30, 100, 300, 1000, 2000], fmt: (v) => v.toLocaleString('en-US'), label: 'S-WMMSE iterations (log scale)', tip: (v) => `${v} iterations` },
    y: rateAxis(380, 540),
    series: [{ ...ST.SWMMSE, xs: c.wm.it.slice(1), ys: c.wm.r.slice(1) }],
    hline: [{ y: c.lf.r[4], label: 'LEOFormer, L = 4', left: true }, { y: c.lf.r[0], label: 'LEOFormer, L = 0', left: true }, { y: c.wm.r[0], label: 'S-RZF start', left: true }],
  });

  // ------------------------------------------------------------------ Figure 4(b): number of users
  const k = D.kgen;
  const kx = { min: 16, max: 64, ticks: k.K, label: 'Number of users', fmt: String, tip: (v) => `${v} users` };
  Charts.line($('#x-load'), { x: kx, y: rateAxis(100, 750), shade: [[14, 20], [60, 66]], series: ['CB', 'SRZF', 'GNN', 'GNN4', 'SWMMSE', 'LF0', 'LF'].map((id) => ser(id, k.K, k[id])) });
  Charts.line($('#x-loadgap'), { x: kx, y: pctAxis(-8, 3, 'Relative to S-WMMSE'), shade: [[14, 20], [60, 66]], series: ['GNN', 'GNN4', 'LF0', 'LF'].map((id) => ser(id, k.K, rel(k[id], k.SWMMSE))), hline: [{ y: 0, label: 'S-WMMSE, 200 iterations' }] });
  tbl($('#t-load .scroll'), ['Users', ...['CB', 'SRZF', 'GNN', 'GNN4', 'SWMMSE', 'LF0', 'LF'].map((id) => ST[id].name), 'LEOFormer vs S-WMMSE, 95% interval'], k.K.map((K, i) => [K, ...['CB', 'SRZF', 'GNN', 'GNN4', 'SWMMSE', 'LF0', 'LF'].map((id) => k[id][i].toFixed(1)), `${k.lo[i].toFixed(2)}% to ${k.hi[i].toFixed(2)}%`]));

  // ------------------------------------------------------------------ tabs
  const tabs = [...document.querySelectorAll('.qtabs [role=tab]')];
  function select(t, focus) {
    tabs.forEach((b) => { const on = b === t; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; $(`#${b.getAttribute('aria-controls')}`).hidden = !on; });
    if (focus) t.focus();
  }
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t));
    t.addEventListener('keydown', (e) => {
      const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!d) return;
      e.preventDefault(); select(tabs[(i + d + tabs.length) % tabs.length], true);
    });
  });

  // ------------------------------------------------------------------ copy buttons
  document.querySelectorAll('.copy').forEach((b) => b.addEventListener('click', async () => {
    const txt = $(`#${b.dataset.copy}`).textContent;
    try { await navigator.clipboard.writeText(txt); b.textContent = 'Copied'; } catch (e) { b.textContent = 'Select and copy'; }
    setTimeout(() => { b.textContent = 'Copy'; }, 1600);
  }));
})();
