/* LEOFormer website: the simulator, the three "How it works" pictures, and the sweep charts.
   The numbers come from js/engine.js, which runs the channel model and precoders of the letter in the browser. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const { esc } = Charts;
  const UC = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--s6)', 'var(--s7)', 'var(--s8)'];
  const ucol = (k) => UC[k % UC.length];
  const SCH = [
    { id: 'mrt', name: 'S-MRT', c: 'var(--s8)', mk: 'x' },
    { id: 'rzf', name: 'S-RZF', c: 'var(--s3)', mk: 'sq' },
    { id: 'wm', name: 'S-WMMSE', c: 'var(--s2)', mk: 'o', w: 2.6 },
  ];
  const ITERS = 40, NW = 32, NEV = 64;
  const EXT = 650; // map half-width in km
  const DEF = { S: 5, K: 12, Sk: 3, P: 25, z2: 0.4, seed: 7, crowd: 1 };
  let st = { ...DEF };
  let sats = [], users = [], sel = 0, pickS = 0;
  let sc = null, res = null, job = 0;

  // ------------------------------------------------------------------ layout
  function layout(seed, crowd = 1) {
    const R = LEO.rng(seed * 7919 + 3);
    const S = 5, Kmax = 16;
    const a0 = 2 * Math.PI * R.u();
    sats = Array.from({ length: S }, (_, i) => {
      const a = a0 + 2 * Math.PI * i / S + 0.35 * (R.u() - 0.5), r = 330 + 220 * R.u();
      return { x: r * Math.cos(a), y: r * Math.sin(a) };
    });
    users = Array.from({ length: Kmax }, () => {
      const r = 480 * crowd * Math.sqrt(R.u()), a = 2 * Math.PI * R.u();
      return { x: r * Math.cos(a), y: r * Math.sin(a), psi: 2 * Math.PI * R.u() };
    });
  }

  // ------------------------------------------------------------------ controls
  function seg(el, vals, cur, on, fmt = String) {
    el.innerHTML = vals.map((v) => `<button type="button" role="radio" aria-checked="${v === cur}" data-v="${v}"${v === cur ? '' : ' tabindex="-1"'}>${fmt(v)}</button>`).join('');
    el.onclick = (e) => { const b = e.target.closest('button'); if (b && !b.disabled) on(+b.dataset.v); };
  }
  function controls() {
    seg($('#s-seg'), [2, 3, 4, 5], st.S, (v) => { st.S = v; st.Sk = Math.min(st.Sk, v); pickS = Math.min(pickS, v - 1); controls(); rebuild(); });
    seg($('#k-seg'), [4, 8, 12, 16], st.K, (v) => { st.K = v; sel = Math.min(sel, v - 1); controls(); rebuild(); });
    seg($('#sk-seg'), [2, 3, 4], st.Sk, (v) => { if (v <= st.S) { st.Sk = v; controls(); rebuild(); } });
    [...$('#sk-seg').children].forEach((b) => { b.disabled = +b.dataset.v > st.S; });
    $('#pw').value = st.P; $('#pw-out').textContent = `${st.P} dBm`;
    $('#ph').value = st.z2; $('#ph-out').textContent = `${st.z2.toFixed(1)} rad²`;
    $('#pick').innerHTML = Array.from({ length: st.S }, (_, s) => `<button type="button" aria-pressed="${s === pickS}" data-s="${s}">S${s + 1}</button>`).join('');
  }
  $('#pick').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; pickS = +b.dataset.s; controls(); drawHow(); };
  $('#pw').oninput = () => { st.P = +$('#pw').value; $('#pw-out').textContent = `${st.P} dBm`; schedule(false); };
  $('#ph').oninput = () => { st.z2 = +$('#ph').value; $('#ph-out').textContent = `${st.z2.toFixed(1)} rad²`; schedule(false); };
  $('#again').onclick = () => { st.seed++; layout(st.seed, st.crowd); rebuild(); };
  $('#reset').onclick = () => { st = { ...DEF }; sel = 0; pickS = 0; layout(st.seed); controls(); rebuild(); };
  $('#presets').onclick = (e) => {
    const b = e.target.closest('button'); if (!b) return;
    const p = b.dataset.p;
    st = { ...DEF, seed: st.seed };
    if (p === 'crowd') { st.K = 16; st.crowd = 0.35; }
    if (p === 'sync') st.z2 = 1.2;
    if (p === 'high') st.P = 45;
    if (p === 'light') st.K = 4;
    layout(st.seed, st.crowd); sel = 0; controls(); rebuild();
  };

  // ------------------------------------------------------------------ computing
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  function build() {
    sc = LEO.scenario(sats.slice(0, st.S), users.slice(0, st.K), { Sk: st.Sk, seed: 11 });
  }
  function quick() {
    LEO.setPower(sc, st.P); LEO.setPhase(sc, st.z2);
    const ev = LEO.draw(sc, NEV, 4321);
    const out = { ev, sc };
    for (const [id, f] of [['mrt', LEO.smrt], ['rzf', LEO.srzf]]) {
      const g = LEO.gains(sc, f(sc)), r = LEO.rates(sc, g, ev), c = LEO.coherence(sc, g);
      out[id] = { r, sum: sum(r), min: Math.min(...r), chi: LEO.crossShare(sc, g, ev).eta, share: c.share };
    }
    return out;
  }
  let timer = 0;
  function schedule(geom) {
    clearTimeout(timer);
    job++;
    timer = setTimeout(() => (geom ? rebuild() : run()), geom ? 90 : 60);
  }
  function rebuild() { build(); run(); }
  function run() {
    const my = ++job;
    res = quick();
    res.wm = null;
    drawMap(); drawStats(); drawClose(); drawHow();
    const bar = $('#stats-bar'); bar.classList.add('on'); bar.firstElementChild.style.width = '0%';
    $('#stats-note').textContent = 'S-WMMSE running…';
    const draws = LEO.draw(sc, NW, 99);
    let W = LEO.srzf(sc), it = 0, last = null;
    const hist = [];
    const step = () => {
      if (my !== job) return;
      const t0 = performance.now();
      while (it < ITERS && performance.now() - t0 < 30) { last = LEO.wmmseStep(sc, W, draws); hist.push(last.obj); W = last.W; it++; }
      bar.firstElementChild.style.width = `${(100 * it / ITERS).toFixed(0)}%`;
      if (it < ITERS) { setTimeout(step, 0); return; }
      const g = LEO.gains(sc, W), r = LEO.rates(sc, g, res.ev), c = LEO.coherence(sc, g);
      hist.push(sum(LEO.rates(sc, g, draws)));
      res.wm = { r, sum: sum(r), min: Math.min(...r), chi: LEO.crossShare(sc, g, res.ev).eta, share: c.share, hist, prices: last.prices, mu: last.mu };
      bar.classList.remove('on');
      let un = 0; for (let k = 0; k < st.K; k++) { let n = 0; for (let i = 0; i < st.S; i++) n += sc.o[i * st.K + k]; if (!n) un++; }
      $('#stats-note').textContent = `${st.S} satellites, ${st.K} users, ${st.P} dBm, ${st.z2.toFixed(1)} rad²${un ? `. ${un} user${un > 1 ? 's get' : ' gets'} no satellite: each satellite serves at most three quarters of the users` : ''}`;
      drawMap(); drawStats(); drawClose(); drawHow(); drawIter();
    };
    setTimeout(step, 0);
  }

  // ------------------------------------------------------------------ map
  const px = (v) => 200 + v * 200 / EXT;
  const km = (p) => (p - 200) * EXT / 200;
  const satIcon = (s) => `<g class="sat" data-s="${s}" tabindex="0" role="button" aria-label="Satellite ${s + 1}"><circle class="hit" r="18"/><rect class="panel" x="-17" y="-4" width="11" height="8"/><rect class="panel" x="6" y="-4" width="11" height="8"/><rect class="body" x="-6" y="-6" width="12" height="12" rx="2"/><text class="t ink" x="0" y="-12" text-anchor="middle">S${s + 1}</text></g>`;
  function drawMap() {
    const svg = $('#sky');
    svg.setAttribute('viewBox', '0 0 400 400');
    let s = '';
    for (const r of [250, 500, 750]) s += `<circle class="ring" cx="200" cy="200" r="${r * 200 / EXT}"/>`;
    s += `<text class="t" x="${px(500) + 4}" y="196">500 km</text>`;
    const share = res && (res.wm ? res.wm.share : res.rzf.share);
    for (let k = 0; k < st.K; k++) for (let i = 0; i < st.S; i++) {
      if (!sc.o[i * st.K + k]) continue;
      const w = share ? 1 + 7 * share[i * st.K + k] : 1.5;
      s += `<line class="lnk" style="stroke:${ucol(k)};stroke-opacity:${k === sel ? 0.9 : 0.45}" stroke-width="${w.toFixed(1)}" x1="${px(sats[i].x).toFixed(1)}" y1="${px(-sats[i].y).toFixed(1)}" x2="${px(users[k].x).toFixed(1)}" y2="${px(-users[k].y).toFixed(1)}"/>`;
    }
    for (let i = 0; i < st.S; i++) s += `<g transform="translate(${px(sats[i].x).toFixed(1)} ${px(-sats[i].y).toFixed(1)})">${satIcon(i)}</g>`;
    for (let k = 0; k < st.K; k++) s += `<g class="ut${k === sel ? ' on' : ''}" data-k="${k}" tabindex="0" role="button" aria-label="User ${k + 1}" transform="translate(${px(users[k].x).toFixed(1)} ${px(-users[k].y).toFixed(1)})"><circle class="hit" r="14"/>${k === sel ? '<circle class="halo" r="12.5"/>' : ''}<circle class="disc" r="9" style="fill:${ucol(k)}"/><text class="lab" y="3.8" text-anchor="middle">${k + 1}</text></g>`;
    svg.innerHTML = s;
  }
  // dragging and keys
  let drag = null;
  const sky = $('#sky');
  const pt = (e) => { const r = sky.getBoundingClientRect(); return [(e.clientX - r.left) * 400 / r.width, (e.clientY - r.top) * 400 / r.height]; };
  const clampKm = (v) => Math.max(-EXT + 20, Math.min(EXT - 20, v));
  function moveTo(t, x, y) {
    const o = t.kind === 's' ? sats[t.i] : users[t.i];
    o.x = clampKm(x); o.y = clampKm(y);
    build(); res = quick(); res.wm = null; job++;
    drawMap(); drawStats(); drawClose(); drawHow();
  }
  sky.addEventListener('pointerdown', (e) => {
    const g = e.target.closest('.sat, .ut'); if (!g) return;
    const t = g.classList.contains('sat') ? { kind: 's', i: +g.dataset.s } : { kind: 'u', i: +g.dataset.k };
    if (t.kind === 'u') { sel = t.i; }
    drag = { ...t, moved: false };
    sky.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  let rafQ = false, lastPt = null;
  sky.addEventListener('pointermove', (e) => {
    if (!drag) return;
    lastPt = pt(e); drag.moved = true;
    if (rafQ) return; rafQ = true;
    requestAnimationFrame(() => { rafQ = false; if (drag && lastPt) moveTo(drag, km(lastPt[0]), -km(lastPt[1])); });
  });
  const end = () => { if (!drag) return; const moved = drag.moved; drag = null; if (moved) schedule(false); else { drawMap(); drawClose(); } };
  sky.addEventListener('pointerup', end); sky.addEventListener('pointercancel', end);
  sky.addEventListener('keydown', (e) => {
    const g = e.target.closest('.sat, .ut'); if (!g) return;
    const d = { ArrowLeft: [-25, 0], ArrowRight: [25, 0], ArrowUp: [0, 25], ArrowDown: [0, -25] }[e.key];
    if (!d) { if (e.key === 'Enter' && g.classList.contains('ut')) { sel = +g.dataset.k; drawMap(); drawClose(); } return; }
    e.preventDefault();
    const t = g.classList.contains('sat') ? { kind: 's', i: +g.dataset.s } : { kind: 'u', i: +g.dataset.k };
    const o = t.kind === 's' ? sats[t.i] : users[t.i];
    moveTo(t, o.x + d[0], o.y + d[1]);
    const again = sky.querySelector(t.kind === 's' ? `.sat[data-s="${t.i}"]` : `.ut[data-k="${t.i}"]`); if (again) again.focus();
    schedule(false);
  });

  // ------------------------------------------------------------------ the table and the close-up
  const f1 = (v) => v.toFixed(v >= 100 ? 0 : 1);
  function drawStats() {
    const rows = SCH.map((x) => [x, res[x.id]]);
    const best = Math.max(...rows.map(([, r]) => (r ? r.sum : -1)));
    const cost = LEO.cost(sc, ITERS, NW);
    $('#stats-tbl tbody').innerHTML = rows.map(([x, r]) => {
      const c = x.id === 'wm' ? `${Charts.sci(cost.wmmse)} (${ITERS} iterations)` : Charts.sci(cost.map);
      if (!r) return `<tr><td><span class="key" style="background:${x.c}"></span>${x.name}</td><td class="num busy" colspan="3">running…</td><td class="num">${c}</td></tr>`;
      return `<tr><td><span class="key" style="background:${x.c}"></span>${x.name}</td><td class="num${r.sum === best ? ' best' : ''}">${f1(r.sum)} bit/s/Hz</td><td class="num">${r.min.toFixed(2)}</td><td class="num">${(Math.abs(r.chi) < 0.005 ? 0 : r.chi).toFixed(2)}</td><td class="num">${c}</td></tr>`;
    }).join('');
  }
  function drawClose() {
    const svg = $('#close'), k = sel, K = st.K, S = st.S;
    svg.setAttribute('viewBox', '0 0 400 400');
    $('#close-title').textContent = `User ${k + 1} up close`;
    const srv = Array.from({ length: S }, (_, i) => i).filter((i) => sc.o[i * K + k]);
    const shares = (id) => (res[id] ? srv.map((i) => res[id].share[i * K + k]) : null);
    const A = shares('rzf'), B = shares('wm');
    const x0 = 70, x1 = 380, y0 = 40, y1 = 330, bw = (x1 - x0) / Math.max(srv.length, 1);
    let s = '';
    for (const t of [0, 0.25, 0.5, 0.75, 1]) { const y = y1 - t * (y1 - y0); s += `<line class="gl" x1="${x0}" x2="${x1}" y1="${y}" y2="${y}"/><text class="t" x="${x0 - 8}" y="${y + 4}" text-anchor="end">${Math.round(t * 100)}%</text>`; }
    srv.forEach((i, j) => {
      const cx = x0 + (j + 0.5) * bw, w = Math.min(46, bw * 0.32);
      if (A) s += `<rect style="fill:var(--s3)" x="${(cx - w - 2).toFixed(1)}" width="${w.toFixed(1)}" y="${(y1 - A[j] * (y1 - y0)).toFixed(1)}" height="${(A[j] * (y1 - y0)).toFixed(1)}" rx="3"/>`;
      if (B) s += `<rect style="fill:var(--s2)" x="${(cx + 2).toFixed(1)}" width="${w.toFixed(1)}" y="${(y1 - B[j] * (y1 - y0)).toFixed(1)}" height="${(B[j] * (y1 - y0)).toFixed(1)}" rx="3"/>`;
      s += `<text class="t ink" x="${cx.toFixed(1)}" y="${y1 + 20}" text-anchor="middle">S${i + 1}</text>`;
      const d = Math.hypot(users[k].x - sats[i].x, users[k].y - sats[i].y, 550);
      s += `<text class="t" x="${cx.toFixed(1)}" y="${y1 + 36}" text-anchor="middle">${Math.round(d)} km</text>`;
    });
    s += `<text class="t" x="${x0}" y="22">Share of this user's signal from each satellite</text>`;
    s += `<rect x="${x0}" y="372" width="12" height="12" rx="3" style="fill:var(--s3)"/><text class="t" x="${x0 + 18}" y="382">S-RZF</text><rect x="${x0 + 90}" y="372" width="12" height="12" rx="3" style="fill:var(--s2)"/><text class="t" x="${x0 + 108}" y="382">S-WMMSE</text>`;
    svg.innerHTML = s;
    const rd = (id) => (res[id] ? res[id].r[k].toFixed(2) : '…');
    let txt = `User ${k + 1} gets ${rd('wm')} bit/s/Hz with S-WMMSE, ${rd('rzf')} with S-RZF and ${rd('mrt')} with S-MRT.`;
    if (B && srv.length > 1) { const j = B.indexOf(Math.max(...B)); txt += ` S${srv[j] + 1} delivers ${Math.round(100 * B[j])}% of its signal.`; }
    $('#close-read').textContent = txt;
    $('#close-note').textContent = 'Tap another user on the map';
  }

  // ------------------------------------------------------------------ How it works
  function leakage() {
    // c_{k,j} = log10(1 + sum_{s in S_j} P beta_{s,k} |q_{s,k}^T q_{s,j}^*|^2 / (K_s ||q_{s,j}||^2))
    const { S, K, B } = sc, Ks = Array.from({ length: S }, (_, s) => { let n = 0; for (let k = 0; k < K; k++) n += sc.o[s * K + k]; return Math.max(n, 1); });
    const C = [];
    for (let k = 0; k < K; k++) for (let j = 0; j < K; j++) {
      if (j === k) continue;
      let v = 0;
      for (let s = 0; s < S; s++) {
        if (!sc.o[s * K + j]) continue;
        const a = sc.Q[s * K + k], b = sc.Q[s * K + j];
        let re = 0, im = 0, nb = 0;
        for (let i = 0; i < B; i++) { re += a[2 * i] * b[2 * i] + a[2 * i + 1] * b[2 * i + 1]; im += a[2 * i + 1] * b[2 * i] - a[2 * i] * b[2 * i + 1]; nb += b[2 * i] ** 2 + b[2 * i + 1] ** 2; }
        v += sc.P * sc.gamma[s * K + k] * (re * re + im * im) / (Ks[s] * Math.max(nb, 1e-30));
      }
      C.push({ k, j, c: Math.log10(1 + v) });
    }
    return C;
  }
  function drawHow() {
    if (!sc) return;
    const { S, K } = sc;
    // 1. graph
    {
      const svg = $('#graph'); svg.setAttribute('viewBox', '0 0 300 300');
      const sx = (i) => 30 + (i + 0.5) * 240 / S, sy = 50;
      const order = Array.from({ length: K }, (_, k) => k).sort((a, b) => users[a].x - users[b].x);
      const pos = []; order.forEach((k, r) => { pos[k] = 20 + (r + 0.5) * 260 / K; });
      const uy = 210;
      let s = '';
      for (let i = 0; i < S; i++) for (let k = 0; k < K; k++) if (sc.gamma[i * K + k] > 0) s += `<line class="edge${sc.o[i * K + k] ? ' srv' : ''}" x1="${sx(i).toFixed(1)}" y1="${sy}" x2="${pos[k].toFixed(1)}" y2="${uy}"/>`;
      const L = leakage(), mx = Math.max(...L.map((l) => l.c), 1e-9), seen = new Set();
      L.sort((a, b) => b.c - a.c).forEach((l) => {
        const key = Math.min(l.k, l.j) * 100 + Math.max(l.k, l.j); if (seen.has(key)) return; seen.add(key);
        if (l.c < 0.35 * mx) return;
        const a = pos[l.k], b = pos[l.j], h = 12 + Math.abs(a - b) * 0.35;
        s += `<path class="leak" stroke-width="${(1 + 3.5 * l.c / mx).toFixed(1)}" stroke-opacity="${(0.3 + 0.6 * l.c / mx).toFixed(2)}" d="M${a.toFixed(1)} ${uy + 8} Q${((a + b) / 2).toFixed(1)} ${(uy + 8 + h).toFixed(1)} ${b.toFixed(1)} ${uy + 8}"/>`;
      });
      for (let i = 0; i < S; i++) s += `<rect class="node-s" x="${(sx(i) - 9).toFixed(1)}" y="${sy - 9}" width="18" height="18" rx="4"/><text class="t ink" x="${sx(i).toFixed(1)}" y="${sy - 15}" text-anchor="middle">S${i + 1}</text>`;
      for (let k = 0; k < K; k++) s += `<circle class="node-u" cx="${pos[k].toFixed(1)}" cy="${uy}" r="7" style="fill:${ucol(k)}"/>`;
      s += `<text class="t" x="150" y="${uy - 16}" text-anchor="middle"></text><text class="t" x="20" y="290">Users, west to east</text>`;
      svg.innerHTML = s;
    }
    // 2. prices of the picked satellite: zero-forcing anchor vs optimized (c / mu)
    {
      const svg = $('#prices'); svg.setAttribute('viewBox', '0 0 300 300');
      const s0 = Math.min(pickS, S - 1), ks = Array.from({ length: K }, (_, k) => k).filter((k) => sc.o[s0 * K + k]);
      const anc = LEO.anchorPrices(sc);
      const A = ks.map((k) => anc[s0 * K + k]);
      const Bv = res && res.wm ? ks.map((k) => res.wm.prices[s0 * K + k] / res.wm.mu[s0]) : null;
      const all = [...A, ...(Bv || [])].filter((v) => v > 0);
      let s = '';
      if (!ks.length) s = '<text class="t" x="150" y="150" text-anchor="middle">This satellite serves no user</text>';
      else {
        const lo = Math.floor(Math.log10(Math.min(...all))), hi = Math.ceil(Math.log10(Math.max(...all)));
        const y = (v) => 250 - (Math.log10(Math.max(v, 10 ** lo)) - lo) / Math.max(hi - lo, 1) * 210;
        for (let e = lo; e <= hi; e++) s += `<line class="gl" x1="44" x2="292" y1="${y(10 ** e).toFixed(1)}" y2="${y(10 ** e).toFixed(1)}"/><text class="t" x="38" y="${(y(10 ** e) + 4).toFixed(1)}" text-anchor="end">${Charts.pow10(10 ** e)}</text>`;
        const bw = 248 / ks.length;
        ks.forEach((k, i) => {
          const cx = 44 + (i + 0.5) * bw, w = Math.max(2, Math.min(12, bw * 0.34));
          s += `<rect class="barA" x="${(cx - w - 1).toFixed(1)}" width="${w.toFixed(1)}" y="${y(A[i]).toFixed(1)}" height="${(250 - y(A[i])).toFixed(1)}" rx="2"/>`;
          if (Bv) s += `<rect class="barB" x="${(cx + 1).toFixed(1)}" width="${w.toFixed(1)}" y="${y(Bv[i]).toFixed(1)}" height="${(250 - y(Bv[i])).toFixed(1)}" rx="2"/>`;
          s += `<circle cx="${cx.toFixed(1)}" cy="266" r="5" style="fill:${ucol(k)}"/>`;
        });
        s += `<text class="t ink" x="44" y="20">Prices of S${s0 + 1} toward its users</text>`;
        s += `<text class="t" x="44" y="292">${Bv ? '' : 'optimizing…'}</text>`;
      }
      svg.innerHTML = s;
    }
    // 3. refinement curve
    {
      const svg = $('#refine'); svg.setAttribute('viewBox', '0 0 300 300');
      let s = '';
      if (res && res.wm) {
        const h = res.wm.hist, lo = h[0], hi = Math.max(...h), n = h.length - 1;
        const X = (i) => 44 + i / n * 244, Y = (v) => 250 - (v - lo) / Math.max(hi - lo, 1e-9) * 200;
        for (const t of Charts.niceTicks(lo, hi, 4)) s += `<line class="gl" x1="44" x2="288" y1="${Y(t).toFixed(1)}" y2="${Y(t).toFixed(1)}"/><text class="t" x="38" y="${(Y(t) + 4).toFixed(1)}" text-anchor="end">${Math.round(t)}</text>`;
        s += `<rect x="${X(0)}" y="40" width="${(X(4) - X(0)).toFixed(1)}" height="210" style="fill:var(--s2);fill-opacity:0.1"/><text class="t" x="${(X(2)).toFixed(1)}" y="34" text-anchor="middle">4 layers</text>`;
        s += `<path class="ln" style="stroke:var(--s2)" d="${h.map((v, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join('')}"/>`;
        for (let i = 0; i <= 4 && i <= n; i++) s += `<circle cx="${X(i).toFixed(1)}" cy="${Y(h[i]).toFixed(1)}" r="3.6" style="fill:var(--s2);stroke:var(--card);stroke-width:1.5"/>`;
        s += `<line class="ref" x1="44" x2="288" y1="${Y(hi).toFixed(1)}" y2="${Y(hi).toFixed(1)}"/>`;
        s += `<text class="t" x="166" y="278" text-anchor="middle">Refinement steps from S-RZF</text><text class="t" transform="translate(12 145) rotate(-90)" text-anchor="middle">Sum rate [bit/s/Hz]</text>`;
      } else s = '<text class="t" x="150" y="150" text-anchor="middle">optimizing…</text>';
      svg.innerHTML = s;
    }
  }

  // ------------------------------------------------------------------ sweep and convergence charts
  const rateAxis = (lo, hi) => ({ min: lo, max: hi, label: 'Sum rate [bit/s/Hz]', fmt: (v) => Math.round(v).toLocaleString('en-US'), tip: (v) => `${v.toFixed(1)} bit/s/Hz` });
  function drawIter() {
    if (!res || !res.wm) return;
    const h = res.wm.hist, xs = h.map((_, i) => i);
    const lo = Math.min(h[0], res.mrt.sum) * 0.95, hi = Math.max(...h) * 1.03;
    Charts.line($('#sw-it'), {
      x: { min: 0, max: h.length - 1, label: 'Iteration', ticks: Charts.niceTicks(0, h.length - 1, 5), tip: (v) => `Iteration ${v}` },
      y: rateAxis(lo, hi),
      series: [{ name: 'S-WMMSE, on its own channel draws', c: 'var(--s2)', xs, ys: h, w: 2.4 }],
      hline: [{ y: res.rzf.sum, label: 'S-RZF' }, { y: res.mrt.sum, label: 'S-MRT' }],
    });
  }
  const PS = [5, 10, 15, 20, 25, 30, 35, 40, 45];
  let sweepData = null, sweepJob = 0;
  function drawSweep() {
    const d = sweepData || { mrt: [], rzf: [], wm: [] };
    const all = [...d.mrt, ...d.rzf, ...d.wm].filter(Charts.fin);
    const hi = all.length ? Math.max(...all) * 1.06 : 100;
    Charts.line($('#sw-p'), {
      x: { min: 5, max: 45, ticks: PS, label: 'Power per satellite [dBm]', tip: (v) => `${v} dBm` },
      y: rateAxis(0, hi),
      series: SCH.map((x) => ({ name: x.name, c: x.c, mk: x.mk, w: x.w, xs: PS, ys: d[x.id] })),
    });
  }
  $('#sweep-run').onclick = () => {
    const my = ++sweepJob, bar = $('#sweep-bar');
    sweepData = { mrt: PS.map(() => NaN), rzf: PS.map(() => NaN), wm: PS.map(() => NaN) };
    bar.classList.add('on'); bar.firstElementChild.style.width = '0%';
    $('#sweep-run').textContent = 'Running…';
    const base = LEO.scenario(sats.slice(0, st.S), users.slice(0, st.K), { Sk: st.Sk, seed: 11 });
    let pi = 0, it = 0, W = null, draws = null, ev = null;
    const IT = 30;
    const step = () => {
      if (my !== sweepJob) return;
      const t0 = performance.now();
      while (pi < PS.length && performance.now() - t0 < 30) {
        if (it === 0) {
          LEO.setPower(base, PS[pi]); LEO.setPhase(base, st.z2);
          ev = LEO.draw(base, NEV, 4321); draws = LEO.draw(base, 24, 99);
          sweepData.mrt[pi] = sum(LEO.rates(base, LEO.gains(base, LEO.smrt(base)), ev));
          sweepData.rzf[pi] = sum(LEO.rates(base, LEO.gains(base, LEO.srzf(base)), ev));
          W = LEO.srzf(base);
        }
        W = LEO.wmmseStep(base, W, draws).W; it++;
        if (it === IT) { sweepData.wm[pi] = sum(LEO.rates(base, LEO.gains(base, W), ev)); it = 0; pi++; drawSweep(); }
      }
      bar.firstElementChild.style.width = `${(100 * (pi * IT + it) / (PS.length * IT)).toFixed(0)}%`;
      if (pi < PS.length) setTimeout(step, 0);
      else { bar.classList.remove('on'); $('#sweep-run').textContent = 'Run the power sweep again'; }
    };
    drawSweep();
    setTimeout(step, 0);
  };

  // ------------------------------------------------------------------ start
  layout(st.seed);
  controls();
  drawSweep();
  rebuild();
  // run the power sweep once when its card comes into view
  new IntersectionObserver((es, ob) => { if (es.some((e) => e.isIntersecting)) { ob.disconnect(); setTimeout(() => { if (!sweepData) $('#sweep-run').click(); }, 400); } }, { rootMargin: '200px' }).observe($('.card.sweep'));
})();
