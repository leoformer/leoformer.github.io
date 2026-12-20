/* LEOFormer website: the in-browser simulator. A scaled-down copy of Part 1 of leoformer_sim.py: a local
   flat-Earth snapshot of S cooperating LEO satellites and K user terminals (UTs), the statistical beamspace
   channel, user-centric clustering, beam selection, the price-based precoder map (S-MRT and S-RZF) and
   stochastic WMMSE with the shared-factorization update of the letter, plus the ergodic-rate evaluator.
   The trained LEOFormer network is not run here: it is trained to reach S-WMMSE quality in one pass.
   Everything runs in the browser and nothing is sent anywhere. */
const LEO = (() => {
  'use strict';
  const C0 = 299792458, KB = 1.380649e-23;

  // ------------------------------------------------------------------ random numbers (seeded)
  function rng(seed) {
    let a = seed >>> 0;
    const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    let spare = null;
    const n = () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let x, y, r;
      do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0);
      const f = Math.sqrt(-2 * Math.log(r) / r); spare = y * f; return x * f;
    };
    return { u, n };
  }

  // ------------------------------------------------------------------ small complex linear algebra
  // a complex vector or matrix is a Float64Array of interleaved (re, im) values, matrices row-major
  const cz = (n) => new Float64Array(2 * n);
  /** Hermitian positive definite n×n: Cholesky in place (lower), returns log|det| (natural log) */
  function cholLogdet(A, n) {
    let ld = 0;
    for (let j = 0; j < n; j++) {
      let d = A[2 * (j * n + j)];
      for (let k = 0; k < j; k++) { const r = A[2 * (j * n + k)], i = A[2 * (j * n + k) + 1]; d -= r * r + i * i; }
      if (d <= 1e-300) d = 1e-300;
      const L = Math.sqrt(d);
      A[2 * (j * n + j)] = L; A[2 * (j * n + j) + 1] = 0;
      ld += 2 * Math.log(L);
      for (let i = j + 1; i < n; i++) {
        let sr = A[2 * (i * n + j)], si = A[2 * (i * n + j) + 1];
        for (let k = 0; k < j; k++) {
          const ar = A[2 * (i * n + k)], ai = A[2 * (i * n + k) + 1], br = A[2 * (j * n + k)], bi = -A[2 * (j * n + k) + 1];
          sr -= ar * br - ai * bi; si -= ar * bi + ai * br;
        }
        A[2 * (i * n + j)] = sr / L; A[2 * (i * n + j) + 1] = si / L;
      }
    }
    return ld;
  }
  /** general complex solve A X = B (A n×n, B n×m), Gaussian elimination with partial pivoting; A and B are overwritten */
  function solve(A, B, n, m) {
    for (let c = 0; c < n; c++) {
      let p = c, best = -1;
      for (let r = c; r < n; r++) { const v = A[2 * (r * n + c)] ** 2 + A[2 * (r * n + c) + 1] ** 2; if (v > best) { best = v; p = r; } }
      if (p !== c) {
        for (let k = 0; k < n; k++) for (let t = 0; t < 2; t++) { const i1 = 2 * (c * n + k) + t, i2 = 2 * (p * n + k) + t; const x = A[i1]; A[i1] = A[i2]; A[i2] = x; }
        for (let k = 0; k < m; k++) for (let t = 0; t < 2; t++) { const i1 = 2 * (c * m + k) + t, i2 = 2 * (p * m + k) + t; const x = B[i1]; B[i1] = B[i2]; B[i2] = x; }
      }
      const pr = A[2 * (c * n + c)], pi = A[2 * (c * n + c) + 1], den = pr * pr + pi * pi || 1e-300;
      const ir = pr / den, ii = -pi / den;
      for (let r = c + 1; r < n; r++) {
        const ar = A[2 * (r * n + c)], ai = A[2 * (r * n + c) + 1];
        const fr = ar * ir - ai * ii, fi = ar * ii + ai * ir;
        if (fr === 0 && fi === 0) continue;
        for (let k = c; k < n; k++) { const br = A[2 * (c * n + k)], bi = A[2 * (c * n + k) + 1]; A[2 * (r * n + k)] -= fr * br - fi * bi; A[2 * (r * n + k) + 1] -= fr * bi + fi * br; }
        for (let k = 0; k < m; k++) { const br = B[2 * (c * m + k)], bi = B[2 * (c * m + k) + 1]; B[2 * (r * m + k)] -= fr * br - fi * bi; B[2 * (r * m + k) + 1] -= fr * bi + fi * br; }
      }
    }
    for (let c = n - 1; c >= 0; c--) {
      const pr = A[2 * (c * n + c)], pi = A[2 * (c * n + c) + 1], den = pr * pr + pi * pi || 1e-300;
      const ir = pr / den, ii = -pi / den;
      for (let k = 0; k < m; k++) {
        let sr = B[2 * (c * m + k)], si = B[2 * (c * m + k) + 1];
        for (let j = c + 1; j < n; j++) { const ar = A[2 * (c * n + j)], ai = A[2 * (c * n + j) + 1], xr = B[2 * (j * m + k)], xi = B[2 * (j * m + k) + 1]; sr -= ar * xr - ai * xi; si -= ar * xi + ai * xr; }
        B[2 * (c * m + k)] = sr * ir - si * ii; B[2 * (c * m + k) + 1] = sr * ii + si * ir;
      }
    }
    return B;
  }
  /** real symmetric eigen-decomposition by cyclic Jacobi: returns {lam, V} with V column-major eigenvectors (V[k*n + i] = i-th entry of vector k) */
  function jacobi(A, n) {
    const a = Float64Array.from(A), V = new Float64Array(n * n);
    for (let i = 0; i < n; i++) V[i * n + i] = 1;
    for (let sweep = 0; sweep < 30; sweep++) {
      let off = 0, tot = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const v = a[i * n + j] ** 2; tot += v; if (i !== j) off += v; }
      if (off <= 1e-22 * tot) break;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vp = V[p * n + k], vq = V[q * n + k]; V[p * n + k] = c * vp - s * vq; V[q * n + k] = s * vp + c * vq; }
      }
    }
    const lam = new Float64Array(n);
    for (let i = 0; i < n; i++) lam[i] = a[i * n + i];
    return { lam, V };
  }
  /** top-M eigenvectors of a small Hermitian PSD matrix (power iteration with deflation); returns n×M complex */
  function topEig(H, n, M) {
    const A = Float64Array.from(H), out = cz(n * M), vals = [];
    for (let m = 0; m < M; m++) {
      let v = cz(n);
      for (let i = 0; i < n; i++) { v[2 * i] = 1 + 0.1 * i; v[2 * i + 1] = 0.05 * i; }
      let lam = 0;
      for (let it = 0; it < 200; it++) {
        const w = cz(n);
        for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const ar = A[2 * (i * n + j)], ai = A[2 * (i * n + j) + 1]; w[2 * i] += ar * v[2 * j] - ai * v[2 * j + 1]; w[2 * i + 1] += ar * v[2 * j + 1] + ai * v[2 * j]; }
        let nr = 0; for (let i = 0; i < 2 * n; i++) nr += w[i] * w[i];
        nr = Math.sqrt(nr);
        if (nr < 1e-300) break;
        for (let i = 0; i < 2 * n; i++) w[i] /= nr;
        const d = Math.abs(nr - lam); lam = nr; v = w;
        if (d < 1e-12 * nr) break;
      }
      vals.push(lam);
      for (let i = 0; i < n; i++) { out[2 * (i * M + m)] = v[2 * i]; out[2 * (i * M + m) + 1] = v[2 * i + 1]; }
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { // deflate A -= lam v v^H
        const vr = v[2 * i], vi = v[2 * i + 1], wr = v[2 * j], wi = -v[2 * j + 1];
        A[2 * (i * n + j)] -= lam * (vr * wr - vi * wi); A[2 * (i * n + j) + 1] -= lam * (vr * wi + vi * wr);
      }
    }
    return { V: out, vals };
  }

  // ------------------------------------------------------------------ scenario
  const DEF = { fc: 2e9, df: 30e3, nf: 7, h: 550, NTV: 12, NTH: 12, NRV: 2, NRH: 2, B: 24, M: 2, Gt: 6, sf: 4, minEl: 10, nsc: 20 };

  function steer(N, x) { const v = cz(N), s = 1 / Math.sqrt(N); for (let n = 0; n < N; n++) { v[2 * n] = Math.cos(-Math.PI * x * n) * s; v[2 * n + 1] = Math.sin(-Math.PI * x * n) * s; } return v; }
  function kron(a, na, b, nb) { const o = cz(na * nb); for (let i = 0; i < na; i++) for (let j = 0; j < nb; j++) { const ar = a[2 * i], ai = a[2 * i + 1], br = b[2 * j], bi = b[2 * j + 1]; o[2 * (i * nb + j)] = ar * br - ai * bi; o[2 * (i * nb + j) + 1] = ar * bi + ai * br; } return o; }

  /**
   * One snapshot. sats: [{x, y}] ground points of the satellites (km), users: [{x, y, psi}] (km, rad),
   * opts: {Sk, seed}. Returns the sCSI and everything the precoders need.
   */
  function scenario(sats, users, opts = {}) {
    const c = { ...DEF, ...opts };
    const S = sats.length, K = users.length, NR = c.NRV * c.NRH, NT = c.NTV * c.NTH, B = c.B, M = c.M;
    const R = rng(opts.seed || 1);
    const noise = 10 * Math.log10(KB * 290 * c.df) + 30 + c.nf;
    const gamma = new Float64Array(S * K), kap = new Float64Array(S * K), el = new Float64Array(S * K);
    const b = [], Lc = [], Af = [];
    const wv = Array.from({ length: c.NTV }, (_, i) => -1 + 2 * i / c.NTV), wh = Array.from({ length: c.NTH }, (_, i) => -1 + 2 * i / c.NTH);
    for (let s = 0; s < S; s++) for (let k = 0; k < K; k++) {
      const dx = users[k].x - sats[s].x, dy = users[k].y - sats[s].y, dz = -c.h;
      const dist = Math.hypot(dx, dy, dz), ux = dx / dist, uy = dy / dist, uz = dz / dist;
      const e = Math.asin(-uz); el[s * K + k] = e;
      // satellite body frame: x along the velocity (east here), z to nadir, y = z × x = (0, -1, 0)
      const ax = ux, ay = -uy;
      // UT frame: horizontal array rotated by psi
      const ps = users[k].psi, xu = [Math.cos(ps), Math.sin(ps)], yu = [-Math.sin(ps), Math.cos(ps)];
      const bx = -(ux * xu[0] + uy * xu[1]), by = -(ux * yu[0] + uy * yu[1]);
      b[s * K + k] = kron(steer(c.NRV, bx), c.NRV, steer(c.NRH, by), c.NRH);
      // response to the full DFT codebook
      const rv = cz(c.NTV), rh = cz(c.NTH);
      for (let q = 0; q < c.NTV; q++) { let sr = 0, si = 0; for (let n = 0; n < c.NTV; n++) { const ph = -Math.PI * (ax - wv[q]) * n; sr += Math.cos(ph); si += Math.sin(ph); } rv[2 * q] = sr / c.NTV; rv[2 * q + 1] = si / c.NTV; }
      for (let q = 0; q < c.NTH; q++) { let sr = 0, si = 0; for (let n = 0; n < c.NTH; n++) { const ph = -Math.PI * (ay - wh[q]) * n; sr += Math.cos(ph); si += Math.sin(ph); } rh[2 * q] = sr / c.NTH; rh[2 * q + 1] = si / c.NTH; }
      Af[s * K + k] = kron(rv, c.NTV, rh, c.NTH);
      const fspl = 20 * Math.log10(4 * Math.PI * dist * 1e3 * c.fc / C0);
      const atm = 0.1 / Math.max(Math.sin(e), 0.1);
      const gdb = 10 * Math.log10(NT * NR) + c.Gt - fspl - c.sf * R.n() - atm - noise;
      gamma[s * K + k] = e > c.minEl * Math.PI / 180 ? 10 ** (gdb / 10) : 0;
      kap[s * K + k] = 10 ** ((6 + 8 * Math.sin(Math.max(e, 0)) + 1.5 * R.n()) / 10);
      // local scattering covariance from nsc scatterers, then its Cholesky factor
      const Sig = cz(NR * NR);
      for (let p = 0; p < c.nsc; p++) {
        const az = 2 * Math.PI * R.u(), ev = Math.PI / 3 * R.u();
        const a = kron(steer(c.NRV, Math.cos(ev) * Math.cos(az)), c.NRV, steer(c.NRH, Math.cos(ev) * Math.sin(az)), c.NRH);
        for (let i = 0; i < NR; i++) for (let j = 0; j < NR; j++) { Sig[2 * (i * NR + j)] += (a[2 * i] * a[2 * j] + a[2 * i + 1] * a[2 * j + 1]) / c.nsc; Sig[2 * (i * NR + j) + 1] += (a[2 * i + 1] * a[2 * j] - a[2 * i] * a[2 * j + 1]) / c.nsc; }
      }
      for (let i = 0; i < NR; i++) Sig[2 * (i * NR + i)] += 1e-9;
      cholLogdet(Sig, NR);
      for (let i = 0; i < NR; i++) for (let j = i + 1; j < NR; j++) { Sig[2 * (i * NR + j)] = 0; Sig[2 * (i * NR + j) + 1] = 0; }
      Lc[s * K + k] = Sig;
    }
    // user-centric clustering: strongest links first, at most ceil(0.75 K) UTs per satellite
    const Sk = Math.min(c.Sk || 3, S), Ksmax = Math.max(1, Math.ceil(0.75 * K));
    const o = new Uint8Array(S * K), load = new Int32Array(S), need = new Int32Array(K).fill(Sk);
    const order = Array.from({ length: S * K }, (_, i) => i).sort((p, q) => gamma[q] - gamma[p]);
    for (const i of order) { const s = Math.floor(i / K), k = i % K; if (gamma[i] > 0 && need[k] > 0 && load[s] < Ksmax) { o[i] = 1; load[s]++; need[k]--; } }
    // beam selection: the B beams with the largest total gain toward the served UTs; q_{s,k} = their responses
    const beams = [], Q = [];
    for (let s = 0; s < S; s++) {
      const score = new Float64Array(NT);
      for (let k = 0; k < K; k++) if (o[s * K + k]) { const a = Af[s * K + k]; for (let q = 0; q < NT; q++) score[q] += a[2 * q] ** 2 + a[2 * q + 1] ** 2; }
      const idx = Array.from({ length: NT }, (_, i) => i).sort((p, q) => score[q] - score[p]).slice(0, B);
      beams.push(idx);
      for (let k = 0; k < K; k++) { const a = Af[s * K + k], v = cz(B); idx.forEach((q, j) => { v[2 * j] = a[2 * q]; v[2 * j + 1] = a[2 * q + 1]; }); Q[s * K + k] = v; }
    }
    const rho = new Float64Array(S * K), rhot = new Float64Array(S * K);
    for (let i = 0; i < S * K; i++) { rho[i] = kap[i] / (kap[i] + 1) * gamma[i]; rhot[i] = gamma[i] / (kap[i] + 1); }
    return { S, K, NR, B, M, NT, gamma, kap, el, b, Lc, Q, o, beams, rho, rhot, users, sats, P: 1, z2: 0.4, Sk };
  }
  const setPower = (sc, dBm) => { sc.P = 10 ** (dBm / 10); sc.PdBm = dBm; return sc; };
  const setPhase = (sc, z2) => { sc.z2 = z2; return sc; };

  // ------------------------------------------------------------------ channel draws
  /** n draws of hb[s,k] (NR complex) and phase factors ph[s,k] */
  function draw(sc, n, seed) {
    const { S, K, NR } = sc, R = rng(seed), out = [];
    const sd = Math.sqrt(sc.z2);
    for (let t = 0; t < n; t++) {
      const hb = [], ph = new Float64Array(2 * S * K);
      for (let i = 0; i < S * K; i++) {
        const z = cz(NR); for (let a = 0; a < 2 * NR; a++) z[a] = R.n() / Math.SQRT2;
        const L = sc.Lc[i], h = cz(NR), a1 = Math.sqrt(sc.rho[i]), a2 = Math.sqrt(sc.rhot[i]), bb = sc.b[i];
        for (let r = 0; r < NR; r++) {
          let sr = 0, si = 0;
          for (let j = 0; j <= r; j++) { const lr = L[2 * (r * NR + j)], li = L[2 * (r * NR + j) + 1]; sr += lr * z[2 * j] - li * z[2 * j + 1]; si += lr * z[2 * j + 1] + li * z[2 * j]; }
          h[2 * r] = a1 * bb[2 * r] + a2 * sr; h[2 * r + 1] = a1 * bb[2 * r + 1] + a2 * si;
        }
        hb.push(h);
        const th = sd * R.n(); ph[2 * i] = Math.cos(th); ph[2 * i + 1] = Math.sin(th);
      }
      out.push({ hb, ph });
    }
    return out;
  }

  // ------------------------------------------------------------------ precoders in the rank-one form W_{s,k} = z_{s,k} x_{s,k}^T
  /** gains g_{s,k,j} = q_{s,k}^T W_{s,j}: returns gs[s][k] (M complex, desired) and pint[s*K+k] */
  function gains(sc, Wp) {
    const { S, K, M, B } = sc, gs = [], pint = new Float64Array(S * K);
    for (let s = 0; s < S; s++) {
      const row = [];
      for (let k = 0; k < K; k++) {
        const q = sc.Q[s * K + k]; let tot = 0; const gd = cz(M);
        for (let j = 0; j < K; j++) {
          if (!sc.o[s * K + j]) continue;
          const z = Wp.Z[s][j]; let ar = 0, ai = 0;
          for (let bb = 0; bb < B; bb++) { ar += q[2 * bb] * z[2 * bb] - q[2 * bb + 1] * z[2 * bb + 1]; ai += q[2 * bb] * z[2 * bb + 1] + q[2 * bb + 1] * z[2 * bb]; }
          const x = Wp.X[s][j];
          for (let m = 0; m < M; m++) {
            const gr = ar * x[2 * m] - ai * x[2 * m + 1], gi = ar * x[2 * m + 1] + ai * x[2 * m];
            if (j === k) { gd[2 * m] = gr; gd[2 * m + 1] = gi; } else tot += gr * gr + gi * gi;
          }
        }
        row.push(gd); pint[s * K + k] = tot;
      }
      gs.push(row);
    }
    return { gs, pint };
  }

  /** per-satellite eigen-decomposition of Q_s^* diag(c_s) Q_s^T, in the real embedding, plus the projections of every q^*_{s,k} */
  function eigs(sc, c) {
    const { S, K, B } = sc, n = 2 * B, out = [];
    for (let s = 0; s < S; s++) {
      const H = new Float64Array(n * n);
      for (let k = 0; k < K; k++) {
        const w = c[s * K + k]; if (!(w > 0)) continue;
        const q = sc.Q[s * K + k];
        for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) {
          // (q*_i)(q_j) = conj(q_i) q_j
          const ar = q[2 * i], ai = -q[2 * i + 1], br = q[2 * j], bi = q[2 * j + 1];
          const re = w * (ar * br - ai * bi), im = w * (ar * bi + ai * br);
          H[i * n + j] += re; H[(i + B) * n + j + B] += re; H[(i + B) * n + j] += im; H[i * n + j + B] -= im;
        }
      }
      const { lam, V } = jacobi(H, n);
      for (let i = 0; i < n; i++) lam[i] = Math.max(lam[i], 0);
      const P = []; // P[k][a] = e_a · q*_k (real embedding of q* = [Re q; -Im q])
      for (let k = 0; k < K; k++) {
        const q = sc.Q[s * K + k], p = new Float64Array(n);
        for (let a = 0; a < n; a++) { let v = 0; for (let i = 0; i < B; i++) v += V[a * n + i] * q[2 * i] - V[a * n + i + B] * q[2 * i + 1]; p[a] = v; }
        P.push(p);
      }
      out.push({ lam, V, P, n });
    }
    return out;
  }
  /** z_{s,k} = (mu I + A_s)^{-1} q^*_{s,k} from the decomposition */
  function zvec(sc, E, mu, k) {
    const { B } = sc, { lam, V, P, n } = E, z = cz(B);
    for (let a = 0; a < n; a++) { const f = P[k][a] / (lam[a] + mu); if (f === 0) continue; for (let i = 0; i < B; i++) { z[2 * i] += f * V[a * n + i]; z[2 * i + 1] += f * V[a * n + i + B]; } }
    return z;
  }

  /** dominant M right singular vectors of the mean satellite-domain matrix of every UT: t0[s][k] (M complex) */
  function streamInit(sc) {
    const { S, K, NR, M } = sc, t = Array.from({ length: S }, () => Array.from({ length: K }, () => cz(M)));
    const phib = Math.exp(-sc.z2 / 2);
    for (let k = 0; k < K; k++) {
      const G = cz(S * S); // Phi^H Phi, Phi = [phib sqrt(rho) o b]_s (NR×S)
      const cols = [];
      for (let s = 0; s < S; s++) { const f = phib * Math.sqrt(sc.rho[s * K + k]) * sc.o[s * K + k], v = cz(NR); for (let i = 0; i < 2 * NR; i++) v[i] = f * sc.b[s * K + k][i]; cols.push(v); }
      for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) { let sr = 0, si = 0; for (let r = 0; r < NR; r++) { const ar = cols[i][2 * r], ai = -cols[i][2 * r + 1], br = cols[j][2 * r], bi = cols[j][2 * r + 1]; sr += ar * br - ai * bi; si += ar * bi + ai * br; } G[2 * (i * S + j)] = sr; G[2 * (i * S + j) + 1] = si; }
      const { V } = topEig(G, S, Math.min(M, S));
      for (let s = 0; s < S; s++) if (sc.o[s * K + k]) for (let m = 0; m < Math.min(M, S); m++) { t[s][k][2 * m] = V[2 * (s * Math.min(M, S) + m)]; t[s][k][2 * m + 1] = V[2 * (s * Math.min(M, S) + m) + 1]; }
    }
    return t;
  }
  /** the price map: W_{s,k} = (I + Q_s^* Pi_s Q_s^T)^{-1} q^*_{s,k} t_{s,k}^T, scaled to the power budget */
  function priceMap(sc, price, t) {
    const { S, K } = sc, E = eigs(sc, price), Z = [], X = [];
    for (let s = 0; s < S; s++) {
      const zr = [], xr = []; let pw = 0;
      for (let k = 0; k < K; k++) {
        const z = sc.o[s * K + k] ? zvec(sc, E[s], 1, k) : cz(sc.B), x = sc.o[s * K + k] ? Float64Array.from(t[s][k]) : cz(sc.M);
        let nz = 0, nx = 0; for (const v of z) nz += v * v; for (const v of x) nx += v * v; pw += nz * nx;
        zr.push(z); xr.push(x);
      }
      const f = Math.sqrt(sc.P / Math.max(pw, 1e-300));
      xr.forEach((x) => { for (let i = 0; i < x.length; i++) x[i] *= f; });
      Z.push(zr); X.push(xr);
    }
    return { Z, X };
  }
  const anchorPrices = (sc) => {
    const { S, K } = sc, p = new Float64Array(S * K);
    for (let s = 0; s < S; s++) { let Ks = 0; for (let k = 0; k < K; k++) Ks += sc.o[s * K + k]; Ks = Math.max(Ks, 1); for (let k = 0; k < K; k++) p[s * K + k] = sc.P * sc.gamma[s * K + k] / Ks; }
    return p;
  };
  const smrt = (sc) => priceMap(sc, new Float64Array(sc.S * sc.K), streamInit(sc));
  const srzf = (sc) => priceMap(sc, anchorPrices(sc), streamInit(sc));

  // ------------------------------------------------------------------ per-UT matrices for one draw
  /** for UT k and one draw: G (NR×M) and N (NR×NR) */
  function GN(sc, d, g, k) {
    const { S, K, NR, M } = sc, G = cz(NR * M), N = cz(NR * NR);
    for (let i = 0; i < NR; i++) N[2 * (i * NR + i)] = 1;
    for (let s = 0; s < S; s++) {
      const i0 = s * K + k, h = d.hb[i0], p = g.pint[i0];
      if (p > 0) for (let a = 0; a < NR; a++) for (let c = 0; c < NR; c++) { const ar = h[2 * a], ai = h[2 * a + 1], br = h[2 * c], bi = -h[2 * c + 1]; N[2 * (a * NR + c)] += p * (ar * br - ai * bi); N[2 * (a * NR + c) + 1] += p * (ar * bi + ai * br); }
      if (!sc.o[i0]) continue;
      const pr = d.ph[2 * i0], pi = d.ph[2 * i0 + 1], gd = g.gs[s][k];
      for (let a = 0; a < NR; a++) {
        const hr = pr * h[2 * a] - pi * h[2 * a + 1], hi = pr * h[2 * a + 1] + pi * h[2 * a];
        for (let m = 0; m < M; m++) { G[2 * (a * M + m)] += hr * gd[2 * m] - hi * gd[2 * m + 1]; G[2 * (a * M + m) + 1] += hr * gd[2 * m + 1] + hi * gd[2 * m]; }
      }
    }
    return { G, N };
  }
  const addGG = (N, G, NR, M) => { const T = Float64Array.from(N); for (let a = 0; a < NR; a++) for (let c = 0; c < NR; c++) for (let m = 0; m < M; m++) { const ar = G[2 * (a * M + m)], ai = G[2 * (a * M + m) + 1], br = G[2 * (c * M + m)], bi = -G[2 * (c * M + m) + 1]; T[2 * (a * NR + c)] += ar * br - ai * bi; T[2 * (a * NR + c) + 1] += ar * bi + ai * br; } return T; };

  /** ergodic rate of every UT (bit/s/Hz) over the draws */
  function rates(sc, g, draws) {
    const { K, NR, M } = sc, R = new Float64Array(K);
    for (const d of draws) for (let k = 0; k < K; k++) {
      const { G, N } = GN(sc, d, g, k), T = addGG(N, G, NR, M);
      R[k] += (cholLogdet(T, NR) - cholLogdet(Float64Array.from(N), NR)) / Math.LN2;
    }
    for (let k = 0; k < K; k++) R[k] /= draws.length;
    return R;
  }

  // ------------------------------------------------------------------ stochastic WMMSE
  function stats(sc, g, draws) {
    const { S, K, NR, M } = sc, n = draws.length;
    const c = new Float64Array(S * K), Phi = Array.from({ length: K }, () => cz(S * S)), Lam = Array.from({ length: K }, () => cz(S * M));
    let rate = 0;
    for (const d of draws) for (let k = 0; k < K; k++) {
      const { G, N } = GN(sc, d, g, k), T = addGG(N, G, NR, M);
      rate += (cholLogdet(Float64Array.from(T), NR) - cholLogdet(Float64Array.from(N), NR)) / Math.LN2;
      const U = solve(Float64Array.from(T), Float64Array.from(G), NR, M); // T^{-1} G
      const E = cz(M * M); // I - G^H U
      for (let a = 0; a < M; a++) for (let b2 = 0; b2 < M; b2++) { let sr = a === b2 ? 1 : 0, si = 0; for (let r = 0; r < NR; r++) { const gr = G[2 * (r * M + a)], gi = -G[2 * (r * M + a) + 1], ur = U[2 * (r * M + b2)], ui = U[2 * (r * M + b2) + 1]; sr -= gr * ur - gi * ui; si -= gr * ui + gi * ur; } E[2 * (a * M + b2)] = sr; E[2 * (a * M + b2) + 1] = si; }
      for (let a = 0; a < M; a++) for (let b2 = a; b2 < M; b2++) { const r1 = (E[2 * (a * M + b2)] + E[2 * (b2 * M + a)]) / 2, i1 = (E[2 * (a * M + b2) + 1] - E[2 * (b2 * M + a) + 1]) / 2; E[2 * (a * M + b2)] = r1; E[2 * (a * M + b2) + 1] = i1; E[2 * (b2 * M + a)] = r1; E[2 * (b2 * M + a) + 1] = -i1; }
      const I = cz(M * M); for (let a = 0; a < M; a++) I[2 * (a * M + a)] = 1;
      const Om = solve(E, I, M, M);
      const UO = cz(NR * M); // U Om
      for (let r = 0; r < NR; r++) for (let b2 = 0; b2 < M; b2++) { let sr = 0, si = 0; for (let a = 0; a < M; a++) { const ur = U[2 * (r * M + a)], ui = U[2 * (r * M + a) + 1], or = Om[2 * (a * M + b2)], oi = Om[2 * (a * M + b2) + 1]; sr += ur * or - ui * oi; si += ur * oi + ui * or; } UO[2 * (r * M + b2)] = sr; UO[2 * (r * M + b2) + 1] = si; }
      // v_s = (UO)^H h_s and u_s = U^H h_s give h^H UOU h = v_s^H... use w_s = U^H h_s, UOU = U Om U^H, h^H U Om U^H h = w^H Om w
      const w = [], hp = [];
      for (let s = 0; s < S; s++) {
        const i0 = s * K + k, h = d.hb[i0], pr = d.ph[2 * i0], pi = d.ph[2 * i0 + 1];
        const ws = cz(M), hs = cz(M); // U^H h (no phase) and U^H (ph h)
        for (let a = 0; a < M; a++) { let sr = 0, si = 0; for (let r = 0; r < NR; r++) { const ur = U[2 * (r * M + a)], ui = -U[2 * (r * M + a) + 1]; sr += ur * h[2 * r] - ui * h[2 * r + 1]; si += ur * h[2 * r + 1] + ui * h[2 * r]; } ws[2 * a] = sr; ws[2 * a + 1] = si; hs[2 * a] = pr * sr - pi * si; hs[2 * a + 1] = pr * si + pi * sr; }
        w.push(ws); hp.push(hs);
        // c_{s,k} += w^H Om w
        let q = 0; for (let a = 0; a < M; a++) for (let b2 = 0; b2 < M; b2++) { const ar = ws[2 * a], ai = -ws[2 * a + 1], or = Om[2 * (a * M + b2)], oi = Om[2 * (a * M + b2) + 1], br = ws[2 * b2], bi = ws[2 * b2 + 1]; const tr = ar * or - ai * oi, ti = ar * oi + ai * or; q += tr * br - ti * bi; }
        c[i0] += q / n;
        // Lam_k[s,:] += (ph h)^H U Om = hs^H Om
        for (let b2 = 0; b2 < M; b2++) { let sr = 0, si = 0; for (let a = 0; a < M; a++) { const ar = hs[2 * a], ai = -hs[2 * a + 1], or = Om[2 * (a * M + b2)], oi = Om[2 * (a * M + b2) + 1]; sr += ar * or - ai * oi; si += ar * oi + ai * or; } Lam[k][2 * (s * M + b2)] += sr / n; Lam[k][2 * (s * M + b2) + 1] += si / n; }
      }
      // Phi_k[s,t] += (ph_s h_s)^H U Om U^H (ph_t h_t) = hp_s^H Om hp_t
      for (let s = 0; s < S; s++) for (let t2 = 0; t2 < S; t2++) { let sr = 0, si = 0; for (let a = 0; a < M; a++) for (let b2 = 0; b2 < M; b2++) { const ar = hp[s][2 * a], ai = -hp[s][2 * a + 1], or = Om[2 * (a * M + b2)], oi = Om[2 * (a * M + b2) + 1], br = hp[t2][2 * b2], bi = hp[t2][2 * b2 + 1]; const tr = ar * or - ai * oi, ti = ar * oi + ai * or; sr += tr * br - ti * bi; si += tr * bi + ti * br; } Phi[k][2 * (s * S + t2)] += sr / n; Phi[k][2 * (s * S + t2) + 1] += si / n; }
    }
    return { c, Phi, Lam, rate: rate / n };
  }

  /** the structured WMMSE update for multipliers mu: per-satellite power and the combiners X */
  function update(sc, st, E, mu) {
    const { S, K, M } = sc, al = new Float64Array(S * K), zn = new Float64Array(S * K);
    for (let s = 0; s < S; s++) { const { lam, P, n } = E[s]; for (let k = 0; k < K; k++) { if (!sc.o[s * K + k]) continue; let a1 = 0, a2 = 0; const p = P[k]; for (let a = 0; a < n; a++) { const d = 1 / (lam[a] + mu[s]), p2 = p[a] * p[a]; a1 += d * p2; a2 += d * d * p2; } al[s * K + k] = a1; zn[s * K + k] = a2; } }
    const X = Array.from({ length: S }, () => Array.from({ length: K }, () => cz(M))), pw = new Float64Array(S);
    for (let k = 0; k < K; k++) {
      const A = cz(S * S), Bm = cz(S * M);
      for (let s = 0; s < S; s++) {
        const i0 = s * K + k, ka = sc.o[i0] ? al[i0] / Math.max(1 - st.c[i0] * al[i0], 1e-12) : 0;
        A[2 * (s * S + s)] += 1;
        for (let t2 = 0; t2 < S; t2++) { A[2 * (s * S + t2)] += ka * st.Phi[k][2 * (s * S + t2)]; A[2 * (s * S + t2) + 1] += ka * st.Phi[k][2 * (s * S + t2) + 1]; }
        for (let m = 0; m < M; m++) { Bm[2 * (s * M + m)] = ka * st.Lam[k][2 * (s * M + m)]; Bm[2 * (s * M + m) + 1] = ka * st.Lam[k][2 * (s * M + m) + 1]; }
      }
      const Y = solve(A, Bm, S, M);
      for (let s = 0; s < S; s++) {
        const i0 = s * K + k; if (!sc.o[i0]) continue;
        const f = 1 / Math.max(al[i0], 1e-300); let nx = 0;
        for (let m = 0; m < M; m++) { X[s][k][2 * m] = Y[2 * (s * M + m)] * f; X[s][k][2 * m + 1] = Y[2 * (s * M + m) + 1] * f; nx += X[s][k][2 * m] ** 2 + X[s][k][2 * m + 1] ** 2; }
        pw[s] += zn[i0] * nx;
      }
    }
    return { pw, X };
  }

  /** one S-WMMSE iteration from precoder Wp on fixed draws: joint bisection of the per-satellite multipliers, then power rescaling */
  function wmmseStep(sc, Wp, draws, steps = 28) {
    const { S, K } = sc;
    const g = gains(sc, Wp), st = stats(sc, g, draws), E = eigs(sc, st.c);
    const scale = E.map((e) => Math.max(Math.max(...e.lam), 1e-12));
    const lo = scale.map((v) => Math.log(v) - 25), hi = scale.map((v) => Math.log(v) + 12);
    for (let it = 0; it < steps; it++) {
      const mid = lo.map((v, s) => 0.5 * (v + hi[s]));
      const { pw } = update(sc, st, E, mid.map(Math.exp));
      for (let s = 0; s < S; s++) { if (pw[s] > sc.P) lo[s] = mid[s]; else hi[s] = mid[s]; }
    }
    const mu = hi.map(Math.exp), { X } = update(sc, st, E, mu), Z = [];
    for (let s = 0; s < S; s++) {
      const zr = []; let pw = 0;
      for (let k = 0; k < K; k++) { const z = sc.o[s * K + k] ? zvec(sc, E[s], mu[s], k) : cz(sc.B); let nz = 0, nx = 0; for (const v of z) nz += v * v; for (const v of X[s][k]) nx += v * v; pw += nz * nx; zr.push(z); }
      const f = Math.sqrt(sc.P / Math.max(pw, 1e-300)); X[s].forEach((x) => { for (let i = 0; i < x.length; i++) x[i] *= f; });
      Z.push(zr);
    }
    return { W: { Z, X }, obj: st.rate, prices: st.c, mu };
  }

  /** S-WMMSE from S-RZF for iters iterations on nw fixed draws; calls onIter(i, W, obj) if given */
  function swmmse(sc, iters = 40, nw = 32, seed = 99, onIter) {
    const draws = draw(sc, nw, seed);
    let W = srzf(sc), last = null;
    const hist = [];
    for (let i = 0; i < iters; i++) {
      last = wmmseStep(sc, W, draws);
      hist.push(last.obj);
      W = last.W;
      if (onIter) onIter(i, W, last.obj);
    }
    return { W, hist, prices: last ? last.prices : null, mu: last ? last.mu : null };
  }

  /** coherence index: share of each stream's gain not from its strongest satellite, 1 for equal sharing */
  function coherence(sc, g) {
    const { S, K, M } = sc; let sum = 0, cnt = 0;
    const per = new Float64Array(K), share = new Float64Array(S * K);
    for (let k = 0; k < K; k++) {
      let ns = 0, tot = 0; for (let s = 0; s < S; s++) ns += sc.o[s * K + k];
      let pk = 0, ck = 0;
      for (let m = 0; m < M; m++) {
        let mx = 0, t = 0;
        for (let s = 0; s < S; s++) if (sc.o[s * K + k]) { const p = g.gs[s][k][2 * m] ** 2 + g.gs[s][k][2 * m + 1] ** 2; t += p; mx = Math.max(mx, p); share[s * K + k] += p; }
        tot += t;
        if (ns > 1 && t > 0) { const v = (1 - mx / t) / (1 - 1 / ns); sum += v; cnt++; pk += v; ck++; }
      }
      per[k] = ck ? pk / ck : 0;
      for (let s = 0; s < S; s++) share[s * K + k] = tot > 0 ? share[s * K + k] / tot : 0;
    }
    return { chi: cnt ? sum / cnt : 0, per, share };
  }


  /** cross-satellite share eta: the part of the mean desired power E||G_k||_F^2 that comes from cross terms between serving satellites, per UT and averaged over UTs (independent of the stream basis) */
  function crossShare(sc, g, draws) {
    const { S, K, NR, M } = sc, tot = new Float64Array(K), single = new Float64Array(K);
    for (const d of draws) for (let k = 0; k < K; k++) {
      const G = cz(NR * M);
      for (let s = 0; s < S; s++) {
        const i0 = s * K + k; if (!sc.o[i0]) continue;
        const h = d.hb[i0], pr = d.ph[2 * i0], pi = d.ph[2 * i0 + 1], gd = g.gs[s][k];
        for (let a = 0; a < NR; a++) {
          const hr = pr * h[2 * a] - pi * h[2 * a + 1], hi = pr * h[2 * a + 1] + pi * h[2 * a];
          for (let m = 0; m < M; m++) { const re = hr * gd[2 * m] - hi * gd[2 * m + 1], im = hr * gd[2 * m + 1] + hi * gd[2 * m]; G[2 * (a * M + m)] += re; G[2 * (a * M + m) + 1] += im; single[k] += re * re + im * im; }
        }
      }
      for (let i = 0; i < NR * M; i++) tot[k] += G[2 * i] ** 2 + G[2 * i + 1] ** 2;
    }
    const per = new Float64Array(K); let sum = 0, n = 0;
    for (let k = 0; k < K; k++) if (tot[k] > 0) { per[k] = (tot[k] - single[k]) / tot[k]; sum += per[k]; n++; }
    return { eta: n ? sum / n : 0, per };
  }

  /** complex multiplications of the schemes, counted as in Part 7 of the code (one per complex product, Cholesky-like factorizations) */
  function cost(sc, iters, nw) {
    const { S, B, K, NR, M } = sc;
    const mapCost = S * (B ** 3 / 3 + B * B * K + B * K * K);
    const it = mapCost + 28 * S * B * K + nw * K * S * (NR * NR + NR * M) + nw * K * (NR ** 3 / 3);
    return { map: mapCost, wmmse: iters * it };
  }

  return { rng, scenario, setPower, setPhase, draw, gains, rates, smrt, srzf, swmmse, wmmseStep, streamInit, anchorPrices, coherence, crossShare, cost, _t: { cholLogdet, solve, jacobi, topEig } };
})();
if (typeof module !== 'undefined') module.exports = LEO;
