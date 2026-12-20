#!/usr/bin/env python3
"""
LEOFormer: graph transformer-empowered ergodic beamspace precoding for cooperative LEO satellites.
Complete simulation code behind every figure of the letter (single file).

Contents
  Part 1  constellation geometry, sCSI beamspace channels, clustering, beam selection,
          classical precoders (codebook BF, S-MRT, S-RZF), stochastic WMMSE and the
          ergodic-rate evaluator (numpy)
  Part 2  snapshot pools for training and testing
  Part 3  classical benchmark sweeps
  Part 4  LEOFormer and the GNN baseline: features, heterogeneous graph transformer,
          price map and unfolded stochastic WMMSE layers (JAX)
  Part 5  unsupervised end-to-end training on the ergodic rate
  Part 6  evaluation of the trained models on the common test snapshots
  Part 7  complexity counts (complex multiplications per snapshot)
  Part 8  pgfplots data tables and TikZ figure files

Pipeline (each step writes pickles in the working directory):
  python leoformer_sim.py pool 1600 200
  python leoformer_sim.py train --mode gt  --L 0 --steps 1500 --bs 16 --lr 1e-3 --out m_gt_L0.pkl
  python leoformer_sim.py train --mode gnn --L 0 --steps 1500 --bs 16 --lr 1e-3 --out m_gnn_L0.pkl
  python leoformer_sim.py train --mode gt  --L 4 --steps 600 --bs 12 --lr 3e-4 --init m_gt_L0.pkl --out m_gt_L4.pkl
  python leoformer_sim.py train --mode gt  --L 4 --enc 0 --steps 250 --bs 12 --lr 5e-3 --out m_unf_L4.pkl
  python leoformer_sim.py bench psweepA 5,10,15,20,25     (power sweep, one process per chunk,
  python leoformer_sim.py bench psweepB 30,35,40,45       any split of the power list works)
  python leoformer_sim.py bench heatA 0.0,0.2,0.4,0.6     (synchronization grid, any split works)
  python leoformer_sim.py bench heatB 0.8,1.0,1.2
  python leoformer_sim.py bench kgen                      (load sweep, also writes pool_K*.pkl)
  python leoformer_sim.py eval psweep        (then: cplx, heat, kgen)
  python leoformer_sim.py figs ../paper

Requirements: python 3.10+, numpy, jax, optax.
"""
import os, sys, glob, time, json, pickle, argparse
import numpy as np
import jax
import jax.numpy as jnp
import optax

M = 2   # streams per UT


# ============================================================================================
# Part 1: constellation, sCSI beamspace channel, classical precoders and stochastic WMMSE (numpy)
# ============================================================================================
C0 = 299792458.0
RE = 6371e3
KB = 1.380649e-23


class Cfg:
    def __init__(self, **kw):
        self.fc = 2e9; self.df = 30e3; self.nf_db = 7.0; self.temp = 290.0
        self.radius = 500e3; self.K = 40; self.Ksmax = 30; self.S = 6
        self.Sk = 3; self.B = 64; self.M = 2
        self.Gt_db = 6.0; self.Gr_db = 0.0
        self.NTV = 24; self.NTH = 24; self.NRV = 2; self.NRH = 2
        self.zeta2 = 0.4; self.h = 550e3; self.planes = 72
        self.per_plane = 22; self.inc = 53.0; self.F = 17
        self.PdBm = 25.0; self.sf_std = 4.0; self.kappa_off = 0.0
        self.min_el = 10.0
        for k, v in kw.items():
            setattr(self, k, v)

    @property
    def NT(self):
        return self.NTV * self.NTH

    @property
    def NR(self):
        return self.NRV * self.NRH

    @property
    def noise_dbm(self):
        return 10 * np.log10(KB * self.temp * self.df) + 30 + self.nf_db


def steer(N, x):
    n = np.arange(N)
    return np.exp(-1j * np.pi * np.asarray(x)[..., None] * n) / np.sqrt(N)


def walker(cfg, phase0=0.0):
    P, Q = cfg.planes, cfg.per_plane
    T = P * Q
    r = RE + cfg.h
    inc = np.deg2rad(cfg.inc)
    p = np.repeat(np.arange(P), Q)
    q = np.tile(np.arange(Q), P)
    raan = 2 * np.pi * p / P
    M = 2 * np.pi * q / Q + 2 * np.pi * cfg.F * p / T + phase0
    x, y = r * np.cos(M), r * np.sin(M)
    vx, vy = -np.sin(M), np.cos(M)
    ci, si = np.cos(inc), np.sin(inc)
    cO, sO = np.cos(raan), np.sin(raan)
    pos = np.stack([x * cO - y * ci * sO, x * sO + y * ci * cO, y * si], -1)
    vel = np.stack([vx * cO - vy * ci * sO, vx * sO + vy * ci * cO, vy * si], -1)
    return pos, vel


def ecef(lat, lon, r=RE):
    return r * np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def dest(lat1, lon1, dist, brg):
    d = dist / RE
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(lat1),
                             np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return lat2, lon2


def gen_scenario(cfg, rng, Kpad=None):
    """One random snapshot.  Arrays over UTs are padded to Kpad (mask 'km')."""
    S, K, NR, NT = cfg.S, cfg.K, cfg.NR, cfg.NT
    pos, vel = walker(cfg, phase0=rng.uniform(0, 2 * np.pi))
    lat0 = np.arcsin(rng.uniform(np.sin(np.deg2rad(-48)), np.sin(np.deg2rad(48))))
    lon0 = rng.uniform(-np.pi, np.pi)
    c = ecef(lat0, lon0)
    idx = np.argsort(np.linalg.norm(pos - c, axis=1))[:S]
    sp, sv = pos[idx], vel[idx]
    lat, lon = dest(lat0, lon0, cfg.radius * np.sqrt(rng.uniform(0, 1, K)), rng.uniform(0, 2 * np.pi, K))
    up = ecef(lat, lon)
    zs = -sp / np.linalg.norm(sp, axis=1, keepdims=True)
    xs = sv - np.sum(sv * zs, 1, keepdims=True) * zs
    xs /= np.linalg.norm(xs, axis=1, keepdims=True)
    ys = np.cross(zs, xs)
    zu = up / np.linalg.norm(up, axis=1, keepdims=True)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros(K)], -1)
    north = np.cross(zu, east)
    psi = rng.uniform(0, 2 * np.pi, K)
    xu = np.cos(psi)[:, None] * east + np.sin(psi)[:, None] * north
    yu = np.cross(zu, xu)
    d = up[None] - sp[:, None]
    dist = np.linalg.norm(d, axis=-1)
    di = d / dist[..., None]
    el = np.arcsin(np.clip(np.sum(-di * zu[None], -1), -1, 1))
    ax = np.sum(di * xs[:, None], -1); ay = np.sum(di * ys[:, None], -1)
    bx = np.sum(-di * xu[None], -1); by = np.sum(-di * yu[None], -1)
    b = (steer(cfg.NRV, bx)[..., :, None] * steer(cfg.NRH, by)[..., None, :]).reshape(S, K, NR)
    # responses to the full DFT beam codebook  A[s,k,q] = a_{s,k}^T f_q
    wv = -1 + 2 * np.arange(cfg.NTV) / cfg.NTV
    wh = -1 + 2 * np.arange(cfg.NTH) / cfg.NTH
    nv, nh = np.arange(cfg.NTV), np.arange(cfg.NTH)
    rv = np.exp(-1j * np.pi * (ax[..., None, None] - wv[:, None]) * nv).sum(-1) / cfg.NTV
    rh = np.exp(-1j * np.pi * (ay[..., None, None] - wh[:, None]) * nh).sum(-1) / cfg.NTH
    Afull = (rv[..., :, None] * rh[..., None, :]).reshape(S, K, NT)
    fspl = 20 * np.log10(4 * np.pi * dist * cfg.fc / C0)
    sf = cfg.sf_std * rng.standard_normal((S, K))
    atm = 0.1 / np.maximum(np.sin(el), 0.1)
    g_db = 10 * np.log10(NT * NR) + cfg.Gt_db + cfg.Gr_db - fspl - sf - atm - cfg.noise_dbm
    gamma = 10 ** (g_db / 10) * (el > np.deg2rad(cfg.min_el))
    kap_db = 6 + 8 * np.sin(np.maximum(el, 0)) + 1.5 * rng.standard_normal((S, K)) + cfg.kappa_off
    nsc = 20
    az = rng.uniform(0, 2 * np.pi, (S, K, nsc))
    ev = np.deg2rad(rng.uniform(0, 60, (S, K, nsc)))
    a = (steer(cfg.NRV, np.cos(ev) * np.cos(az))[..., :, None] *
         steer(cfg.NRH, np.cos(ev) * np.sin(az))[..., None, :]).reshape(S, K, nsc, NR)
    Sig = np.einsum('skpa,skpb->skab', a, a.conj()) / nsc
    o = cluster(gamma, cfg.Sk, cfg.Ksmax)
    beams = np.stack([select_beams(Afull[s], o[s], cfg.B) for s in range(S)])
    Q = np.stack([Afull[s][:, beams[s]].T for s in range(S)])           # S,B,K
    sc = dict(gamma=gamma, kappa_db=kap_db, b=b, Sig=Sig, o=o.astype(float), Q=Q,
              Afull=Afull, el=el, beams=beams, km=np.ones(K))
    if Kpad is not None and Kpad > K:
        sc = pad(sc, Kpad)
    kap = 10 ** (sc['kappa_db'] / 10)
    sc['rho'] = kap / (kap + 1) * sc['gamma']
    sc['rhot'] = sc['gamma'] / (kap + 1)
    sc['Lc'] = np.linalg.cholesky(sc['Sig'] + 1e-9 * np.eye(NR))
    set_phase(sc, cfg.zeta2)
    set_power(sc, cfg.PdBm)
    return sc


def pad(sc, Kp):
    K = sc['km'].shape[0]
    out = {}
    for key, v in sc.items():
        if key in ('gamma', 'kappa_db', 'b', 'Sig', 'o', 'Afull', 'el'):
            w = np.zeros((v.shape[0], Kp) + v.shape[2:], v.dtype)
            w[:, :K] = v
            if key == 'Sig':
                w[:, K:] = np.eye(v.shape[-1]) / v.shape[-1]
            if key == 'b':
                w[:, K:] = 1 / np.sqrt(v.shape[-1])
            out[key] = w
        elif key == 'Q':
            w = np.zeros(v.shape[:2] + (Kp,), v.dtype); w[:, :, :K] = v; out[key] = w
        elif key == 'km':
            w = np.zeros(Kp); w[:K] = 1; out[key] = w
        else:
            out[key] = v
    return out


def set_power(sc, PdBm):
    S = sc['Q'].shape[0]
    sc['P'] = np.full(S, 10 ** (np.asarray(PdBm) / 10)) if np.ndim(PdBm) == 0 else 10 ** (np.asarray(PdBm) / 10)
    return sc


def set_phase(sc, zeta2):
    sc['zeta2'] = np.full(sc['gamma'].shape, float(zeta2))
    sc['phib'] = np.exp(-sc['zeta2'] / 2)
    return sc


def cluster(gamma, Sk, Ksmax):
    """user-centric association: strongest links first under a load cap"""
    S, K = gamma.shape
    o = np.zeros((S, K), bool)
    load = np.zeros(S, int); need = np.full(K, min(Sk, S))
    for idx in np.argsort(-gamma.ravel()):
        s, k = divmod(idx, K)
        if need[k] > 0 and load[s] < Ksmax:
            o[s, k] = True; load[s] += 1; need[k] -= 1
    return o


def select_beams(Af, served, B):
    """max-magnitude beam selection: B beams with the largest aggregate
    normalised average power toward the served UTs"""
    score = np.sum(np.abs(Af[served]) ** 2, 0)
    return np.argsort(-score)[:B]


# ------------------------------------------------------------------ sampling
def np_draw(sc, n, rng):
    S, K, NR = sc['b'].shape
    z = (rng.standard_normal((n, S, K, NR)) + 1j * rng.standard_normal((n, S, K, NR))) / np.sqrt(2)
    ht = np.einsum('skab,nskb->nska', sc['Lc'], z)
    hb = np.sqrt(sc['rho'])[..., None] * sc['b'] + np.sqrt(sc['rhot'])[..., None] * ht
    ph = np.exp(1j * np.sqrt(sc['zeta2']) * rng.standard_normal((n, S, K)))
    return hb, ph


def gains_from_W(sc, W):
    g = np.einsum('sbk,sjbm->skjm', sc['Q'], W)
    gs = np.einsum('skkm->skm', g)
    pint = np.sum(np.abs(g) ** 2, (2, 3)) - np.sum(np.abs(gs) ** 2, -1)
    return gs, np.maximum(pint, 0)


def rate_samples(hb, ph, gs, pint):
    NR = hb.shape[-1]
    G = np.einsum('nsk,nska,skm->nkam', ph, hb, gs)
    N = np.eye(NR) + np.einsum('sk,nska,nskb->nkab', pint, hb, hb.conj())
    T = N + G @ np.conj(np.swapaxes(G, -1, -2))
    return (np.linalg.slogdet(T)[1] - np.linalg.slogdet(N)[1]) / np.log(2)


def ergodic_rate(sc, gs, pint, n=256, seed=4321):
    hb, ph = np_draw(sc, n, np.random.default_rng(seed))
    return rate_samples(hb, ph, gs, pint).mean(0) * sc['km']


# ------------------------------------------------------------- structured map
def stream_init(sc, M):
    """dominant M right singular vectors of the mean satellite-domain matrix"""
    S, K, NR = sc['b'].shape
    Phi = (sc['phib'] * np.sqrt(sc['rho']) * sc['o'])[..., None] * sc['b']   # S,K,NR
    Phi = np.transpose(Phi, (1, 2, 0))                                        # K,NR,S
    _, sv, Vh = np.linalg.svd(Phi)
    T = np.conj(np.swapaxes(Vh, -1, -2))[:, :, :M]                            # K,S,M
    return np.transpose(T, (1, 0, 2)) * sc['o'][..., None], sv[:, :M]


def struct_prec(sc, price, t):
    """W_{s,k} = (I + Q_s^* diag(price_s) Q_s^T)^{-1} q_{s,k}^* t_{s,k}^T, per-satellite power"""
    Q = sc['Q']; S, B, K = Q.shape
    A = np.eye(B) + np.einsum('sbk,sk,sck->sbc', Q.conj(), price, Q)
    Z = np.linalg.solve(A, Q.conj())                                          # S,B,K
    W = Z[:, None].transpose(0, 3, 2, 1)[..., 0][:, :, :, None] * t[:, :, None, :]
    W = W * sc['o'][:, :, None, None]
    pw = np.sum(np.abs(W) ** 2, (1, 2, 3))
    return W * np.sqrt(sc['P'] / np.maximum(pw, 1e-30))[:, None, None, None]


def np_price_rzf(sc):
    Ks = np.maximum(sc['o'].sum(1), 1)
    return sc['P'][:, None] * sc['gamma'] / Ks[:, None]


def prec_smrt(sc, M):
    t, _ = stream_init(sc, M)
    return struct_prec(sc, np.zeros_like(sc['gamma']), t)


def prec_srzf(sc, M):
    t, _ = stream_init(sc, M)
    return struct_prec(sc, np_price_rzf(sc), t)


def gains_cb(sc, M):
    """codebook beamforming: each serving satellite steers its strongest DFT beam
    to the UT, streams mapped round-robin over the serving satellites, equal power"""
    Af = sc['Afull']; S, K, _ = Af.shape
    o = sc['o'] > 0
    qs = np.argmax(np.abs(Af), -1)
    Ks = np.maximum(o.sum(1), 1)
    g = np.zeros((S, K, K, M), complex)
    for k in range(K):
        m = 0
        for s in range(S):
            if o[s, k]:
                g[s, :, k, m] = Af[s, :, qs[s, k]] * np.sqrt(sc['P'][s] / Ks[s]); m = (m + 1) % M
    gs = np.einsum('skkm->skm', g)
    pint = np.sum(np.abs(g) ** 2, (2, 3)) - np.sum(np.abs(gs) ** 2, -1)
    return gs, np.maximum(pint, 0)


# --------------------------------------------------------- stochastic WMMSE
def wmmse_stats(hb, ph, gs, pint):
    n, S, K, NR = hb.shape
    M = gs.shape[-1]
    h = ph[..., None] * hb
    G = np.einsum('nska,skm->nkam', h, gs)
    N = np.eye(NR) + np.einsum('sk,nska,nskb->nkab', pint, hb, hb.conj())
    T = N + G @ np.conj(np.swapaxes(G, -1, -2))
    Ti = np.linalg.inv(T)
    U = Ti @ G
    E = np.eye(M) - np.conj(np.swapaxes(G, -1, -2)) @ U
    E = (E + np.conj(np.swapaxes(E, -1, -2))) / 2
    Om = np.linalg.inv(E)
    UO = U @ Om
    UOU = UO @ np.conj(np.swapaxes(U, -1, -2))
    c = np.real(np.einsum('nska,nkab,nskb->sk', hb.conj(), UOU, hb)) / n
    Phi = np.einsum('nska,nkab,ntkb->kst', h.conj(), UOU, h) / n
    Lam = np.einsum('nska,nkam->ksm', h.conj(), UO) / n
    om = np.real(np.einsum('nkma,nkam->k', np.conj(np.swapaxes(U, -1, -2)) @ U, Om)) / n
    rate = (np.linalg.slogdet(T)[1] - np.linalg.slogdet(N)[1]).mean(0) / np.log(2)
    return c, Phi, Lam, om, rate


def wmmse_update(sc, c, Phi, Lam, mu, eig=None):
    """closed-form structured WMMSE precoder for given per-satellite multipliers mu.
    Returns per-satellite power and a builder for (Z, X)."""
    Q = sc['Q']; S, B, K = Q.shape
    o = sc['o']
    if eig is None:
        A = np.einsum('sbk,sk,sck->sbc', Q.conj(), c, Q)
        lam, E = np.linalg.eigh(A)
        Pm = np.einsum('sba,sbk->sak', E.conj(), Q.conj())
        eig = (np.maximum(lam, 0), E, np.abs(Pm) ** 2, Pm)
    lam, E, P2, Pm = eig
    d = 1.0 / (lam + mu[:, None])                                             # S,B
    al = np.einsum('sb,sbk->sk', d, P2)
    zn = np.einsum('sb,sbk->sk', d ** 2, P2)
    kap = o * al / np.maximum(1 - c * al, 1e-12)
    Kd = np.einsum('sk,st->kst', kap, np.eye(S))
    Y = np.linalg.solve(np.eye(S) + Kd @ Phi, Kd @ Lam)
    Y = np.transpose(Y, (1, 0, 2))
    X = Y * np.where(o > 0, 1 / np.maximum(al, 1e-30), 0)[..., None]
    pw = np.sum(zn * np.sum(np.abs(X) ** 2, -1), 1)
    return pw, X, d, eig


def build_W(Z, X):
    return np.einsum('sbk,skm->skbm', Z, X)


def wmmse_project(sc, c, Phi, Lam, mu0=None, sweeps=1, steps=28):
    """per-satellite multipliers by one simultaneous bisection on log(mu), then power rescaling
    (repeated sweeps restart from the same bracket and give the same result)"""
    Q = sc['Q']; S, B, K = Q.shape
    _, _, _, eig = wmmse_update(sc, c, Phi, Lam, np.ones(S))
    scale = np.maximum(eig[0].max(1), 1e-12)
    mu = 1e-2 * scale if mu0 is None else mu0.copy()
    for sw in range(sweeps):
        lo = np.log(scale) - 25.0; hi = np.log(scale) + 12.0
        for _ in range(steps):
            mid = 0.5 * (lo + hi)
            pw, *_ = wmmse_update(sc, c, Phi, Lam, np.exp(mid), eig)
            big = pw > sc['P']
            lo = np.where(big, mid, lo); hi = np.where(big, hi, mid)
        mu = np.exp(hi)
    pw, X, d, eig = wmmse_update(sc, c, Phi, Lam, mu, eig)
    lam, E, P2, Pm = eig
    Z = np.einsum('sba,sa,sak->sbk', E, d, Pm)
    W = build_W(Z, X)
    W *= np.sqrt(sc['P'] / np.maximum(np.sum(np.abs(W) ** 2, (1, 2, 3)), 1e-30))[:, None, None, None]
    return W, mu


def swmmse(sc, M, W0, n_w=64, iters=60, seed=99, tol=None, track=False):
    """sample-average WMMSE with update (10) on n_w fixed channel draws and per-satellite
    multipliers by bisection. tol=None runs all iterations (used for every result in the letter)."""
    hb, ph = np_draw(sc, n_w, np.random.default_rng(seed))
    W = W0
    mu = None
    hist, objs = [], []
    prev = -np.inf
    for it in range(iters):
        gs, pint = gains_from_W(sc, W)
        c, Phi, Lam, om, rate = wmmse_stats(hb, ph, gs, pint)
        obj = np.sum(rate * sc['km'])
        objs.append(obj)
        if track:
            hist.append(W)
        if tol is not None and it > 0 and obj - prev < tol * abs(obj):
            break
        prev = obj
        W, mu = wmmse_project(sc, c, Phi, Lam, mu0=mu)
    return (W, hist, objs) if track else W


# ============================================================================================
# Part 2: snapshot pools
# ============================================================================================
def make_pool(n, seed, Kpad=64, Krange=(20,60), Sks=(2,3,4), Skp=(0.2,0.6,0.2), fixed=None):
    rng = np.random.default_rng(seed); out=[]
    for i in range(n):
        if fixed is None:
            K = int(rng.integers(Krange[0], Krange[1]+1)); Sk = int(rng.choice(Sks, p=Skp))
        else:
            K, Sk = fixed
        cfg = Cfg(K=K, Sk=Sk, Ksmax=int(np.ceil(0.75*K)))
        sc = gen_scenario(cfg, rng, Kpad=Kpad)
        sc.pop('Afull') if fixed is None else None
        sc.pop('cfg', None)
        out.append(sc)
    return out


def cmd_pool(argv):
    t0 = time.time()
    pickle.dump(make_pool(int(argv[0]), 1), open('pool_train.pkl', 'wb'))
    pickle.dump(make_pool(int(argv[1]), 777, fixed=(40, 3)), open('pool_test.pkl', 'wb'))
    print('pools done', time.time() - t0)


# ============================================================================================
# Part 3: classical benchmark sweeps
# ============================================================================================
def unpad(sc):
    K = int(sc['km'].sum()); out = {}
    for k, v in sc.items():
        if k in ('gamma','kappa_db','b','Sig','o','Afull','el','rho','rhot','Lc','zeta2','phib'):
            out[k] = v[:, :K]
        elif k == 'Q':
            out[k] = v[:, :, :K]
        elif k == 'km':
            out[k] = v[:K]
        else:
            out[k] = v
    return out

def bench_run(sc, M, P, z2, track=False):
    set_power(sc, P); set_phase(sc, z2)
    r = {}
    r['CB'] = ergodic_rate(sc, *gains_cb(sc, M)).sum()
    r['SMRT'] = ergodic_rate(sc, *gains_from_W(sc, prec_smrt(sc, M))).sum()
    W0 = prec_srzf(sc, M)
    r['SRZF'] = ergodic_rate(sc, *gains_from_W(sc, W0)).sum()
    out = swmmse(sc, M, W0, n_w=64, iters=200, track=track)
    if track:
        W, hist, objs = out
        # true ergodic rate after a log-spaced subset of iterations (iteration 0 = S-RZF start)
        grid = [0, 1, 2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90, 128, 199]
        tr = {}
        for g in grid:
            w = hist[min(g, len(hist) - 1)]
            tr[g] = float(ergodic_rate(sc, *gains_from_W(sc, w)).sum())
        r['SWMMSE_trace'] = tr
        r['SWMMSE_iters'] = len(hist)
    else:
        W = out
    r['SWMMSE'] = ergodic_rate(sc, *gains_from_W(sc, W)).sum()
    if z2 == 0.0:
        # perfect synchronization: second start from the S-WMMSE solution for sigma^2 = 0.2, keep the better
        set_phase(sc, 0.2)
        W2 = swmmse(sc, M, W0, n_w=64, iters=200)
        set_phase(sc, 0.0)
        W3 = swmmse(sc, M, W2, n_w=64, iters=200)
        r['SWMMSE_cold'] = r['SWMMSE']
        r['SWMMSE'] = max(r['SWMMSE'], ergodic_rate(sc, *gains_from_W(sc, W3)).sum())
    return r


def cmd_bench(argv):
    job = argv[0]
    M = 2
    te = [unpad(s) for s in pickle.load(open('pool_test.pkl', 'rb'))[:80]]
    res = {}
    t0 = time.time()
    if job.startswith('psweep'):
        Plist = [float(x) for x in argv[1].split(',')]
        for P in Plist:
            res[P] = [bench_run(te[i], M, P, 0.4, track=(P == 25)) for i in range(60)]
            print(job, P, np.mean([r['SWMMSE'] for r in res[P]]), time.time() - t0, flush=True)
            pickle.dump(res, open('bench_%s.pkl' % job, 'wb'))
    elif job.startswith('heat'):
        z2list = [float(x) for x in argv[1].split(',')] if len(argv) > 1 else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        for z2 in z2list:
            for P in [10, 20, 30, 40]:
                res[(z2, P)] = [bench_run(te[60 + i], M, P, z2) for i in range(20)]
                print(job, z2, P, np.mean([r['SWMMSE'] for r in res[(z2, P)]]), time.time() - t0, flush=True)
                pickle.dump(res, open('bench_%s.pkl' % job, 'wb'))
    elif job == 'kgen':
        for K in [16, 24, 32, 48, 56, 64]:
            pool = make_pool(20, 1000 + K, fixed=(K, 3))
            pickle.dump(pool, open('pool_K%d.pkl' % K, 'wb'))
            scs = [unpad(s) for s in pool]
            res[K] = [bench_run(scs[i], M, 25.0, 0.4) for i in range(20)]
            print(job, K, np.mean([r['SWMMSE'] for r in res[K]]), time.time() - t0, flush=True)
            pickle.dump(res, open('bench_kgen.pkl', 'wb'))


# ============================================================================================
# Part 4: LEOFormer and GNN baseline (JAX)
# ============================================================================================
KEYS = ('Q', 'o', 'km', 'gamma', 'kappa_db', 'b', 'rho', 'rhot', 'Lc', 'el')


def stack_pool(scs):
    out = {k: np.stack([s[k] for s in scs]) for k in KEYS}
    out['Q'] = out['Q'].astype(np.complex64)
    out['b'] = out['b'].astype(np.complex64)
    out['Lc'] = out['Lc'].astype(np.complex64)
    for k in ('o', 'km', 'gamma', 'kappa_db', 'rho', 'rhot', 'el'):
        out[k] = out[k].astype(np.float32)
    return out


def take(pool, idx, PdBm, zeta2):
    bt = {k: jnp.asarray(v[idx]) for k, v in pool.items()}
    S = pool['o'].shape[1]
    bt['P'] = jnp.asarray(np.broadcast_to(10 ** (np.asarray(PdBm, np.float32) / 10), (len(idx),)).astype(np.float32))[:, None] * jnp.ones((1, S))
    bt['zeta2'] = jnp.asarray(np.broadcast_to(np.asarray(zeta2, np.float32), (len(idx),)))[:, None, None] * jnp.ones_like(bt['gamma'])
    bt['phib'] = jnp.exp(-bt['zeta2'] / 2)
    return bt


# ------------------------------------------------------------------ layers
def init_dense(key, i, o, scale=1.0):
    return {'w': jax.random.normal(key, (i, o)) * scale / np.sqrt(i), 'b': jnp.zeros(o)}


def dense(p, x):
    return x @ p['w'] + p['b']


def init_mlp(key, sizes, last_scale=1.0):
    ks = jax.random.split(key, len(sizes) - 1)
    return [init_dense(ks[i], sizes[i], sizes[i + 1], last_scale if i == len(sizes) - 2 else 1.0)
            for i in range(len(sizes) - 1)]


def mlp(ps, x):
    for i, p in enumerate(ps):
        x = dense(p, x)
        if i < len(ps) - 1:
            x = jax.nn.gelu(x)
    return x


def init_ln(d):
    return {'g': jnp.ones(d), 'b': jnp.zeros(d)}


def ln(p, x):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5) * p['g'] + p['b']


def init_mha(key, d):
    k = jax.random.split(key, 4)
    return {n: init_dense(k[i], d, d) for i, n in enumerate(('q', 'k', 'v', 'o'))}


def mha(p, xq, xkv, H, bias=None, kmask=None):
    d = xq.shape[-1]; dh = d // H
    q = dense(p['q'], xq).reshape(xq.shape[:-1] + (H, dh))
    k = dense(p['k'], xkv).reshape(xkv.shape[:-1] + (H, dh))
    v = dense(p['v'], xkv).reshape(xkv.shape[:-1] + (H, dh))
    lg = jnp.einsum('...qhd,...khd->...hqk', q, k) / np.sqrt(dh)
    if bias is not None:
        lg = lg + bias
    if kmask is not None:
        lg = jnp.where(kmask[..., None, None, :] > 0, lg, -1e9)
    a = jax.nn.softmax(lg, -1)
    out = jnp.einsum('...hqk,...khd->...qhd', a, v).reshape(xq.shape)
    return dense(p['o'], out)


# --------------------------------------------------------------- features
def stream_basis(bt, M):
    Phi = (bt['phib'] * jnp.sqrt(bt['rho']) * bt['o'])[..., None] * bt['b']       # x,S,K,NR
    Phi = jnp.transpose(Phi, (0, 2, 3, 1))                                       # x,K,NR,S
    _, sv, Vh = jnp.linalg.svd(Phi, full_matrices=False)
    T = jnp.conj(jnp.swapaxes(Vh, -1, -2))[..., :M]                              # x,K,S,M
    T = jnp.transpose(T, (0, 2, 1, 3)) * bt['o'][..., None]                      # x,S,K,M
    # remove the per-column phase ambiguity: strongest entry real positive
    idx = jnp.argmax(jnp.abs(T), axis=1, keepdims=True)
    ref = jnp.take_along_axis(T, idx, axis=1)
    T = T * jnp.conj(ref) / jnp.maximum(jnp.abs(ref), 1e-9)
    return jax.lax.stop_gradient(T), jax.lax.stop_gradient(sv[..., :M])


def features(bt, M):
    o = bt['o']; km = bt['km']
    Ks = jnp.maximum(o.sum(-1), 1.0)                                             # x,S
    share = bt['P'] / Ks
    snr = share[..., None] * bt['gamma']
    Q = bt['Q']
    qn = jnp.sum(jnp.abs(Q) ** 2, -2)                                            # x,S,K
    QQ = jnp.einsum('xsbk,xsbj->xskj', Q, jnp.conj(Q))
    Imrt = o[:, :, None, :] * snr[..., None] * jnp.abs(QQ) ** 2 / jnp.maximum(qn[:, :, None, :], 1e-9)
    eye = jnp.eye(Q.shape[-1])
    Imrt = Imrt * (1 - eye)
    Iex = Imrt.sum(-1)
    cpl = jnp.log10(1 + Imrt.sum(1))                                             # x,K,K
    T0, sv = stream_basis(bt, M)
    svf = jnp.log10(1 + jnp.mean(share, -1)[:, None, None] * sv ** 2) / 3        # x,K,M
    S = o.shape[1]
    ef = [o, jnp.log10(1 + snr) / 3, bt['kappa_db'] / 10, bt['phib'], qn, jnp.log10(1 + Iex) / 3,
          jnp.broadcast_to(jnp.log10(Ks)[..., None] / 2, o.shape),
          jnp.broadcast_to(jnp.log10(bt['P'])[..., None] / 4, o.shape),
          jnp.sin(bt['el'])]
    ef = jnp.stack(ef, -1)
    ef = jnp.concatenate([ef, jnp.real(T0), jnp.imag(T0), jnp.broadcast_to(svf[:, None], o.shape + (M,))], -1)
    ef = ef * km[:, None, :, None]
    return jax.lax.stop_gradient(ef), jax.lax.stop_gradient(cpl), T0


def jx_price_rzf(bt):
    Ks = jnp.maximum(bt['o'].sum(-1), 1.0)
    return (bt['P'] / Ks)[..., None] * bt['gamma']


# --------------------------------------------------------------- encoders
def init_former(key, fe, M, d=64, H=4, nblk=3, mode='gt'):
    ks = iter(jax.random.split(key, 64))
    p = {'emb': init_mlp(next(ks), [fe, d, d]), 'u0': init_mlp(next(ks), [d, d]),
         'v0': init_mlp(next(ks), [d, d]), 'blocks': []}
    for _ in range(nblk):
        b = {'ln': [init_ln(d) for _ in range(6)],
             'edge': init_mlp(next(ks), [3 * d, d, d]),
             'ffu': init_mlp(next(ks), [d, 2 * d, d]), 'ffv': init_mlp(next(ks), [d, 2 * d, d])}
        if mode == 'gt':
            b.update({'xu': init_mha(next(ks), d), 'su': init_mha(next(ks), d), 'xv': init_mha(next(ks), d),
                      'bw': jnp.zeros(H), 'bb': jnp.zeros(H)})
        else:  # message-passing GNN
            b.update({'mu': init_mlp(next(ks), [2 * d, d, d]), 'mv': init_mlp(next(ks), [2 * d, d, d])})
        p['blocks'].append(b)
    p['hp'] = init_mlp(next(ks), [d, d, 1], 0.01)
    p['ht'] = init_mlp(next(ks), [d, d, 2 * M], 0.01)
    return p


def encode(p, ef, cpl, km, o, H=4, mode='gt'):
    e = mlp(p['emb'], ef)                                                        # x,S,K,d
    w = km[:, None, :, None]
    u = mlp(p['u0'], (e * w).sum(1) / e.shape[1])                                # x,K,d
    v = mlp(p['v0'], (e * w).sum(2) / jnp.maximum(km.sum(-1), 1)[:, None, None])  # x,S,d
    for b in p['blocks']:
        L = b['ln']
        if mode == 'gt':
            kv = jnp.swapaxes(e + v[:, :, None], 1, 2)                           # x,K,S,d
            u = ln(L[0], u + mha(b['xu'], u[:, :, None], kv, H)[:, :, 0])
            bias = b['bw'][None, :, None, None] * cpl[:, None] + b['bb'][None, :, None, None]
            u = ln(L[1], u + mha(b['su'], u, u, H, bias=bias, kmask=km))
            u = ln(L[2], u + mlp(b['ffu'], u))
            v = ln(L[3], v + mha(b['xv'], v[:, :, None], e + u[:, None], H, kmask=km[:, None])[:, :, 0])
            v = ln(L[4], v + mlp(b['ffv'], v))
        else:
            mu_ = (e * w).sum(1) / e.shape[1]
            u = ln(L[0], u + mlp(b['mu'], jnp.concatenate([u, mu_], -1)))
            u = ln(L[2], u + mlp(b['ffu'], u))
            mv_ = (e * w).sum(2) / jnp.maximum(km.sum(-1), 1)[:, None, None]
            v = ln(L[3], v + mlp(b['mv'], jnp.concatenate([v, mv_], -1)))
            v = ln(L[4], v + mlp(b['ffv'], v))
        ecat = jnp.concatenate([e, jnp.broadcast_to(u[:, None], e.shape), jnp.broadcast_to(v[:, :, None], e.shape)], -1)
        e = ln(L[5], e + mlp(b['edge'], ecat))
    return e


# ------------------------------------------------------------ precoder map
def struct_gains(bt, price, t):
    Q = bt['Q']; B = Q.shape[2]
    A = jnp.eye(B) + jnp.einsum('xsbk,xsk,xsck->xsbc', jnp.conj(Q), price.astype(Q.dtype), Q)
    Z = jnp.linalg.solve(A, jnp.conj(Q))
    return gains_ZX(bt, Z, t)


def gains_ZX(bt, Z, X):
    """W_{s,k} = Z_s[:,k] X_{s,k}^T with per-satellite power scaling -> (gs, pint)"""
    Q = bt['Q']; o = bt['o']
    G = jnp.einsum('xsbk,xsbj->xskj', Q, Z)                                     # q_k^T z_j
    zn = jnp.sum(jnp.abs(Z) ** 2, -2)
    xn = jnp.sum(jnp.abs(X) ** 2, -1) * o
    pw = jnp.sum(zn * xn, -1)
    a2 = bt['P'] / jnp.maximum(pw, 1e-20)
    gd = jnp.einsum('xskk->xsk', G)
    gs = jnp.sqrt(a2)[..., None, None] * gd[..., None] * X * o[..., None]
    pint = a2[..., None] * (jnp.einsum('xskj,xsj->xsk', jnp.abs(G) ** 2, xn) - jnp.abs(gd) ** 2 * xn)
    return gs, jnp.maximum(pint, 0.0)


def jx_draw(bt, key, n):
    k1, k2, k3 = jax.random.split(key, 3)
    shp = (n,) + bt['b'].shape
    z = (jax.random.normal(k1, shp) + 1j * jax.random.normal(k2, shp)) / np.sqrt(2)
    z = jnp.moveaxis(z, 0, 1).astype(jnp.complex64)                              # x,n,S,K,NR
    ht = jnp.einsum('xskab,xnskb->xnska', bt['Lc'], z)
    hb = jnp.sqrt(bt['rho'])[:, None, ..., None] * bt['b'][:, None] + jnp.sqrt(bt['rhot'])[:, None, ..., None] * ht
    ph = jnp.exp(1j * jnp.sqrt(bt['zeta2'])[:, None] * jax.random.normal(k3, (bt['b'].shape[0], n) + bt['o'].shape[1:]))
    return hb, ph.astype(jnp.complex64)


def hlogdet(A):
    Lc = jnp.linalg.cholesky(A)
    return 2 * jnp.sum(jnp.log(jnp.real(jnp.diagonal(Lc, axis1=-2, axis2=-1))), -1)


def rates(hb, ph, gs, pint):
    NR = hb.shape[-1]
    G = jnp.einsum('xnsk,xnska,xskm->xnkam', ph, hb, gs)
    N = jnp.eye(NR) + jnp.einsum('xsk,xnska,xnskb->xnkab', pint.astype(hb.dtype), hb, jnp.conj(hb))
    T = N + G @ jnp.conj(jnp.swapaxes(G, -1, -2))
    r = hlogdet(T) - hlogdet(N)
    return r / np.log(2)                                                         # x,n,K


def wmmse_layer(bt, hb, ph, gs, pint, lmu, lpr):
    """one unfolded stochastic-WMMSE layer in the structured (price, stream) domain"""
    o = bt['o']; Q = bt['Q']; B = Q.shape[2]; S = o.shape[1]; M = gs.shape[-1]
    n = hb.shape[1]
    h = ph[..., None] * hb
    G = jnp.einsum('xnska,xskm->xnkam', h, gs)
    N = jnp.eye(hb.shape[-1]) + jnp.einsum('xsk,xnska,xnskb->xnkab', pint.astype(hb.dtype), hb, jnp.conj(hb))
    T = N + G @ jnp.conj(jnp.swapaxes(G, -1, -2))
    Lt = jnp.linalg.cholesky(T)
    U = jax.scipy.linalg.cho_solve((Lt, True), G)
    E = jnp.eye(M) - jnp.conj(jnp.swapaxes(G, -1, -2)) @ U
    E = (E + jnp.conj(jnp.swapaxes(E, -1, -2))) / 2
    Le = jnp.linalg.cholesky(E)
    Om = jax.scipy.linalg.cho_solve((Le, True), jnp.broadcast_to(jnp.eye(M, dtype=E.dtype), E.shape))
    UO = U @ Om
    UOU = UO @ jnp.conj(jnp.swapaxes(U, -1, -2))
    c = jnp.real(jnp.einsum('xnska,xnkab,xnskb->xsk', jnp.conj(hb), UOU, hb)) / n
    Phi = jnp.einsum('xnska,xnkab,xntkb->xkst', jnp.conj(h), UOU, h) / n
    Lam = jnp.einsum('xnska,xnkam->xksm', jnp.conj(h), UO) / n
    om = jnp.real(jnp.einsum('xnkma,xnkam->xk', jnp.conj(jnp.swapaxes(U, -1, -2)) @ U, Om)) / n
    c = c * jnp.exp(lpr) * bt['km'][:, None]
    Sk = jnp.maximum(o.sum(1), 1.0)
    mu = jnp.exp(lmu) * jnp.einsum('xsk,xk->xs', o, om / Sk) / bt['P']
    A = mu[..., None, None] * jnp.eye(B) + jnp.einsum('xsbk,xsk,xsck->xsbc', jnp.conj(Q), c.astype(Q.dtype), Q)
    Z = jnp.linalg.solve(A, jnp.conj(Q))
    al = jnp.real(jnp.einsum('xsbk,xsbk->xsk', Q, Z))
    kap = o * al / jnp.maximum(1 - c * al, 1e-6)
    Kd = jnp.einsum('xsk,st->xkst', kap, jnp.eye(S)).astype(Q.dtype)
    Y = jnp.linalg.solve(jnp.eye(S) + Kd @ Phi, Kd @ Lam)
    Y = jnp.transpose(Y, (0, 2, 1, 3))
    X = Y * (o / jnp.maximum(al, 1e-12))[..., None]
    return gains_ZX(bt, Z, X)


def init_model(key, fe, M, L, mode='gt'):
    return {'enc': init_former(key, fe, M, mode=mode), 'lmu': jnp.zeros(L), 'lpr': jnp.zeros(L)}


def forward(params, bt, key, M, L, n_u, mode='gt', use_enc=True, return_all=False):
    ef, cpl, T0 = features(bt, M)
    if use_enc:
        e = encode(params['enc'], ef, cpl, bt['km'], bt['o'], mode=mode)
        dlp = mlp(params['enc']['hp'], e)[..., 0]
        dt = mlp(params['enc']['ht'], e)
        t = (T0 + (dt[..., :M] + 1j * dt[..., M:]).astype(T0.dtype)) * bt['o'][..., None]
        price = jx_price_rzf(bt) * jnp.exp(dlp)
    else:
        t = T0; price = jx_price_rzf(bt)
    price = price * bt['km'][:, None]
    gs, pint = struct_gains(bt, price, t)
    outs = [(gs, pint)]
    keys = jax.random.split(key, max(L, 1))
    for l in range(L):
        hb, ph = jx_draw(bt, keys[l], n_u)
        gs, pint = wmmse_layer(bt, hb, ph, gs, pint, params['lmu'][l], params['lpr'][l])
        outs.append((gs, pint))
    return outs if return_all else outs[-1]


# ============================================================================================
# Part 5: unsupervised end-to-end training
# ============================================================================================
def get_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='gt'); ap.add_argument('--L', type=int, default=4)
    ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--nu', type=int, default=16); ap.add_argument('--ne', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--enc', type=int, default=1)
    ap.add_argument('--out', default='model_gt.pkl'); ap.add_argument('--init', default=''); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--initfull', default=''); ap.add_argument('--norm', type=int, default=0)
    return ap.parse_args(argv)

def make_loss(L, nu, ne, mode, use_enc, norm=False):
    def loss(params, bt, key):
        k1, k2 = jax.random.split(key)
        outs = forward(params, bt, k1, M, L, nu, mode=mode, use_enc=use_enc, return_all=True)
        hb, ph = jx_draw(bt, k2, ne)
        if norm:   # power-balanced objective: rate relative to the S-RZF anchor of the same snapshot
            g0, p0 = forward(params, bt, k1, M, 0, nu, mode=mode, use_enc=False)
            r0 = jax.lax.stop_gradient((rates(hb, ph, g0, p0).mean(1) * bt['km']).sum(-1))
        tot = 0.0; ws = 0.0
        vals = []
        for i, (gs, pint) in enumerate(outs):
            r = (rates(hb, ph, gs, pint).mean(1) * bt['km']).sum(-1)    # x
            r = r / r0 if norm else r / bt['km'].sum(-1)
            w = 1.0 if i == len(outs) - 1 else 0.2
            tot = tot + w * r.mean(); ws += w
            vals.append(r.mean())
        return -tot / ws, jnp.stack(vals)
    return loss


def cmd_train(argv):
    a = get_args(argv)
    pool = stack_pool(pickle.load(open('pool_train.pkl', 'rb')))
    N = pool['o'].shape[0]
    rng = np.random.default_rng(a.seed)
    key = jax.random.PRNGKey(a.seed)
    bt0 = take(pool, np.arange(2), 25.0, 0.4)
    ef, _, _ = features(bt0, M)
    params = init_model(key, ef.shape[-1], M, a.L, mode=a.mode)
    if a.init:
        old = pickle.load(open(a.init, 'rb'))
        params['enc'] = jax.tree_util.tree_map(jnp.asarray, old['enc'])
        print('loaded encoder from', a.init)
    if a.initfull:
        params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a.initfull, 'rb')))
        print('loaded all parameters from', a.initfull)
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(100, a.steps // 4 + 1), max(a.steps, 200), a.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    ost = opt.init(params)
    lossf = make_loss(a.L, a.nu, a.ne, a.mode, bool(a.enc), bool(a.norm))
    @jax.jit
    def step(params, ost, bt, key):
        (l, vals), g = jax.value_and_grad(lossf, has_aux=True)(params, bt, key)
        up, ost = opt.update(g, ost, params)
        return optax.apply_updates(params, up), ost, l, vals
    t0 = time.time(); log = []
    for it in range(a.steps):
        idx = rng.integers(0, N, a.bs)
        P = rng.uniform(5, 45, a.bs); z2 = rng.uniform(0.0, 1.2, a.bs)
        bt = take(pool, idx, P, z2)
        key, sk = jax.random.split(key)
        params, ost, l, vals = step(params, ost, bt, sk)
        if it % 50 == 0 or it == a.steps - 1:
            v = np.asarray(vals)
            log.append([it, float(l)] + v.tolist())
            print(it, '%.4f' % float(l), np.round(v, 3), 'lmu', np.round(np.asarray(params['lmu']), 2), 'lpr', np.round(np.asarray(params['lpr']), 2), '%.0fs' % (time.time() - t0), flush=True)
        if it % 500 == 0 or it == a.steps - 1:
            pickle.dump(jax.device_get(params), open(a.out, 'wb'))
    json.dump(log, open(a.out.replace('.pkl', '_log.json'), 'w'))


# ============================================================================================
# Part 6: evaluation of the trained models
# ============================================================================================
def load_model(fn, L_test):
    p = pickle.load(open(fn, 'rb'))
    p = jax.tree_util.tree_map(jnp.asarray, p)
    L0 = p['lmu'].shape[0]
    if L_test > L0:
        if L0 == 0:
            p['lmu'] = jnp.zeros(L_test); p['lpr'] = jnp.zeros(L_test)
        else:
            p['lmu'] = jnp.concatenate([p['lmu'], jnp.repeat(p['lmu'][-1:], L_test - L0)])
            p['lpr'] = jnp.concatenate([p['lpr'], jnp.repeat(p['lpr'][-1:], L_test - L0)])
    return p

_cache = {}
def predict(params, pool, idx, P, z2, L, mode='gt', use_enc=True, nu=16, seed=0):
    key = (L, mode, use_enc, nu)
    if key not in _cache:
        _cache[key] = jax.jit(lambda prm, bt, k: forward(prm, bt, k, M, L, nu, mode=mode, use_enc=use_enc))
    f = _cache[key]
    outs = []
    for c in range(0, len(idx), 10):
        sub = idx[c:c + 10]
        bt = take(pool, np.asarray(sub), P, z2)
        gs, pint = f(params, bt, jax.random.PRNGKey(seed + c))
        outs.append((np.asarray(gs, dtype=np.complex128), np.asarray(pint, dtype=np.float64)))
    gs = np.concatenate([o[0] for o in outs]); pint = np.concatenate([o[1] for o in outs])
    return gs, pint

def coherence(gs, o):
    """per-UT coherence index of the stream-to-satellite gain pattern"""
    p = np.abs(gs) ** 2                                  # S,K,M
    tot = p.sum(0) + 1e-30
    frac = 1 - p.max(0) / tot                            # K,M
    Sk = np.maximum(o.sum(0), 1)
    ci = (frac / (1 - 1 / Sk)[:, None]).mean(-1)
    return ci

def eval_set(tag, params, pool, scs, idx, P, z2, L, mode='gt', use_enc=True, ci=False):
    gs, pint = predict(params, pool, idx, P, z2, L, mode, use_enc)
    rs, cis = [], []
    for n, i in enumerate(idx):
        sc = scs[i]; set_power(sc, P); set_phase(sc, z2)
        K = int(sc['km'].sum())
        r = ergodic_rate(sc, gs[n][:, :K], pint[n][:, :K]).sum()
        rs.append(r)
        if ci:
            cis.append(coherence(gs[n][:, :K], sc['o']).mean())
    return (np.array(rs), np.array(cis)) if ci else np.array(rs)


def cmd_eval(argv):
    job = argv[0]
    te_raw = pickle.load(open('pool_test.pkl', 'rb'))
    pool = stack_pool(te_raw)
    scs = [unpad(s) for s in te_raw]
    models = {'LF': ('m_gt_L4.pkl', 4, 'gt', True), 'LF0': ('m_gt_L0.pkl', 0, 'gt', True),
              'GNN': ('m_gnn_L0.pkl', 0, 'gnn', True), 'UNF': ('m_unf_L4.pkl', 4, 'gt', False)}
    P_list = [5, 10, 15, 20, 25, 30, 35, 40, 45]
    t0 = time.time()
    res = {}
    only = sys.argv[2].split(',') if len(sys.argv) > 2 else None     # re-evaluate only these models, keep the rest
    if only:
        models = {k: v for k, v in models.items() if k in only}
        fn_out = {'psweep': 'learn_psweep.pkl', 'cplx': 'learn_cplx.pkl', 'heat': 'learn_heat.pkl', 'kgen': 'learn_kgen.pkl'}[job]
        if os.path.exists(fn_out):
            res = pickle.load(open(fn_out, 'rb'))
    if job == 'psweep':
        for name, (fn, L, mode, enc) in models.items():
            if not os.path.exists(fn):
                print('missing', fn); continue
            prm = load_model(fn, L)
            for P in P_list:
                r, ci = eval_set(name, prm, pool, scs, list(range(60)), P, 0.4, L, mode, enc, ci=True)
                res[(name, P)] = (r, ci)
                print(name, P, r.mean(), ci.mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('learn_psweep.pkl', 'wb'))
    elif job == 'cplx':
        for name, (fn, L, mode, enc) in [(n, models[n]) for n in ('LF', 'UNF') if n in models]:
            for Lt in range(0, 9):
                if name == 'UNF' and Lt == 0:
                    continue
                prm = load_model(fn, Lt)
                r = eval_set(name, prm, pool, scs, list(range(60)), 25.0, 0.4, Lt, mode, enc)
                res[(name, Lt)] = r
                print(name, Lt, r.mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('learn_cplx.pkl', 'wb'))
    elif job == 'heat':
        prm = load_model(models['LF'][0], 4)
        for z2 in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
            for P in [10, 20, 30, 40]:
                r, ci = eval_set('LF', prm, pool, scs, list(range(60, 80)), P, z2, 4, 'gt', True, ci=True)
                res[(z2, P)] = (r, ci)
                print(z2, P, r.mean(), ci.mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('learn_heat.pkl', 'wb'))
    elif job == 'kgen':
        for K in [16, 24, 32, 48, 56, 64]:
            raw = pickle.load(open('pool_K%d.pkl' % K, 'rb'))
            pk = stack_pool(raw); sk = [unpad(s) for s in raw]
            for name in [n for n in ['LF', 'LF0', 'GNN'] if n in models]:
                fn, L, mode, enc = models[name]
                prm = load_model(fn, L)
                r = eval_set(name, prm, pk, sk, list(range(20)), 25.0, 0.4, L, mode, enc)
                res[(name, K)] = r
                print(name, K, r.mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('learn_kgen.pkl', 'wb'))


# ============================================================================================
# Part 7: complexity counts
# ============================================================================================
# Every B x B factorization (Cholesky or eigendecomposition) is charged B^3/3, which favors
# S-WMMSE because its eigendecomposition costs more than a Cholesky factorization.
FL = dict(S=6, K=40, B=64, Sk=3, NR=4, M=2, d=64, Nb=3)


def flops_enc(K=FL['K'], mode='gt', S=FL['S'], B=FL['B'], d=FL['d'], Nb=FL['Nb'], M=FL['M']):
    """encoder; every real multiplication is charged as one complex multiplication"""
    E = S * K                                                           # link tokens
    fe = 9 + 3 * M                                                      # link features
    dense = E * (fe * d + d * d) + (K + S) * d * d + Nb * E * 4 * d * d  # embedding, u0/v0, link updates
    if mode == 'gt':
        # UT<-link and satellite<-link cross-attention (projections of all link tokens) and UT-UT attention
        att = Nb * (4 * E * d * d + 2 * K * d * d + 2 * S * d * d + 4 * E * d + 4 * K * d * d + 2 * K * K * d)
    else:
        att = Nb * (K + S) * 3 * d * d
    ffn = Nb * (K + S) * 4 * d * d
    heads = E * (2 * d * d + (1 + 2 * M) * d)                           # price and combiner heads
    feats = S * B * K * K                                               # beam-space Gram for features
    return dense + att + ffn + heads + feats


def flops_struct(K=FL['K'], S=FL['S'], B=FL['B']):
    """price map (9): Gram, one factorization per satellite, K right-hand sides, gains"""
    return S * (B ** 3 / 3 + 2 * B * B * K + B * K * K)


def flops_unf_layer(K=FL['K'], nu=16, S=FL['S'], NR=FL['NR'], M=FL['M'], Sk=FL['Sk']):
    return flops_struct(K) + nu * K * (S * NR * NR + 2 * NR ** 3 + S * NR * M) + K * Sk ** 3


def flops_swmmse_iter(K=FL['K'], nw=64, nbis=28, S=FL['S'], B=FL['B'], NR=FL['NR'], M=FL['M'], Sk=FL['Sk']):
    """one S-WMMSE iteration with update (10): one factorization per satellite, one bisection sweep"""
    return S * (B ** 3 / 3 + 3 * B * B * K + B * K * K) + nbis * (2 * S * B * K + K * Sk ** 3) \
        + nw * K * (S * NR * NR + 2 * NR ** 3 + S * NR * M)


def flops_swmmse_iter_perut(K=FL['K'], nw=64, nbis=28, S=FL['S'], B=FL['B'], NR=FL['NR'], M=FL['M'], Sk=FL['Sk']):
    """the same iteration with a standard per-UT update (one S_k B x S_k B factorization per UT)"""
    return K * (Sk * B) ** 3 / 3 + nbis * K * (Sk * B) ** 2 + S * (B * B * K + B * K * K) \
        + nw * K * (S * NR * NR + 2 * NR ** 3 + S * NR * M)


def flops_srzf(K=FL['K']):
    return flops_struct(K)


# ============================================================================================
# Part 8: pgfplots data tables and TikZ figures
# ============================================================================================
def cmd_figs(argv):
    OUT = argv[0] if argv else '../paper'
    D = OUT + '/data'
    os.makedirs(D, exist_ok=True)
    def load_pickle(fn):
        return pickle.load(open(fn, 'rb')) if os.path.exists(fn) else None

    def wtab(fn, cols, rows, blank_every=None):
        with open(os.path.join(D, fn), 'w') as f:
            f.write(' '.join(cols) + '\n')
            for i, r in enumerate(rows):
                f.write(' '.join('%.6g' % v for v in r) + '\n')
                if blank_every and (i + 1) % blank_every == 0:
                    f.write('\n')

    # ---------------------------------------------------------------- power sweep
    def merge(*fns):
        out = {}
        for fn in fns:
            d = load_pickle(fn)
            if d:
                out.update(d)
        return out or None

    bp, lp = merge(*sorted(glob.glob('bench_psweep*.pkl'))), load_pickle('learn_psweep.pkl')
    Ps = sorted(bp.keys()) if bp else []
    names_b = ['CB', 'SMRT', 'SRZF', 'SWMMSE']
    names_l = ['GNN', 'LF0', 'UNF', 'LF']
    rows = []
    for P in Ps:
        if lp is not None and not all((n, P) in lp for n in names_l):
            continue
        row = [P] + [np.mean([r[n] for r in bp[P]]) for n in names_b]
        row += [lp[(n, P)][0][:len(bp[P])].mean() if lp else np.nan for n in names_l]
        rows.append(row)
    wtab('psweep.dat', ['P'] + names_b + names_l, rows)
    print('psweep rows', len(rows))
    if rows:
        R = np.array(rows)
        for r in R:
            print(' P=%g  ' % r[0] + '  '.join('%s=%.1f' % (n, v) for n, v in zip(names_b + names_l, r[1:])))

    LEG = {'CB': 'Codebook BF', 'SMRT': 'S-MRT', 'SRZF': 'S-RZF', 'SWMMSE': r'S-WMMSE \cite{Shi2011}',
           'GNN': r'GNN \cite{Shen2021}', 'LF0': r'LEOFormer, $L=0$', 'UNF': 'Unfolded only', 'LF': r'LEOFormer, $L=4$'}
    STY = {'CB': 'sCB', 'SMRT': 'sMRT', 'SRZF': 'sRZF', 'SWMMSE': 'sWM', 'GNN': 'sGNN', 'LF0': 'sLF0', 'UNF': 'sUNF', 'LF': 'sLF'}

    def fig_psweep(R, order=('SMRT', 'SRZF', 'UNF', 'GNN', 'SWMMSE', 'LF0', 'LF'), zoom=('SWMMSE', 'GNN', 'LF0', 'LF'),
                   x0=29.0, x1=31.0, ins_w=2.0, ins_h=0.78, ins_x=8.4, ins_y=0.47, legend_ext=1.06):
        cols = ['P'] + names_b + names_l
        P = R[:, 0]
        ymax = np.ceil(R[:, 1:].max() * legend_ext / 100) * 100
        val = lambda n, x: np.interp(x, P, R[:, cols.index(n)])
        lo = min(min(val(n, x0), val(n, x1)) for n in zoom); hi = max(max(val(n, x0), val(n, x1)) for n in zoom)
        pad = 0.08 * (hi - lo)
        y0, y1 = lo - pad, hi + pad
        s = [r'\begin{tikzpicture}',
             r'\begin{axis}[name=main, width=0.98\columnwidth, height=3.6cm, xlabel={Transmit power per satellite $P_s$ [dBm]}, ylabel={Sum rate [bit/s/Hz]},',
             r'  xmin=5, xmax=45, ymin=0, ymax=%d, xtick={5,10,...,45}, legend columns=3, legend cell align=left,' % ymax,
             r'  legend style={font=\scriptsize, at={(1,1.03)}, anchor=south east, inner sep=1.5pt, /tikz/every even column/.append style={column sep=0.12cm}},',
             r'  legend image post style={xscale=0.8}]']
        for n in order:
            s.append(r'\addplot[%s] table[x=P, y=%s] {data/psweep.dat}; \addlegendentry{%s}' % (STY[n], n, LEG[n]))
        s += [r'\draw[gray!70!black, line width=0.5pt] (axis cs:%g,%g) rectangle (axis cs:%g,%g);' % (x0, y0, x1, y1),
              r'\coordinate (zbl) at (axis cs:%g,%g); \coordinate (ztl) at (axis cs:%g,%g);' % (x0, y0, x0, y1),
              r'\coordinate (insat) at (axis cs:%g,%g);' % (ins_x, ins_y * ymax),
              r'\end{axis}',
              r'\begin{axis}[name=ins, at={(insat)}, anchor=south west, width=%gcm, height=%gcm, scale only axis,' % (ins_w, ins_h),
              r'  xmin=%g, xmax=%g, ymin=%g, ymax=%g, xtick={%g}, xticklabels={}, extra x ticks={%g,%g}, extra x tick labels={}, ticklabel style={font=\scriptsize}, axis background/.style={fill=white}, grid=major, tick pos=left, yticklabel pos=left]' % (x0, x1, y0, y1, 0.5 * (x0 + x1), x0, x1)]
        for n in order:
            s.append(r'\addplot[%s, forget plot] table[x=P, y=%s] {data/psweep.dat};' % (STY[n], n))
        s += [r'\end{axis}',
              r'\draw[gray!70!black, line width=0.4pt] (ztl) -- (ins.north east) (zbl) -- (ins.south east);',
              r'\end{tikzpicture}']
        open(OUT + '/fig_psweep.tex', 'w').write('\n'.join(s) + '\n')

    if rows:
        fig_psweep(np.array(rows))

    # ---------------------------------------------------------- heat maps (zeta2, P)
    bh, lh = merge(*sorted(glob.glob('bench_heat?*.pkl'))), load_pickle('learn_heat.pkl')
    if bh is not None and lh is not None:
        keys = sorted(k for k in bh if k in lh)
        z2s = sorted(set(k[0] for k in keys)); Pz = sorted(set(k[1] for k in keys))
        full = [(z, P) for P in Pz for z in z2s]
        if all(k in bh and k in lh for k in full):
            rows = []
            for (z, P) in full:
                n = len(bh[(z, P)])
                wm = np.array([r['SWMMSE'] for r in bh[(z, P)]])
                rz = np.array([r['SRZF'] for r in bh[(z, P)]])
                lf, ci = lh[(z, P)][0][:n], lh[(z, P)][1][:n]
                rows.append([z, P, lf.mean(), wm.mean(), 100 * (lf.mean() / wm.mean() - 1), ci.mean(), rz.mean()])
            wtab('heat.dat', ['z2', 'P', 'LF', 'WM', 'gain', 'ci', 'RZF'], rows, blank_every=len(z2s))
            print('heat grid', len(z2s), 'x', len(Pz))
            for r in rows:
                print(' z2=%.1f P=%d LF=%.1f WM=%.1f gain=%.1f%% ci=%.3f' % tuple(r[:6]))

    # ------------------------------------------------------------- complexity
    bc, lc = bp, load_pickle('learn_cplx.pkl')
    if bc is not None and 25 in bc and lc is not None:
        tr = [r['SWMMSE_trace'] for r in bc[25]]
        its = sorted(tr[0].keys())
        T = np.array([[t[g] for g in its] for t in tr]).mean(0)
        wtab('cplx_wm.dat', ['f', 'r', 'it'], [[flops_srzf() + i * flops_swmmse_iter(), T[n], i] for n, i in enumerate(its)])
        I = its[-1] + 1
        lf = [[flops_enc() + flops_struct() + L * flops_unf_layer(), lc[('LF', L)].mean(), L] for L in range(0, 9) if ('LF', L) in lc]
        wtab('cplx_lf.dat', ['f', 'r', 'L'], lf)
        un = [[flops_srzf(), np.mean([r['SRZF'] for r in bc[25]]), 0]] + \
             [[flops_srzf() + L * flops_unf_layer(), lc[('UNF', L)].mean(), L] for L in range(1, 9) if ('UNF', L) in lc]
        wtab('cplx_unf.dat', ['f', 'r', 'L'], un)
        print('cplx: WM final %.1f after %d its, LF L=0..8:' % (T[-1], I), [round(x[1], 1) for x in lf])

    def fig_heat():
        s = r'''\begin{tikzpicture}
    \begin{axis}[name=a3d, width=6.4cm, height=3.8cm, view={-35}{28}, xlabel={$\sigma_\theta^2$ [rad$^2$]}, ylabel={$P_s$ [dBm]}, zlabel={Sum rate [bit/s/Hz]},
      xlabel style={sloped like x axis, font=\scriptsize}, ylabel style={sloped like y axis, font=\scriptsize}, zlabel style={font=\scriptsize}, ticklabel style={font=\scriptsize},
      colormap/viridis, xmin=0, xmax=1.2, ymin=10, ymax=40, ytick={10,20,30,40}, xtick={0,0.4,0.8,1.2}, ztick={200,400,600,800}, grid=major]
    \addplot3[mesh, draw=black, line width=0.35pt, mark=*, mark size=0.6pt, mark options={fill=black}] table[x=z2, y=P, z=WM] {data/heat.dat};
    \addplot3[surf, shader=interp, opacity=0.8] table[x=z2, y=P, z=LF] {data/heat.dat};
    \end{axis}
    \begin{axis}[at={($(a3d.east)+(1.35cm,0)$)}, anchor=west, name=ag, width=4.9cm, height=3.4cm, xlabel={$\sigma_\theta^2$ [rad$^2$]}, ylabel={$P_s$ [dBm]},
      ticklabel style={font=\scriptsize}, xlabel style={font=\scriptsize}, ylabel style={font=\scriptsize}, enlargelimits=false, grid=none, axis on top,
      colormap={gainmap}{rgb255=(40,90,180) rgb255=(150,185,230) rgb255=(255,255,255) rgb255=(245,160,120) rgb255=(200,30,45)}, point meta min=-%(gm)g, point meta max=%(gm)g, colorbar, colorbar style={width=0.18cm, font=\scriptsize, yticklabel pos=left},
      xtick={0,0.4,0.8,1.2}, ytick={10,20,30,40}]
    \addplot[matrix plot*, mesh/cols=%(nc)d, mesh/rows=%(nr)d, point meta=explicit, shader=flat corner] table[x=z2, y=P, meta=gain] {data/heat.dat};
    \end{axis}
    \begin{axis}[at={($(ag.east)+(2.15cm,0)$)}, anchor=west, name=ach, width=4.8cm, height=3.4cm, xlabel={$\sigma_\theta^2$ [rad$^2$]},
      ticklabel style={font=\scriptsize}, xlabel style={font=\scriptsize}, ylabel style={font=\scriptsize}, enlargelimits=false, grid=none, axis on top,
      colormap/cool, colorbar, colorbar style={width=0.18cm, font=\scriptsize, yticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2}},
      xtick={0,0.4,0.8,1.2}, ytick={10,20,30,40}]
    \addplot[matrix plot*, mesh/cols=%(nc)d, mesh/rows=%(nr)d, point meta=explicit, shader=flat corner] table[x=z2, y=P, meta=ci] {data/heat.dat};
    \end{axis}
    %% sub-figure labels under the sub-figures, on one common baseline
    \coordinate (low) at (current bounding box.south);
    \node[anchor=north, font=\scriptsize, inner sep=2pt] at (a3d.south |- low) {(a) LEOFormer (surface) vs.\ S-WMMSE (mesh)};
    \node[anchor=north, font=\scriptsize, inner sep=2pt] at (ag.south |- low) {(b) Gain of LEOFormer over S-WMMSE [\%%]};
    \node[anchor=north, font=\scriptsize, inner sep=2pt] at (ach.south |- low) {(c) Coherence index $\chi$ of LEOFormer};
    \end{tikzpicture}
    '''
        return s

    if bh is not None and lh is not None and os.path.exists(D + '/heat.dat'):
        gmax = np.abs(np.loadtxt(D + '/heat.dat', skiprows=1)[:, 4]).max()
        open(OUT + '/fig_heat.tex', 'w').write(fig_heat() % {'nc': len(z2s), 'nr': len(Pz), 'gm': np.ceil(gmax * 1.05 * 2) / 2})

    # --------------------------------------------------------- load_pickle generalization
    bk, lk = load_pickle('bench_kgen.pkl'), load_pickle('learn_kgen.pkl')
    if bk is not None and lk is not None and bp is not None and lp is not None:
        Ks = sorted(set(k for k in bk if all((n, k) in lk for n in ('LF', 'LF0', 'GNN'))))
        rows = []
        for K in sorted(Ks + [40]):
            if K == 40:
                b = bp[25][:60]; l = {n: lp[(n, 25)][0][:60] for n in ('LF', 'LF0', 'GNN')}
            else:
                b = bk[K]; l = {n: lk[(n, K)] for n in ('LF', 'LF0', 'GNN')}
            rows.append([K] + [np.mean([r[n] for r in b]) for n in ('CB', 'SRZF', 'SWMMSE')] + [l[n].mean() for n in ('GNN', 'LF0', 'LF')])
        wtab('kgen.dat', ['K', 'CB', 'SRZF', 'SWMMSE', 'GNN', 'LF0', 'LF'], rows)
        for r in rows:
            print(' K=%d ' % r[0] + ' '.join('%.1f' % v for v in r[1:]))

    def nice_ticks(lo, hi, n=3):
        span = hi - lo
        for st in (0.5, 1, 2, 2.5, 4, 5, 10, 20, 25, 50):
            t0 = np.ceil(lo / st) * st
            ts = np.arange(t0, hi + 1e-9, st)
            if len(ts) <= n:
                return [float('%g' % t) for t in ts]
        return [lo, hi]


    def fig_cplxk(ins_w=1.7, ins_h=0.85, ins_x=1.5e9, ins_frac=0.06):
        wm = np.loadtxt(D + '/cplx_wm.dat', skiprows=1); lf = np.loadtxt(D + '/cplx_lf.dat', skiprows=1)
        un = np.loadtxt(D + '/cplx_unf.dat', skiprows=1); kg = np.loadtxt(D + '/kgen.dat', skiprows=1)
        wfin = wm[-1, 1]
        ymin = np.floor(min(un[:, 1].min(), wm[:, 1].min()) / 20) * 20 - 20
        ymax = np.ceil(max(lf[:, 1].max(), wm[:, 1].max()) / 20) * 20 + 90
        # inset window around the LEOFormer operating points (L >= 1) and the final S-WMMSE rate
        zx0, zx1 = lf[1:, 0].min() / 1.25, lf[:, 0].max() * 1.25
        zv = np.concatenate([lf[1:, 1], [wfin]])
        zy0, zy1 = zv.min(), zv.max()
        pad = 0.12 * (zy1 - zy0) + 1e-6
        zy0, zy1 = zy0 - pad, zy1 + pad
        yt = nice_ticks(zy0, zy1)
        # load_pickle sweep as the gap to S-WMMSE in percent
        cols = ['K', 'CB', 'SRZF', 'SWMMSE', 'GNN', 'LF0', 'LF']
        gap = {n: 100 * (kg[:, cols.index(n)] / kg[:, cols.index('SWMMSE')] - 1) for n in ('GNN', 'LF0', 'LF')}
        glo = min(min(g.min() for g in gap.values()), 0); ghi = max(max(g.max() for g in gap.values()), 0)
        gpad = 0.15 * (ghi - glo)
        s = [r'\begin{tikzpicture}',
             r'\begin{axis}[name=ac, width=0.96\columnwidth, height=3.3cm, xmode=log, xlabel={Multiplications per snapshot}, ylabel={Sum rate [bit/s/Hz]}, clip=false,',
             r'  xmin=1e6, xmax=1e11, ymin=%g, ymax=%g, legend columns=3, legend image post style={xscale=0.8},' % (ymin, ymax),
             r'  legend style={font=\scriptsize, at={(0.02,0.96)}, anchor=north west, inner sep=1.5pt, /tikz/every even column/.append style={column sep=0.15cm}}]',
             r'\addplot[sWM, mark=none, line width=1pt] table[x=f, y=r] {data/cplx_wm.dat}; \addlegendentry{S-WMMSE}',
             r'\addplot[sUNF] table[x=f, y=r] {data/cplx_unf.dat}; \addlegendentry{Unfolded only}',
             r'\addplot[sLF] table[x=f, y=r] {data/cplx_lf.dat}; \addlegendentry{LEOFormer}',
             r'\draw[cWM, densely dashed, line width=0.5pt] (axis cs:1e6,%g) -- (axis cs:1e11,%g);' % (wfin, wfin),
             r'\draw[gray!70!black, line width=0.5pt] (axis cs:%g,%g) rectangle (axis cs:%g,%g);' % (zx0, zy0, zx1, zy1),
             r'\coordinate (zbl) at (axis cs:%g,%g); \coordinate (zbr) at (axis cs:%g,%g);' % (zx0, zy0, zx1, zy0),
             r'\coordinate (insat) at (axis cs:%g,%g);' % (ins_x, ymin + ins_frac * (ymax - ymin)),
             r'\end{axis}',
             r'\begin{axis}[name=ins, at={(insat)}, anchor=south west, width=%gcm, height=%gcm, scale only axis, xmode=log,' % (ins_w, ins_h),
             r'  xmin=%g, xmax=%g, ymin=%g, ymax=%g, ytick={%s}, ticklabel style={font=\scriptsize}, axis background/.style={fill=white}, grid=major, tick pos=left, log basis x=10, xticklabels={}]' % (zx0, zx1, zy0, zy1, ','.join('%g' % t for t in yt)),
             r'\addplot[sUNF, forget plot] table[x=f, y=r] {data/cplx_unf.dat};',
             r'\addplot[sLF, forget plot] table[x=f, y=r] {data/cplx_lf.dat};',
             r'\draw[cWM, densely dashed, line width=0.7pt] (axis cs:%g,%g) -- (axis cs:%g,%g);' % (zx0, wfin, zx1, wfin),
             r'\end{axis}',
             r'\draw[gray!70!black, line width=0.4pt] (zbl) -- (ins.north west) (zbr) -- (ins.north east);',
             r'\node[anchor=north, font=\scriptsize, inner sep=2pt] at (ac.south |- ac.outer south) {(a)};',
             r'\begin{axis}[name=bk, at={($(ac.south)-(0,1.6cm)$)}, anchor=north, width=0.96\columnwidth, height=2.85cm, xlabel={Number of UTs $K$}, ylabel={Rate gap [\%]}, clip=false, set layers,',
             r'  xmin=16, xmax=64, ymin=%g, ymax=%g, xtick={16,24,...,64}]' % (np.floor(glo - gpad), np.ceil(ghi + gpad))]
        s += [r'\pgfonlayer{axis background}',
              r'\fill[gray!13] ({axis cs:16,0}|-{rel axis cs:0,0}) rectangle ({axis cs:20,0}|-{rel axis cs:0,1});',
              r'\fill[gray!13] ({axis cs:60,0}|-{rel axis cs:0,0}) rectangle ({axis cs:64,0}|-{rel axis cs:0,1});',
              r'\endpgfonlayer',
              r'\draw[cWM, densely dashed, line width=0.7pt] (axis cs:16,0) -- (axis cs:64,0);']
        for n in ('GNN', 'LF0', 'LF'):
            s.append(r'\addplot[%s] table[x=K, y expr={100*(\thisrow{%s}/\thisrow{SWMMSE}-1)}] {data/kgen.dat};' % (STY[n], n))
        s += [r'\end{axis}', r'\node[anchor=north, font=\scriptsize, inner sep=2pt] at (bk.south |- bk.outer south) {(b)};', r'\end{tikzpicture}']
        open(OUT + '/fig_cplxk.tex', 'w').write('\n'.join(s) + '\n')


    if os.path.exists(D + '/cplx_lf.dat') and os.path.exists(D + '/kgen.dat'):
        fig_cplxk()


if __name__ == '__main__':
    cmds = {'pool': cmd_pool, 'train': cmd_train, 'bench': cmd_bench, 'eval': cmd_eval, 'figs': cmd_figs}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(1)
    cmds[sys.argv[1]](sys.argv[2:])
