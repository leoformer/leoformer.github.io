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

Revision experiments (resubmission of CL2026-3673), run after the pipeline above:
  python leoformer_sim.py train --mode gnn  --L 4 --steps 600 --bs 12 --lr 3e-4 --init m_gnn_L0.pkl --out m_gnn_L4.pkl
  python leoformer_sim.py train --mode gtnb --L 0 --steps 1500 --bs 16 --lr 1e-3 --out m_gtnb_L0.pkl     (no leakage bias)
  python leoformer_sim.py train --mode gtnb --L 4 --steps 600 --bs 12 --lr 3e-4 --init m_gtnb_L0.pkl --out m_gtnb_L4.pkl
  python leoformer_sim.py train --mode gt --L 4 --nu 4 --steps 600 --bs 12 --lr 3e-4 --init m_gt_L0.pkl --out m_gt_L4_nu4.pkl
        (also --nu 8 -> m_gt_L4_nu8.pkl, --nu 32 -> m_gt_L4_nu32.pkl, and --seed 1 -> m_gt_L4_s1.pkl)
  python leoformer_sim.py rev longcold 25 0 60       (2000 S-WMMSE iterations from S-RZF, any split of the
  python leoformer_sim.py rev longcold 30 0 10        snapshot range works)
  python leoformer_sim.py rev longcold 40 0 10
  python leoformer_sim.py rev longwarm 40 0 10       (from the LEOFormer output, 64 and 256 samples)
  python leoformer_sim.py rev long40ext 0 10         (6000 iterations at 40 dBm, from S-RZF and from LEOFormer)
  python leoformer_sim.py rev bisect                 (joint bisection versus Gauss-Seidel)
  python leoformer_sim.py rev pools                  (S=4, S=8, TR 38.811 K-factors, hotspot drop)
  python leoformer_sim.py rev benchpool S4           (also S8, kdu, krural, clu)
  python leoformer_sim.py rev2 evalpool S4,S8,kdu,krural,clu
  python leoformer_sim.py rev2 corr                  (also phase, etaal, nuvar, nusweep, jxconv, prices)
  python leoformer_sim.py rev2 prices40w 0 10        (prices at the 6000-iteration warm starts, 40 dBm)
  python leoformer_sim.py rev2 timeall               (also timing and timenp: run each alone on one core,
                                                       e.g. taskset -c 0 with OMP_NUM_THREADS=1)
  python leoformer_sim.py figsrev ../paper ../response
  python leoformer_sim.py figsresp ../paper ../response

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


# Ricean K-factor [dB] (mean, std) versus elevation 10:10:90 deg, 3GPP TR 38.811 Tables 6.7.2-1a and 6.7.2-7a (S band, LOS)
TR38811_K = {'du': ([4.4, 9.0, 9.3, 7.9, 7.4, 7.0, 6.9, 6.5, 6.8], [3.3, 6.6, 6.1, 4.0, 3.0, 2.6, 2.2, 2.1, 1.9]),
             'rural': ([24.72, 12.31, 8.05, 6.21, 5.04, 4.42, 3.92, 3.65, 3.59], [5.07, 5.75, 5.46, 5.23, 3.95, 3.75, 2.56, 1.77, 1.77])}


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
        self.min_el = 10.0; self.kmodel = 'lin'; self.ncl = 0; self.rcl = 2e3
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
    if cfg.ncl == 0:
        lat, lon = dest(lat0, lon0, cfg.radius * np.sqrt(rng.uniform(0, 1, K)), rng.uniform(0, 2 * np.pi, K))
    else:   # hotspots: ncl cluster centers in the disc, UTs uniform within rcl of their center
        clat, clon = dest(lat0, lon0, cfg.radius * np.sqrt(rng.uniform(0, 1, cfg.ncl)), rng.uniform(0, 2 * np.pi, cfg.ncl))
        ci = np.arange(K) % cfg.ncl
        lat, lon = dest(clat[ci], clon[ci], cfg.rcl * np.sqrt(rng.uniform(0, 1, K)), rng.uniform(0, 2 * np.pi, K))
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
    zk = rng.standard_normal((S, K))
    if cfg.kmodel == 'lin':
        kap_db = 6 + 8 * np.sin(np.maximum(el, 0)) + 1.5 * zk + cfg.kappa_off
    else:   # elevation tables of 3GPP TR 38.811 (S band, LOS), linear interpolation in elevation
        mu_t, sd_t = TR38811_K[cfg.kmodel]
        e = np.clip(np.rad2deg(el), 10, 90)
        kap_db = np.interp(e, np.arange(10, 91, 10), mu_t) + np.interp(e, np.arange(10, 91, 10), sd_t) * zk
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
              Afull=Afull, el=el, beams=beams, km=np.ones(K), dist=dist, up=up)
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
        r['SWMMSE_objs'] = np.array(objs)
    else:
        W = out
    r['SWMMSE'] = ergodic_rate(sc, *gains_from_W(sc, W)).sum()
    r['SWMMSE_ut'] = ergodic_rate(sc, *gains_from_W(sc, W)).astype(np.float32)    # per-UT rates
    r['W'] = W.astype(np.complex64)
    if z2 == 0.0:
        # perfect synchronization: second start from the S-WMMSE solution for sigma^2 = 0.2, keep the better
        set_phase(sc, 0.2)
        W2 = swmmse(sc, M, W0, n_w=64, iters=200)
        set_phase(sc, 0.0)
        W3 = swmmse(sc, M, W2, n_w=64, iters=200)
        r['SWMMSE_cold'] = r['SWMMSE']
        r3 = ergodic_rate(sc, *gains_from_W(sc, W3)).sum()
        if r3 > r['SWMMSE']:
            r['SWMMSE'] = r3; r['W'] = W3.astype(np.complex64)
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
        if mode in ('gt', 'gtnb'):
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
        if mode in ('gt', 'gtnb'):
            kv = jnp.swapaxes(e + v[:, :, None], 1, 2)                           # x,K,S,d
            u = ln(L[0], u + mha(b['xu'], u[:, :, None], kv, H)[:, :, 0])
            # leakage bias w_h c_{k,j}; mode 'gtnb' is the ablation without it (bias set to zero)
            bias = (b['bw'][None, :, None, None] * cpl[:, None] + b['bb'][None, :, None, None]) if mode == 'gt' else None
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
    return gains_ZX(bt, *wmmse_layer_ZX(bt, hb, ph, gs, pint, lmu, lpr))


def wmmse_layer_ZX(bt, hb, ph, gs, pint, lmu, lpr):
    """one unfolded stochastic-WMMSE layer in the structured (price, stream) domain.
    Each layer draws its own N_u samples (no reuse across layers). Safeguard: 1 - c*alpha >= 1e-6."""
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
    return Z, X


def init_model(key, fe, M, L, mode='gt'):
    return {'enc': init_former(key, fe, M, mode=mode), 'lmu': jnp.zeros(L), 'lpr': jnp.zeros(L)}


def forward(params, bt, key, M, L, n_u, mode='gt', use_enc=True, return_all=False, return_ZX=False):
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
    if return_ZX == 'price':
        return price
    Q = bt['Q']; B = Q.shape[2]
    A = jnp.eye(B) + jnp.einsum('xsbk,xsk,xsck->xsbc', jnp.conj(Q), price.astype(Q.dtype), Q)
    Z = jnp.linalg.solve(A, jnp.conj(Q)); X = t
    gs, pint = gains_ZX(bt, Z, X)
    outs = [(gs, pint)]
    keys = jax.random.split(key, max(L, 1))
    for l in range(L):
        hb, ph = jx_draw(bt, keys[l], n_u)
        Z, X = wmmse_layer_ZX(bt, hb, ph, gs, pint, params['lmu'][l], params['lpr'][l])
        gs, pint = gains_ZX(bt, Z, X)
        outs.append((gs, pint))
    if return_ZX:
        return full_gains(bt, Z, X)
    return outs if return_all else outs[-1]


def full_gains(bt, Z, X):
    """all cross gains g_{s,k,j,m} = q_{s,k}^T w_{s,j,m} (after per-satellite power scaling)"""
    Q = bt['Q']; o = bt['o']
    G = jnp.einsum('xsbk,xsbj->xskj', Q, Z)
    zn = jnp.sum(jnp.abs(Z) ** 2, -2)
    xn = jnp.sum(jnp.abs(X) ** 2, -1) * o
    a2 = bt['P'] / jnp.maximum(jnp.sum(zn * xn, -1), 1e-20)
    return jnp.sqrt(a2)[..., None, None, None] * G[..., None] * (X * o[..., None])[:, :, None]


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

def eval_set(tag, params, pool, scs, idx, P, z2, L, mode='gt', use_enc=True, ci=False, nu=16):
    """sum rates on the common test draws; with ci=True also the stream-basis coherence index chi
    (previous version) and the basis-invariant cross-satellite share eta of the desired power, per
    snapshot (mean over UTs), and the rate with independently randomized cross-satellite phases"""
    gs, pint = predict(params, pool, idx, P, z2, L, mode, use_enc, nu=nu)
    rs, cis, etas, rus = [], [], [], []
    for n, i in enumerate(idx):
        sc = scs[i]; set_power(sc, P); set_phase(sc, z2)
        K = int(sc['km'].sum())
        r = ergodic_rate(sc, gs[n][:, :K], pint[n][:, :K]).sum()
        rs.append(r)
        if ci:
            cis.append(coherence(gs[n][:, :K], sc['o']).mean())
            D, Dinc = desired_split(sc, gs[n][:, :K])
            etas.append(np.mean((D - Dinc) / np.maximum(D, 1e-30)))
            rus.append(rate_uniform_phase(sc, gs[n][:, :K], pint[n][:, :K]).sum())
    return (np.array(rs), np.array(cis), np.array(etas), np.array(rus)) if ci else np.array(rs)


def cmd_eval(argv):
    job = argv[0]
    te_raw = pickle.load(open('pool_test.pkl', 'rb'))
    pool = stack_pool(te_raw)
    scs = [unpad(s) for s in te_raw]
    models = {k: MODELS[k] for k in ('LF', 'LF0', 'GNN', 'UNF', 'GNN4', 'NB0', 'NB4', 'LFs1')}
    P_list = [5, 10, 15, 20, 25, 30, 35, 40, 45]
    t0 = time.time()
    res = {}
    only = argv[1].split(",") if len(argv) > 1 else None             # re-evaluate only these models, keep the rest
    if only:
        models = {k: v for k, v in models.items() if k in only}
        fn_out = {'psweep': 'learn_psweep.pkl', 'cplx': 'learn_cplx.pkl', 'heat': 'learn_heat.pkl', 'kgen': 'learn_kgen.pkl'}[job]
        if os.path.exists(fn_out):
            res = pickle.load(open(fn_out, 'rb'))
    if job == 'psweep':
        for name, (fn, L, mode, enc, nu) in models.items():
            if not os.path.exists(fn):
                print('missing', fn); continue
            prm = load_model(fn, L)
            for P in P_list:
                out = eval_set(name, prm, pool, scs, list(range(60)), P, 0.4, L, mode, enc, ci=True, nu=nu)
                res[(name, P)] = out
                print(name, P, out[0].mean(), out[1].mean(), out[2].mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('learn_psweep.pkl', 'wb'))
    elif job == 'cplx':
        for name, (fn, L, mode, enc, nu) in [(n, models[n]) for n in ('LF', 'UNF') if n in models]:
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
                out = eval_set('LF', prm, pool, scs, list(range(60, 80)), P, z2, 4, 'gt', True, ci=True)
                res[(z2, P)] = out
                print(z2, P, out[0].mean(), out[1].mean(), out[2].mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('learn_heat.pkl', 'wb'))
    elif job == 'kgen':
        for K in [16, 24, 32, 48, 56, 64]:
            raw = pickle.load(open('pool_K%d.pkl' % K, 'rb'))
            pk = stack_pool(raw); sk = [unpad(s) for s in raw]
            for name in [n for n in ['LF', 'LF0', 'GNN', 'GNN4', 'NB4'] if n in models]:
                fn, L, mode, enc, nu = models[name]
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


# ============================================================================================
# Part 9: experiments added in the revision (reviewer requests)
# ============================================================================================
# 9a  batched S-WMMSE in JAX (same update (10) and joint bisection as the numpy version), used for
#     long-budget runs, warm starts from LEOFormer, larger sample averages and wall-clock timing
# 9b  basis-invariant cross-satellite share of the desired power, and phase-randomized rates
# 9c  partially correlated interference from geometry (differential delay vs. cyclic prefix)
# 9d  learned prices versus theoretical prices (8) at converged S-WMMSE solutions
# 9e  wall-clock timing of LEOFormer and S-WMMSE on the same hardware and batch

def stack_eval(scs, dtype=np.complex64):
    """stack unpadded snapshots with a common K (test pools) for the batched JAX solvers"""
    K = int(scs[0]['km'].sum())
    out = {k: np.stack([s[k][..., :K] if k not in ('Q',) else s[k][..., :K] for s in scs]) for k in KEYS}
    rdt = np.float32 if dtype == np.complex64 else np.float64
    for k in ('Q', 'b', 'Lc'):
        out[k] = out[k].astype(dtype)
    for k in ('o', 'km', 'gamma', 'kappa_db', 'rho', 'rhot', 'el'):
        out[k] = out[k].astype(rdt)
    return out


def take_eval(pool, idx, PdBm, zeta2):
    bt = {k: jnp.asarray(v[idx]) for k, v in pool.items()}
    rdt = pool['gamma'].dtype
    S = pool['o'].shape[1]
    bt['P'] = jnp.asarray(np.full((len(idx), S), 10 ** (PdBm / 10), rdt))
    bt['zeta2'] = jnp.full(bt['gamma'].shape, zeta2, rdt)
    bt['phib'] = jnp.exp(-bt['zeta2'] / 2)
    return bt


def jx_stats(hb, ph, gs, pint):
    """sample statistics of the WMMSE receivers and weights: prices c, Phi, Lambda, omega and the
    sample-average rate"""
    n = hb.shape[1]; M = gs.shape[-1]; NR = hb.shape[-1]
    h = ph[..., None] * hb
    G = jnp.einsum('xnska,xskm->xnkam', h, gs)
    N = jnp.eye(NR, dtype=hb.dtype) + jnp.einsum('xsk,xnska,xnskb->xnkab', pint.astype(hb.dtype), hb, jnp.conj(hb))
    T = N + G @ jnp.conj(jnp.swapaxes(G, -1, -2))
    Ti = jnp.linalg.inv(T)
    U = Ti @ G
    E = jnp.eye(M, dtype=hb.dtype) - jnp.conj(jnp.swapaxes(G, -1, -2)) @ U
    E = (E + jnp.conj(jnp.swapaxes(E, -1, -2))) / 2
    Om = jnp.linalg.inv(E)
    UO = U @ Om
    UOU = UO @ jnp.conj(jnp.swapaxes(U, -1, -2))
    c = jnp.real(jnp.einsum('xnska,xnkab,xnskb->xsk', jnp.conj(hb), UOU, hb)) / n
    Phi = jnp.einsum('xnska,xnkab,xntkb->xkst', jnp.conj(h), UOU, h) / n
    Lam = jnp.einsum('xnska,xnkam->xksm', jnp.conj(h), UO) / n
    rate = (hlogdet(T) - hlogdet(N)).mean(1) / np.log(2)
    return c, Phi, Lam, rate


def jx_swmmse_step(bt, hb, ph, gs, pint, nbis=28):
    """one S-WMMSE iteration: statistics, one eigendecomposition per satellite, joint bisection of the
    per-satellite multipliers (each bisection step repeats the per-UT S_k x S_k solves of all UTs,
    which couples the satellites), then power rescaling. Returns new (gs, pint), the sample rate of
    the input precoder, the multipliers and the relative power error left by the bisection."""
    o = bt['o']; Q = bt['Q']; S = o.shape[1]
    c, Phi, Lam, rate = jx_stats(hb, ph, gs, pint)
    c = c * bt['km'][:, None]
    A = jnp.einsum('xsbk,xsk,xsck->xsbc', jnp.conj(Q), c.astype(Q.dtype), Q)
    lam, E = jnp.linalg.eigh(A)
    lam = jnp.maximum(lam, 0)
    Pm = jnp.einsum('xsba,xsbk->xsak', jnp.conj(E), jnp.conj(Q))
    P2 = jnp.abs(Pm) ** 2
    eyeS = jnp.eye(S, dtype=Q.dtype)

    def upd(mu):
        d = 1.0 / (lam + mu[..., None])
        al = jnp.einsum('xsb,xsbk->xsk', d, P2)
        zn = jnp.einsum('xsb,xsbk->xsk', d ** 2, P2)
        kap = o * al / jnp.maximum(1 - c * al, 1e-12)
        Kd = jnp.einsum('xsk,st->xkst', kap, eyeS).astype(Q.dtype)
        Y = jnp.linalg.solve(eyeS + Kd @ Phi, Kd @ Lam)
        X = jnp.transpose(Y, (0, 2, 1, 3)) * jnp.where(o > 0, 1 / jnp.maximum(al, 1e-30), 0)[..., None]
        pw = jnp.sum(zn * jnp.sum(jnp.abs(X) ** 2, -1), -1)
        return pw, X, d

    scale = jnp.maximum(lam.max(-1), 1e-12)
    lo0 = jnp.log(scale) - 25.0; hi0 = jnp.log(scale) + 12.0

    def body(i, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        pw, _, _ = upd(jnp.exp(mid))
        big = pw > bt['P']
        return jnp.where(big, mid, lo), jnp.where(big, hi, mid)

    lo, hi = jax.lax.fori_loop(0, nbis, body, (lo0, hi0))
    mu = jnp.exp(hi)
    pw, X, d = upd(mu)
    perr = jnp.abs(pw / bt['P'] - 1)
    Z = jnp.einsum('xsba,xsa,xsak->xsbk', E, d.astype(Q.dtype), Pm)
    gs2, pint2 = gains_ZX(bt, Z, X)
    return gs2, pint2, rate, mu, perr, Z, X


_sw_cache = {}
def jx_swmmse(bt, gs0, pint0, iters, n_w=64, seed=99, keep=(), nbis=28):
    """batched S-WMMSE from (gs0, pint0) on a fixed sample average of n_w draws.
    Returns final (gs, pint), the sample objective per iteration, and the iterates listed in keep."""
    key = (n_w, nbis)
    if key not in _sw_cache:
        _sw_cache[key] = jax.jit(lambda bt, hb, ph, g, p: jx_swmmse_step(bt, hb, ph, g, p, nbis))
    f = _sw_cache[key]
    hb, ph = jx_draw(bt, jax.random.PRNGKey(seed), n_w)
    hb = hb.astype(bt['Q'].dtype); ph = ph.astype(bt['Q'].dtype)
    gs, pint = gs0, pint0
    objs, kept, perrs = [], {}, []
    for it in range(iters):
        if it in keep:
            kept[it] = (np.asarray(gs), np.asarray(pint))
        gs, pint, rate, mu, perr, Z, X = f(bt, hb, ph, gs, pint)
        objs.append(np.asarray((rate * bt['km']).sum(-1)))
        perrs.append(np.asarray(perr))
    if iters in keep:
        kept[iters] = (np.asarray(gs), np.asarray(pint))
    return gs, pint, np.array(objs), kept, dict(mu=np.asarray(mu), perr=np.array(perrs), Z=Z, X=X)


def jx_srzf(bt, M):
    T0, _ = stream_basis(bt, M)
    return struct_gains(bt, jx_price_rzf(bt) * bt['km'][:, None], T0)


# ------------------------------------------------------------------ 9b coherent share
def desired_split(sc, gs, n=256, seed=4321, uniform_phase=False):
    """per-UT desired power E||G_k||_F^2 (with the phase errors) and its incoherent part
    sum_s E||h_{s,k} g_{s,k,k}^T||^2. The cross-satellite share (D - D_inc)/D is invariant to any
    unitary rotation of the stream basis of UT k."""
    rng = np.random.default_rng(seed)
    hb, ph = np_draw(sc, n, rng)
    if uniform_phase:
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, ph.shape))
    G = np.einsum('nsk,nska,skm->nkam', ph, hb, gs)
    D = np.sum(np.abs(G) ** 2, (-1, -2)).mean(0)
    Dinc = np.einsum('nska->sk', np.abs(hb) ** 2 / n) * np.sum(np.abs(gs) ** 2, -1)
    return D, Dinc.sum(0)


def rate_uniform_phase(sc, gs, pint, n=256, seed=4321):
    """ergodic rate with the cross-satellite phases independently randomized (uniform)"""
    rng = np.random.default_rng(seed)
    hb, ph = np_draw(sc, n, rng)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, ph.shape))
    return rate_samples(hb, ph, gs, pint).mean(0) * sc['km']


# ------------------------------------------------------------------ 9c correlated interference
T_SYM = 1 / 30e3            # useful OFDM symbol, 30 kHz
T_CP = 2.34e-6              # normal cyclic prefix at 30 kHz


def overlap_weights(delta, nsym=8):
    """fraction of the FFT window of the victim UT that captures OFDM symbol n+m (m=-nsym..nsym) of a
    copy arriving with timing offset delta (s). A symbol is captured cyclically while the window lies
    within its CP plus useful part. Returns (..., 2*nsym+1)."""
    Ts = T_SYM + T_CP
    m = np.arange(-nsym, nsym + 1)
    a0 = delta[..., None] + m * Ts                 # start of the CP of symbol n+m
    lo = np.maximum(a0, T_CP); hi = np.minimum(a0 + Ts, Ts)
    return np.clip(hi - lo, 0, None) / T_SYM


def corr_from_geometry(sc):
    """correlation of the copies of d_j at UT k sent by satellites s and s' (|rho| matrix S x S per
    pair k, j). Copies are pre-compensated for UT j, and arrive at UT k with offsets
    delta_s = (d_{s,k} - d_{s,j}) / c relative to the desired signal of UT k. Different symbols are
    independent, and the part of a copy outside the captured symbols is treated as independent."""
    d = sc['dist']                                    # S,K
    delta = (d[:, :, None] - d[:, None, :]) / C0      # S,K(victim),J(intended)
    w = overlap_weights(delta)                        # S,K,J,m
    R = np.einsum('skjm,tkjm->kjst', w, w)
    S = d.shape[0]
    diag = np.einsum('kjss->kjs', R)
    R = R + np.einsum('kjs,st->kjst', 1 - diag, np.eye(S))
    return R


def rate_corr(sc, g, R, n=256, seed=4321):
    """ergodic rate when the copies of each interfering stream are correlated with |rho| = R[k,j]
    and a random relative phase per block (residual Doppler and delay phase), desired part unchanged.
    g: full cross gains S,K(victim),J(intended),M."""
    rng = np.random.default_rng(seed)
    hb, ph = np_draw(sc, n, rng)
    S, K, NR = hb.shape[1:]
    gs = np.einsum('skkm->skm', g)
    out = np.zeros((n, K))
    off = np.ones((K, K)) - np.eye(K)
    for c0 in range(0, n, 32):
        h = hb[c0:c0 + 32]; p = ph[c0:c0 + 32]; nn = h.shape[0]
        phi = np.exp(1j * rng.uniform(0, 2 * np.pi, (nn, S, K, K)))
        C = R[None] * np.einsum('nskj,ntkj->nkjst', phi, phi.conj())
        A = np.einsum('nska,skjm->nkjmas', h, g) * off[None, :, :, None, None, None]
        Nk = np.eye(NR) + np.einsum('nkjmas,nkjst,nkjmbt->nkab', A, C, A.conj())
        G = np.einsum('nsk,nska,skm->nkam', p, h, gs)
        T = Nk + G @ np.conj(np.swapaxes(G, -1, -2))
        out[c0:c0 + nn] = (np.linalg.slogdet(T)[1] - np.linalg.slogdet(Nk)[1]) / np.log(2)
    return out.mean(0) * sc['km']


# ------------------------------------------------------------------ 9d theoretical prices
def theory_prices(sc, gs, pint, n=256, seed=4321):
    """prices (8) with omega_k = 1, evaluated by Monte Carlo at a given precoder (equal to the WMMSE
    price E{h^H U Omega U^H h} at the MMSE receiver)"""
    hb, ph = np_draw(sc, n, np.random.default_rng(seed))
    NR = hb.shape[-1]
    G = np.einsum('nsk,nska,skm->nkam', ph, hb, gs)
    N = np.eye(NR) + np.einsum('sk,nska,nskb->nkab', pint, hb, hb.conj())
    Ni = np.linalg.inv(N); Ti = np.linalg.inv(N + G @ np.conj(np.swapaxes(G, -1, -2)))
    D = Ni - Ti
    return np.real(np.einsum('nska,nkab,nskb->sk', hb.conj(), D, hb)) / n / np.log(2)


# ------------------------------------------------------------------ numpy S-WMMSE with diagnostics
def swmmse_diag(sc, M, W0, n_w=64, iters=200, seed=99, grid=(), gs_mode='exact'):
    """S-WMMSE as in swmmse() with diagnostics: sample objective per iteration, true ergodic rate
    (256 draws) at the iterations in grid, final multipliers mu and prices c, and the relative power
    error left by the joint bisection before rescaling. gs_mode='gs' replaces the joint bisection by
    Gauss-Seidel bisection sweeps (one satellite at a time with the others fixed, 6 sweeps), which
    resolves the coupling of the satellites exactly at about 36 times the cost."""
    hb, ph = np_draw(sc, n_w, np.random.default_rng(seed))
    W = W0; mu = None
    objs, trace, perr = [], {}, []
    S = sc['Q'].shape[0]
    for it in range(iters + 1):
        if it in grid:
            trace[it] = float(ergodic_rate(sc, *gains_from_W(sc, W)).sum())
        gs, pint = gains_from_W(sc, W)
        c, Phi, Lam, om, rate = wmmse_stats(hb, ph, gs, pint)
        objs.append(float(np.sum(rate * sc['km'])))
        if it == iters:
            break
        if gs_mode == 'exact':
            W, mu = wmmse_project(sc, c, Phi, Lam, mu0=mu)
            pw, *_ = wmmse_update(sc, c, Phi, Lam, mu)
        else:
            _, _, _, eig = wmmse_update(sc, c, Phi, Lam, np.ones(S))
            scale = np.maximum(eig[0].max(1), 1e-12)
            lmu = np.log(1e-2 * scale) if mu is None else np.log(mu)
            for sw in range(6):
                for s in range(S):
                    lo = np.log(scale[s]) - 25.0; hi = np.log(scale[s]) + 12.0
                    for _ in range(28):
                        mid = 0.5 * (lo + hi); t = lmu.copy(); t[s] = mid
                        pw, *_ = wmmse_update(sc, c, Phi, Lam, np.exp(t), eig)
                        if pw[s] > sc['P'][s]:
                            lo = mid
                        else:
                            hi = mid
                    lmu[s] = hi
            mu = np.exp(lmu)
            pw, X, d, eig = wmmse_update(sc, c, Phi, Lam, mu, eig)
            lam, E, P2, Pm = eig
            Z = np.einsum('sba,sa,sak->sbk', E, d, Pm)
            W = build_W(Z, X)
            W *= np.sqrt(sc['P'] / np.maximum(np.sum(np.abs(W) ** 2, (1, 2, 3)), 1e-30))[:, None, None, None]
        perr.append(np.abs(pw / sc['P'] - 1))
    return W, dict(objs=np.array(objs), trace=trace, perr=np.array(perr), mu=mu, c=c)


def full_np(sc, W):
    return np.einsum('sbk,sjbm->skjm', sc['Q'], W)


# ------------------------------------------------------------------ learned-model helpers
_pcache = {}
def predict_extra(params, pool, idx, P, z2, L, mode='gt', use_enc=True, nu=16, seed=0, what='full'):
    """what='full': all cross gains g (x,S,K,K,M); what='price': head prices (x,S,K)"""
    key = (L, mode, use_enc, nu, what)
    if key not in _pcache:
        flag = True if what == 'full' else 'price'
        _pcache[key] = jax.jit(lambda prm, bt, k: forward(prm, bt, k, M, L, nu, mode=mode, use_enc=use_enc, return_ZX=flag))
    f = _pcache[key]
    outs = []
    for c in range(0, len(idx), 10):
        sub = idx[c:c + 10]
        bt = take(pool, np.asarray(sub), P, z2)
        outs.append(np.asarray(f(params, bt, jax.random.PRNGKey(seed + c))))
    return np.concatenate(outs)


MODELS = {'LF': ('m_gt_L4.pkl', 4, 'gt', True, 16), 'LF0': ('m_gt_L0.pkl', 0, 'gt', True, 16),
          'GNN': ('m_gnn_L0.pkl', 0, 'gnn', True, 16), 'UNF': ('m_unf_L4.pkl', 4, 'gt', False, 16),
          'GNN4': ('m_gnn_L4.pkl', 4, 'gnn', True, 16), 'NB0': ('m_gtnb_L0.pkl', 0, 'gtnb', True, 16),
          'NB4': ('m_gtnb_L4.pkl', 4, 'gtnb', True, 16), 'LFs1': ('m_gt_L4_s1.pkl', 4, 'gt', True, 16),
          'LFnu4': ('m_gt_L4_nu4.pkl', 4, 'gt', True, 4), 'LFnu8': ('m_gt_L4_nu8.pkl', 4, 'gt', True, 8),
          'LFnu32': ('m_gt_L4_nu32.pkl', 4, 'gt', True, 32)}


def eval_model(name, pool, scs, idx, P, z2, nu=None, ci=False):
    fn, L, mode, enc, nu0 = MODELS[name]
    prm = load_model(fn, L)
    nu = nu0 if nu is None else nu
    gs, pint = predict(prm, pool, idx, P, z2, L, mode, enc, nu=nu)
    rs = []
    for n, i in enumerate(idx):
        sc = scs[i]; set_power(sc, P); set_phase(sc, z2)
        K = int(sc['km'].sum())
        rs.append(ergodic_rate(sc, gs[n][:, :K], pint[n][:, :K]))
    return rs, gs, pint


LONG_GRID = (0, 1, 2, 3, 4, 6, 8, 11, 16, 22, 32, 45, 64, 90, 128, 181, 200, 256, 362, 512, 724, 1000, 1024, 1448, 2000)


def gen_pool_custom(n, seed, **kw):
    rng = np.random.default_rng(seed); out = []
    for i in range(n):
        cfg = Cfg(K=40, Sk=3, Ksmax=30, **kw)
        sc = gen_scenario(cfg, rng, Kpad=64)
        sc.pop('Afull'); out.append(sc)
    return out


def cmd_rev(argv):
    job = argv[0]
    t0 = time.time()
    te_raw = pickle.load(open('pool_test.pkl', 'rb'))
    scs = [unpad(s) for s in te_raw]
    if job in ('longcold', 'longwarm'):
        P = float(argv[1]); n0, n1 = int(argv[2]), int(argv[3])
        fn = 'rev_%s_%g_%d.pkl' % (job, P, n0)
        res = {}
        if job == 'longwarm':
            pool = stack_pool(te_raw)
            prm = load_model(MODELS['LF'][0], 4)
        for i in range(n0, n1):
            sc = scs[i]; set_power(sc, P); set_phase(sc, 0.4)
            K = int(sc['km'].sum())
            if job == 'longcold':
                W0 = prec_srzf(sc, M)
                W, info = swmmse_diag(sc, M, W0, n_w=64, iters=2000, grid=LONG_GRID)
                info['ut'] = ergodic_rate(sc, *gains_from_W(sc, W)).astype(np.float32)
                info['W'] = W.astype(np.complex64)
                res[i] = info
            else:
                Wlf = W_lf_cache(prm, pool, i, P, 0.4)
                out = {}
                for nw in (64, 256):
                    W, info = swmmse_diag(sc, M, Wlf, n_w=nw, iters=1000, grid=LONG_GRID)
                    info['ut'] = ergodic_rate(sc, *gains_from_W(sc, W)).astype(np.float32)
                    out[nw] = info
                out['LF'] = float(ergodic_rate(sc, *gains_from_W(sc, Wlf)).sum())
                res[i] = out
            print(job, P, i, '%.0fs' % (time.time() - t0), flush=True)
            pickle.dump(res, open(fn, 'wb'))
    elif job == 'long40ext':
        # 40 dBm: the cold start (from S-RZF) and the warm start (from the LEOFormer output) for 6000 iterations,
        # N_w = 64 fixed draws as in all S-WMMSE runs (the first 2000 and 1000 iterations repeat rev_longcold/rev_longwarm)
        n0, n1 = int(argv[1]), int(argv[2]); P = 40.0
        pool = stack_pool(te_raw); prm = load_model(MODELS['LF'][0], 4)
        gw = tuple(sorted(set(LONG_GRID) | {3000, 4000, 5000, 6000}))
        res = {}; fn = 'rev_long40ext_%d.pkl' % n0
        for i in range(n0, n1):
            sc = scs[i]; set_power(sc, P); set_phase(sc, 0.4)
            Wc, ic = swmmse_diag(sc, M, prec_srzf(sc, M), n_w=64, iters=6000, grid=gw)
            Wlf = W_lf_cache(prm, pool, i, P, 0.4)
            Ww, iw = swmmse_diag(sc, M, Wlf, n_w=64, iters=6000, grid=gw)
            res[i] = dict(cold=dict(trace=ic['trace'], objs=ic['objs']),
                          warm=dict(trace=iw['trace'], objs=iw['objs']),
                          LF=float(ergodic_rate(sc, *gains_from_W(sc, Wlf)).sum()))
            print('long40ext', i, 'cold', {k: round(res[i]['cold']['trace'][k], 1) for k in (0, 1000, 2000, 4000, 6000)},
                  'warm', {k: round(res[i]['warm']['trace'][k], 1) for k in (0, 1000, 2000, 4000, 6000)}, 'LF %.1f' % res[i]['LF'],
                  '%.0fs' % (time.time() - t0), flush=True)
            pickle.dump(res, open(fn, 'wb'))
    elif job == 'bisect':
        res = {}
        for P in (25.0, 40.0):
            for i in range(3):
                sc = scs[i]; set_power(sc, P); set_phase(sc, 0.4)
                W0 = prec_srzf(sc, M)
                r = {}
                for mode in ('exact', 'gs'):
                    W, info = swmmse_diag(sc, M, W0, n_w=64, iters=200, grid=(0, 200), gs_mode=mode)
                    r[mode] = dict(rate=info['trace'][200], perr=info['perr'], objs=info['objs'], mu=info['mu'])
                res[(P, i)] = r
                print('bisect', P, i, r['exact']['rate'], r['gs']['rate'], np.max(r['exact']['perr'][-1]), '%.0fs' % (time.time() - t0), flush=True)
                pickle.dump(res, open('rev_bisect.pkl', 'wb'))
    elif job == 'pools':
        pickle.dump(gen_pool_custom(20, 2001, S=4), open('pool_S4.pkl', 'wb'))
        pickle.dump(gen_pool_custom(20, 2002, S=8), open('pool_S8.pkl', 'wb'))
        pickle.dump(gen_pool_custom(20, 2003, kmodel='du'), open('pool_kdu.pkl', 'wb'))
        pickle.dump(gen_pool_custom(20, 2004, kmodel='rural'), open('pool_krural.pkl', 'wb'))
        pickle.dump(gen_pool_custom(20, 2005, ncl=8, rcl=2e3), open('pool_clu.pkl', 'wb'))
        print('pools', time.time() - t0)
    elif job == 'benchpool':
        name = argv[1]
        raw = pickle.load(open('pool_%s.pkl' % name, 'rb'))
        sp = [unpad(s) for s in raw]
        res = []
        for i, sc in enumerate(sp):
            set_power(sc, 25.0); set_phase(sc, 0.4)
            W0 = prec_srzf(sc, M)
            W = swmmse(sc, M, W0, n_w=64, iters=200)
            res.append(dict(SRZF=ergodic_rate(sc, *gains_from_W(sc, W0)).sum(), SWMMSE=ergodic_rate(sc, *gains_from_W(sc, W)).sum(),
                            W=W.astype(np.complex64)))
            print(name, i, res[-1]['SWMMSE'], '%.0fs' % (time.time() - t0), flush=True)
            pickle.dump(res, open('rev_bench_%s.pkl' % name, 'wb'))


_wlf = {}
def W_lf_cache(prm, pool, i, P, z2):
    """LEOFormer precoder W (S,K,B,M) of snapshot i, rebuilt from its structured output Z, X"""
    key = ('LF', P, z2)
    if key not in _wlf:
        _wlf[key] = jax.jit(lambda prm, bt, k: forward_W(prm, bt, k))
    bt = take(pool, np.asarray([i]), P, z2)
    W = np.asarray(_wlf[key](prm, bt, jax.random.PRNGKey(i)))[0]
    K = int(pool['km'][i].sum())
    return W[:, :K].astype(np.complex128)


def forward_W(params, bt, key, L=4, n_u=16, mode='gt'):
    ef, cpl, T0 = features(bt, M)
    e = encode(params['enc'], ef, cpl, bt['km'], bt['o'], mode=mode)
    dlp = mlp(params['enc']['hp'], e)[..., 0]
    dt = mlp(params['enc']['ht'], e)
    t = (T0 + (dt[..., :M] + 1j * dt[..., M:]).astype(T0.dtype)) * bt['o'][..., None]
    price = jx_price_rzf(bt) * jnp.exp(dlp) * bt['km'][:, None]
    Q = bt['Q']; B = Q.shape[2]
    A = jnp.eye(B) + jnp.einsum('xsbk,xsk,xsck->xsbc', jnp.conj(Q), price.astype(Q.dtype), Q)
    Z = jnp.linalg.solve(A, jnp.conj(Q)); X = t
    gs, pint = gains_ZX(bt, Z, X)
    keys = jax.random.split(key, max(L, 1))
    for l in range(L):
        hb, ph = jx_draw(bt, keys[l], n_u)
        Z, X = wmmse_layer_ZX(bt, hb, ph, gs, pint, params['lmu'][l], params['lpr'][l])
        gs, pint = gains_ZX(bt, Z, X)
    o = bt['o']
    zn = jnp.sum(jnp.abs(Z) ** 2, -2); xn = jnp.sum(jnp.abs(X) ** 2, -1) * o
    a2 = bt['P'] / jnp.maximum(jnp.sum(zn * xn, -1), 1e-20)
    # W[s,k,b,m] = sqrt(a2_s) Z[s,b,k] X[s,k,m]
    return jnp.sqrt(a2)[..., None, None, None] * jnp.einsum('xsbk,xskm->xskbm', Z, X * o[..., None])




def cmd_rev2(argv):
    """revision experiments that use the trained models (run after training and benchmarks)"""
    job = argv[0]
    t0 = time.time()
    te_raw = pickle.load(open('pool_test.pkl', 'rb'))
    scs = [unpad(s) for s in te_raw]
    pool = stack_pool(te_raw)
    if job == 'evalpool':
        # learned models on the extra pools (unseen satellite counts, 3GPP K-factors, hotspots)
        res = {}
        for name in argv[1].split(','):
            raw = pickle.load(open('pool_%s.pkl' % name, 'rb'))
            pk = stack_pool(raw); sk = [unpad(s) for s in raw]
            for mn in ('LF', 'LF0', 'GNN', 'GNN4', 'NB4'):
                if not os.path.exists(MODELS[mn][0]):
                    continue
                rs, gs, pint = eval_model(mn, pk, sk, list(range(len(sk))), 25.0, 0.4)
                res[(name, mn)] = np.array([r.sum() for r in rs])
                print(name, mn, res[(name, mn)].mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('rev_evalpool_%s.pkl' % argv[1].replace(',', '_'), 'wb'))
    elif job == 'corr':
        # rates of fixed precoders under the independent-copy model (4) and under partially or fully
        # correlated copies of the interfering streams
        bp = {}
        for fn in sorted(glob.glob('bench_psweep*.pkl')):
            bp.update(pickle.load(open(fn, 'rb')))
        res = {}
        prm = load_model(MODELS['LF'][0], 4)
        sets = [('uni', scs, pool, bp, 20)]
        if os.path.exists('rev_bench_clu.pkl'):
            raw = pickle.load(open('pool_clu.pkl', 'rb'))
            bc = pickle.load(open('rev_bench_clu.pkl', 'rb'))
            sets.append(('clu', [unpad(s) for s in raw], stack_pool(raw), {25.0: bc}, 20))
        for tag, sl, pl, bench, n in sets:
            for P in (25.0, 40.0):
                if P not in bench:
                    continue
                g = predict_extra(prm, pl, list(range(n)), P, 0.4, 4, 'gt', True, 16)
                for i in range(n):
                    sc = sl[i]; set_power(sc, P); set_phase(sc, 0.4)
                    K = int(sc['km'].sum())
                    Rg = corr_from_geometry(sc)
                    Rf = np.ones_like(Rg)
                    Ri = np.broadcast_to(np.eye(sc['Q'].shape[0]), Rg.shape)
                    gl = {'LF': g[i][:, :K, :K].astype(np.complex128),
                          'SWMMSE': full_np(sc, bench[P][i]['W'].astype(np.complex128)),
                          'SRZF': full_np(sc, prec_srzf(sc, M))}
                    off = ~np.eye(K, dtype=bool)
                    So = sc['Q'].shape[0]
                    od = Rg[off][:, ~np.eye(So, dtype=bool)]
                    r = {'frac': float(np.mean(od > 0.1)), 'mean': float(od.mean())}
                    for nm, gg in gl.items():
                        for mod, R in (('ind', Ri), ('geo', Rg), ('full', Rf)):
                            r[(nm, mod)] = float(rate_corr(sc, gg, R).sum())
                    res[(tag, P, i)] = r
                    print(tag, P, i, {k: round(v, 1) for k, v in r.items() if isinstance(k, tuple)}, '%.3f' % r['frac'], '%.0fs' % (time.time() - t0), flush=True)
                    pickle.dump(res, open('rev_corr.pkl', 'wb'))
    elif job == 'phase':
        # S-WMMSE on the heat snapshots: cross-satellite share and rate with randomized phases
        bh = {}
        for fn in sorted(glob.glob('bench_heat*.pkl')):
            bh.update(pickle.load(open(fn, 'rb')))
        res = {}
        for (z2, P), lst in bh.items():
            et, ru, rr = [], [], []
            for n, r in enumerate(lst):
                sc = scs[60 + n]; set_power(sc, P); set_phase(sc, z2)
                gs, pint = gains_from_W(sc, r['W'].astype(np.complex128))
                D, Dinc = desired_split(sc, gs)
                et.append(np.mean((D - Dinc) / np.maximum(D, 1e-30)))
                ru.append(rate_uniform_phase(sc, gs, pint).sum()); rr.append(r['SWMMSE'])
            res[(z2, P)] = (np.array(rr), np.array(et), np.array(ru))
            print(z2, P, np.mean(rr), np.mean(et), np.mean(ru), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('rev_phase_wm.pkl', 'wb'))
    elif job == 'etaal':
        # cross-satellite share of LEOFormer and S-WMMSE on the heat grid: (i) as designed, (ii) the designed
        # precoders evaluated without phase errors (phase-aligned share, cross terms without e^{-sigma^2}),
        # (iii) the precoders designed for sigma^2 = 0 evaluated at each sigma^2 (no adaptation)
        prm = load_model(MODELS['LF'][0], 4)
        bh = {}
        for f_ in sorted(glob.glob('bench_heat*.pkl')):
            bh.update(pickle.load(open(f_, 'rb')))
        z2s = sorted(set(k[0] for k in bh)); Pz = sorted(set(k[1] for k in bh))
        idx = list(range(60, 60 + len(bh[(z2s[0], Pz[0])])))
        def share(sc, g):
            D, Di = desired_split(sc, g)
            return float(np.mean((D - Di) / np.maximum(D, 1e-30)))
        res = {}
        for P in Pz:
            g0 = {}
            for z in z2s:
                gl, _ = predict(prm, pool, idx, P, z, 4)
                r = {k: [] for k in ('lf', 'lf_al', 'lf_fix', 'wm', 'wm_al', 'wm_fix')}
                for n, i in enumerate(idx):
                    sc = scs[i]; set_power(sc, P); set_phase(sc, z); K = int(sc['km'].sum())
                    g = gl[n][:, :K]
                    gw, _ = gains_from_W(sc, bh[(z, P)][n]['W'].astype(np.complex128))
                    if z == z2s[0]:
                        g0[n] = (g, gw)
                    r['lf'].append(share(sc, g)); r['wm'].append(share(sc, gw))
                    r['lf_fix'].append(share(sc, g0[n][0])); r['wm_fix'].append(share(sc, g0[n][1]))
                    set_phase(sc, 0.0)
                    r['lf_al'].append(share(sc, g)); r['wm_al'].append(share(sc, gw))
                res[(z, P)] = {k: np.array(v) for k, v in r.items()}
                print('etaal', P, z, {k: round(float(np.mean(v)), 4) for k, v in r.items()}, '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('rev_etaal.pkl', 'wb'))
    elif job == 'nuvar':
        # spread of the rate of each test snapshot when the layer samples of LEOFormer are redrawn
        prm = load_model(MODELS['LF'][0], 4)
        idx = list(range(60)); res = {}
        for P in (25.0, 40.0):
            for nu in (4, 16):
                R = []
                for sd in range(6):
                    gs, pint = predict(prm, pool, idx, P, 0.4, 4, nu=nu, seed=1000 * (sd + 1))
                    row = []
                    for n, i in enumerate(idx):
                        sc = scs[i]; set_power(sc, P); set_phase(sc, 0.4); K = int(sc['km'].sum())
                        row.append(float(ergodic_rate(sc, gs[n][:, :K], pint[n][:, :K]).sum()))
                    R.append(row)
                res[(P, nu)] = np.array(R)
                sd_rel = 100 * (res[(P, nu)].std(0, ddof=1) / res[(P, nu)].mean(0))
                print('nuvar', P, nu, 'mean rel. std over redraws %.4f%%, max %.4f%%' % (sd_rel.mean(), sd_rel.max()), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('rev_nuvar.pkl', 'wb'))
    elif job == 'jxconv':
        # the timed JAX S-WMMSE in single precision: rate after given iteration counts at 25 dBm
        te = stack_eval(scs[:60], np.complex64)
        keep = (0, 50, 100, 110, 120, 129, 140, 160, 181, 200)
        res = {it: [] for it in keep}
        fz = jax.jit(lambda b: jx_srzf(b, M))
        for c in range(0, 60, 10):
            bte = take_eval(te, np.arange(c, c + 10), 25.0, 0.4)
            gs0, p0 = fz(bte)
            _, _, objs, kept, _ = jx_swmmse(bte, gs0, p0, 200, keep=keep)
            for it in keep:
                g, pp = kept[it]
                for n in range(10):
                    sc = scs[c + n]; set_power(sc, 25.0); set_phase(sc, 0.4); K = int(sc['km'].sum())
                    res[it].append(float(ergodic_rate(sc, np.asarray(g[n])[:, :K].astype(np.complex128), np.asarray(pp[n])[:, :K].astype(np.float64)).sum()))
            print('jxconv', c, {it: round(float(np.mean(res[it])), 1) for it in keep}, '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump({k: np.array(v) for k, v in res.items()}, open('rev_jxconv.pkl', 'wb'))
    elif job == 'timeall':
        # wall-clock time per snapshot of every scheme on the same CPU core, all compiled with JAX (complex64)
        import timeit, functools
        te = stack_eval(scs[:10], np.complex64)
        res = {}
        def tmeas(f, n):
            o = f(); jax.block_until_ready(o)
            return timeit.timeit(lambda: jax.block_until_ready(f()), number=n) / n
        def smrt(b):
            T0, _ = stream_basis(b, M)
            return struct_gains(b, 0.0 * jx_price_rzf(b) * b['km'][:, None], T0)
        fz = jax.jit(lambda b: jx_srzf(b, M)); fm = jax.jit(smrt)
        models = {}
        for mn in ('LF0', 'GNN', 'UNF', 'GNN4', 'NB4', 'LF'):
            fn_, L_, mode_, enc_, nu_ = MODELS[mn]
            models[mn] = (load_model(fn_, L_), jax.jit(functools.partial(lambda prm, bt, k, L_, nu_, mode_, enc_: forward(prm, bt, k, M, L_, nu_, mode=mode_, use_enc=enc_),
                                                                         L_=L_, nu_=nu_, mode_=mode_, enc_=enc_)))
        stp = jax.jit(lambda b, h, p, g, q: jx_swmmse_step(b, h, p, g, q)[:2])
        for bs in (1, 10):
            bte = take_eval(te, np.arange(bs), 25.0, 0.4)
            n = 20 if bs == 1 else 5
            res[('SMRT', bs)] = tmeas(lambda: fm(bte), n) / bs
            res[('SRZF', bs)] = tmeas(lambda: fz(bte), n) / bs
            for mn, (prm_, f_) in models.items():
                res[(mn, bs)] = tmeas(lambda: f_(prm_, bte, jax.random.PRNGKey(1)), n) / bs
            gs, pint = fz(bte)
            hb, ph = jx_draw(bte, jax.random.PRNGKey(99), 64)
            hb = hb.astype(jnp.complex64); ph = ph.astype(jnp.complex64)
            res[('SW_iter', bs)] = tmeas(lambda: stp(bte, hb, ph, gs, pint), n) / bs
            print(bs, {k: '%.2f ms' % (1e3 * v) for k, v in res.items() if k[1] == bs}, flush=True)
        pickle.dump(res, open('rev_timeall.pkl', 'wb'))
    elif job == 'prices':
        # effective prices of LEOFormer (head output, unit regularization) versus the normalized
        # theoretical prices (8), pi/lambda_s, of converged S-WMMSE solutions on the same snapshots
        res = {}
        prm = load_model(MODELS['LF'][0], 4)
        prm0 = load_model(MODELS['LF0'][0], 0)
        for P in (25.0, 30.0, 40.0):
            fns = sorted(glob.glob('rev_longcold_%g_*.pkl' % P))
            if not fns:
                continue
            lc = {}
            for fn in fns:
                lc.update(pickle.load(open(fn, 'rb')))
            idx = sorted(lc.keys())
            pr = predict_extra(prm, pool, idx, P, 0.4, 4, 'gt', True, 16, what='price')
            pr0 = predict_extra(prm0, pool, idx, P, 0.4, 0, 'gt', True, 16, what='price')
            for n, i in enumerate(idx):
                sc = scs[i]; set_power(sc, P); set_phase(sc, 0.4)
                K = int(sc['km'].sum())
                W = lc[i]['W'].astype(np.complex128)
                gs, pint = gains_from_W(sc, W)
                th = theory_prices(sc, gs, pint)                 # (8) with omega = 1, includes 1/ln 2
                mu = lc[i]['mu']                                  # multipliers of the WMMSE problem
                th_n = th * np.log(2) / mu[:, None]              # unit-regularized form pi/lambda
                res[(P, i)] = dict(theory=th_n, learned=pr[n][:, :K], learned0=pr0[n][:, :K],
                                   anchor=np_price_rzf(sc), o=sc['o'].copy(), gamma=sc['gamma'].copy())
            print('prices', P, '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('rev_prices.pkl', 'wb'))
    elif job == 'prices40w':
        # 40 dBm: the 2000-iteration cold starts have not converged, so the normalized theoretical prices (8)
        # are also evaluated at the warm-start S-WMMSE solutions after 6000 iterations (from the LEOFormer
        # output, N_w = 64 fixed draws), which have nearly settled. The run repeats the warm start of
        # rev long40ext and stores the final precoder and multipliers.
        n0, n1 = int(argv[1]), int(argv[2]); P = 40.0
        prm = load_model(MODELS['LF'][0], 4)
        prm0 = load_model(MODELS['LF0'][0], 0)
        gw = tuple(sorted(set(LONG_GRID) | {3000, 4000, 5000, 6000}))
        idx = list(range(n0, n1))
        pr = predict_extra(prm, pool, idx, P, 0.4, 4, 'gt', True, 16, what='price')
        pr0 = predict_extra(prm0, pool, idx, P, 0.4, 0, 'gt', True, 16, what='price')
        res = {}; fn = 'rev_prices40w_%d.pkl' % n0
        for n, i in enumerate(idx):
            sc = scs[i]; set_power(sc, P); set_phase(sc, 0.4)
            K = int(sc['km'].sum())
            Wlf = W_lf_cache(prm, pool, i, P, 0.4)
            W, info = swmmse_diag(sc, M, Wlf, n_w=64, iters=6000, grid=gw)
            gs, pint = gains_from_W(sc, W)
            th = theory_prices(sc, gs, pint)                 # (8) with omega = 1, includes 1/ln 2
            th_n = th * np.log(2) / info['mu'][:, None]      # unit-regularized form pi/lambda
            res[(P, i)] = dict(theory=th_n, learned=pr[n][:, :K], learned0=pr0[n][:, :K],
                               anchor=np_price_rzf(sc), o=sc['o'].copy(), gamma=sc['gamma'].copy(),
                               trace=info['trace'], mu=info['mu'])
            print('prices40w', i, {k: round(info['trace'][k], 1) for k in (0, 1000, 2000, 6000)}, '%.0fs' % (time.time() - t0), flush=True)
            pickle.dump(res, open(fn, 'wb'))
    elif job == 'timenp':
        # NumPy reference of S-WMMSE (double precision) on one core with single-threaded BLAS:
        # launch with taskset -c 0 and OMP_NUM_THREADS=1 (run_timenp.sh), with no other job running
        sc = scs[0]; set_power(sc, 25.0); set_phase(sc, 0.4)
        W0 = prec_srzf(sc, M)
        swmmse(sc, M, W0, n_w=64, iters=2)
        ts = []
        for r in range(5):
            t = time.time(); swmmse(sc, M, W0, n_w=64, iters=20); ts.append((time.time() - t) / 20)
        res = {('SW_iter_numpy', 1): float(np.median(ts))}
        print('timenp', ['%.4f' % x for x in ts], res, flush=True)
        pickle.dump(res, open('rev_timenp.pkl', 'wb'))
    elif job == 'nusweep':
        # sample count: models trained with N_u in {4, 8, 16, 32}, tested with their own N_u, and the
        # N_u = 16 model tested with N_u in {4, ..., 64}
        res = {}
        idx = list(range(60))
        for P in (25.0, 40.0):
            for mn in ('LF', 'LFs1', 'LFnu4', 'LFnu8', 'LFnu32'):
                if not os.path.exists(MODELS[mn][0]):
                    continue
                rs, _, _ = eval_model(mn, pool, scs, idx, P, 0.4)
                res[(mn, P, MODELS[mn][4])] = np.array([r.sum() for r in rs])
                print(mn, P, res[(mn, P, MODELS[mn][4])].mean(), '%.0fs' % (time.time() - t0), flush=True)
            for nu in (4, 8, 32, 64):
                rs, _, _ = eval_model('LF', pool, scs, idx, P, 0.4, nu=nu)
                res[('LF', P, nu)] = np.array([r.sum() for r in rs])
                print('LF test nu', nu, P, res[('LF', P, nu)].mean(), '%.0fs' % (time.time() - t0), flush=True)
        pickle.dump(res, open('rev_nusweep.pkl', 'wb'))
    elif job == 'timing':
        # wall-clock per snapshot on the same CPU, both jit-compiled in JAX (complex64), same batch
        import timeit
        res = {}
        prm = load_model(MODELS['LF'][0], 4)
        lf = jax.jit(lambda prm, bt, k: forward(prm, bt, k, M, 4, 16, mode='gt'))
        te = stack_eval(scs[:10], np.complex64)
        for bs in (1, 10):
            bte = take_eval(te, np.arange(bs), 25.0, 0.4)          # K = 40 without padding, for both
            out = lf(prm, bte, jax.random.PRNGKey(0)); jax.block_until_ready(out)
            n = 20 if bs == 1 else 5
            t = timeit.timeit(lambda: jax.block_until_ready(lf(prm, bte, jax.random.PRNGKey(1))), number=n) / n
            res[('LF', bs)] = t / bs
            gs, pint = jax.jit(lambda b: jx_srzf(b, M))(bte)
            hb, ph = jx_draw(bte, jax.random.PRNGKey(99), 64)
            hb = hb.astype(jnp.complex64); ph = ph.astype(jnp.complex64)
            stp = jax.jit(lambda b, h, p, g, q: jx_swmmse_step(b, h, p, g, q)[:2])
            o = stp(bte, hb, ph, gs, pint); jax.block_until_ready(o)
            t = timeit.timeit(lambda: jax.block_until_ready(stp(bte, hb, ph, gs, pint)), number=n) / n
            res[('SW_iter', bs)] = t / bs
            print(bs, {k: v for k, v in res.items()}, flush=True)
        # numpy reference (single thread as in the benchmarks)
        sc = scs[0]; set_power(sc, 25.0); set_phase(sc, 0.4)
        W0 = prec_srzf(sc, M)
        t = time.time(); swmmse(sc, M, W0, n_w=64, iters=20); res[('SW_iter_numpy', 1)] = (time.time() - t) / 20
        print(res)
        pickle.dump(res, open('rev_timing.pkl', 'wb'))




# ============================================================================================
# Part 10: data tables, TikZ figures and statistics of the revision (manuscript and response)
# ============================================================================================
def paired_ci(a, b, rel=True):
    """mean of a - b with a 95% t-interval over common snapshots, in % of mean(b) if rel"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = min(len(a), len(b)); d = a[:n] - b[:n]
    from math import sqrt
    tq = {9: 2.262, 19: 2.093, 59: 2.001}.get(n - 1, 1.96 if n > 60 else 2.1)
    m = d.mean(); h = tq * d.std(ddof=1) / sqrt(n)
    sc = 100 / np.mean(b[:n]) if rel else 1.0
    return m * sc, (m - h) * sc, (m + h) * sc


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def cmd_figsrev(argv):
    OUT = argv[0] if argv else '../paper'
    ROUT = argv[1] if len(argv) > 1 else '../response'
    D = OUT + '/data'; RD = ROUT + '/data'
    os.makedirs(D, exist_ok=True); os.makedirs(RD, exist_ok=True)
    st = {}                                   # numbers for the response letter
    L = lambda fn: pickle.load(open(fn, 'rb')) if os.path.exists(fn) else None

    def merge(pat):
        out = {}
        for fn in sorted(glob.glob(pat)):
            out.update(pickle.load(open(fn, 'rb')))
        return out

    def wtab(path, cols, rows, blank_every=None):
        with open(path, 'w') as f:
            f.write(' '.join(cols) + '\n')
            for i, r in enumerate(rows):
                f.write(' '.join('%.6g' % v for v in r) + '\n')
                if blank_every and (i + 1) % blank_every == 0:
                    f.write('\n')

    def fci(x):
        # a confidence bound that rounds to zero keeps three decimals, as its sign matters
        return '%.3f' % x if (round(x, 2) == 0 and x != 0) else '%.2f' % x

    def fmt(x, nd=1):
        return ('%.' + str(nd) + 'f') % x

    def fup(x, nd=2):
        # an upper bound or a maximum, rounded up
        return ('%.' + str(nd) + 'f') % (np.ceil(x * 10 ** nd - 1e-9) / 10 ** nd)

    def fdn(x, nd=2):
        # a lower bound, rounded down
        return ('%.' + str(nd) + 'f') % (np.floor(x * 10 ** nd + 1e-9) / 10 ** nd)

    bp = merge('bench_psweep*.pkl'); lp = L('learn_psweep.pkl')
    Ps = sorted(bp.keys())
    names_b = ['CB', 'SMRT', 'SRZF', 'SWMMSE']
    names_l = ['GNN', 'LF0', 'UNF', 'LF', 'GNN4', 'NB0', 'NB4', 'LFs1']
    have = [n for n in names_l if all((n, P) in lp for P in Ps)]
    rows = []
    for P in Ps:
        row = [P] + [np.mean([r[n] for r in bp[P]]) for n in names_b] + [lp[(n, P)][0].mean() if n in have else np.nan for n in names_l]
        rows.append(row)
    wtab(D + '/psweep.dat', ['P'] + names_b + names_l, rows)
    R = np.array(rows)
    cols = ['P'] + names_b + names_l
    print('psweep:')
    for r in R:
        print('  P=%g ' % r[0] + ' '.join('%s=%.1f' % (c, v) for c, v in zip(cols[1:], r[1:])))
    # paired CIs of every learned model against S-WMMSE and against LEOFormer
    ci_rows = []
    for P in Ps:
        wm = np.array([r['SWMMSE'] for r in bp[P]])
        lf = lp[('LF', P)][0]
        row = [P]
        for n in ('LF', 'GNN4', 'NB4', 'LF0', 'GNN', 'NB0', 'UNF', 'LFs1'):
            if n not in have:
                row += [np.nan] * 3; continue
            m, lo, hi = paired_ci(lp[(n, P)][0], wm)
            row += [m, lo, hi]
        for n in ('GNN4', 'NB4', 'LFs1'):
            if n not in have:
                row += [np.nan] * 3; continue
            m, lo, hi = paired_ci(lf, lp[(n, P)][0])
            row += [m, lo, hi]
        ci_rows.append(row)
    ci_cols = ['P'] + ['%s_%s' % (n, s) for n in ('LF', 'GNN4', 'NB4', 'LF0', 'GNN', 'NB0', 'UNF', 'LFs1') for s in ('m', 'lo', 'hi')] + \
              ['LFvs%s_%s' % (n, s) for n in ('GNN4', 'NB4', 'LFs1') for s in ('m', 'lo', 'hi')]
    wtab(RD + '/psweep_ci.dat', ci_cols, ci_rows)
    CI = {P: dict(zip(ci_cols, r)) for P, r in zip(Ps, ci_rows)}
    for P in Ps:
        c = CI[P]
        print('  CI P=%g LF-WM %.2f [%.2f,%.2f]  LF-GNN4 %.2f [%.2f,%.2f]  LF-NB4 %.2f [%.2f,%.2f]  LF-LFs1 %.2f [%.2f %.2f]' % (
            P, c['LF_m'], c['LF_lo'], c['LF_hi'], c['LFvsGNN4_m'], c['LFvsGNN4_lo'], c['LFvsGNN4_hi'],
            c['LFvsNB4_m'], c['LFvsNB4_lo'], c['LFvsNB4_hi'], c['LFvsLFs1_m'], c['LFvsLFs1_lo'], c['LFvsLFs1_hi']))
    json.dump({str(k): v for k, v in CI.items()}, open(RD + '/psweep_ci.json', 'w'), indent=1)

    # ---------------------------------------------------------------- heat (zeta2, P)
    bh = merge('bench_heat*.pkl'); lh = L('learn_heat.pkl'); pw = L('rev_phase_wm.pkl')
    hrows = []; ns = []
    if bh and lh:
        z2s = sorted(set(k[0] for k in bh)); Pz = sorted(set(k[1] for k in bh))
        for P in Pz:
            for z in z2s:
                wm = np.array([r['SWMMSE'] for r in bh[(z, P)]]); rz = np.array([r['SRZF'] for r in bh[(z, P)]])
                lf, chi, eta, ru = lh[(z, P)]
                m, lo, hi = paired_ci(lf, wm)
                etaw = pw[(z, P)][1].mean() if pw else np.nan
                ruw = pw[(z, P)][2].mean() if pw else np.nan
                g_ = 100 * (lf.mean() / wm.mean() - 1)
                hrows.append([z, P, lf.mean(), wm.mean(), g_, chi.mean(), rz.mean(), eta.mean(),
                              lo, hi, 100 * (1 - ru.mean() / lf.mean()), etaw, 100 * (1 - ruw / wm.mean()) if pw else np.nan,
                              np.sign(g_) * np.log10(1 + abs(g_))])
                if lo < 0 < hi:
                    ns.append([z, P])
        wtab(D + '/heat.dat', ['z2', 'P', 'LF', 'WM', 'gain', 'ci', 'RZF', 'eta', 'glo', 'ghi', 'cohloss', 'etaWM', 'cohlossWM', 'gsl'], hrows, blank_every=len(z2s))
        wtab(D + '/heat_ns.dat', ['z2', 'P'], ns if ns else [[-1, -1]])
        print('heat:')
        for r in hrows:
            print('  z2=%.1f P=%d LF=%.1f WM=%.1f gain=%.2f%% [%.2f,%.2f] chi=%.3f eta=%.3f cohloss=%.2f%% etaWM=%.3f cohlossWM=%.2f%%' % (
                r[0], r[1], r[2], r[3], r[4], r[8], r[9], r[5], r[7], r[10], r[11], r[12]))
        open(OUT + '/fig_heat.tex', 'w').write(FIG_HEAT % {'nc': len(z2s), 'nr': len(Pz),
            'gl': np.log10(1 + np.ceil(np.abs(np.array(hrows)[:, 4]).max() * 1.05 * 2) / 2)})

    # ------------------------------------------------------------- complexity, long runs
    lc25 = merge('rev_longcold_25_*.pkl'); lcx = L('learn_cplx.pkl')
    f_lf = lambda L_: flops_enc() + flops_struct() + L_ * flops_unf_layer()
    f_wm = lambda it: flops_srzf() + it * flops_swmmse_iter()
    if lc25 and lcx:
        idx = sorted(lc25.keys())
        grid = sorted(lc25[idx[0]]['trace'].keys())
        T = np.array([[lc25[i]['trace'][g] for g in grid] for i in idx])            # n, grid
        Tm = T.mean(0)
        wtab(D + '/cplx_wm.dat', ['f', 'r', 'it'], [[f_wm(g), Tm[n], g] for n, g in enumerate(grid)])
        lf_rows = [[f_lf(l), lcx[('LF', l)][idx].mean(), l] for l in range(0, 9) if ('LF', l) in lcx]
        wtab(D + '/cplx_lf.dat', ['f', 'r', 'L'], lf_rows)
        srz = np.mean([bp[25.0][i]['SRZF'] for i in idx])
        un_rows = [[flops_srzf(), srz, 0]] + [[flops_srzf() + l * flops_unf_layer(), lcx[('UNF', l)][idx].mean(), l] for l in range(1, 9) if ('UNF', l) in lcx]
        wtab(D + '/cplx_unf.dat', ['f', 'r', 'L'], un_rows)
        # operating point: iterations of S-WMMSE to reach the LEOFormer (L=4) rate, log-interpolated
        target = lcx[('LF', 4)][idx].mean()
        lg = np.log(np.maximum(grid, 0.5))
        k = np.argmax(Tm >= target) if np.any(Tm >= target) else None
        if k:
            it_star = float(np.exp(lg[k - 1] + (target - Tm[k - 1]) / (Tm[k] - Tm[k - 1]) * (lg[k] - lg[k - 1])))
        else:
            it_star = np.nan
        def tr_at(tr, s):
            # rate after s iterations, interpolated in log(iteration) between the logged iterations
            if s in tr:
                return tr[s]
            lo = max(g for g in grid if g <= s); hi = min(g for g in grid if g >= s)
            a = np.log(max(lo, 0.5)); b = np.log(hi)
            return tr[lo] + (np.log(s) - a) / (b - a) * (tr[hi] - tr[lo])
        st['op_target'] = fmt(target); st['op_it'] = '%d' % np.ceil(it_star) if np.isfinite(it_star) else 'n/a'
        if np.isfinite(it_star):
            st['wm_at_opit'] = fmt(tr_at(dict(zip(grid, Tm)), int(np.ceil(it_star))))
        st['op_flf'] = '%.2g' % f_lf(4); st['op_fwm'] = '%.2g' % f_wm(np.ceil(it_star))
        st['op_ratio'] = fmt(f_wm(np.ceil(it_star)) / f_lf(4))
        st['wm200'] = fmt(Tm[grid.index(200)]); st['wm2000'] = fmt(Tm[-1]); st['wm200_gap'] = fmt(100 * (target / Tm[grid.index(200)] - 1), 2)
        m, lo, hi = paired_ci(lcx[('LF', 4)][idx], T[:, grid.index(2000)])
        st['lf_vs_wm2000_25'] = '%.2f' % m; st['lf_vs_wm2000_25_ci'] = '[%.2f, %.2f]' % (lo, hi)
        m, lo, hi = paired_ci(lcx[('LF', 4)][idx], T[:, grid.index(200)])
        st['lf_vs_wm200_25'] = '%.2f' % m; st['lf_vs_wm200_25_ci'] = '[%.2f, %.2f]' % (lo, hi)
        # iterations of S-WMMSE to come within 1% / 0.5% of its own 2000-iteration rate
        for tol in (1.0, 0.5):
            thr = Tm[-1] * (1 - tol / 100)
            kk = int(np.argmax(Tm >= thr))
            itw = float(np.exp(lg[kk - 1] + (thr - Tm[kk - 1]) / (Tm[kk] - Tm[kk - 1]) * (lg[kk] - lg[kk - 1]))) if kk > 0 else float(grid[0])
            st['it_within_%g' % tol] = '%d' % np.ceil(itw); st['it_within_%g_rate' % tol] = fmt(thr)
            st['it_within_%g_ratio' % tol] = fmt(f_wm(np.ceil(itw)) / f_lf(4))
        # sample-objective stopping rules
        for tol in (1e-3, 1e-4, 1e-5):
            its, rr = [], []
            for i in idx:
                ob = lc25[i]['objs']
                inc = np.diff(ob) / np.abs(ob[1:])
                s_ = int(np.argmax(inc < tol)) + 1 if np.any(inc < tol) else len(ob) - 1
                its.append(s_)
                rr.append(tr_at(lc25[i]['trace'], s_))
            st['stop_%g_it' % tol] = '%d' % np.median(its); st['stop_%g_rate' % tol] = fmt(np.mean(rr))
            st['stop_%g_rel' % tol] = '%.1f' % (100 * (np.mean(rr) / target - 1))
            st['stop_%g_relmag' % tol] = '%.1f' % abs(100 * (np.mean(rr) / target - 1))
        st['lf8_25'] = fmt(lcx[('LF', 8)][idx].mean())
        print('cplx: target %.1f reached after %.1f its (%.3g vs %.3g mult, x%.1f); WM200 %.1f WM2000 %.1f' % (
            target, it_star, f_wm(np.ceil(it_star)), f_lf(4), f_wm(np.ceil(it_star)) / f_lf(4), Tm[grid.index(200)], Tm[-1]))
        print('  stats', {k: v for k, v in st.items()})
        # convergence curves relative to LEOFormer, response figure
        conv = {}
        le = merge('rev_long40ext_*.pkl')
        for P, d in ((25.0, lc25), (30.0, merge('rev_longcold_30_*.pkl')), (40.0, merge('rev_longcold_40_*.pkl'))):
            if not d:
                continue
            ii = sorted(d.keys())
            if P == 40.0 and le and set(ii) <= set(le):
                # the 6000-iteration runs repeat the first 2000 iterations and store the LEOFormer rate they start from,
                # which is the one reference of every 40 dBm comparison
                tr = {i: le[i]['cold']['trace'] for i in ii}; lfi = np.array([le[i]['LF'] for i in ii])
            else:
                tr = {i: d[i]['trace'] for i in ii}; lfi = lp[('LF', P)][0][ii]
            Tp = np.array([[tr[i][g] for g in grid] for i in ii]).mean(0)
            lfp = lfi.mean()
            conv[P] = (Tp, lfp, ii)
            dd = np.array([tr[i][2000] for i in ii]); m, lo, hi = paired_ci(dd, lfi)
            st['wm2000_rel_%g' % P] = '%.2f' % m; st['wm2000_rel_%g_ci' % P] = '[%s, %s]' % (fci(lo), fci(hi))
            m2, lo2, hi2 = paired_ci(np.array([tr[i][200] for i in ii]), lfi)
            st['wm200_rel_%g' % P] = '%.2f' % m2
            # objective still increasing at 2000 iterations?
            inc = np.mean([(d[i]['objs'][-1] - d[i]['objs'][-201]) / abs(d[i]['objs'][-1]) for i in ii])
            st['inc_last200_%g' % P] = '%.2g' % (100 * inc)
            st['n_long_%g' % P] = '%d' % len(ii)
            perr = np.concatenate([d[i]['perr'][-1] for i in ii]); st['perr_%g' % P] = '%.1g' % np.max(perr)
            st['perr_med_%g' % P] = '%.1g' % np.median(np.concatenate([d[i]['perr'].ravel() for i in ii]))
        rows = []
        for n, g in enumerate(grid):
            if g == 0:
                continue
            rows.append([g] + [100 * (conv[P][0][n] / conv[P][1] - 1) if P in conv else np.nan for P in (25.0, 30.0, 40.0)])
        wtab(RD + '/conv.dat', ['it', 'P25', 'P30', 'P40'], rows)
    # warm start at 40 dBm
    lw = merge('rev_longwarm_40_*.pkl'); le = merge('rev_long40ext_*.pkl')
    if lw and le:
        # cold start (S-RZF) and warm start (LEOFormer output) with N_w = 64 for 6000 iterations (rev long40ext),
        # warm start with N_w = 256 for 1000 iterations (rev longwarm), all against the LEOFormer rate they start from
        ii = sorted(le.keys())
        lfv = np.array([le[i]['LF'] for i in ii]); lfw = np.array([lw[i]['LF'] for i in ii])
        st['lf_ref_diff_40'] = '%.2g' % (100 * np.max(np.abs(lfw / lfv - 1)))
        gc = sorted(le[ii[0]]['cold']['trace'].keys()); g256 = sorted(lw[ii[0]][256]['trace'].keys())
        rows = []
        for g in sorted(set(gc) | set(g256)):
            row = [max(g, 0.7)]
            for src_ in ('cold', 'warm'):
                row.append(100 * (np.mean([le[i][src_]['trace'][g] for i in ii]) / lfv.mean() - 1) if g in gc else np.nan)
            row.append(100 * (np.mean([lw[i][256]['trace'][g] for i in ii]) / lfv.mean() - 1) if g in g256 else np.nan)
            rows.append(row)
        wtab(RD + '/warm.dat', ['it', 'cold64', 'warm64', 'warm256'], rows)
        cold = lambda g: np.array([le[i]['cold']['trace'][g] for i in ii])
        warm = lambda g: np.array([le[i]['warm']['trace'][g] for i in ii])
        w256 = np.array([lw[i][256]['trace'][1000] for i in ii])
        for tag, a, b in (('cold2000', cold(2000), lfv), ('cold6000', cold(6000), lfv), ('warm64', warm(1000), lfv),
                          ('warm6000', warm(6000), lfv), ('warm256', w256, lfv), ('warmcold6000', warm(6000), cold(6000)),
                          ('w256vs64', w256, warm(1000))):
            m, lo, hi = paired_ci(a, b)
            st[tag + '_rel'] = '%.2f' % m; st[tag + '_ci'] = '[%s, %s]' % (fci(lo), fci(hi))
        st['cold2000_rel_40'] = st['cold2000_rel']; st['cold2000_ci_40'] = st['cold2000_ci']
        for src_ in ('cold', 'warm'):
            ob = [np.asarray(le[i][src_]['objs']) for i in ii]
            st['inc_4000to6000_%s' % src_] = '%.2g' % (100 * np.mean([(o[6000] - o[4000]) / abs(o[6000]) for o in ob]))
            st['inc_1000to2000_%s' % src_] = '%.2g' % (100 * np.mean([(o[2000] - o[1000]) / abs(o[2000]) for o in ob]))
        # iterations of the cold start to reach the LEOFormer rate on average (log-interpolated), and its cost
        Tc = np.array([cold(g).mean() for g in gc]); lgc = np.log(np.maximum(gc, 0.5)); tgt = lfv.mean()
        if np.any(Tc >= tgt):
            k = int(np.argmax(Tc >= tgt))
            it40 = float(np.exp(lgc[k - 1] + (tgt - Tc[k - 1]) / (Tc[k] - Tc[k - 1]) * (lgc[k] - lgc[k - 1])))
            it40l = gc[k - 1] + (tgt - Tc[k - 1]) / (Tc[k] - Tc[k - 1]) * (gc[k] - gc[k - 1])
            # the logged iterations are 1000 apart here: log and linear interpolation bracket the crossing
            st['op_it_40_lo'] = '%d' % (50 * np.round(min(it40, it40l) / 50)); st['op_it_40_hi'] = '%d' % (50 * np.round(max(it40, it40l) / 50))
            st['op_it_40_bracket'] = '%d--%d' % (gc[k - 1], gc[k])
            it40 = 10 * np.round(it40 / 10)
            st['op_it_40'] = '%d' % it40
            r40 = (flops_srzf() + it40 * flops_swmmse_iter()) / (flops_enc() + flops_struct() + 4 * flops_unf_layer())
            st['op_ratio_40'] = '%d' % (10 * np.round(r40 / 10))
        else:
            st['op_it_40'] = 'n/a'
        st['ratio6000'] = '%.0f' % ((flops_srzf() + 6000 * flops_swmmse_iter()) / (flops_enc() + flops_struct() + 4 * flops_unf_layer()))
        st['n_cold_above_lf_6000'] = '%d' % int(np.sum(cold(6000) > lfv)); st['n_ext_40'] = '%d' % len(ii)
        st['n_warm_above_lf_6000'] = '%d' % int(np.sum(warm(6000) > lfv))
        st['n_warm_above_lf_1000'] = '%d' % int(np.sum(warm(1000) > lfv))
        # first logged iteration at which each cold start exceeds the LEOFormer rate
        fx = []
        for n_, i in enumerate(ii):
            above = [g for g in gc if le[i]['cold']['trace'][g] >= lfv[n_]]
            fx.append(above[0] if above else np.nan)
        fx = np.array(fx, float)
        st['cold_cross_min'] = '%d' % np.nanmin(fx); st['cold_cross_max'] = '%d' % np.nanmax(fx)
        st['n_cold_never_6000'] = '%d' % int(np.sum(~np.isfinite(fx)))
        lf_eval = lp[('LF', 40.0)][0][ii]
        st['lf_check_40'] = '%.2f' % (100 * (lfv.mean() / lf_eval.mean() - 1))
        print('warm/cold 40:', {k: v for k, v in st.items() if 'warm' in k or 'cold' in k or k in ('op_it_40', 'op_ratio_40', 'ratio6000', 'lf_ref_diff_40')})

    # -------------------------------------------------------------------- loads
    bk, lk = L('bench_kgen.pkl'), L('learn_kgen.pkl')
    if bk and lk:
        rows = []
        for K in sorted(list(bk.keys()) + [40]):
            if K == 40:
                b = bp[25.0]; l = {n: lp[(n, 25.0)][0] for n in ('LF', 'LF0', 'GNN', 'GNN4', 'NB4')}
            else:
                b = bk[K]; l = {n: lk[(n, K)] for n in ('LF', 'LF0', 'GNN', 'GNN4', 'NB4')}
            wm = np.array([r['SWMMSE'] for r in b])
            m, lo, hi = paired_ci(l['LF'], wm)
            rows.append([K] + [np.mean([r[n] for r in b]) for n in ('CB', 'SRZF', 'SWMMSE')] + [l[n].mean() for n in ('GNN', 'LF0', 'LF', 'GNN4', 'NB4')] + [lo, hi, m])
        wtab(D + '/kgen.dat', ['K', 'CB', 'SRZF', 'SWMMSE', 'GNN', 'LF0', 'LF', 'GNN4', 'NB4', 'lo', 'hi', 'gap'], rows)
        print('kgen:')
        for r in rows:
            print('  K=%d WM=%.1f LF=%.1f gap=%.2f [%.2f,%.2f] GNN4=%.1f NB4=%.1f' % (r[0], r[3], r[6], r[11], r[9], r[10], r[7], r[8]))

    # ----------------------------------------------------------- correlated interference
    rc = L('rev_corr.pkl')
    if rc:
        for tag in ('uni', 'clu'):
            for P in (25.0, 40.0):
                keys = [k for k in rc if k[0] == tag and k[1] == P]
                if not keys:
                    continue
                st['corr_frac_%s_%g' % (tag, P)] = fmt(100 * np.mean([rc[k]['frac'] for k in keys]))
                for nm in ('LF', 'SWMMSE', 'SRZF'):
                    ind = np.array([rc[k][(nm, 'ind')] for k in keys])
                    for mod in ('geo', 'full'):
                        v = np.array([rc[k][(nm, mod)] for k in keys])
                        st['corr_%s_%s_%s_%g' % (nm, mod, tag, P)] = '%.2f' % (100 * (v.mean() / ind.mean() - 1))
                    st['corr_%s_ind_%s_%g' % (nm, tag, P)] = fmt(ind.mean())
                st['corr_n_%s_%g' % (tag, P)] = '%d' % len(keys)
        print('corr:', {k: v for k, v in st.items() if k.startswith('corr')})

    # ------------------------------------------------------------------ prices
    pr = L('rev_prices.pkl')
    pw = merge('rev_prices40w_*.pkl')
    if pr and pw:
        # keep the 2000-iteration cold-start reference at 40 dBm under its own key, for the record
        for k in [k for k in pr if k[0] == 40.0]:
            pr[('40c2000',) + k[1:]] = pr.pop(k)
        pr.update(pw)
        st['price_ref40'] = 'warm6000'
    if pr:
        rows = []
        for P in (25.0, 30.0, 40.0, '40c2000'):
            keys = [k for k in pr if k[0] == P]
            if not keys:
                continue
            th, le, an, le0, srv = [], [], [], [], []
            for k in keys:
                d = pr[k]
                m = d['gamma'] > 0
                th.append(d['theory'][m]); le.append(d['learned'][m]); an.append(d['anchor'][m]); le0.append(d['learned0'][m]); srv.append(d['o'][m])
            th, le, an, le0, srv = [np.concatenate(x) for x in (th, le, an, le0, srv)]
            ok = (th > 0) & (le > 0) & (an > 0)
            lt, ll, la = np.log10(th[ok]), np.log10(le[ok]), np.log10(an[ok])
            P = P if P != '40c2000' else 'c2000_40'
            if not isinstance(P, float):
                st['price_rho_%s' % P] = '%.2f' % spearman(lt, ll)
                st['price_rho_anchor_%s' % P] = '%.2f' % spearman(lt, la)
                st['price_bias_%s' % P] = '%.2f' % np.median(ll - lt)
                st['price_bias_anchor_%s' % P] = '%.2f' % np.median(la - lt)
                st['price_bias_%s_mag' % P] = '%.2f' % abs(np.median(ll - lt))
                st['price_factor_%s' % P] = '%.1f' % (10 ** (-np.median(ll - lt)))
                sv = srv[ok] > 0
                st['price_rho_srv_%s' % P] = '%.2f' % spearman(lt[sv], ll[sv])
                st['price_rho_int_%s' % P] = '%.2f' % spearman(lt[~sv], ll[~sv])
                continue
            st['price_rho_%g' % P] = '%.2f' % spearman(lt, ll)
            st['price_rho_anchor_%g' % P] = '%.2f' % spearman(lt, la)
            st['price_rho0_%g' % P] = '%.2f' % spearman(lt, np.log10(le0[ok]))
            st['price_mad_%g' % P] = '%.2f' % np.median(np.abs(ll - lt))
            st['price_mad_anchor_%g' % P] = '%.2f' % np.median(np.abs(la - lt))
            st['price_bias_%g' % P] = '%.2f' % np.median(ll - lt)
            st['price_bias_anchor_%g' % P] = '%.2f' % np.median(la - lt)
            # median factor by which the learned effective prices lie below the S-WMMSE prices
            st['price_factor_%g' % P] = '%.1f' % (10 ** (-np.median(ll - lt)))
            st['price_n_%g' % P] = '%d' % len(keys)
            # serving links only
            sv = srv[ok] > 0
            st['price_rho_srv_%g' % P] = '%.2f' % spearman(lt[sv], ll[sv])
            st['price_rho_int_%g' % P] = '%.2f' % spearman(lt[~sv], ll[~sv])
            if P in (25.0, 40.0):
                rng = np.random.default_rng(0); sel = rng.permutation(len(lt))[:1200]
                wtab(RD + '/price_%g.dat' % P, ['th', 'le', 'an', 'srv'], np.stack([lt[sel], ll[sel], la[sel], srv[ok][sel]], 1))
        print('prices:', {k: v for k, v in st.items() if k.startswith('price')})

    # ----------------------------------------------------------- sample count, seeds
    nu = L('rev_nusweep.pkl')
    if nu:
        for P in (25.0, 40.0):
            wm = np.array([r['SWMMSE'] for r in bp[P]])
            for key, v in nu.items():
                if key[1] != P:
                    continue
                m, lo, hi = paired_ci(v, wm)
                st['nu_%s_%d_%g' % (key[0], key[2], P)] = '%.2f' % m
                st['nu_%s_%d_%g_ci' % (key[0], key[2], P)] = '[%.2f, %.2f]' % (lo, hi)
        logs = {}
        for tag, fn in (('4', 'm_gt_L4_nu4_log.json'), ('8', 'm_gt_L4_nu8_log.json'), ('16', 'm_gt_L4_log.json'),
                        ('16s1', 'm_gt_L4_s1_log.json'), ('32', 'm_gt_L4_nu32_log.json')):
            if os.path.exists(fn):
                logs[tag] = np.array([[r[0], -r[1]] for r in json.load(open(fn))])
        if logs:
            n = min(len(v) for v in logs.values())
            dev = [100 * (logs[t][:n, 1] / logs['16'][:n, 1] - 1) for t in ('4', '8', '32') if t in logs]
            st['nu_train_dev_max'] = fup(np.max(np.abs(dev)))
            wtab(RD + '/nu_train.dat', ['it'] + ['nu' + t for t in logs], [[logs['16'][i, 0]] + [logs[t][i, 1] for t in logs] for i in range(n)])
        trn = {4: 'LFnu4', 8: 'LFnu8', 32: 'LFnu32'}
        for P in (25.0, 40.0):
            ref = nu[('LF', P, 16)]
            dm, dlo, dhi = [], [], []
            for n_, mn in trn.items():
                if (mn, P, n_) in nu:
                    m, lo, hi = paired_ci(nu[(mn, P, n_)], ref); dm.append(m); dlo.append(lo); dhi.append(hi)
            for n_ in (4, 8, 32, 64):
                if ('LF', P, n_) in nu:
                    m, lo, hi = paired_ci(nu[('LF', P, n_)], ref); dm.append(m); dlo.append(lo); dhi.append(hi)
            st['nu_vs16_max_%g' % P] = fup(np.max(np.abs(dm)))
            st['nu_vs16_ci_%g' % P] = '[%s, %s]' % (fdn(np.min(dlo)), fup(np.max(dhi)))
        nv = L('rev_nuvar.pkl')
        if nv:
            for (P, n_), Rr in nv.items():
                sd_rel = 100 * Rr.std(0, ddof=1) / Rr.mean(0)
                st['nuvar_%d_%g' % (n_, P)] = '%.2f' % sd_rel.mean(); st['nuvar_max_%d_%g' % (n_, P)] = fup(sd_rel.max())
        print('nu:', {k: v for k, v in st.items() if k.startswith('nu')})
    # ----------------------------------------------------------- cross-satellite share: phase factor versus precoder adaptation
    ea = L('rev_etaal.pkl')
    if ea:
        for P in (10, 20, 30, 40):
            e0 = np.mean(ea[(0.0, P)]['lf']); e1 = np.mean(ea[(1.2, P)]['lf'])
            efix = np.mean(ea[(1.2, P)]['lf_fix']); eal = np.mean(ea[(1.2, P)]['lf_al'])
            st['eta_phase_share_%d' % P] = '%.0f' % (100 * (e0 - efix) / (e0 - e1))
            st['eta_al_drop_%d' % P] = '%.0f' % (100 * (1 - eal / e0))

    # ------------------------------------------------------- extra pools (OOD, K-factor, hotspots)
    ep = {}
    for fn in glob.glob('rev_evalpool_*.pkl'):
        ep.update(pickle.load(open(fn, 'rb')))
    for name in ('S4', 'S8', 'kdu', 'krural', 'clu'):
        b = L('rev_bench_%s.pkl' % name)
        if not b or (name, 'LF') not in ep:
            continue
        wm = np.array([r['SWMMSE'] for r in b]); rz = np.array([r['SRZF'] for r in b])
        st['pool_%s_wm' % name] = fmt(wm.mean()); st['pool_%s_rzf' % name] = fmt(rz.mean())
        for mn in ('LF', 'LF0', 'GNN', 'GNN4', 'NB4'):
            if (name, mn) in ep:
                m, lo, hi = paired_ci(ep[(name, mn)], wm)
                st['pool_%s_%s' % (name, mn)] = '%.2f' % m; st['pool_%s_%s_ci' % (name, mn)] = '[%.2f, %.2f]' % (lo, hi)
                st['pool_%s_%s_abs' % (name, mn)] = fmt(ep[(name, mn)].mean())
        st['pool_%s_rzf_rel' % name] = '%.2f' % (100 * (rz.mean() / wm.mean() - 1))
    print('pools:', {k: v for k, v in st.items() if k.startswith('pool')})

    # ------------------------------------------------------------------ bisection
    bi = L('rev_bisect.pkl')
    if bi:
        d = [100 * (v['gs']['rate'] / v['exact']['rate'] - 1) for v in bi.values()]
        st['bisect_maxdiff'] = fup(np.max(np.abs(d)))
        st['bisect_min'] = '%.2f' % np.min(d); st['bisect_max'] = '%.2f' % np.max(d)
        st['bisect_n'] = '%d' % len([k for k in bi if k[0] == 25.0])
        st['bisect_perr_max'] = '%.1g' % max(np.max(v['exact']['perr'][-50:]) for v in bi.values())
        st['bisect_perr_gs_max'] = '%.1g' % max(np.max(v['gs']['perr'][-50:]) for v in bi.values())
        print('bisect:', d, st['bisect_perr_max'], st['bisect_perr_gs_max'])

    # ------------------------------------------------------------------ timing
    tm = L('rev_timing.pkl')
    ta = L('rev_timeall.pkl')
    if tm and ta:
        tm.update(ta)          # every JAX timing from the same run, the NumPy reference from rev_timing
    tn = L('rev_timenp.pkl')
    if tm and tn:
        tm.update(tn)          # NumPy reference rerun on one core with single-threaded BLAS (run_timenp.sh)
    if tm:
        for k, v in tm.items():
            st['t_%s_%d' % k] = '%.3g' % (1e3 * v)
        if 'op_it' in st and st['op_it'] != 'n/a':
            it = int(st['op_it'])
            for bs in (1, 10):
                twm = tm[('SW_iter', bs)] * it
                st['t_wm_total_%d' % bs] = '%.3g' % (1e3 * twm)
                st['t_wm_total_%d_s' % bs] = '%.2f' % twm
                st['t_ratio_%d' % bs] = '%.1f' % (twm / tm[('LF', bs)])
        l4 = [tm[(mn, 1)] for mn in ('UNF', 'GNN4', 'NB4', 'LF') if (mn, 1) in tm]
        st['t_L4_min_1'] = '%.3g' % (1e3 * min(l4)); st['t_L4_max_1'] = '%.3g' % (1e3 * max(l4))
    jx = L('rev_jxconv.pkl')
    if jx:
        for it_ in (129, 200):
            st['jx_%d' % it_] = fmt(np.mean(jx[it_]))
        print('timing:', {k: v for k, v in st.items() if k.startswith('t_')})

    # ------------------------------------------------------- manuscript Figs. 2 and 4 (TikZ)
    if lp is not None and len(have) == len(names_l):
        fig_psweep_rev(OUT, R, cols, order=FIG2_ORDER, zoom=FIG2_ZOOM)
    if os.path.exists(D + '/cplx_wm.dat') and os.path.exists(D + '/kgen.dat'):
        fig_cplxk_rev(OUT)

    # flop counts of Section III-B (parameters of Section IV)
    st['f_enc'] = '%.3g' % flops_enc(); st['f_layer'] = '%.3g' % flops_unf_layer(); st['f_struct'] = '%.3g' % flops_struct()
    st['f_iter'] = '%.3g' % flops_swmmse_iter(); st['f_perut'] = '%.3g' % flops_swmmse_iter_perut()
    st['f_ratio'] = '%.1f' % (flops_swmmse_iter_perut() / flops_swmmse_iter()); st['f_lf4'] = '%.3g' % (flops_enc() + flops_struct() + 4 * flops_unf_layer())
    for k in list(st.keys()):
        if k.startswith('price_bias_') or (k.startswith('pool_') and k.endswith(('_LF', '_LF0', '_GNN', '_GNN4', '_NB4'))):
            try:
                st[k + '_mag'] = '%.2f' % abs(float(st[k]))
            except ValueError:
                pass
    json.dump(st, open(RD + '/stats.json', 'w'), indent=1, sort_keys=True)
    print('stats written', len(st))


FIG_HEAT = r'''\begin{tikzpicture}
%% gain on a symmetric logarithmic color scale, sign(g) log10(1+|g|), with ticks at 1 and 10 percent
\begin{axis}[name=ag, width=2.35cm, height=2.15cm, scale only axis, xlabel={$\sigma_\theta^2$ [rad$^2$]}, ylabel={$P_s$ [dBm]},
  ticklabel style={font=\scriptsize}, xlabel style={font=\scriptsize}, ylabel style={font=\scriptsize}, enlargelimits=false, grid=none, axis on top,
  colormap={gainmap}{rgb255=(40,90,180) rgb255=(150,185,230) rgb255=(255,255,255) rgb255=(245,160,120) rgb255=(200,30,45)}, point meta min=-%(gl)g, point meta max=%(gl)g,
  colorbar, colorbar style={width=0.14cm, font=\scriptsize, xshift=-0.12cm, ytick={-1.0414,-0.30103,0.30103,1.0414}, yticklabels={$-10$,$-1$,$1$,$10$}},
  xtick={0,0.4,0.8,1.2}, ytick={10,20,30,40}]
\addplot[matrix plot*, mesh/cols=%(nc)d, mesh/rows=%(nr)d, point meta=explicit, shader=flat corner] table[x=z2, y=P, meta=gsl] {data/heat.dat};
\addplot[only marks, mark=o, mark size=1.3pt, black, line width=0.4pt] table[x=z2, y=P] {data/heat_ns.dat};
\end{axis}
\begin{axis}[at={($(ag.east)+(1.66cm,0)$)}, anchor=west, name=ach, width=2.35cm, height=2.15cm, scale only axis, xlabel={$\sigma_\theta^2$ [rad$^2$]}, yticklabels={},
  ticklabel style={font=\scriptsize}, xlabel style={font=\scriptsize}, enlargelimits=false, grid=none, axis on top,
  colormap/cool, colorbar, colorbar style={width=0.14cm, font=\scriptsize, xshift=-0.12cm, yticklabel style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2}},
  xtick={0,0.4,0.8,1.2}, ytick={10,20,30,40}]
\addplot[matrix plot*, mesh/cols=%(nc)d, mesh/rows=%(nr)d, point meta=explicit, shader=flat corner] table[x=z2, y=P, meta=eta] {data/heat.dat};
\end{axis}
%% sub-figure labels under the sub-figures, on one common baseline
\coordinate (low) at (current bounding box.south);
\node[anchor=north, font=\scriptsize, inner sep=2pt] at (ag.south |- low) {(a) Gain over S-WMMSE [\%%]};
\node[anchor=north, font=\scriptsize, inner sep=2pt] at (ach.south |- low) {(b) Cross-satellite share $\eta$};
\end{tikzpicture}
'''
FIG_HEAT3D = r'''\begin{tikzpicture}
\begin{axis}[name=a3d, width=8.5cm, height=5.2cm, view={-35}{28}, xlabel={$\sigma_\theta^2$ [rad$^2$]}, ylabel={$P_s$ [dBm]}, zlabel={Sum rate [bit/s/Hz]},
  xlabel style={sloped like x axis, font=\scriptsize}, ylabel style={sloped like y axis, font=\scriptsize}, zlabel style={font=\scriptsize}, ticklabel style={font=\scriptsize},
  colormap/viridis, xmin=0, xmax=1.2, ymin=10, ymax=40, ytick={10,20,30,40}, xtick={0,0.4,0.8,1.2}, ztick={200,400,600,800}, grid=major]
\addplot3[mesh, draw=black, line width=0.35pt, mark=*, mark size=0.6pt, mark options={fill=black}] table[x=z2, y=P, z=WM] {data/heat.dat};
\addplot3[surf, shader=interp, opacity=0.8] table[x=z2, y=P, z=LF] {data/heat.dat};
\end{axis}
\end{tikzpicture}
'''


STY_REV = {'CB': 'sCB', 'SMRT': 'sMRT', 'SRZF': 'sRZF', 'SWMMSE': 'sWM', 'GNN': 'sGNN', 'LF0': 'sLF0', 'UNF': 'sUNF', 'LF': 'sLF',
           'GNN4': 'sGNN4', 'NB4': 'sNB4', 'NB0': 'sNB0', 'LFs1': 'sLF'}
LEG_REV = {'CB': 'Codebook BF', 'SMRT': 'S-MRT', 'SRZF': 'S-RZF', 'SWMMSE': r'S-WMMSE \cite{Shi2011}',
           'GNN': r'GNN \cite{Shen2021}', 'LF0': r'LEOFormer, $L{=}0$', 'UNF': 'Unfolded only', 'LF': r'LEOFormer',
           'GNN4': r'GNN, $L{=}4$', 'NB4': r'No bias, $L{=}4$', 'NB0': r'No bias, $L{=}0$'}


def fig_psweep_rev(OUT, R, cols, order, zoom, x0=29.0, x1=31.0, W=202.0, H=2.75, ins=(8.8, 21.5, 0.48, 0.955), ymax=None, ncol=4):
    """Fig. 2: sum rate versus power with the legend above the axis and an inset in the empty upper-left
    region that magnifies the curves around 30 dBm. The plot area is W pt by H cm (scale only axis), and
    the inset spans ins = (x_left, x_right, bottom, top), with the bottom and top as fractions of the y range,
    which keeps it inside the axis and away from the legend and the curves. W and the legend position fill
    the one-column width of the letter without overflow, and the defaults fit the data of the paper."""
    P = R[:, 0]
    top = np.nanmax(R[:, [cols.index(n) for n in order]])
    if ymax is None:
        ymax = np.ceil(top / 100) * 100
    val = lambda n, x: np.interp(x, P, R[:, cols.index(n)])
    lo = min(min(val(n, x0), val(n, x1)) for n in zoom); hi = max(max(val(n, x0), val(n, x1)) for n in zoom)
    pad = 0.1 * (hi - lo)
    y0, y1 = lo - pad, hi + pad
    stp = next(t for t in (5, 10, 20, 25, 50, 100) if np.floor(y1 / t) - np.ceil(y0 / t) + 1 <= 3)
    xl, xr, fb, ft = ins
    iw = (xr - xl) / 40.0 * W                 # inset width in pt (x range of the main axis is 40 dBm)
    ih = (ft - fb) * H                        # inset height in cm
    big = r'tick label style={font=\footnotesize}, label style={font=\footnotesize}'
    s = [r'\begin{tikzpicture}',
         r'\begin{axis}[name=main, scale only axis, width=%gpt, height=%gcm, xlabel={Transmit power per satellite $P_s$ [dBm]}, ylabel={Sum rate [bit/s/Hz]}, xlabel style={yshift=2pt}, %s,' % (W, H, big),
         r'  /pgf/number format/1000 sep={}, xmin=5, xmax=45, ymin=0, ymax=%d, xtick={5,10,...,45}, ytick distance=250, legend columns=%d, legend cell align=left,' % (ymax, ncol),
         r'  legend style={font=\footnotesize, at={(%.4f,1.015)}, anchor=south, inner sep=1pt, row sep=0pt, /tikz/every even column/.append style={column sep=0.07cm}},' % (0.5 - 17.0 / W),
         r'  legend image post style={xscale=0.55}]']
    for n in order:
        s.append(r'\addplot[%s] table[x=P, y=%s] {data/psweep.dat}; \addlegendentry{%s}' % (STY_REV[n], n, LEG_REV[n]))
    s += [r'\draw[black!75, line width=0.6pt] (axis cs:%g,%g) rectangle (axis cs:%g,%g);' % (x0, y0, x1, y1),
          r'\coordinate (zbl) at (axis cs:%g,%g); \coordinate (ztl) at (axis cs:%g,%g);' % (x0, y0, x0, y1),
          r'\coordinate (insat) at (axis cs:%g,%g);' % (xl, fb * ymax),
          r'\end{axis}',
          r'\begin{axis}[name=ins, at={(insat)}, anchor=south west, width=%gpt, height=%gcm, scale only axis,' % (iw, ih),
          r'  xmin=%g, xmax=%g, ymin=%g, ymax=%g, xtick={%g}, xticklabels={}, ytick distance=%g, ticklabel style={font=\scriptsize}, axis background/.style={fill=white},' % (x0, x1, y0, y1, 0.5 * (x0 + x1), stp),
          r'  grid=major, tick pos=left, yticklabel pos=left, ytick style={draw=none}, xtick style={draw=none}, yticklabel style={xshift=1pt, fill=white, inner sep=0.6pt}]']
    for n in order:
        s.append(r'\addplot[%s, forget plot] table[x=P, y=%s] {data/psweep.dat};' % (STY_REV[n], n))
    s += [r'\end{axis}',
          r'\draw[black!60, line width=0.4pt] (ztl) -- (ins.north east) (zbl) -- (ins.south east);',
          r'\end{tikzpicture}%']
    open(OUT + '/fig_psweep.tex', 'w').write('\n'.join(s) + '\n')


def fig_cplxk_rev(OUT, kcurves=('GNN', 'GNN4', 'LF0', 'LF'), W=206.0, Ha=3.0, Hb=1.6, ymin=360, ymax=562, ins_xl=4.3e8, ins_xr=2.6e10,
                  ins_yb=372, ins_yt=485, xmax=3e10, mark200=True, gap=0.12, bmax=6.5, bmin=-7.5):
    """Fig. 4: (a) sum rate versus multiplications with direct labels and an inset in the empty region below
    the S-WMMSE curve that magnifies LEOFormer for L = 1, ..., 8, (b) gap to S-WMMSE versus the load K.
    Both plot areas are W pt wide (scale only axis), Ha and Hb cm high. Labels, the zoom box and the inset
    are placed in data coordinates in regions that the curves leave free. The defaults of the axis ranges
    and of the inset position fit the data of the paper (seeds of this file) and the one-column width of
    the letter. Other data may need other values."""
    D = OUT + '/data'
    wm = np.loadtxt(D + '/cplx_wm.dat', skiprows=1); lf = np.loadtxt(D + '/cplx_lf.dat', skiprows=1); un = np.loadtxt(D + '/cplx_unf.dat', skiprows=1)
    kg = np.loadtxt(D + '/kgen.dat', skiprows=1)
    kcols = open(D + '/kgen.dat').readline().split()
    wfin = wm[-1, 1]
    w200 = wm[np.argmin(np.abs(wm[:, 2] - 200)), :]
    zx0, zx1 = lf[1, 0] * 0.95, lf[-1, 0] * 1.25
    zy0 = min(lf[1:, 1].min(), wfin) - 2; zy1 = max(lf[1:, 1].max(), wfin) + 1.5
    def ticks(lo, hi, n=4):
        for stp in (1, 2, 2.5, 4, 5, 10, 20, 25, 50):
            t0 = np.ceil(lo / stp) * stp
            ts = np.arange(t0, hi + 1e-9, stp)
            if len(ts) <= n:
                return ts
        return [lo, hi]
    yt = ticks(zy0, zy1)
    dec = np.log10(xmax / 1e6)
    iw = np.log10(ins_xr / ins_xl) / dec * W                       # inset width in pt
    ih = (ins_yt - ins_yb) / (ymax - ymin) * Ha                   # inset height in cm
    big = r'tick label style={font=\footnotesize}, label style={font=\footnotesize}'
    s = [r'\begin{tikzpicture}',
         r'\begin{axis}[name=ac, scale only axis, width=%gpt, height=%gcm, xmode=log, xlabel={Multiplications per snapshot}, ylabel={Sum rate [bit/s/Hz]}, clip=false, %s,' % (W, Ha, big),
         r'  xmin=1e6, xmax=%g, ymin=%g, ymax=%g, ytick distance=50, xlabel style={yshift=2pt}, yticklabel style={text width=13pt, align=right}]' % (xmax, ymin, ymax),
         r'\addplot[sWM, mark=none, line width=1.1pt] table[x=f, y=r] {data/cplx_wm.dat};',
         r'\addplot[sUNF] table[x=f, y=r] {data/cplx_unf.dat};',
         r'\addplot[sLF] table[x=f, y=r] {data/cplx_lf.dat};',
         r'\draw[cWM, densely dashed, line width=0.6pt] (axis cs:1e6,%g) -- (axis cs:%g,%g);' % (wfin, xmax, wfin)]
    # direct labels: S-WMMSE below its curve, the unfolded layers above the end of theirs, LEOFormer above the
    # dashed final S-WMMSE rate
    xw = 1.4e7; yw = np.interp(np.log10(xw), np.log10(wm[:, 0]), wm[:, 1])
    s += [r'\node[cWM, font=\footnotesize, anchor=north west, inner sep=1pt] at (axis cs:%g,%g) {S-WMMSE};' % (xw, yw - 6),
          r'\node[cUNF!70!black, font=\footnotesize, anchor=south east, inner sep=1pt] at (axis cs:%g,%g) {Unfolded only};' % (un[-1, 0] * 0.95, un[-1, 1] + 4),
          r'\node[cLF, font=\footnotesize, anchor=south, inner sep=1pt] at (axis cs:%g,%g) {LEOFormer};' % (np.sqrt(lf[0, 0] * lf[-1, 0]), zy1 + 2.5)]
    if mark200:
        s.append(r'\draw[cWM, line width=0.7pt] ([yshift=-3pt]axis cs:%g,%g) -- (axis cs:%g,%g) node[above, font=\scriptsize, inner sep=1pt] {200};' % (w200[0], w200[1], w200[0], wfin + 3))
    s += [r'\draw[black!75, line width=0.6pt] (axis cs:%g,%g) rectangle (axis cs:%g,%g);' % (zx0, zy0, zx1, zy1),
          r'\coordinate (zbl) at (axis cs:%g,%g); \coordinate (zbr) at (axis cs:%g,%g);' % (zx0, zy0, zx1, zy0),
          r'\coordinate (insat) at (axis cs:%g,%g);' % (ins_xl, ins_yb),
          r'\end{axis}',
          r'\begin{axis}[name=ins, at={(insat)}, anchor=south west, width=%gpt, height=%gcm, scale only axis, xmode=log,' % (iw, ih),
          r'  xmin=%g, xmax=%g, ymin=%g, ymax=%g, ytick={%s}, ticklabel style={font=\scriptsize}, axis background/.style={fill=white}, grid=major, tick pos=left,' % (zx0, zx1, zy0, zy1, ','.join('%g' % t for t in yt)),
          r'  log basis x=10, xtick=\empty, ytick style={draw=none}, yticklabel style={xshift=1pt}, clip mode=individual]',
          r'\addplot[sLF, forget plot] table[x=f, y=r] {data/cplx_lf.dat};',
          r'\draw[cWM, densely dashed, line width=0.7pt] (axis cs:%g,%g) -- (axis cs:%g,%g);' % (zx0, wfin, zx1, wfin),
          r'\node[cLF, font=\scriptsize, anchor=west, inner sep=1pt] at (axis cs:%g,%g) {$L{=}1$};' % (lf[1, 0] * 1.03, lf[1, 1] - 0.5),
          r'\node[cLF, font=\scriptsize, anchor=west, inner sep=1pt] at (axis cs:%g,%g) {$L{=}8$};' % (lf[-1, 0] * 1.03, lf[-1, 1] - 0.3),
          r'\end{axis}',
          r'\draw[black!60, line width=0.4pt] (zbl) -- (ins.north west) (zbr) -- (ins.north east);',
          r'\node[anchor=north, font=\footnotesize, inner sep=1pt, yshift=1.5pt] (la) at (ac.south |- ac.outer south) {(a)};']
    gaps = {n: 100 * (kg[:, kcols.index(n)] / kg[:, kcols.index('SWMMSE')] - 1) for n in kcurves}
    s += [r'\begin{axis}[name=bk, at={($(ac.south |- la.south)-(0,%gcm)$)}, anchor=north, scale only axis, width=%gpt, height=%gcm, xlabel={Number of UTs $K$}, ylabel={Rate gap [\%%]}, clip=false, set layers, %s,' % (gap, W, Hb, big),
          r'  xmin=16, xmax=64, ymin=%g, ymax=%g, ytick={-5,0,5}, xtick={16,24,...,64}, xlabel style={yshift=2pt}, yticklabel style={text width=13pt, align=right}, legend columns=4, legend style={font=\scriptsize, at={(0.515,0.97)}, anchor=north, inner sep=1pt, /tikz/every even column/.append style={column sep=0.06cm}}, legend image post style={xscale=0.55}]' % (bmin, bmax),
          r'\pgfonlayer{axis background}',
          r'\fill[gray!13] ({axis cs:16,0}|-{rel axis cs:0,0}) rectangle ({axis cs:20,0}|-{rel axis cs:0,1});',
          r'\fill[gray!13] ({axis cs:60,0}|-{rel axis cs:0,0}) rectangle ({axis cs:64,0}|-{rel axis cs:0,1});',
          r'\endpgfonlayer',
          r'\addplot[name path=cilo, draw=none, forget plot] table[x=K, y=lo] {data/kgen.dat};',
          r'\addplot[name path=cihi, draw=none, forget plot] table[x=K, y=hi] {data/kgen.dat};',
          r'\addplot[cLF!35, forget plot] fill between[of=cilo and cihi];',
          r'\draw[cWM, densely dashed, line width=0.7pt] (axis cs:16,0) -- (axis cs:64,0);']
    for n in kcurves:
        s.append(r'\addplot[%s] table[x=K, y expr={100*(\thisrow{%s}/\thisrow{SWMMSE}-1)}] {data/kgen.dat}; \addlegendentry{%s}' % (STY_REV[n], n, LEG_REV[n].replace(r' \cite{Shen2021}', '')))
    s += [r'\end{axis}', r'\node[anchor=north, font=\footnotesize, inner sep=1pt, yshift=1.5pt] at (bk.south |- bk.outer south) {(b)};', r'\end{tikzpicture}%']
    open(OUT + '/fig_cplxk.tex', 'w').write('\n'.join(s) + '\n')


FIG2_ORDER = ('SMRT', 'SRZF', 'UNF', 'SWMMSE', 'GNN', 'GNN4', 'LF0', 'LF')     # curves of Fig. 2
FIG2_ZOOM = ('GNN4', 'SWMMSE', 'LF0', 'LF')                                        # curves that set the inset window





# ============================================================================================
# Part 11: tables and figures that appear only in the response letter (run after figsrev)
# ============================================================================================
def _pm(m, lo, hi, nd=2):
    return r'$%+.*f$ [$%+.*f$, $%+.*f$]' % (nd, m, nd, lo, nd, hi)


def _sci(x, nd=1):
    e = int(np.floor(np.log10(abs(x)))); m = round(x / 10 ** e, nd)
    if m >= 10:
        m /= 10; e += 1
    return r'$%.*f\times10^{%d}$' % (nd, m, e)


R_WARM = r'''\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, rfig, width=0.47\textwidth, height=5.4cm, xmode=log, xmin=0.7, xmax=8000,
  xlabel={S-WMMSE iterations}, xtick={1,10,100,1000}, xticklabels={1,10,100,1000}, extra x ticks={6000}, extra x tick labels={6000}, unbounded coords=jump]
\nextgroupplot[ylabel={Sum rate relative to LEOFormer [\%%]}, legend to name=lwarm, legend columns=3]
\addplot[cWM, mark=none] table[x=it, y=cold64] {data/warm.dat}; \addlegendentry{From S-RZF, $N_{\mathrm w}=64$}
\addplot[cLF, mark=none] table[x=it, y=warm64] {data/warm.dat}; \addlegendentry{From LEOFormer, $N_{\mathrm w}=64$}
\addplot[cLF0, densely dashed, mark=none] table[x=it, y=warm256] {data/warm.dat}; \addlegendentry{From LEOFormer, $N_{\mathrm w}=256$}
\draw[black!70, dashed] (axis cs:0.7,0) -- (axis cs:8000,0);
\nextgroupplot[ymin=%(zlo)g, ymax=%(zhi)g]
\addplot[cWM, mark=none] table[x=it, y=cold64] {data/warm.dat};
\addplot[cLF, mark=none] table[x=it, y=warm64] {data/warm.dat};
\addplot[cLF0, densely dashed, mark=none] table[x=it, y=warm256] {data/warm.dat};
\draw[black!70, dashed] (axis cs:0.7,0) -- (axis cs:8000,0) node[pos=0.03, below right, font=\footnotesize] {LEOFormer};
\end{groupplot}
\coordinate (low) at (current bounding box.south);
\node[anchor=north, font=\small, inner sep=2pt] at (group c1r1.south |- low) {(a)};
\node[anchor=north, font=\small, inner sep=2pt] at (group c2r1.south |- low) {(b) magnified};
\coordinate (low2) at (current bounding box.south);
\node[anchor=north] at ($(group c1r1.south |- low2)!0.5!(group c2r1.south |- low2)$) {\pgfplotslegendfromname{lwarm}};
\end{tikzpicture}
'''

R_CONV = r'''\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, rfig, width=0.47\textwidth, height=5.4cm, xmode=log, xmin=1, xmax=2000,
  xlabel={S-WMMSE iterations}, xtick={1,10,100,1000}, xticklabels={1,10,100,1000}]
\nextgroupplot[ylabel={S-WMMSE relative to LEOFormer [\%%]}, legend to name=lconv, legend columns=3]
\addplot[cRZF, mark=none] table[x=it, y=P25] {data/conv.dat}; \addlegendentry{$P_s=25$~dBm}
\addplot[cWM, mark=none, densely dashed] table[x=it, y=P30] {data/conv.dat}; \addlegendentry{$P_s=30$~dBm}
\addplot[cGNN, mark=none, dashdotted] table[x=it, y=P40] {data/conv.dat}; \addlegendentry{$P_s=40$~dBm}
\draw[black!70, dashed] (axis cs:1,0) -- (axis cs:2000,0);
\draw[gray, densely dotted] (axis cs:200,\pgfkeysvalueof{/pgfplots/ymin}) -- (axis cs:200,\pgfkeysvalueof{/pgfplots/ymax});
\nextgroupplot[ymin=%(zlo)g, ymax=%(zhi)g]
\addplot[cRZF, mark=none] table[x=it, y=P25] {data/conv.dat};
\addplot[cWM, mark=none, densely dashed] table[x=it, y=P30] {data/conv.dat};
\addplot[cGNN, mark=none, dashdotted] table[x=it, y=P40] {data/conv.dat};
\draw[black!70, dashed] (axis cs:1,0) -- (axis cs:2000,0) node[pos=0.03, above right, font=\footnotesize] {LEOFormer};
\draw[gray, densely dotted] (axis cs:200,%(zlo)g) -- (axis cs:200,%(zhi)g) node[pos=0.9, right, font=\footnotesize] {200};
\end{groupplot}
\coordinate (low) at (current bounding box.south);
\node[anchor=north, font=\small, inner sep=2pt] at (group c1r1.south |- low) {(a)};
\node[anchor=north, font=\small, inner sep=2pt] at (group c2r1.south |- low) {(b) magnified};
\coordinate (low2) at (current bounding box.south);
\node[anchor=north] at ($(group c1r1.south |- low2)!0.5!(group c2r1.south |- low2)$) {\pgfplotslegendfromname{lconv}};
\end{tikzpicture}
'''

R_PRICE = r'''\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm}, rfig, width=0.47\textwidth, height=6.2cm,
  xmin=%(lo)g, xmax=%(hi)g, ymin=%(lo)g, ymax=%(hi)g, xlabel={$\log_{10}$ of $\pi_{s,k}/\lambda_s$ from \eqref{eq:price}}]
\nextgroupplot[ylabel={$\log_{10}$ of the price}, legend to name=lprice, legend columns=3]
\addplot[only marks, mark=*, mark size=0.8pt, gray!60] table[x=th, y=an] {data/price_25.dat}; \addlegendentry{Anchor $\pi^0_{s,k}$ (S-RZF)}
\addplot[only marks, mark=*, mark size=0.8pt, cLF, restrict expr to domain={\thisrow{srv}}{0.5:1.5}] table[x=th, y=le] {data/price_25.dat}; \addlegendentry{LEOFormer, serving links}
\addplot[only marks, mark=o, mark size=0.9pt, cWM, restrict expr to domain={\thisrow{srv}}{-0.5:0.5}] table[x=th, y=le] {data/price_25.dat}; \addlegendentry{LEOFormer, interfering links}
\draw[black, dashed] (axis cs:%(lo)g,%(lo)g) -- (axis cs:%(hi)g,%(hi)g);
\nextgroupplot
\addplot[only marks, mark=*, mark size=0.8pt, gray!60] table[x=th, y=an] {data/price_40.dat};
\addplot[only marks, mark=*, mark size=0.8pt, cLF, restrict expr to domain={\thisrow{srv}}{0.5:1.5}] table[x=th, y=le] {data/price_40.dat};
\addplot[only marks, mark=o, mark size=0.9pt, cWM, restrict expr to domain={\thisrow{srv}}{-0.5:0.5}] table[x=th, y=le] {data/price_40.dat};
\draw[black, dashed] (axis cs:%(lo)g,%(lo)g) -- (axis cs:%(hi)g,%(hi)g);
\end{groupplot}
\coordinate (low) at (current bounding box.south);
\node[anchor=north, font=\small, inner sep=2pt] at (group c1r1.south |- low) {(a) $P_s=25$~dBm};
\node[anchor=north, font=\small, inner sep=2pt] at (group c2r1.south |- low) {(b) $P_s=40$~dBm};
\coordinate (low2) at (current bounding box.south);
\node[anchor=north] at ($(group c1r1.south |- low2)!0.5!(group c2r1.south |- low2)$) {\pgfplotslegendfromname{lprice}};
\end{tikzpicture}
'''

R_COH = r'''\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.7cm}, rfig, width=0.47\textwidth, height=5.4cm, xmin=0, xmax=1.2,
  xlabel={$\sigma_\theta^2$ [rad$^2$]}, xtick={0,0.2,...,1.2}]
\nextgroupplot[ylabel={Cross-satellite share $\eta$}, yticklabel style={/pgf/number format/.cd, fixed, precision=2}, legend to name=lcoh, legend columns=4]
%(ploteta)s
\nextgroupplot[ylabel={Rate loss with uniform phases [\%%]}]
%(plotloss)s
\end{groupplot}
\coordinate (low) at (current bounding box.south);
\node[anchor=north, font=\small, inner sep=2pt] at (group c1r1.south |- low) {(a)};
\node[anchor=north, font=\small, inner sep=2pt] at (group c2r1.south |- low) {(b)};
\coordinate (low2) at (current bounding box.south);
\node[anchor=north] at ($(group c1r1.south |- low2)!0.5!(group c2r1.south |- low2)$) {\pgfplotslegendfromname{lcoh}};
\end{tikzpicture}
'''

R_NU = r'''\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.9cm}, rfig, width=0.32\textwidth, height=5.2cm]
\nextgroupplot[xlabel={Training step with $L=4$}, ylabel={Objective relative to $N_{\mathrm u}=16$ [\%%]}, ymin=-0.3, ymax=0.3, xmin=0, xmax=600, legend to name=lnu, legend columns=3]
\addplot[cGNN, mark=triangle*] table[x=it, y=dev4] {data/nu_train_dev.dat}; \addlegendentry{$N_{\mathrm u}=4$}
\addplot[cRZF, mark=o] table[x=it, y=dev8] {data/nu_train_dev.dat}; \addlegendentry{$N_{\mathrm u}=8$}
\addplot[cWM, mark=square*] table[x=it, y=dev32] {data/nu_train_dev.dat}; \addlegendentry{$N_{\mathrm u}=32$}
\draw[black!70, dashed] (axis cs:0,0) -- (axis cs:600,0);
\nextgroupplot[xmode=log, log basis x=2, xtick={4,8,16,32,64}, xticklabels={4,8,16,32,64}, xmin=3, xmax=80, xlabel={$N_{\mathrm u}$}, ylabel={Gap to S-WMMSE [\%%]}, ymin=%(ylo25)g, ymax=%(yhi25)g, legend to name=lnu2, legend columns=2]
\addplot[cLF, mark=*, error bars/.cd, y dir=both, y explicit] table[x=nu, y=tr25, y error plus expr=\thisrow{tr25hi}-\thisrow{tr25}, y error minus expr=\thisrow{tr25}-\thisrow{tr25lo}] {data/nu_test.dat}; \addlegendentry{Trained and tested with $N_{\mathrm u}$}
\addplot[cWM, mark=square*, densely dashed, error bars/.cd, y dir=both, y explicit] table[x expr=\thisrow{nu}*1.08, y=te25, y error plus expr=\thisrow{te25hi}-\thisrow{te25}, y error minus expr=\thisrow{te25}-\thisrow{te25lo}] {data/nu_test.dat}; \addlegendentry{Trained with $N_{\mathrm u}=16$, tested with $N_{\mathrm u}$}
\nextgroupplot[xmode=log, log basis x=2, xtick={4,8,16,32,64}, xticklabels={4,8,16,32,64}, xmin=3, xmax=80, xlabel={$N_{\mathrm u}$}, ymin=%(ylo40)g, ymax=%(yhi40)g]
\addplot[cLF, mark=*, error bars/.cd, y dir=both, y explicit] table[x=nu, y=tr40, y error plus expr=\thisrow{tr40hi}-\thisrow{tr40}, y error minus expr=\thisrow{tr40}-\thisrow{tr40lo}] {data/nu_test.dat};
\addplot[cWM, mark=square*, densely dashed, error bars/.cd, y dir=both, y explicit] table[x expr=\thisrow{nu}*1.08, y=te40, y error plus expr=\thisrow{te40hi}-\thisrow{te40}, y error minus expr=\thisrow{te40}-\thisrow{te40lo}] {data/nu_test.dat};
\end{groupplot}
\coordinate (low) at (current bounding box.south);
\node[anchor=north, font=\small, inner sep=2pt] at (group c1r1.south |- low) {(a)};
\node[anchor=north, font=\small, inner sep=2pt] at (group c2r1.south |- low) {(b) $P_s=25$~dBm};
\node[anchor=north, font=\small, inner sep=2pt] at (group c3r1.south |- low) {(c) $P_s=40$~dBm};
\coordinate (low2) at (current bounding box.south);
\node[anchor=north] at (group c2r1.south |- low2) {\pgfplotslegendfromname{lnu}\hspace{8mm}\pgfplotslegendfromname{lnu2}};
\end{tikzpicture}
'''

R_HEAT3D = r'''\begin{tikzpicture}
\begin{axis}[rfig, width=0.66\textwidth, height=7.2cm, view={-35}{28}, xlabel={$\sigma_\theta^2$ [rad$^2$]}, ylabel={$P_s$ [dBm]}, zlabel={Sum rate [bit/s/Hz]},
  xlabel style={sloped like x axis}, ylabel style={sloped like y axis}, colormap/viridis, xmin=0, xmax=1.2, ymin=10, ymax=40,
  ytick={10,20,30,40}, xtick={0,0.4,0.8,1.2}, ztick={200,400,600,800}]
\addplot3[mesh, draw=black, line width=0.45pt, mark=*, mark size=0.9pt, mark options={fill=black}] table[x=z2, y=P, z=WM] {data/heat.dat};
\addplot3[surf, shader=interp, opacity=0.8] table[x=z2, y=P, z=LF] {data/heat.dat};
\end{axis}
\end{tikzpicture}
'''


def cmd_figsresp(argv):
    OUT = argv[0] if argv else '../paper'
    ROUT = argv[1] if len(argv) > 1 else '../response'
    D = OUT + '/data'; RD = ROUT + '/data'; TD = ROUT + '/tables'; FD = ROUT + '/figs'
    for d in (RD, TD, FD):
        os.makedirs(d, exist_ok=True)
    st = json.load(open(RD + '/stats.json'))
    L = lambda fn: pickle.load(open(fn, 'rb')) if os.path.exists(fn) else None

    def merge(pat):
        out = {}
        for fn in sorted(glob.glob(pat)):
            out.update(pickle.load(open(fn, 'rb')))
        return out

    def wtab(path, cols, rows):
        with open(path, 'w') as f:
            f.write(' '.join(cols) + '\n')
            for r in rows:
                f.write(' '.join('nan' if not np.isfinite(v) else '%.6g' % v for v in r) + '\n')

    def wtex(name, s):
        open(TD + '/' + name, 'w').write(s)

    import shutil
    for fn in ('heat.dat', 'psweep.dat', 'kgen.dat'):
        if os.path.exists(D + '/' + fn):
            shutil.copy(D + '/' + fn, RD + '/' + fn)
    bp = merge('bench_psweep*.pkl'); lp = L('learn_psweep.pkl')
    f_lf = lambda L_: flops_enc() + flops_struct() + L_ * flops_unf_layer()
    f_wm = lambda it: flops_srzf() + it * flops_swmmse_iter()

    # ------------------------------------------------------------ Table: paired CIs along the power sweep
    Ps = sorted(bp.keys())
    rows = []
    for P in Ps:
        wm = np.array([r['SWMMSE'] for r in bp[P]])
        m, lo, hi = paired_ci(lp[('LF', P)][0], wm)
        rows.append(r'%d & %.1f & %.1f & %s\\' % (P, wm.mean(), lp[('LF', P)][0].mean(), _pm(m, lo, hi)))
    wtex('ci.tex', '\\begin{tabular}{rrrl}\n\\toprule\n$P_s$ [dBm] & S-WMMSE [bit/s/Hz] & LEOFormer [bit/s/Hz] & Paired difference [\\%]\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

    # ------------------------------------------------------------ Table: ablations (paired, in % of the second scheme)
    pairs = [('LF', 'GNN4', r'LEOFormer vs.\ GNN, both $L=4$'), ('LF', 'NB4', r'LEOFormer vs.\ no bias, both $L=4$'),
             ('LF0', 'GNN', r'LEOFormer vs.\ GNN, both $L=0$'), ('LF0', 'NB0', r'LEOFormer vs.\ no bias, both $L=0$'),
             ('LF', 'LF0', r'LEOFormer $L=4$ vs.\ $L=0$'), ('LF', 'UNF', r'LEOFormer vs.\ unfolded only'), ('LF', 'LFs1', r'LEOFormer vs.\ second seed')]
    Psel = [5.0, 15.0, 25.0, 30.0, 40.0, 45.0]
    rows = []
    for a, b, lab in pairs:
        ms, cis = [], []
        for P in Psel:
            m, lo, hi = paired_ci(lp[(a, P)][0], lp[(b, P)][0])
            fb = lambda x: '%+.3f' % x if (round(x, 2) == 0 and x != 0) else '%+.2f' % x
            ms.append('$%+.2f$' % m); cis.append(r'{\footnotesize [$%s$, $%s$]}' % (fb(lo), fb(hi)))
        rows.append(lab + ' & ' + ' & '.join(ms) + r'\\')
        rows.append(' & ' + ' & '.join(cis) + r'\\[3pt]')
    wtex('abl.tex', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{l' + 'c' * len(Psel) + '}\n\\toprule\nComparison & ' +
         ' & '.join(r'$P_s=%d$~dBm' % P for P in Psel) + '\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}}\n')

    # ------------------------------------------------------------ Table: operating point at 25 dBm
    lc25 = merge('rev_longcold_25_*.pkl'); lcx = L('learn_cplx.pkl')
    if lc25 and lcx:
        idx = sorted(lc25.keys()); grid = sorted(lc25[idx[0]]['trace'].keys())
        Tm = np.array([[lc25[i]['trace'][g] for g in grid] for i in idx]).mean(0)
        rate_at = lambda it: Tm[grid.index(max(g for g in grid if g <= it))]
        rows = [r'LEOFormer & $L=4$ & %s & %s & 1\\' % (_sci(f_lf(4)), st['op_target']),
                r'LEOFormer, deeper than trained & $L=8$ & %s & %s & %.2f\\' % (_sci(f_lf(8)), st['lf8_25'], f_lf(8) / f_lf(4)),
                r'\midrule',
                r'S-WMMSE, to reach LEOFormer ($L=4$) & %s & %s & %s & %s\\' % (st['op_it'], _sci(float(st['op_fwm'])), st['op_target'], st['op_ratio']),
                r'S-WMMSE, previous fixed budget & 200 & %s & %s & %.1f\\' % (_sci(f_wm(200)), st['wm200'], f_wm(200) / f_lf(4))]
        for tol in ('1e-03', '0.0001', '1e-05'):
            key = {'1e-03': '0.001', '0.0001': '0.0001', '1e-05': '1e-05'}[tol]
            it = int(st['stop_%s_it' % key])
            rows.append(r'S-WMMSE, stop when the objective rises by less than $%s$ & %d (median) & %s & %s & %.1f\\' % (
                {'0.001': '10^{-3}', '0.0001': '10^{-4}', '1e-05': '10^{-5}'}[key], it, _sci(f_wm(it)), st['stop_%s_rate' % key], f_wm(it) / f_lf(4)))
        for tol in ('1', '0.5'):
            it = int(st['it_within_%s' % tol])
            rows.append(r'S-WMMSE, within %s\%% of its rate after 2000 iterations & %d & %s & %s & %.1f\\' % (tol, it, _sci(f_wm(it)), st['it_within_%s_rate' % tol], f_wm(it) / f_lf(4)))
        rows.append(r'S-WMMSE, ten times the previous budget & 2000 & %s & %s & %.1f\\' % (_sci(f_wm(2000)), st['wm2000'], f_wm(2000) / f_lf(4)))
        wtex('op.tex', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{lrrrr}\n\\toprule\nMethod & Layers or iterations & Multiplications & Sum rate [bit/s/Hz] & Relative cost\\\\\n\\midrule\n' +
             '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}}\n')

    # ------------------------------------------------------------ Table: correlated interference
    rc = L('rev_corr.pkl')
    if rc:
        rows = []
        for tag, P, lab in (('uni', 25.0, 'Uniform, 25~dBm'), ('uni', 40.0, 'Uniform, 40~dBm'), ('clu', 25.0, 'Hotspots, 25~dBm')):
            keys = [k for k in rc if k[0] == tag and k[1] == P]
            if not keys:
                continue
            frac = 100 * np.mean([rc[k]['frac'] for k in keys])
            for j, (nm, nml) in enumerate((('LF', 'LEOFormer'), ('SWMMSE', 'S-WMMSE'), ('SRZF', 'S-RZF'))):
                ind = np.array([rc[k][(nm, 'ind')] for k in keys])
                cells = []
                for mod in ('geo', 'full'):
                    v = np.array([rc[k][(nm, mod)] for k in keys])
                    m, lo, hi = paired_ci(v, ind)
                    cells.append(_pm(m, lo, hi))
                first = (r'%s (%.1f\%%)' % (lab, frac)) if j == 0 else ''
                rows.append(r'%s & %s & %.1f & %s & %s\\' % (first, nml, ind.mean(), cells[0], cells[1]))
            rows.append(r'\midrule')
        rows = rows[:-1]
        wtex('corr.tex', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{llrll}\n\\toprule\nDrop and power (correlated pairs) & Precoder & Independent copies [bit/s/Hz] & Geometric correlation [\\%] & Full correlation [\\%]\\\\\n\\midrule\n' +
             '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}}\n')

    # ------------------------------------------------------------ Table: other configurations, no retraining
    ep = {}
    for fn in glob.glob('rev_evalpool_*.pkl'):
        ep.update(pickle.load(open(fn, 'rb')))
    rows = []
    wm25 = np.array([r['SWMMSE'] for r in bp[25.0]])
    def two(cs):
        return ' & '.join('$%+.2f$' % c[0] for c in cs), ' & '.join(r'{\footnotesize [$%+.2f$, $%+.2f$]}' % (c[1], c[2]) for c in cs)
    cs = [paired_ci(lp[(mn, 25.0)][0], wm25) for mn in ('LF', 'GNN4', 'NB4', 'LF0', 'GNN')]
    a_, b_ = two(cs)
    rows.append(r'Training distribution & %.1f & %s\\' % (wm25.mean(), a_)); rows.append(r'($S=6$, our K-factor model) & & %s\\[3pt]' % b_)
    rows.append(r'\midrule')
    for name, lab in (('S4', r'$S=4$ satellites'), ('S8', r'$S=8$ satellites'), ('kdu', r'TR~38.811 dense-urban K-factors'),
                      ('krural', r'TR~38.811 rural K-factors'), ('clu', r'Hotspot drop, 8 clusters of 2~km')):
        b = L('rev_bench_%s.pkl' % name)
        if not b or (name, 'LF') not in ep:
            continue
        wm = np.array([r['SWMMSE'] for r in b])
        cs = [paired_ci(ep[(name, mn)], wm) for mn in ('LF', 'GNN4', 'NB4', 'LF0', 'GNN')]
        a_, b_ = two(cs)
        rows.append(r'%s & %.1f & %s\\' % (lab, wm.mean(), a_)); rows.append(r' & & %s\\[3pt]' % b_)
    wtex('ood.tex', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{lrccccc}\n\\toprule\nConfiguration & S-WMMSE [bit/s/Hz] & LEOFormer & GNN, $L=4$ & No bias, $L=4$ & LEOFormer, $L=0$ & GNN\\\\\n\\midrule\n' +
         '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}}\n')

    # ------------------------------------------------------------ Table and data: sample count per layer
    nu = L('rev_nusweep.pkl')
    if nu:
        wmP = {P: np.array([r['SWMMSE'] for r in bp[P]]) for P in (25.0, 40.0)}
        def g(name, P, n):
            return paired_ci(nu[(name, P, n)], wmP[P]) if (name, P, n) in nu else (np.nan,) * 3
        trn = {4: 'LFnu4', 8: 'LFnu8', 16: 'LF', 32: 'LFnu32'}
        drows, trows = [], []
        for n in (4, 8, 16, 32, 64):
            tr25 = g(trn[n], 25.0, n) if n in trn else (np.nan,) * 3
            tr40 = g(trn[n], 40.0, n) if n in trn else (np.nan,) * 3
            te25 = g('LF', 25.0, n); te40 = g('LF', 40.0, n)
            drows.append([n, *tr25, *te25, *tr40, *te40])
            fmtc = lambda x: _pm(*x) if np.isfinite(x[0]) else '--'
            trows.append(r'%d & %s & %s & %s & %s\\' % (n, fmtc(tr25), fmtc(tr40), fmtc(te25), fmtc(te40)))
        s1 = (g('LFs1', 25.0, 16), g('LFs1', 40.0, 16))
        trows.append(r'16, second seed & %s & %s & -- & --\\' % (_pm(*s1[0]), _pm(*s1[1])))
        cols = ['nu'] + [p + s for p in ('tr25', 'te25', 'tr40', 'te40') for s in ('', 'lo', 'hi')]
        # reorder to match the column names: tr25, tr25lo, tr25hi, te25, ...
        wtab(RD + '/nu_test.dat', ['nu', 'tr25', 'tr25lo', 'tr25hi', 'te25', 'te25lo', 'te25hi', 'tr40', 'tr40lo', 'tr40hi', 'te40', 'te40lo', 'te40hi'], drows)
        wtex('nu.tex', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{rllll}\n\\toprule\n & \\multicolumn{2}{c}{Trained and tested with $N_{\\mathrm u}$} & \\multicolumn{2}{c}{Trained with $N_{\\mathrm u}=16$, tested with $N_{\\mathrm u}$}\\\\\n' +
             '$N_{\\mathrm u}$ & 25~dBm & 40~dBm & 25~dBm & 40~dBm\\\\\n\\midrule\n' + '\n'.join(trows) + '\n\\bottomrule\n\\end{tabular}}\n')

    # ------------------------------------------------------------ Table: wall-clock time
    tm = L('rev_timing.pkl')
    ta = L('rev_timeall.pkl')
    if tm and ta:
        tm.update(ta)
    tn = L('rev_timenp.pkl')
    if tm and tn:
        tm.update(tn)
    if tm:
        it = int(st['op_it'])
        rows = []
        if ta:
            for mn, lab in (('SMRT', 'S-MRT'), ('SRZF', 'S-RZF'), ('UNF', 'Unfolded only ($L=4$)'), ('GNN', 'GNN'), ('GNN4', 'GNN, $L=4$'),
                            ('LF0', 'LEOFormer, $L=0$'), ('NB4', 'No bias ($L=4$)')):
                if (mn, 1) in ta:
                    rows.append(r'%s & %.2f & %.2f\\' % (lab, 1e3 * ta[(mn, 1)], 1e3 * ta[(mn, 10)]))
            rows.append(r'\midrule')
        rows += [r'LEOFormer ($L=4$), whole precoder & %.1f & %.1f\\' % (1e3 * tm[('LF', 1)], 1e3 * tm[('LF', 10)]),
                r'S-WMMSE, one iteration & %.2f & %.2f\\' % (1e3 * tm[('SW_iter', 1)], 1e3 * tm[('SW_iter', 10)]),
                r'S-WMMSE, %d iterations to reach LEOFormer & %.0f & %.0f\\' % (it, 1e3 * it * tm[('SW_iter', 1)], 1e3 * it * tm[('SW_iter', 10)]),
                r'Ratio S-WMMSE / LEOFormer & %.0f & %.0f\\' % (it * tm[('SW_iter', 1)] / tm[('LF', 1)], it * tm[('SW_iter', 10)] / tm[('LF', 10)]),
                r'\midrule',
                r'S-WMMSE, one iteration in NumPy (double precision, reference) & %.1f & --\\' % (1e3 * tm[('SW_iter_numpy', 1)])]
        wtex('time.tex', '\\begin{tabular}{lrr}\n\\toprule\n & Batch of 1 & Batch of 10\\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

    # ------------------------------------------------------------ table: cross-satellite share, phase factor versus precoder adaptation
    ea = L('rev_etaal.pkl')
    if ea:
        rows = []
        for P in (10, 20, 30, 40):
            m = lambda z, k: float(np.mean(ea[(z, P)][k]))
            rows.append(r'%d & %.3f & %.3f & %.3f & %.3f & %s\\' % (P, m(0.0, 'lf'), m(1.2, 'lf'), m(1.2, 'lf_fix'), m(1.2, 'lf_al'), st['eta_phase_share_%d' % P]))
        wtex('etaal.tex', '\\begin{tabular}{rccccc}\n\\toprule\n & \\multicolumn{4}{c}{Cross-satellite share $\\eta$ of LEOFormer} & Fall of $\\eta$\\\\\n' +
             '$P_s$ [dBm] & $\\sigma_\\theta^2=0$ & $\\sigma_\\theta^2=1.2$~rad$^2$ & precoder for $\\sigma_\\theta^2=0$ & phases aligned & due to $e^{-\\sigma_\\theta^2}$ [\\%]\\\\\n\\midrule\n' +
             '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n')

    # ------------------------------------------------------------ data: coherence (from the heat grid)
    hd = np.genfromtxt(D + '/heat.dat', names=True)
    z2s = np.unique(hd['z2']); Pz = np.unique(hd['P'])
    rows = []
    for z in z2s:
        row = [z]
        for col in ('eta', 'etaWM', 'cohloss', 'cohlossWM'):
            for P in Pz:
                row.append(float(hd[col][(hd['z2'] == z) & (hd['P'] == P)][0]))
        rows.append(row)
    cols = ['z2'] + ['%s%d' % (c, P) for c in ('eta', 'etaWM', 'loss', 'lossWM') for P in Pz]
    wtab(RD + '/coh.dat', cols, rows)
    clr = {10: 'cRZF', 20: 'cWM', 30: 'cGNN', 40: 'cLF'}
    mk = {10: 'o', 20: 'square*', 30: 'triangle*', 40: '*'}
    pe, pl = [], []
    for P in Pz:
        P = int(P)
        pe.append(r'\addplot[%s, mark=%s] table[x=z2, y=eta%d] {data/coh.dat}; \addlegendentry{LEOFormer, %d~dBm}' % (clr[P], mk[P], P, P))
        pl.append(r'\addplot[%s, mark=%s] table[x=z2, y=loss%d] {data/coh.dat};' % (clr[P], mk[P], P))
    for P in Pz:
        P = int(P)
        pe.append(r'\addplot[%s, densely dashed, mark=%s, mark options={solid, fill=white}] table[x=z2, y=etaWM%d] {data/coh.dat}; \addlegendentry{S-WMMSE, %d~dBm}' % (clr[P], mk[P], P, P))
        pl.append(r'\addplot[%s, densely dashed, mark=%s, mark options={solid, fill=white}] table[x=z2, y=lossWM%d] {data/coh.dat};' % (clr[P], mk[P], P))
    open(FD + '/r_coh.tex', 'w').write(R_COH % {'ploteta': '\n'.join(pe), 'plotloss': '\n'.join(pl)})

    # ------------------------------------------------------------ figures with fixed templates
    wd = np.genfromtxt(RD + '/warm.dat', names=True)
    allv = np.concatenate([wd[c][np.isfinite(wd[c])] for c in ('warm64', 'warm256')])
    cfin = wd['cold64'][np.isfinite(wd['cold64'])]
    open(FD + '/r_warm.tex', 'w').write(R_WARM % {'zlo': np.floor(min(-1.0, cfin[-4] - 0.5)), 'zhi': np.ceil(allv.max() + 0.5)})
    cd = np.genfromtxt(RD + '/conv.dat', names=True)
    fin = np.array([cd[c][-1] for c in ('P25', 'P30', 'P40')])
    open(FD + '/r_conv.tex', 'w').write(R_CONV % {'zlo': np.floor(fin.min() - 3), 'zhi': np.ceil(fin.max() + 1)})
    pv = np.concatenate([np.genfromtxt(RD + '/price_%d.dat' % P, names=True)[c] for P in (25, 40) for c in ('th', 'le', 'an')])
    open(FD + '/r_price.tex', 'w').write(R_PRICE % {'lo': np.floor(np.percentile(pv, 0.5) * 2) / 2, 'hi': np.ceil(np.percentile(pv, 99.5) * 2) / 2})
    # training objective of the N_u models relative to N_u = 16 (same seed, hence the same training batches)
    tdat = np.genfromtxt(RD + '/nu_train.dat', names=True)
    dev = [[tdat['it'][i]] + [100 * (tdat['nu%d' % n][i] / tdat['nu16'][i] - 1) for n in (4, 8, 32)] for i in range(len(tdat))]
    wtab(RD + '/nu_train_dev.dat', ['it', 'dev4', 'dev8', 'dev32'], dev)
    st_dev = np.max(np.abs(np.array(dev)[:, 1:]))
    nt = np.genfromtxt(RD + '/nu_test.dat', names=True)
    def yr(cols):
        v = np.concatenate([nt[c][np.isfinite(nt[c])] for c in cols])
        lo, hi = v.min(), v.max(); pad = 0.25 * (hi - lo)
        return np.floor((lo - pad) * 10) / 10, np.ceil((hi + pad) * 10) / 10
    y25 = yr(('tr25lo', 'tr25hi', 'te25lo', 'te25hi')); y40 = yr(('tr40lo', 'tr40hi', 'te40lo', 'te40hi'))
    open(FD + '/r_nu.tex', 'w').write(R_NU % {'ylo25': y25[0], 'yhi25': y25[1], 'ylo40': y40[0], 'yhi40': y40[1]})
    print('max deviation of the training objective from N_u = 16: %.3f %%' % st_dev)
    open(FD + '/r_heat3d.tex', 'w').write(R_HEAT3D)
    print('response tables:', sorted(os.listdir(TD)), 'figures:', sorted(os.listdir(FD)))


if __name__ == '__main__':
    cmds = {'pool': cmd_pool, 'train': cmd_train, 'bench': cmd_bench, 'eval': cmd_eval, 'figs': cmd_figs, 'rev': cmd_rev, 'rev2': cmd_rev2, 'figsrev': cmd_figsrev, 'figsresp': cmd_figsresp}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(1)
    cmds[sys.argv[1]](sys.argv[2:])
