"""Streaming ImageNet fit, frozen scoring and paired cluster bootstrap."""

import argparse
import gc
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import spearmanr

from g3common import REG, ckpt, head, sha, sync, partitions, tensor, moment, save, read
from g3data import setup as g3_setup, measure as g3_measure
from g3stats import boot as g3_boot, PANEL as G3_PANEL
from g3common import ARCHES, CACHE, PROD, TEST, blocks, sqmin, actscale, normalize, kernel

SEEDS = (40, 41, 42, 43, 44)


def eval_cache_dir(arch: str) -> Path:
    return CACHE / arch


def load_train_cpu(arch: str):
    p = CACHE / arch / "train"
    z = np.load(p / "z.npy", mmap_mode="r")
    logits = np.load(p / "logits.npy", mmap_mode="r")
    y = np.load(p / "y.npy")
    energy = np.load(p / "energy.npy")
    pred = np.load(p / "pred.npy")
    info = json.loads((p / "info.json").read_text())
    return z, logits, y, energy, pred, info


def load_eval_gpu(arch: str):
    p = eval_cache_dir(arch)
    zs, ls = [], []
    sizes = {}
    for s in TEST:
        a_z = np.load(p / s / "z.npy", mmap_mode="r")
        a_l = np.load(p / s / "logits.npy", mmap_mode="r")
        sizes[s] = len(a_z)
        zs.append(torch.tensor(a_z, device="cuda", dtype=torch.float32))
        ls.append(torch.tensor(a_l, device="cuda", dtype=torch.float32))
    y_val = torch.tensor(np.load(p / "val" / "y.npy"), device="cuda", dtype=torch.long)
    return torch.cat(zs, dim=0), torch.cat(ls, dim=0), y_val, sizes


# ---------------- STREAMING MIXED PRECISION ROUTINES (1.28M SAMPLES!) ----------------


@torch.no_grad()
def chunk_norm_fp64(z_np, idx_np, chunk=32768):
    """Generator yielding (idx_chunk, u_fp64_gpu) where u = L2-normalized FP64."""
    for i in range(0, len(idx_np), chunk):
        ix = idx_np[i : i + chunk]
        x = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda().double()
        yield ix, normalize(x)


@torch.no_grad()
def chunk_raw_fp64(z_np, idx_np, chunk=32768):
    for i in range(0, len(idx_np), chunk):
        ix = idx_np[i : i + chunk]
        x = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda().double()
        yield ix, x


@torch.no_grad()
def chunk_norm_fp32(z_np, idx_np, chunk=65536):
    for i in range(0, len(idx_np), chunk):
        ix = idx_np[i : i + chunk]
        x = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda()
        yield ix, F.normalize(x, dim=1)


@torch.no_grad()
def fitprec_stream_x(
    z_np, y_np, idx_fit, idx_hold, C, log, unit=True, rho=None, canonical=False, chunk=65536
):
    """Streaming FP32-load + FP64-accumulated class means + within-class cov + FP64 eigh."""
    D = z_np.shape[1]
    sums = torch.zeros((C, D), device="cuda", dtype=torch.float64)
    cnts = torch.zeros(C, device="cuda", dtype=torch.float64)
    for i in range(0, len(idx_fit), chunk):
        ix = idx_fit[i : i + chunk]
        x = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda()
        if unit:
            x = F.normalize(x, dim=1)
        yy = torch.from_numpy(y_np[ix]).cuda().long()
        sums.index_add_(0, yy, x.double())
        cnts.index_add_(0, yy, torch.ones(len(yy), device="cuda", dtype=torch.float64))
    c = sums / cnts[:, None]
    c_f = c.float()
    cov = torch.zeros((D, D), device="cuda", dtype=torch.float64)
    for i in range(0, len(idx_fit), chunk):
        ix = idx_fit[i : i + chunk]
        x = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda()
        if unit:
            x = F.normalize(x, dim=1)
        yy = torch.from_numpy(y_np[ix]).cuda().long()
        r = x.double() - c[yy]
        cov.addmm_(r.T, r)
    cov /= len(idx_fit)
    v, u = torch.linalg.eigh(cov)
    assert v.min() > -1e-6, float(v.min())
    v = v.clamp_min(0.0)

    if idx_hold is not None:
        h = torch.zeros(D, device="cuda", dtype=torch.float64)
        u_f = u.float()
        for i in range(0, len(idx_hold), chunk):
            ix = idx_hold[i : i + chunk]
            x = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda()
            if unit:
                x = F.normalize(x, dim=1)
            yy = torch.from_numpy(y_np[ix]).cuda().long()
            h += ((x - c_f[yy]) @ u_f).square().double().sum(0)
        h /= len(idx_hold)
        losses = {}
        for r_val in (0.05, 0.1, 0.2):
            w = v + v.mean() * r_val
            losses[r_val] = float(
                0.5 * ((h / w).sum() + w.log().sum() + len(v) * math.log(2 * math.pi))
            )
        rho = min(losses, key=losses.get)
        log["nll"] = losses

    tau = rho * v.mean()
    keep = (v + tau > len(v) * torch.finfo(v.dtype).eps * v.max()) if canonical else (v + tau > 0)
    a = u[:, keep] * (v[keep] + tau).rsqrt()
    log.update(
        tau=float(tau),
        rho=float(rho),
        deff=float((v[keep] / (v[keep] + tau)).sum()),
        rank=int(keep.sum()),
    )
    return c @ a, a


@torch.no_grad()
def search_capture_stream(z_np, idx_hold, B, trace, chunk=65536):
    """Exact capture-matched bandwidth search (eta_0 = 0.98) using FP32 Tensor Cores + FP64 eigh."""
    M = len(B)
    w = (B.square().sum(1, keepdim=True) + B.square().sum(1) - 2.0 * (B @ B.T)).clamp_min_(0.0)
    w.fill_diagonal_(0.0)
    B_f = B.float()
    b_sq = B_f.square().sum(1)
    d_hold = torch.empty((len(idx_hold), M), device="cuda", dtype=torch.float32)
    off = 0
    for _, u in chunk_norm_fp32(z_np, idx_hold, chunk):
        d_blk = (u.square().sum(1, keepdim=True) + b_sq - 2.0 * (u @ B_f.T)).clamp_min_(0.0)
        d_hold[off : off + len(u)] = d_blk
        off += len(u)

    def cap(g):
        eig, U = torch.linalg.eigh((-g * w).exp())
        use_f64 = float(eig.min().item()) < 5e-4
        T_m = U * eig.clamp_min(1e-6).rsqrt()
        T_f = T_m if use_f64 else T_m.float()
        s_sum = 0.0
        bs = 16384 if use_f64 else 65536
        for i in range(0, len(d_hold), bs):
            blk = d_hold[i : i + bs].double() if use_f64 else d_hold[i : i + bs]
            v = (-g * blk).exp() @ T_f
            s_sum += float(v.square().sum(1).clamp_max(1.0).double().sum().item())
        c = s_sum / len(d_hold)
        assert math.isfinite(c)
        trace.append([g, c])
        return c

    lo, hi = 0.0, 1.0
    for _ in range(21):
        if cap(hi) <= 0.98:
            break
        hi *= 2.0
    else:
        raise ValueError("capture bracket")
    for _ in range(35):
        g = 0.5 * (lo + hi)
        c = cap(g)
        if abs(c - 0.98) < 1e-7:
            break
        if c > 0.98:
            lo = g
        else:
            hi = g
    assert abs(c - 0.98) < 2e-4, f"capture failed: M={M} g={g} c={c}"
    del d_hold
    return g


@torch.no_grad()
def fit_nystrom_stream(
    z_np, y_np, idx_fit, idx_hold, B, T, g, C, log, rho=None, need_global=False, chunk=65536
):
    """Streaming FP32 projection + FP64 covariance accumulation + FP64 eigh."""
    M = len(B)
    use_f64 = float(T.abs().max().item()) > 40.0
    B_f = B if use_f64 else B.float()
    b_sq = B_f.square().sum(1)
    T_f = T if use_f64 else T.float()
    if use_f64:
        chunk = 16384

    def proj_f32(u_f):
        if use_f64:
            u_f = u_f.double()
        d2 = (u_f.square().sum(1, keepdim=True) + b_sq - 2.0 * (u_f @ B_f.T)).clamp_min_(0.0)
        return ((-g * d2).exp() @ T_f).float()

    sums = torch.zeros((C, M), device="cuda", dtype=torch.float64)
    cnts = torch.zeros(C, device="cuda", dtype=torch.float64)
    for ix, u in chunk_norm_fp32(z_np, idx_fit, chunk):
        f = proj_f32(u)
        yy = torch.from_numpy(y_np[ix]).cuda().long()
        sums.index_add_(0, yy, f.double())
        cnts.index_add_(0, yy, torch.ones(len(yy), device="cuda", dtype=torch.float64))
    c = sums / cnts[:, None]
    c_f = c.float()

    cov = torch.zeros((M, M), device="cuda", dtype=torch.float64)
    for ix, u in chunk_norm_fp32(z_np, idx_fit, chunk):
        f = proj_f32(u)
        yy = torch.from_numpy(y_np[ix]).cuda().long()
        r = f - c_f[yy]
        cov.add_(torch.mm(r.T, r).double())
    cov /= len(idx_fit)
    v, U = torch.linalg.eigh(cov)
    assert v.min() > -1e-6, float(v.min())
    v = v.clamp_min(0.0)

    cal_vals = None
    if idx_hold is not None:
        h = torch.zeros(M, device="cuda", dtype=torch.float64)
        U_f = U.float()
        e_list = []
        for ix, u in chunk_norm_fp32(z_np, idx_hold, chunk):
            q = proj_f32(u)
            yy = torch.from_numpy(y_np[ix]).cuda().long()
            h += ((q - c_f[yy]) @ U_f).square().double().sum(0)
            e_list.append((1.0 - q.square().sum(1)).clamp_min(0.0).double())
        h /= len(idx_hold)
        e_all = torch.cat(e_list)
        mu, var = e_all.mean(), e_all.var(correction=0)
        assert (
            float(mu) > 0.0 and float(var) > 0.0
        ), f"Degenerate residual moments: mu={mu}, var={var}"
        sig = float(var / (2.0 * mu))
        log.update(
            mu=float(mu), var=float(var), sigma2=sig, rhat=float(mu / sig), capture=1.0 - float(mu)
        )
        losses = {}
        for r_val in (0.05, 0.1, 0.2):
            w = v + v.mean() * r_val
            losses[r_val] = float(
                0.5 * ((h / w).sum() + w.log().sum() + len(v) * math.log(2 * math.pi))
            )
        rho = min(losses, key=losses.get)
        log["nll"] = losses

    tau = rho * v.mean()
    keep = v + tau > 0
    a = U[:, keep] * (v[keep] + tau).rsqrt()
    prec = (c @ a, a)
    log.update(
        tau=float(tau),
        rho=float(rho),
        deff=float((v[keep] / (v[keep] + tau)).sum()),
        rank=int(keep.sum()),
    )

    if idx_hold is not None:
        m_f, a_f = prec[0].float(), prec[1].float()
        m_sq = m_f.square().sum(1)
        sc_list = []
        for ix, u in chunk_norm_fp32(z_np, idx_hold, chunk):
            q = proj_f32(u)
            e = (1.0 - q.square().sum(1)).clamp_min(0.0)
            qa = q @ a_f
            p_d = (
                (qa.square().sum(1, keepdim=True) + m_sq - 2.0 * (qa @ m_f.T))
                .clamp_min_(0.0)
                .amin(1)
            )
            sc_list.append(-(p_d + e / sig).sqrt())
        cal_vals = torch.cat(sc_list)

    glob_obj = None
    if need_global:
        g_mu = (c * cnts[:, None]).sum(0) / cnts.sum()
        diff_c = c - g_mu
        b_cov = (diff_c.T * cnts) @ diff_c / cnts.sum()
        g_v, g_U = torch.linalg.eigh(cov + b_cov)
        g_v = g_v.clamp_min(0.0)
        frac = g_v.flip(0).cumsum(0) / g_v.sum()
        q_dim = int(torch.searchsorted(frac, 0.99).item()) + 1
        glob_obj = (g_mu, g_U[:, -q_dim:])
        log["q"] = q_dim

    return prec, c, glob_obj, cal_vals


@torch.no_grad()
def select_landmarks(sets, rule, m, seed, pred, y_np, energy, z_np):
    rng = np.random.default_rng(seed)
    C = len(sets)
    if rule == "Uniform":
        return rng.choice(np.concatenate(sets), m, replace=False)
    if rule == "Medoid":
        # Subsample 100K uniformly for Medoid k-means if N > 100K to keep exact O(1) runtime
        all_ids = np.concatenate(sets)
        if len(all_ids) > 100000:
            sub_ids = rng.choice(all_ids, 100000, replace=False)
        else:
            sub_ids = all_ids
        z = normalize(torch.from_numpy(np.asarray(z_np[sub_ids], dtype=np.float32)).cuda().double())
        cen = z[tensor(rng.choice(len(z), m, replace=False))]
        for _ in range(10):
            ix = blocks(lambda h: (h @ cen.T).argmax(1), z)
            avg = torch.zeros_like(cen).index_add_(0, ix, z)
            cen = torch.where((avg.norm(dim=1) > 0)[:, None], normalize(avg), cen)
        pick = blocks(lambda h: (h @ z.T).argmax(1), cen, 256).tolist()
        return sub_ids[list(dict.fromkeys(pick + list(range(m))))[:m]]
    k, r = divmod(m, C)
    selected = set(rng.choice(C, r, replace=False).tolist())
    rows = []
    for i, v in enumerate(sets):
        n = k + int(i in selected)
        if rule != "SR":
            v = v[pred[v] == i]
        if rule == "CSB":
            v = v[energy[v].argsort(kind="stable")]
        if len(v) < n:
            raise ValueError(f"{rule} class {i} only {len(v)} eligible for {n}")
        rows.extend(v[:n])
    return np.array(rows)


def mapping_nystrom(B, g, rec):
    K = kernel(B, B, g)
    K.fill_diagonal_(1.0)
    v, V = torch.linalg.eigh(K)
    rec.update(floor=int((v < 1e-6).sum()), min_eigen=float(v.min()))
    return V * v.clamp_min(1e-6).rsqrt()


# ---------------- STREAMING BASELINES (1.28M SAMPLES!) ----------------


@torch.no_grad()
def fit_eval_baselines_1m28(
    arch, seed, z_np, y_np, energy_np, W, b, z_eval, l_eval, y_val, cut100, curve100, out, info_base
):
    """Fit and score comparators for the ImageNet experiments."""
    N, D = z_np.shape
    C = len(b)
    vit = arch in ("timm", "swag")

    # 1. KPCA-RFF (every seed 40-44!) & KPCA-Nys / KPCA-P90 (seed 40)
    def run_kpca_anchor(method, react=False):
        t0 = sync()
        if method == "RFF":
            g, m, r = (0.1, 2048, 0.9) if vit else (3.0, 4096, 0.5)
            rng = np.random.RandomState(seed)
            w_rff = tensor(np.sqrt(2 * g) * rng.normal(size=(m, D)))
            u_rff = tensor(2 * np.pi * rng.rand(m))

            def fmap(h):
                return (2.0 / m) ** 0.5 * torch.cos(h @ w_rff.T + u_rff)

        else:
            g, m, r = (0.2, 2048, 0.96) if vit else (0.15, 2048, 0.995)
            if react and not vit:
                g, m, r = (0.2, 2560, 0.996) if arch == "mobile" else (0.6, 2048, 0.99)
            if react:
                # ReAct energies on 1.28M in chunks
                en_r = np.empty(N, dtype=np.float32)
                for i in range(0, N, 32768):
                    h = (
                        torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32))
                        .cuda()
                        .clamp_max(cut100)
                    )
                    en_r[i : i + 32768] = F.linear(h, W, b).logsumexp(1).cpu().numpy()
                top_idx = np.argsort(en_r)[:m]
            else:
                top_idx = np.argsort(energy_np)[:m]
            b_anc = torch.from_numpy(np.asarray(z_np[top_idx], dtype=np.float32)).cuda().double()
            if react:
                b_anc = b_anc.clamp_max(cut100)
            b_anc = b_anc / (b_anc.norm(dim=1, keepdim=True) + 1e-10)
            v_k, U_k = torch.linalg.eigh(kernel(b_anc, b_anc, g))
            t_k = U_k * v_k.abs().clamp_min(1e-12).rsqrt()

            def fmap(h):
                return kernel(h, b_anc, g) @ t_k

        # Streaming mean & cov of mapped features over ALL 1.28M train!
        f_dim = m
        f_sum = torch.zeros(f_dim, device="cuda", dtype=torch.float64)
        for i in range(0, N, 32768):
            h = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda().double()
            if react:
                h = h.clamp_max(cut100)
            h = h / (h.norm(dim=1, keepdim=True) + 1e-10)
            f_sum += fmap(h).sum(0)
        f_mu = f_sum / N
        f_cov = torch.zeros((f_dim, f_dim), device="cuda", dtype=torch.float64)
        for i in range(0, N, 32768):
            h = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda().double()
            if react:
                h = h.clamp_max(cut100)
            h = h / (h.norm(dim=1, keepdim=True) + 1e-10)
            fc = fmap(h) - f_mu
            f_cov.addmm_(fc.T, fc)
        f_cov /= N
        ev, eU = torch.linalg.eigh(f_cov)
        ev = ev.clamp_min(0.0)
        q_dim = int(torch.searchsorted(ev.flip(0).cumsum(0) / ev.sum(), r).item()) + 1
        V_top = eU[:, -q_dim:]

        def score_chunk(h):
            if react:
                h = h.clamp_max(cut100)
            h = h.double()
            f = fmap(h / (h.norm(dim=1, keepdim=True) + 1e-10)) - f_mu
            return (f - (f @ V_top) @ V_top.T).norm(dim=1)

        d = blocks(score_chunk, z_eval)
        key = "KPCA-" + ("P90" if react else method)
        out[key] = (out["ReAct"] / d.clamp_min(1e-12)) if react else (-d)
        info_base[key] = dict(gamma=g, M=m, target=r, q=q_dim, seconds=sync() - t0)

    run_kpca_anchor("RFF", False)
    if seed != 40:
        return
    run_kpca_anchor("Nys", False)
    run_kpca_anchor("Nys", True)

    # 2. Streaming class means, global mean, ViM, GradPCA, NCI, fDBD, NeCo, SCALE, ActSub, KNN
    t_b = sync()
    sums = torch.zeros((C, D), device="cuda", dtype=torch.float64)
    cnts = torch.zeros(C, device="cuda", dtype=torch.float64)
    for i in range(0, N, 32768):
        x = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda().double()
        yy = torch.from_numpy(y_np[i : i + 32768]).cuda().long()
        sums.index_add_(0, yy, x)
        cnts.index_add_(0, yy, torch.ones(len(yy), device="cuda", dtype=torch.float64))
    c_means = sums / cnts[:, None]
    mu_global = sums.sum(0) / N

    # GradPCA (ICLR 2026)
    mu_c = c_means.mean(0)
    hc = c_means - mu_c
    s_g, u_g = torch.linalg.eigh(hc @ hc.T)
    s_g = s_g.flip(0)
    q_g = int(torch.searchsorted(s_g.cumsum(0), s_g.sum() * 0.99).item()) + 1
    V_g = hc.T @ u_g.flip(1)[:, :q_g] / s_g[:q_g].sqrt()
    h_ev = z_eval.double() - mu_c / C
    out["GradPCA"] = ((h_ev @ V_g) ** 2).sum(1) / (h_ev.square().sum(1) + (1.0 - 1.0 / C) ** 2)

    # ViM (CVPR 2022) — streaming centered cov around origin = -pinv(W)b
    origin = -torch.linalg.pinv(W.double()) @ b.double()
    vim_cov = torch.zeros((D, D), device="cuda", dtype=torch.float64)
    max_l_sum = 0.0
    for i in range(0, N, 32768):
        x = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda().double()
        hx = x - origin
        vim_cov.addmm_(hx.T, hx)
        max_l_sum += float(F.linear(x.float(), W, b).amax(1).sum().item())
    _, U_v = torch.linalg.eigh(vim_cov)
    low_v = U_v[:, : D - D // 2].float()
    origin_f = origin.float()
    res_norm_sum = 0.0
    for i in range(0, N, 32768):
        x = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda()
        res_norm_sum += float(((x - origin_f) @ low_v).norm(dim=1).sum().item())
    alpha_v = (max_l_sum / N) / (res_norm_sum / N)
    out["ViM"] = out["Energy"] - alpha_v * ((z_eval - origin_f) @ low_v).norm(dim=1)

    # NeCo (ICLR 2024): ||P_nc (z - mu)|| / ||z - mu|| * max_logit (Neural Collapse principal subspace, top C/2 or 90% PCA)
    nc_cov = torch.zeros((D, D), device="cuda", dtype=torch.float64)
    for i in range(0, N, 32768):
        x = (
            torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda().double()
            - mu_global
        )
        nc_cov.addmm_(x.T, x)
    ev_nc, U_nc = torch.linalg.eigh(nc_cov)
    k_nc = min(
        D - 1,
        max(
            1,
            int(
                torch.searchsorted(
                    ev_nc.clamp_min(0).flip(0).cumsum(0) / ev_nc.clamp_min(0).sum(), 0.90
                ).item()
            )
            + 1,
        ),
    )
    P_nc = U_nc[:, -k_nc:].float()
    z_ctr = z_eval - mu_global.float()
    neco_ratio = (z_ctr @ P_nc).norm(dim=1) / z_ctr.norm(dim=1).clamp_min(1e-8)
    out["NeCo"] = neco_ratio * l_eval.amax(1) if not vit else neco_ratio

    # fDBD (ICML 2024): mean_j |l_pred - l_j| / ||W_pred - W_j|| / ||z - mu_global||
    W_sq = W.square().sum(1)
    pair_W = (W_sq[:, None] + W_sq[None, :] - 2.0 * (W @ W.T)).clamp_min(1e-8).sqrt()  # (C, C)
    pair_W.fill_diagonal_(1.0)

    def fdbd_chunk(z_b, l_b):
        pred_b = l_b.argmax(1)
        l_max = l_b.gather(1, pred_b[:, None])
        denom = pair_W[pred_b]
        # sum over j != pred_b of (l_max - l_j) / ||w_pred - w_j||
        ratios = (l_max - l_b) / denom
        mean_dist = ratios.sum(1) / (C - 1)
        return mean_dist / (z_b - mu_global.float()).norm(dim=1).clamp_min(1e-8)

    fdbd_out = torch.empty(len(z_eval), device="cuda", dtype=torch.float32)
    for i in range(0, len(z_eval), 2048):
        fdbd_out[i : i + 2048] = fdbd_chunk(z_eval[i : i + 2048], l_eval[i : i + 2048])
    out["fDBD"] = fdbd_out

    # NCI (ICLR 2025)
    out["NCI"] = (W[l_eval.argmax(1)] * z_ctr).sum(1) / z_ctr.norm(dim=1).clamp_min(
        1e-8
    ) + 0.0001 * z_eval.abs().sum(1)

    # SCALE (ICLR 2024)
    def scaled(t, p):
        return F.linear(actscale(t, p).double(), W.double(), b.double()).logsumexp(1)

    out["SCALE"] = blocks(lambda t: scaled(t, 85), z_eval)

    # KNN (ICML 2022, 10% stratified ImageNet train bank = 128,116 samples, k=50, L2-normalized)
    rng_k = np.random.default_rng(40)
    knn_idx = np.concatenate(
        [
            rng_k.choice(
                np.flatnonzero(y_np == c),
                max(1, int(round(0.10 * np.sum(y_np == c)))),
                replace=False,
            )
            for c in range(C)
        ]
    )
    knn_bank = normalize(
        torch.from_numpy(np.asarray(z_np[knn_idx], dtype=np.float32)).cuda()
    ).half()
    out["KNN"] = blocks(
        lambda t: (normalize(t).half() @ knn_bank.T).float().topk(50, 1).values[:, -1], z_eval, 512
    )
    del knn_bank

    # ActSub (CVPR 2025)
    vt = torch.linalg.svd(W.double(), full_matrices=True).Vh
    # Streaming k balance over 1.28M
    e1 = torch.zeros(D + 1, device="cuda", dtype=torch.float64)
    e2 = torch.zeros(D + 1, device="cuda", dtype=torch.float64)
    for i in range(0, N, 32768):
        x = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda().double()
        ec = (x @ vt.T).square().cumsum(1)
        ec = torch.cat([torch.zeros_like(ec[:, :1]), ec], 1)
        e1 += ec.sqrt().sum(0)
        e2 += (ec[:, -1:] - ec).clamp_min(0.0).sqrt().sum(0)
    k_act = int((e1 - e2)[:-1].abs().argmin().item())
    P_act = (vt[:k_act].T @ vt[:k_act]).float()
    # Residual bank on 100K stratified (matches 100K scale without OOM; KMeans on ViT)
    sub_idx = np.concatenate(
        [
            rng_k.choice(np.flatnonzero(y_np == c), min(100, int(np.sum(y_np == c))), replace=False)
            for c in range(C)
        ]
    )
    x_sub = torch.from_numpy(np.asarray(z_np[sub_idx], dtype=np.float32)).cuda()
    r_bank = normalize(x_sub - x_sub @ P_act)
    if vit:
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=C, random_state=42, max_iter=20, n_init="auto")
        r_bank = normalize(tensor(km.fit(r_bank.cpu().numpy()).cluster_centers_).float())

    def act_chunk(h):
        dec = h @ P_act
        sim = (normalize(h - dec) @ r_bank.T).topk(1 if vit else 10, 1).values.mean(1)
        return scaled(dec, 97.5 if vit else 95) * (-torch.log1p(-sim.clamp_max(1.0 - 1e-6))) ** (
            1 if vit else 2
        )

    out["ActSub"] = blocks(act_chunk, z_eval, 512)
    del r_bank, x_sub
    info_base["fast_baselines"] = dict(
        grad_q=q_g, act_k=k_act, neco_k=k_nc, knn_bank=int(len(knn_idx)), seconds=sync() - t_b
    )

    # 3. BNP-Maha & RMDS (TMLR 2026) — exact streaming sufficient statistics on ALL 1.28M samples!
    try:
        import v2bnp as vb

        vb.require_backend()
        from bnp4ood.rmds import compute_rmd_params
    except ImportError as exc:
        info_base["bnp_skipped"] = str(exc)
        print("Skipping optional BNP and RMDS comparisons:", exc)
        return
    for kind in ("raw", "auto", "L2"):
        tk = sync()
        log_k = {}
        rmd = None
        try:
            trans = None
            if kind == "auto":
                # Streaming global cov + within-class cov in whitened space
                g_cov = torch.zeros((D, D), device="cuda", dtype=torch.float64)
                for i in range(0, N, 32768):
                    x = (
                        torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32))
                        .cuda()
                        .double()
                        - mu_global
                    )
                    g_cov.addmm_(x.T, x)
                g_cov /= N - 1
                ev_a, U_a = torch.linalg.eigh(g_cov)
                ok = ev_a > ev_a.max() * len(ev_a) * 1e-7
                T_a = U_a[:, ok].flip(1) / ev_a[ok].flip(0).sqrt()
                # Class means in whitened space
                c_w = (c_means - mu_global) @ T_a
                w_cov = torch.zeros((T_a.size(1), T_a.size(1)), device="cuda", dtype=torch.float64)
                for i in range(0, N, 32768):
                    x = (
                        torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32))
                        .cuda()
                        .double()
                        - mu_global
                    ) @ T_a
                    yy = torch.from_numpy(y_np[i : i + 32768]).cuda().long()
                    rw = x - c_w[yy]
                    w_cov.addmm_(rw.T, rw)
                w_cov /= N
                _, R_a = torch.linalg.eigh(w_cov)
                T_tot = (T_a @ R_a).float()
                trans = (mu_global.float(), T_tot)

            Dk = trans[1].size(1) if trans else D
            sx = torch.zeros((C, Dk), device="cuda", dtype=torch.float64)
            ss = torch.zeros((C, Dk), device="cuda", dtype=torch.float64)
            xtx = torch.zeros((Dk, Dk), device="cuda", dtype=torch.float64)
            for i in range(0, N, 32768):
                x = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda()
                if trans:
                    x = (x - trans[0]) @ trans[1]
                if kind == "L2":
                    x = normalize(x)
                xd = x.double()
                yy = torch.from_numpy(y_np[i : i + 32768]).cuda().long()
                sx.index_add_(0, yy, xd)
                ss.index_add_(0, yy, xd.square())
                xtx.addmm_(xd.T, xd)

            n_f = cnts.float()
            sx_f, ss_f = sx.float(), ss.float()
            mu_k = sx_f.sum(0) / n_f.sum()
            c_k = sx_f / n_f[:, None]
            var_k = (
                ss_f.sum(0) + torch.einsum("k,ki->i", n_f, c_k**2) - 2.0 * (c_k * sx_f).sum(0)
            ) / n_f.sum()
            grid = torch.logspace(-1, 0.75, 100, device="cuda")
            _, k_p, nu_p, al_p = vb.cd.em(
                n_f,
                sx_f,
                ss_f,
                n_f.max() * torch.ones_like(mu_k),
                var_k,
                torch.full_like(mu_k, 0.04),
                mu_k,
                sx_f.new_tensor(3.0),
                num_iter=100,
                gammaks=grid,
                pbar=False,
            )
            k_p, nu_p, al_p = [a[-1].cuda() for a in (k_p, nu_p, al_p)]
            ctr, _, w_g = vb.cd.gammak_centers_weights(al_p, grid)
            prior = (nu_p, ctr[:, None] * var_k, k_p, mu_k, w_g.exp(), w_g)
            post = vb.cd.compute_posterior_params(
                n_f, sx_f, ss_f, nu_p, var_k, k_p, mu_k, al_p, grid
            )
            rmd = compute_rmd_params(cnts, sx, xtx[None])

            # Evaluate BNP & RMDS on z_eval
            ze = (z_eval - trans[0]) @ trans[1] if trans else z_eval
            if kind == "L2":
                ze = normalize(ze)
            pa, pb = vb.prep(prior), vb.prep(post, n_f)
            val_bnp = blocks(lambda h: vb.predict(h, pb) - vb.predict(h, pa), ze, 512)
            # 256-probe author parity verification
            rows_c = [np.flatnonzero(y_val.cpu().numpy() == i) for i in range(C)]
            ids_256 = [
                int(x[j]) for j in range(max(map(len, rows_c))) for x in rows_c if len(x) > j
            ][:256]
            ref_256 = torch.cat(
                [vb.cd.compute_scores(prior, post, h, Ns=n_f) for h in ze[ids_256].split(4)]
            )
            fast_256 = val_bnp[ids_256]
            thresh = val_bnp[: len(y_val)].sort().values[round(0.05 * len(y_val))]
            log_k.update(
                max_abs=float((ref_256 - fast_256).abs().max()),
                crossings=int(((ref_256 > thresh) != (fast_256 > thresh)).sum()),
                seconds=sync() - tk,
            )
            assert torch.allclose(ref_256, fast_256, atol=0.05, rtol=1e-4)
            out["BNP-" + kind] = val_bnp
        except Exception as e:
            log_k["bnp_failure"] = repr(e)
        try:
            if rmd is None:
                raise ValueError("RMDS parameters unavailable")
            mu_r, L_r, c_r, J_r = rmd

            def rmd_score(h):
                hd = h.double()
                v_r = hd @ J_r
                d_r = (
                    (v_r * hd).sum(1, keepdim=True) + ((c_r @ J_r) * c_r).sum(1) - 2.0 * v_r @ c_r.T
                ).amin(1)
                return (
                    torch.linalg.solve_triangular(L_r, (hd - mu_r).T, upper=False).square().sum(0)
                    - d_r
                )

            out["RMDS-" + kind] = blocks(rmd_score, ze)
        except Exception as e:
            log_k["rmds_failure"] = repr(e)
        info_base["bnp_" + kind] = log_k


@torch.no_grad()
def run_arch(arch: str):
    PROD.mkdir(parents=True, exist_ok=True)
    t_all = sync()
    print(f"\n================ 1.28M PRODUCTION: {arch.upper()} ================", flush=True)
    z_np, logits_np, y_np, energy_np, pred_np, train_info = load_train_cpu(arch)
    N, D = z_np.shape
    assert N == 1281167, f"Expected 1,281,167, got {N}"
    W, b = head(arch)
    C = len(b)
    z_eval, l_eval, y_val, eval_sizes = load_eval_gpu(arch)
    u_eval = normalize(z_eval.double())

    splits, masks, clusters, near_sets, far_sets = g3_setup(arch)
    assert list(splits.items()) == list(eval_sizes.items())

    # Precompute 100% train ReAct cut & RAS curve via streaming
    rng_p = np.random.default_rng(40)
    # Estimate the 90th percentile from 50,000 training rows.
    pct_idx = rng_p.choice(N, 50000, replace=False)
    cut100 = float(np.percentile(np.asarray(z_np[pct_idx], dtype=np.float32), 90))
    # Exact RAS curve across ALL 1.28M samples!
    curve_sum = torch.zeros(D, device="cuda", dtype=torch.float64)
    for i in range(0, N, 32768):
        h = torch.from_numpy(np.asarray(z_np[i : i + 32768], dtype=np.float32)).cuda()
        curve_sum += h.sort(1).values.double().sum(0)
    curve100 = (curve_sum / N).float()

    # Eval deterministic headvals once
    def eval_headvals(z_in, l_in, cut_v, curve_v):
        return {
            "Energy": l_in.logsumexp(1),
            "ReAct": blocks(lambda h: F.linear(h.clamp_max(cut_v), W, b).logsumexp(1), z_in, 512),
            "RAS": blocks(
                lambda h: F.linear(
                    torch.empty_like(h).scatter_(1, h.sort(1).indices, curve_v.expand_as(h)), W, b
                ).logsumexp(1),
                z_in,
                512,
            ),
        }

    hd_eval = eval_headvals(z_eval, l_eval, cut100, curve100)

    # Canonical deterministic Mahalanobis baselines on 100% 1.28M (seed-independent)
    all_idx = np.arange(N, dtype=np.int64)
    det_meta = {}
    det_scores = dict(hd_eval)
    for k, r_val, is_unit in (("Raw", 0.0, False), ("Maha++", 0.0, True), ("Ridge++", 1e-4, True)):
        det_meta[k] = {}
        prec_k = fitprec_stream_x(
            z_np, y_np, all_idx, None, C, det_meta[k], unit=is_unit, rho=r_val, canonical=True
        )
        det_scores[k] = -blocks(
            lambda v: sqmin(v, *prec_k).values.clamp_min(0.0),
            u_eval if is_unit else z_eval.double(),
        ).sqrt()

    seeds_stats = {}
    meta_all = dict(train_info=train_info, eval_sizes=eval_sizes, det_meta=det_meta, seeds={})
    scores_40 = None

    for seed in SEEDS:
        ts = sync()
        full_sets, fit_sets, hold_sets = partitions(y_np, C, seed)
        fi = np.concatenate(fit_sets)
        hi = np.concatenate(hold_sets)
        s_rec = dict(maps={}, cal={}, base={})
        out = dict(det_scores) if seed == 40 else {}

        # CV headvals calibration moments on 20% holdout (~256K)
        cut80 = float(
            np.percentile(
                np.asarray(z_np[rng_p.choice(fi, 50000, replace=False)], dtype=np.float32), 90
            )
        )
        c80_sum = torch.zeros(D, device="cuda", dtype=torch.float64)
        for i in range(0, len(fi), 32768):
            h = torch.from_numpy(np.asarray(z_np[fi[i : i + 32768]], dtype=np.float32)).cuda()
            c80_sum += h.sort(1).values.double().sum(0)
        curve80 = (c80_sum / len(fi)).float()

        hd_hold = {k: [] for k in ("Energy", "ReAct", "RAS")}
        for i in range(0, len(hi), 32768):
            ix = hi[i : i + 32768]
            zh = torch.from_numpy(np.asarray(z_np[ix], dtype=np.float32)).cuda()
            lh = torch.from_numpy(np.asarray(logits_np[ix], dtype=np.float32)).cuda()
            hv = eval_headvals(zh, lh, cut80, curve80)
            for k in hd_hold:
                hd_hold[k].append(hv[k])
        for k in hd_hold:
            s_rec["cal"][k] = moment(torch.cat(hd_hold[k]))

        # Linear-CV (fit on 80%, CV rho on 20%, refit on 100%)
        s_rec["linCV"] = {}
        lin_cv = fitprec_stream_x(z_np, y_np, fi, hi, C, s_rec["linCV"], unit=True)
        lin_h_vals = []
        for _, uh in chunk_norm_fp64(z_np, hi, 32768):
            lin_h_vals.append(-sqmin(uh, *lin_cv).values.clamp_min(0.0).sqrt())
        s_rec["cal"]["Linear"] = moment(torch.cat(lin_h_vals))
        s_rec["Linear"] = {}
        lin_full = fitprec_stream_x(
            z_np, y_np, all_idx, None, C, s_rec["Linear"], unit=True, rho=s_rec["linCV"]["rho"]
        )
        out["Linear"] = -blocks(lambda v: sqmin(v, *lin_full).values.clamp_min(0.0), u_eval).sqrt()

        # Grid of maps: primary SW every seed; seed 40 also runs landmark + budget ablations!
        grid = [("CSB", 2 * C, False)]
        if seed == 40:
            grid.extend((k, 2 * C, False) for k in ("SCR", "SR", "Uniform", "Medoid"))
            grid.extend(
                [
                    ("CSB", 500, False),
                    ("SR", 500, False),
                    ("CSB", 1000, False),
                    ("CSB", 4000, False),
                ]
            )

        primary_g = None
        for rule, m, fixed in grid:
            name = (
                "SW"
                if (rule == "CSB" and m == 2 * C)
                else (f"{rule}{m}" + ("-fixed" if fixed else ""))
            )
            tm = sync()
            cv_log, ref_log, tr = {}, {}, []
            small_ids = select_landmarks(fit_sets, rule, m, seed, pred_np, y_np, energy_np, z_np)
            big_ids = select_landmarks(full_sets, rule, m, seed, pred_np, y_np, energy_np, z_np)
            assert not np.intersect1d(small_ids, hi).size
            B_cv = normalize(
                torch.from_numpy(np.asarray(z_np[small_ids], dtype=np.float32)).cuda().double()
            )
            g = primary_g if fixed else search_capture_stream(z_np, hi, B_cv, tr)
            if name == "SW":
                primary_g = g
            T_cv = mapping_nystrom(B_cv, g, cv_log)
            _, _, _, cal_vals = fit_nystrom_stream(z_np, y_np, fi, hi, B_cv, T_cv, g, C, cv_log)
            if name == "SW":
                s_rec["cal"]["SW"] = moment(cal_vals)
            del B_cv, T_cv

            # Full 1.28M refit
            B_full = normalize(
                torch.from_numpy(np.asarray(z_np[big_ids], dtype=np.float32)).cuda().double()
            )
            T_full = mapping_nystrom(B_full, g, ref_log)
            prec_f, centers_f, glob_f, _ = fit_nystrom_stream(
                z_np,
                y_np,
                all_idx,
                None,
                B_full,
                T_full,
                g,
                C,
                ref_log,
                rho=cv_log["rho"],
                need_global=(name == "SW"),
            )
            fit_sec = sync() - tm

            # Read-only evaluation & latency benchmark
            te = sync()
            q_ev = blocks(lambda h: kernel(h, B_full, g) @ T_full, u_eval)
            e_ev = (1.0 - q_ev.square().sum(1)).clamp_min(0.0)
            w_ev = e_ev / cv_log["sigma2"]
            p_ev = blocks(lambda v: sqmin(v, *prec_f).values.clamp_min(0.0), q_ev)
            out[name] = -(p_ev + w_ev).sqrt()
            inf_sec = sync() - te
            out[name + ".span"] = -p_ev.sqrt()
            if name == "SW":
                out["SW.old"] = -(p_ev + e_ev / ref_log["tau"]).sqrt()
                out["SW.perp"] = -w_ev.sqrt()
                out["Centroid"] = -blocks(
                    lambda v: sqmin(v, centers_f).values.clamp_min(0.0), q_ev
                ).sqrt()
                g_mu, g_V = glob_f
                out["Global"] = -blocks(
                    lambda h: ((h - g_mu) - ((h - g_mu) @ g_V) @ g_V.T).norm(dim=1), q_ev
                )

                def std_sc(k_name, arr):
                    mn, sd = s_rec["cal"][k_name]
                    return (arr.double() - mn) / sd

                for k_base in ("SW", "Linear"):
                    for hk in ("Energy", "ReAct", "RAS"):
                        out[f"{k_base}+{hk}"] = std_sc(k_base, out[k_base]) + std_sc(
                            hk, hd_eval[hk]
                        )

                # Batch-1 & Batch-512 exact inference latency profiling on seed 40
                if seed == 40:
                    x1 = u_eval[:1]
                    x512 = u_eval[:512]
                    for _ in range(10):
                        q1 = kernel(x1, B_full, g) @ T_full
                        _ = -(
                            sqmin(q1, *prec_f).values.clamp_min(0.0)
                            + (1.0 - q1.square().sum(1)).clamp_min(0.0) / cv_log["sigma2"]
                        ).sqrt()
                    t1 = sync()
                    for _ in range(200):
                        q1 = kernel(x1, B_full, g) @ T_full
                        _ = -(
                            sqmin(q1, *prec_f).values.clamp_min(0.0)
                            + (1.0 - q1.square().sum(1)).clamp_min(0.0) / cv_log["sigma2"]
                        ).sqrt()
                    b1_ms = (sync() - t1) * 1000.0 / 200.0
                    t5 = sync()
                    for _ in range(50):
                        q5 = kernel(x512, B_full, g) @ T_full
                        _ = -(
                            sqmin(q5, *prec_f).values.clamp_min(0.0)
                            + (1.0 - q5.square().sum(1)).clamp_min(0.0) / cv_log["sigma2"]
                        ).sqrt()
                    b512_ms = (sync() - t5) * 1000.0 / (50.0 * 512.0)
                    ref_log["latency_b1_ms"] = b1_ms
                    ref_log["latency_b512_ms_per_img"] = b512_ms

            s_rec["maps"][name] = dict(
                gamma=g, cv=cv_log, refit=ref_log, fit_s=fit_sec, inference_s=inf_sec
            )
            del q_ev, B_full, T_full, prec_f
            print(
                f"  {arch} s{seed} {name:16s} fit={fit_sec:.1f}s inf={inf_sec:.2f}s gamma={g:.4f} rho={cv_log['rho']}",
                flush=True,
            )

        # Baselines on 1.28M
        fit_eval_baselines_1m28(
            arch,
            seed,
            z_np,
            y_np,
            energy_np,
            W,
            b,
            z_eval,
            l_eval,
            y_val,
            cut100,
            curve100,
            out,
            s_rec["base"],
        )

        # Measure metrics on all protocols (full, full-unique, openood, openood-unique, id45, id45-unique)
        out_np = {k: v.float().cpu().numpy() for k, v in out.items()}
        for k, v in out_np.items():
            assert np.isfinite(v).all(), f"Non-finite {arch} s{seed} {k}"
        s_rec["score_hashes"] = {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in out_np.items()
        }
        s_rec["seconds"] = sync() - ts
        s_rec["peak_MiB"] = torch.cuda.max_memory_allocated() / 2**20
        meta_all["seeds"][str(seed)] = s_rec

        stats_s = {k: g3_measure(v, masks, near_sets, far_sets) for k, v in out_np.items()}
        seeds_stats[str(seed)] = stats_s

        sw_f = stats_s["SW"]["full"]["far"]
        sw_n = stats_s["SW"]["full"]["near"]
        li_f = stats_s["Linear"]["full"]["far"]
        li_n = stats_s["Linear"]["full"]["near"]
        print(
            f"  [SEED {seed} DONE {s_rec['seconds']:.1f}s] SW Far={sw_f[0]*100:.2f}/{sw_f[1]*100:.2f} Near={sw_n[0]*100:.2f}/{sw_n[1]*100:.2f} | Lin Far={li_f[0]*100:.2f} Near={li_n[0]*100:.2f}",
            flush=True,
        )

        if seed == 40:
            scores_40 = out_np
            np.savez(PROD / f"{arch}-40-scores.npz", **out_np)

        del out, out_np
        gc.collect()
        torch.cuda.empty_cache()

    # 10,000-rep duplicate-clustered GPU bootstrap on seed 40 panel
    tb = sync()
    panel = {
        k.replace("2000", ""): v for k, v in scores_40.items() if k.replace("2000", "") in G3_PANEL
    }
    assert set(panel) == set(G3_PANEL), list(panel)
    bootstraps = {}
    for proto in ("full", "full-unique", "openood", "openood-unique"):
        if proto not in masks:
            continue
        ms = masks[proto]
        f_grp = (
            ["inaturalist", "texture", "openimage_o"] if proto.startswith("openood") else far_sets
        )
        bootstraps[proto] = g3_boot(panel, ms, clusters, near_sets, f_grp, reps=10000)
    # IDclass cluster sensitivity
    y_val_np = y_val.cpu().numpy()
    cl = clusters.copy()
    for h_c in np.unique(y_val_np):
        ix = np.flatnonzero(y_val_np == h_c)
        cl[np.isin(cl, cl[ix])] = cl[ix[0]]
    cl = np.unique(cl, return_inverse=True)[1]
    bootstraps["IDclass"] = g3_boot(panel, masks["full"], cl, near_sets, far_sets, reps=10000)
    boot_info = dict(intervals=bootstraps, seconds=sync() - tb)
    print(f"  [BOOT DONE {boot_info['seconds']:.1f}s]", flush=True)

    report = dict(
        arch=arch,
        train_n=N,
        sizes={p: {k: len(v) for k, v in rows.items()} for p, rows in masks.items()},
        seeds=seeds_stats,
        meta=meta_all,
        bootstrap=boot_info,
        total_seconds=sync() - t_all,
    )
    with gzip.open(PROD / f"{arch}-report.gz", "wt", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False)
    print(f"=== SAVED prod/{arch}-report.gz ({report['total_seconds']:.1f}s total) ===", flush=True)


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ap = argparse.ArgumentParser()
    ap.add_argument("arches", nargs="+", choices=ARCHES)
    args = ap.parse_args()
    for a in args.arches:
        run_arch(a)


if __name__ == "__main__":
    main()
