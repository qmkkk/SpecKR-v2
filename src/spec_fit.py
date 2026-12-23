"""Train-only executable. Input partition is fixed to train. No evaluation imports."""

import json
import sys
import math
import numpy as np
import torch
from g3common import (
    G,
    REG,
    blocks,
    dist,
    fitprec,
    head,
    headvals,
    kernel,
    load,
    moment,
    normalize,
    partitions,
    pca,
    proj,
    read,
    sha,
    signature,
    stage,
    sync,
    tensor,
)
from g3base import fitbase


def search(h, B, trace):
    def dist(x):
        return (x.square().sum(1, keepdim=True) + B.square().sum(1) - 2 * (x @ B.T)).clamp_min_(0)

    d, w = dist(h), dist(B)
    w.fill_diagonal_(0)

    def cap(g):
        eig, U = torch.linalg.eigh((-g * w).exp())
        v = (-g * d).exp() @ (U * eig.clamp_min(1e-6).rsqrt())
        c = float(v.square().sum(1).clamp_max(1).mean())
        assert math.isfinite(c)
        trace.append([g, c])
        return c

    lo, hi = 0.0, 1.0
    for _ in range(21):
        if cap(hi) <= 0.98:
            break
        hi *= 2
    else:
        raise ValueError("capture bracket")
    for _ in range(35):
        g = (lo + hi) * 0.5
        c = cap(g)
        if abs(c - 0.98) < 1e-9:
            break
        if c > 0.98:
            lo = g
        else:
            hi = g
    assert abs(c - 0.98) < 1e-7
    return g


def mapping(b, g, rec):
    K = kernel(b, b, g)
    K.fill_diagonal_(1)
    v, V = torch.linalg.eigh(K)
    rec.update(floor=int((v < 1e-6).sum()), min_eigen=float(v.min()))
    return V * v.clamp_min(1e-6).rsqrt()


def landmarks(sets, rule, m, seed, pred, y, energy, x):
    rng = np.random.default_rng(seed)
    C = len(sets)
    if rule == "Uniform":
        return rng.choice(np.concatenate(sets), m, replace=False)
    if rule == "Medoid":
        ids = np.concatenate(sets)
        z = x[tensor(ids)]
        cen = z[tensor(rng.choice(len(z), m, replace=False))]
        for _ in range(10):
            ix = blocks(lambda h: (h @ cen.T).argmax(1), z)
            avg = torch.zeros_like(cen).index_add_(0, ix, z)
            cen = torch.where((avg.norm(dim=1) > 0)[:, None], normalize(avg), cen)
        pick = blocks(lambda h: (h @ z.T).argmax(1), cen, 256).tolist()
        return ids[list(dict.fromkeys(pick + list(range(m))))[:m]]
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


def fit(a, seed, mode):
    stamp = signature(a, seed, mode)
    t = sync()
    x = load(a, "train")
    y = load(a, "train", "y", torch.long)
    l = load(a, "train", "logits")
    W, b = head(a)
    C = len(b)
    assert x.shape == (len(y), REG[a][0]) and W.shape == (C, x.shape[1])
    pred = load(a, "train", "pred", torch.long).cpu().numpy()
    energy = load(a, "train", "energy").cpu().numpy()
    full, fit, hold = partitions(y.cpu().numpy(), C, seed)
    fi, hi = [tensor(np.concatenate(v)) for v in (fit, hold)]
    u = normalize(x.double())
    h = u[hi]
    rec = dict(
        signature=stamp, fit=fi.tolist(), hold=hi.tolist(), counts=list(map(len, full)), maps={}
    )
    state = {"maps": {}}
    if mode in ["primary", "suite"]:
        cut = float(np.percentile(x[fi].cpu().numpy(), 90))
        hd = headvals(x[hi], l[hi], W, b, cut, x[fi].sort(1).values.mean(0))
        rec["cal"] = {k: moment(v) for k, v in hd.items()}
        rec["cut80"] = cut
        state.update(
            W=W, b=b, curve=x.sort(1).values.mean(0), cut=float(np.percentile(x.cpu().numpy(), 90))
        )
        rec["cut100"] = state["cut"]
        rec["linCV"] = {}
        prec = fitprec(u[fi], y[fi], C, rec["linCV"], h, y[hi])
        val = -dist(h, prec).sqrt()
        rec["cal"]["Linear"] = moment(val)
        rec["Linear"] = {}
        state["Linear"] = fitprec(u, y, C, rec["Linear"], rho=rec["linCV"]["rho"])
        for k, r, xx in [("Raw", 0, x.double()), ("Maha++", 0, u), ("Ridge++", 1e-4, u)]:
            rec[k] = {}
            state[k] = fitprec(xx, y, C, rec[k], rho=r, canonical=True)
    grid = []
    if mode in ["primary", "suite"]:
        grid = [("CSB", 2 * C, False)]
        if a == "c100":
            grid.append(("CSB", 1000, False))
    if mode == "suite" and seed == 40:
        grid.extend(
            (k, C * 2, f) for k in ["SCR", "SR", "Uniform", "Medoid"] for f in [False, True]
        )
    if mode == "budget":
        grid = [
            (k, m, f)
            for m in ([500, 1000, 4000] if seed == 40 else [500])
            for k in (["CSB", "SR"] if m == 500 else ["CSB"])
            for f in [False, True]
        ]
    if mode in ["suite", "budget"] and seed > 40 and a in ["rn", "timm"] and mode == "suite":
        grid = [("CSB", C * 2, False)]
    if mode == "budget":
        prior = read(str(stage(a, seed, "suite")) + ".json")
        assert prior["signature"]["train"] == stamp["train"]
        primary = prior["maps"]["SW"]["gamma"]
    for rule, m, fixed in grid:
        name = "SW" if rule == "CSB" and m == 2 * C else rule + str(m) + ("-fixed" if fixed else "")
        print(a, seed, name, "fit", flush=True)
        start = sync()
        cv, ref = {}, {}
        meta = rec["maps"][name] = dict(cv=cv, refit=ref, search=[])
        small, big = [landmarks(v, rule, m, seed, pred, y, energy, u) for v in [fit, full]]
        assert not np.intersect1d(small, hi.cpu().numpy()).size
        B = u[tensor(small)]
        g = primary if fixed else search(h, B, meta["search"])
        if name == "SW":
            primary = g
        T = mapping(B, g, cv)
        f = proj(u[fi], B, T, g)
        q = proj(h, B, T, g)
        e, sig = calibrate_residual(q, cv)
        cp = fitprec(f, y[fi], C, cv, q, y[hi])
        val = -(dist(q, cp) + e / sig).sqrt()
        if name == "SW":
            rec["cal"]["SW"] = moment(val)
        meta.update(
            gamma=g,
            cv_indices=small.tolist(),
            indices=big.tolist(),
            threshold=float(val.sort().values[round(0.05 * len(val))]),
            classes=int(y[tensor(big)].unique().numel()),
        )
        del f, q, T, cp
        B = u[tensor(big)]
        T = mapping(B, g, ref)
        z = proj(u, B, T, g)
        prec = fitprec(z, y, C, ref, rho=cv["rho"])
        obj = dict(B=B, T=T, prec=prec)
        if name == "SW":
            obj["center"] = torch.stack(
                [v.mean(0) for v in z[y.argsort(stable=True)].split(y.bincount().tolist())]
            )
            mn, V, q = pca(z, 0.99)
            obj["global"] = (mn, V)
            ref["q"] = q
        state["maps"][name] = obj
        del z
        meta["seconds"] = sync() - start
    if mode in ["suite", "base"]:
        fitbase(a, seed, x, y, l, W, b, energy, rec, state)
    rec.update(seconds=sync() - t, peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    return rec, state


def calibrate_residual(q, cv):
    """Match the first two moments of the held-out squared RKHS residual."""
    e = (1 - q.square().sum(1)).clamp_min(0)
    mu, var = e.mean(), e.var(correction=0)
    assert mu > 0 and var > 0 and torch.isfinite(mu + var)
    sig = float(var / (2 * mu))
    cv.update(mu=float(mu), var=float(var), sigma2=sig, rhat=float(mu / sig), capture=1 - float(mu))
    return e, sig


@torch.no_grad()
def fit_features(x, y, logits, rule="CSB", seed=40):
    """Fit the primary detector on CPU from training features and classifier logits."""
    if rule not in ("CSB", "SR"):
        raise ValueError("Expected CSB or SR")
    x = torch.as_tensor(x, device="cpu", dtype=torch.float64)
    y = torch.as_tensor(y, device="cpu", dtype=torch.long)
    logits = torch.as_tensor(logits, device="cpu")
    C = logits.shape[1]
    if y.shape != (len(x),) or len(logits) != len(x):
        raise ValueError("Provide one class label and logit vector per training feature")
    full, train, hold = partitions(y.numpy(), C, seed)
    u = normalize(x)
    pred = logits.argmax(1).numpy()
    energy = logits.logsumexp(1).numpy()

    def select(rows):
        return landmarks(rows, rule, 2 * C, seed, pred, y.numpy(), energy, u)

    fi, hi = map(np.concatenate, (train, hold))
    cv, ref, trace = {}, {}, []
    b = u[select(train)]
    gamma = search(u[hi], b, trace)
    t = mapping(b, gamma, cv)
    q = proj(u[hi], b, t, gamma)
    calibrate_residual(q, cv)
    fitprec(proj(u[fi], b, t, gamma), y[fi], C, cv, q, y[hi])
    ids = select(full)
    b = u[ids]
    t = mapping(b, gamma, ref)
    prec = fitprec(proj(u, b, t, gamma), y, C, ref, rho=cv["rho"])
    return dict(B=b, T=t, gamma=gamma, prec=prec, cv=cv, refit=ref, indices=ids)


if __name__ == "__main__":
    a, s, mode = sys.argv[1:]
    torch.set_num_threads(4)
    with torch.no_grad():
        rec, state = fit(a, int(s), mode)
    json.dumps(rec, allow_nan=False)
    G.mkdir(parents=True, exist_ok=True)
    path = stage(a, int(s), mode).with_suffix(".pt")
    torch.save((rec, state), path)
    print(sha(path))
