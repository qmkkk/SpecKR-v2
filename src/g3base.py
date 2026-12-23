"""Frozen comparator adapters. Posterior predictive support is preserved."""

import numpy as np
import torch
import torch.nn.functional as F
from g3common import actscale, blocks, kernel, normalize, pca, sync, tensor


def bfit(x, y, kind, log):
    import v2bnp as v

    v.require_backend()

    C = int(y.max()) + 1
    trans = None
    if kind in ("auto", "pca"):
        m = x.mean(0)
        e, U = torch.linalg.eigh(torch.cov(x.T))
        if kind == "auto":
            ok = e > e.max() * len(e) * 1e-7
            T = U[:, ok].flip(1) / e[ok].flip(0).sqrt()
            z = (x - m) @ T
            c = torch.stack(
                [w.mean(0) for w in z[y.argsort(stable=True)].split(y.bincount().tolist())]
            )
            r = z - c[y]
            _, R = torch.linalg.eigh(r.T @ r / len(r))
            T = T @ R
        else:
            T = U[:, -765:].flip(1)
        trans = m, T
        x = (x - m) @ T
    if kind == "L2":
        x = normalize(x)
    n = y.bincount().float()
    parts = x[y.argsort(stable=True)].split(n.int().tolist())
    sx = torch.stack([w.sum(0) for w in parts])
    ss = torch.stack([w.square().sum(0) for w in parts])
    mu = sx.sum(0) / n.sum()
    c = sx / n[:, None]
    var = (ss.sum(0) + torch.einsum("k,ki->i", n, c**2) - 2 * (c * sx).sum(0)) / n.sum()
    log.update(D=len(mu), nu0=float(n.max()), min_var=float(var.min()))
    assert var.min() > 0, "zero prior variance"
    grid = torch.logspace(-1, 0.75, 100, device="cuda")
    ll, k, nu, al = v.cd.em(
        n,
        sx,
        ss,
        n.max() * torch.ones_like(mu),
        var,
        torch.full_like(mu, 0.04),
        mu,
        x.new_tensor(3.0),
        num_iter=100,
        gammaks=grid,
        pbar=False,
    )
    k, nu, al = [a[-1].cuda() for a in (k, nu, al)]
    ctr, _, w = v.cd.gammak_centers_weights(al, grid)
    prior = (nu, ctr[:, None] * var, k, mu, w.exp(), w)
    post = v.cd.compute_posterior_params(n, sx, ss, nu, var, k, mu, al, grid)
    mask = post[4] > 0
    log.update(
        active=int(mask.sum()),
        floor_fraction=float((post[1] <= 1e-4).float().mean()),
        active_floor=float((post[1][mask] <= 1e-4).float().mean()),
        alpha=float(al),
    )
    # Compact exact source tensors, preserving all nonzero mixture entries.
    compact = (post[0], post[1][mask], *post[2:])
    from bnp4ood.rmds import compute_rmd_params

    xd = x.double()
    rmd = compute_rmd_params(
        n.double(), torch.stack([w.double().sum(0) for w in parts]), (xd.T @ xd)[None]
    )
    return trans, n, prior, compact, rmd


def beval(z, y, kind, obj, log, out):
    import v2bnp as v

    v.require_backend()
    from scipy.stats import spearmanr

    trans, n, prior, cp, rmd = obj
    if trans:
        z = (z - trans[0]) @ trans[1]
    if kind == "L2":
        z = normalize(z)
    mask = cp[4] > 0
    full = z.new_ones((*mask.shape, z.shape[1]))
    full[mask] = cp[1]
    post = (cp[0], full, *cp[2:])
    a, b = v.prep(prior), v.prep(post, n)
    val = blocks(lambda h: v.predict(h, b) - v.predict(h, a), z, 512)
    # Round robin over true classes of held-out, never recalibrate.
    rows = [np.flatnonzero(y.cpu().numpy() == i) for i in range(len(n))]
    ids = [int(x[j]) for j in range(max(map(len, rows))) for x in rows if len(x) > j][:256]
    ref = torch.cat([v.cd.compute_scores(prior, post, h, Ns=n) for h in z[ids].split(4)])
    fast = val[ids]
    thresh = val[: len(y)].sort().values[round(0.05 * len(y))]
    log.update(
        ids=ids,
        classes=int(y[ids].unique().numel()),
        max_abs=float((ref - fast).abs().max()),
        mae=float((ref - fast).abs().mean()),
        spearman=float(spearmanr(ref.cpu(), fast.cpu()).statistic),
        crossings=int(((ref > thresh) != (fast > thresh)).sum()),
        reference=ref.tolist(),
        accelerated=fast.tolist(),
    )
    assert torch.allclose(ref, fast, atol=0.05, rtol=1e-4)
    out["BNP-" + kind] = val
    mu, L, c, J = rmd

    def score(h):
        h = h.double()
        v = h @ J
        d = ((v * h).sum(1, keepdim=True) + ((c @ J) * c).sum(1) - 2 * v @ c.T).amin(1)
        return torch.linalg.solve_triangular(L, (h - mu).T, upper=False).square().sum(0) - d

    out["RMDS-" + kind] = blocks(score, z)


def amap(x, o):
    if o["method"] == "RFF":
        return (2 / len(o["w"])) ** 0.5 * torch.cos(x @ o["w"].T + o["u"])
    return kernel(x, o["b"], o["g"]) @ o["t"]


def anchor(a, seed, x, energy, method, react=False):
    vit = a in ["swag", "timm"]
    z = x.double()
    z = z / (z.norm(dim=1, keepdim=True) + 1e-10)
    if method == "RFF":
        g, m, r = (0.1, 2048, 0.9) if vit else (3.0, 4096, 0.5)
        rng = np.random.RandomState(seed)
        o = dict(
            method=method,
            w=tensor(np.sqrt(2 * g) * rng.normal(size=(m, x.size(1)))),
            u=tensor(2 * np.pi * rng.rand(m)),
        )
    else:
        g, m, r = (0.2, 2048, 0.96) if vit else (0.15, 2048, 0.995)
        if react and not vit:
            g, m, r = (0.2, 2560, 0.996) if a == "mobile" else (0.6, 2048, 0.99)
        b = z[tensor(np.argsort(energy)[:m])]
        v, U = torch.linalg.eigh(kernel(b, b, g))
        o = dict(method=method, b=b, g=g, t=U * v.abs().clamp_min(1e-12).rsqrt())
    f = blocks(lambda h: amap(h, o), z)
    mu, V, q = pca(f, r)
    o.update(mu=mu, V=V)
    return o, dict(gamma=g, M=m, target=r, q=q, seed=seed)


def fitbase(a, seed, x, y, l, W, b, energy, rec, state):
    t = sync()
    C, D = W.shape
    base = state["base"] = {}
    info = rec["base"] = {}
    if rec["signature"]["mode"] == "base":
        for k in ["raw", "auto", "L2"] + (["pca"] if D == 768 else []):
            info[k] = {}
            try:
                t = sync()
                base[k] = bfit(x, y, k, info[k])
                info[k]["seconds"] = sync() - t
            except Exception as e:
                info[k]["failure"] = repr(e)
        return
    for k in ["RFF"] + (["Nys", "P90"] if seed == 40 else []):
        z = x.clamp_max(state["cut"]) if k == "P90" else x
        e = (
            blocks(lambda u: F.linear(u, W, b).logsumexp(1), z).cpu().numpy()
            if k == "P90"
            else energy
        )
        base[k], info[k] = anchor(a, seed, z, e, k, k == "P90")
    if seed != 40:
        return
    c = torch.stack(
        [w.double().mean(0) for w in x[y.argsort(stable=True)].split(y.bincount().tolist())]
    )
    mu = c.mean(0)
    h = c - mu
    s, u = torch.linalg.eigh(h @ h.T)
    s = s.flip(0)
    q = int(torch.searchsorted(s.cumsum(0), s.sum() * 0.99)) + 1
    base["grad"] = (mu / C, h.T @ u.flip(1)[:, :q] / s[:q].sqrt())
    origin = -torch.linalg.pinv(W.double()) @ b.double()
    h = x.double() - origin
    _, U = torch.linalg.eigh(h.T @ h)
    low = U[:, : D - D // 2].float()
    origin = origin.float()
    alpha = l.amax(1).mean() / ((x - origin) @ low).norm(dim=1).mean()
    base.update(vim=(origin, low, alpha), train=normalize(x), mu=x.mean(0))
    vt = torch.linalg.svd(W.double(), full_matrices=True).Vh
    e = (x.double() @ vt.T).square().cumsum(1)
    e = torch.cat([torch.zeros_like(e[:, :1]), e], 1)
    k = int((e.sqrt().mean(0) - (e[:, -1:] - e).clamp_min(0).sqrt().mean(0))[:-1].abs().argmin())
    P = (vt[:k].T @ vt[:k]).float()
    r = normalize(x - x @ P)
    vit = a in ["timm", "swag"]
    if vit:
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=C, random_state=42, max_iter=20, n_init="auto")
        r = normalize(tensor(km.fit(r.cpu().numpy()).cluster_centers_))
    base["act"] = (P, r, vit)
    info.update(grad_q=q, act_k=k, seconds=sync() - t)


def evalbase(a, seed, z, l, rec, state, out, y):
    base = state["base"]
    if rec["signature"]["mode"] == "base":
        for k, obj in base.items():
            try:
                t = sync()
                beval(z, y, k, obj, rec["base"][k], out)
                rec["base"][k]["eval_s"] = sync() - t
            except Exception as e:
                rec["base"][k]["failure"] = repr(e)
        return
    for k in ["RFF", "Nys", "P90"]:
        if k not in base:
            continue

        def score(h):
            if k == "P90":
                h = h.clamp_max(state["cut"])
            h = h.double()
            o = base[k]
            f = amap(h / (h.norm(dim=1, keepdim=True) + 1e-10), o) - o["mu"]
            v = o["V"]
            return (f - (f @ v) @ v.T).norm(dim=1)

        d = blocks(score, z)
        out["KPCA-" + k] = out["ReAct"] / d if k == "P90" else -d
    if seed != 40:
        return
    W, b = state["W"], state["b"]
    mu, V = base["grad"]
    origin, low, alpha = base["vim"]
    P, r, vit = base["act"]
    out["ViM"] = out["Energy"] - alpha * ((z - origin) @ low).norm(dim=1)
    h = z.double() - mu
    out["GradPCA"] = ((h @ V) ** 2).sum(1) / (h.square().sum(1) + (1 - 1 / len(W)) ** 2)
    ctr = z - base["mu"]
    out["NCI"] = (W[l.argmax(1)] * ctr).sum(1) / ctr.norm(dim=1) + 0.0001 * z.abs().sum(1)
    out["KNN"] = blocks(
        lambda t: (normalize(t) @ base["train"].T).topk(50, 1).values[:, -1], z, 512
    )

    def scaled(t, p):
        return F.linear(actscale(t, p).double(), W.double(), b.double()).logsumexp(1)

    out["SCALE"] = blocks(lambda t: scaled(t, 85), z)

    def act(h):
        dec = h @ P
        sim = (normalize(h - dec) @ r.T).topk(1 if vit else 10, 1).values.mean(1)
        return scaled(dec, 97.5 if vit else 95) * (-torch.log1p(-sim)) ** (1 if vit else 2)

    out["ActSub"] = blocks(act, z, 512)
