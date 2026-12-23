"""Kernel maps and representation ablations for balanced ImageNet training sets."""

from types import SimpleNamespace
from g3common import (
    F,
    G,
    TEST,
    Path,
    blocks,
    fitcov,
    head,
    kernel,
    load,
    math,
    normalize,
    np,
    partitions,
    save,
    sqmin,
    sync,
    sys,
    tensor,
    torch,
)

DEV = ("rn", "timm")


def data(a):
    y = load(a, "train", "y", torch.long)
    full, _, _ = partitions(y.cpu().numpy(), 1000, 40)
    if any(len(row) != 100 for row in full):
        raise ValueError("The representation grid requires 100 examples per class.")
    W, b = head(a)
    return SimpleNamespace(
        x=load(a, "train"),
        y=y,
        idx=tensor(np.stack(full)),
        pred=load(a, "train", "pred", torch.long),
        energy=load(a, "train", "energy"),
        l=load(a, "train", "logits"),
        W=W,
        b=b,
    )


def test(a):
    return torch.cat([load(a, s) for s in TEST])


def choose(d, idx, rule):
    from spec_fit import landmarks

    as_array = lambda t: t.cpu().numpy()
    return tensor(
        landmarks(
            as_array(idx),
            rule,
            2 * len(idx),
            40,
            as_array(d.pred),
            as_array(d.y),
            as_array(d.energy),
            d.x,
        )
    )


def ridge_model(x, idx, y):
    return fitcov(x, y, len(idx))


RHO = (0.05, 0.1, 0.2)
REPS = [
    "sphere",
    "power",
    "power-unit",
    "power-rms",
    "white-sphere-unit",
    "white-sphere-D",
    "white-power-unit",
    "white-power-D",
]
PRIMARY = "sphere-CSB-98"


def search(h, B, eta):
    def dist(x):
        return (x.square().sum(1, keepdim=True) + B.square().sum(1) - 2 * (x @ B.T)).clamp_min_(0)

    d = dist(h)
    w = dist(B)
    w.fill_diagonal_(0)
    history = []

    def cap(g):
        eig, U = torch.linalg.eigh((-g * w).exp())
        v = (-g * d).exp() @ (U * eig.clamp_min(1e-6).rsqrt())
        c = float(v.square().sum(1).clamp_max(1).mean())
        history.append([g, c])
        return c

    low, high = 0.0, 1.0
    while cap(high) > eta:
        high *= 2
    for _ in range(35):
        g = (low + high) * 0.5
        c = cap(g)
        if abs(c - eta) < 1e-9:
            break
        if c > eta:
            low = g
        else:
            high = g
    assert abs(c - eta) < 1e-7
    return g, history


def project(x, q, sel, g, hy, log):
    B = x[sel]
    K = kernel(B, B, g, hy)
    K.fill_diagonal_(1.0)
    v, V = torch.linalg.eigh(K)
    log.update(min_eigen=float(v.min()), clamped=int((v < 1e-6).sum()))
    T = V * v.clamp_min(1e-6).rsqrt()

    def fn(h):
        return kernel(h, B, g, hy) @ T

    f = blocks(fn, x)
    z = blocks(fn, q)
    e = (1 - z.square().sum(1)).clamp_min(0)
    log.update(capture=float(1 - e.mean()), zero_count=int((e == 0).sum()))
    return f, z, e


def repr_pair(x, z, idx, y, name):
    info = {}
    if "power" in name:
        x, z = [t.sign() * t.abs().sqrt() for t in (x, z)]
    else:
        x, z = normalize(x), normalize(z)
    if name.startswith("white"):
        mu = x.mean(0)
        _, v, U = ridge_model(x, idx, y)
        # Fixed relative ridge, estimated in the current training partition.
        lam = 0.05 * v.mean()
        W = U * (v + lam).rsqrt()
        x, z = (x - mu) @ W, (z - mu) @ W
        info.update(lam=float(lam), mu=mu.tolist(), eigenvalues=v.tolist())
    if name.endswith("-unit"):
        x, z = normalize(x), normalize(z)
    if name.endswith("-D"):
        x, z = x / math.sqrt(x.size(1)), z / math.sqrt(x.size(1))
    if name.endswith("-rms"):
        s = x.square().sum(1).mean().sqrt()
        x, z = x / s, z / s
        info["rms"] = float(s)
    return x, z, info


def metric(x, z, idx, y, info, hold=None, rho=None):
    c, v, U = ridge_model(x, idx, y)
    if hold is not None:
        h = ((z - c[hold]) @ U).square().mean(0)
        nll = {}
        for r in RHO:
            w = v + r * v.mean()
            nll[r] = float(0.5 * ((h / w).sum() + w.log().sum() + len(v) * math.log(2 * math.pi)))
        rho = min(nll, key=nll.get)
        info["nll"] = nll
    tau = v.mean() * rho
    A = U * (v + tau).rsqrt()
    eff = (v / (v + tau)).sum()
    means = c @ A
    info.update(tau=float(tau), rho=rho, deff=float(eff), trace=float(v.sum()))
    if hold is not None:
        return blocks(lambda u: sqmin(u, means, A).values.clamp_min(0), z)
    norm = ((x - c[y]) @ A).square().sum(1) / eff
    sc = (norm[idx].sum(1) + 10) / (idx.shape[1] + 10)
    assert abs(float(sc.mean()) - 1) < 1e-5
    info.update(sc=sc.tolist(), min_scale=float(sc.min()), max_scale=float(sc.max()))
    mu = x.mean(0)
    f = x - mu
    G = f.T @ f / len(f)
    G.diagonal().add_(tau)
    R = torch.linalg.inv(torch.linalg.cholesky(G)).T

    def fn(h):
        t = h @ A
        m = (t.square().sum(1, keepdim=True) + means.square().sum(1) - 2 * t @ means.T).clamp_min_(
            0
        )
        return torch.stack(
            [m.amin(1), (m / sc + eff * sc.log()).amin(1), ((h - mu) @ R).square().sum(1)], 1
        )

    return blocks(fn, z).T


def calibrate(d, fit, hold, primary, saved):
    x = d.x[fit]
    z = d.x[hold]
    curve = x.sort(1).values.mean(0)
    cap = float(np.percentile(x.cpu().numpy(), 90))
    shift = torch.empty_like(z).scatter_(1, z.sort(1).indices, curve.expand_as(z))
    head = lambda q: F.linear(q, d.W, d.b).logsumexp(1)
    cal = {
        "SW": primary,
        "Energy": d.l[hold].logsumexp(1),
        "ReAct": head(z.clamp_max(cap)),
        "RAS": head(shift),
    }
    saved["cap80"] = cap
    saved["calibration"] = {
        k: [float(v.double().mean()), float(v.double().std(correction=0))] for k, v in cal.items()
    }


def fit(a):
    assert a in DEV
    d = data(a)
    fit = d.idx[:, :80].flatten()
    hold = d.idx[:, 80:].flatten()
    i = torch.arange(len(fit), device="cuda").reshape(1000, 80)
    assert not torch.isin(fit, hold).any()

    def landmarks(idx):
        good = d.pred[idx] == d.y[idx]
        rnd = idx.gather(1, (~good).int().argsort(dim=1, stable=True)[:, :2]).flatten()
        pair = {"CSB": choose(d, idx, "CSB"), "SCR": rnd}
        for j in pair.values():
            assert (d.pred[j] == d.y[j]).all() and (d.y[j].bincount() == 2).all()
        return pair

    train = landmarks(d.idx[:, :80])
    final = landmarks(d.idx)
    inv = torch.empty(100000, device="cuda", dtype=torch.long)
    inv[fit] = torch.arange(len(fit), device="cuda")
    x = d.x.double()
    z = test(a).double()
    root = str(G / f"v2_{a}_")
    save(
        root + "split.json",
        dict(
            hold=hold.tolist(),
            cv={k: v.tolist() for k, v in train.items()},
            full={k: v.tolist() for k, v in final.items()},
        ),
    )
    for rep in REPS:
        stem = root + rep
        if Path(stem + ".json").exists():
            continue
        start = sync()
        info = {"rep": rep, "models": {}}
        output = {}
        f, h, info["pre80"] = repr_pair(x[fit], x[hold], i, d.y[fit], rep)
        u, q, info["pre100"] = repr_pair(x, z, d.idx, d.y, rep)
        linear = info["linear"] = {"cv": {}, "refit": {}}
        metric(f, h, i, d.y[fit], linear["cv"], hold=d.y[hold])
        p, l, b = metric(u, q, d.idx, d.y, linear["refit"], rho=linear["cv"]["rho"])
        output.update(CV=-p.sqrt(), Hetero=-l, RMD=b - p)
        linear["seconds"] = sync() - start
        if rep != "power":
            for method in train:
                for tag in ["98", "95", "99", "hyb"] if rep == "sphere" else ["98"]:
                    t = sync()
                    key = method + "-" + tag
                    name = rep + "-" + key
                    cv, ref = {}, {}
                    stats = info["models"][key] = dict(cv=cv, refit=ref)
                    hy = tag == "hyb"
                    sel = inv[train[method]]
                    assert (fit[sel] == train[method]).all()
                    if hy:
                        g = info["models"][method + "-98"]["gamma"]
                    else:
                        g, stats["search"] = search(h, f[sel], int(tag) / 100)
                    stats.update(gamma=g, hybrid=hy)
                    F0, H0, e = project(f, h, sel, g, hy, cv)
                    if not hy:
                        assert abs(cv["capture"] - int(tag) / 100) < 1e-6, (
                            name,
                            cv,
                            stats["search"][-1],
                        )
                    mu = e.mean()
                    var = e.var(correction=0)
                    sig = var / (2 * mu)
                    rank = mu / sig
                    cv.update(mu=float(mu), var=float(var), sigma2=float(sig), rhat=float(rank))
                    m = metric(F0, H0, i, d.y[fit], cv, hold=d.y[hold])
                    if name == PRIMARY:
                        calibrate(d, fit, hold, -(m + e / sig).sqrt(), stats)
                    del F0, H0
                    stats["calibration_seconds"] = sync() - t
                    X, Z, r = project(u, q, final[method], g, hy, ref)
                    p, l, b = metric(X, Z, d.idx, d.y, ref, rho=cv["rho"])
                    w = r / sig
                    for k, v in dict(
                        par2=p,
                        perp2=w,
                        SW=-(p + w).sqrt(),
                        span=-p.sqrt(),
                        perp=-w.sqrt(),
                        Hetero=-l - w,
                        Rel=b - p,
                        RelSW=b - p - w,
                        old=-(p + r / ref["tau"]).sqrt(),
                    ).items():
                        output[key + "/" + k] = v
                    del X, Z
                    stats["seconds"] = sync() - t
                    print(a, name, round(g, 7), "seconds", round(stats["seconds"], 2), flush=True)
        info["seconds"] = sync() - start
        assert all(v.isfinite().all() for v in output.values())
        np.savez(stem + ".npz", **{k: v.cpu().numpy() for k, v in output.items()})
        save(stem + ".json", info)
        del f, h, u, q, output


if __name__ == "__main__":
    torch.set_num_threads(4)
    with torch.no_grad():
        fit(sys.argv[1])
