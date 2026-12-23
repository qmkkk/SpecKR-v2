"""Optional BNP and RMDS comparators for CUDA with bnp4ood and Triton."""

from v2spec import DEV, data, test
from g3common import F, G, blocks, normalize, np, save, sync, sys, torch
import traceback

try:
    import bnp4ood.em_coupled_diag_hdpmm as cd
    from bnp4ood.rmds import compute_rmd_params, rmd_score_fun
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def student(
        X, M, S, A, B, O, D: tl.constexpr, P: tl.constexpr, BD: tl.constexpr, N: tl.constexpr
    ):
        p = tl.program_id(0)
        n = tl.program_id(1) * N + tl.arange(0, N)
        j = tl.arange(0, BD)
        m = tl.load(M + p * D + j, j < D, 0.0)
        s = tl.load(S + p * D + j, j < D, 0.0)
        a = tl.load(A + p * D + j, j < D, 0.0)
        x = tl.load(X + n[:, None] * D + j[None, :], j[None, :] < D, 0.0)
        y = (x - m[None, :]) * s[None, :]
        z = tl.sum(a[None, :] * libdevice.log1p(y * y), 1) + tl.load(B + p)
        tl.store(O + n * P + p, z)

except ImportError as exc:
    _missing = exc
else:
    _missing = None


def require_backend():
    if _missing is not None:
        raise ImportError("The optional comparison requires bnp4ood and CUDA Triton.") from _missing


def prep(params, n=None):
    nu, v, k, m, g, l = params
    if n is None:
        nu, v, k, m, g, l = [t[None] for t in params]
    ix = g > 0
    i = torch.where(ix)[0]
    nu, k, m = nu[i], k[i], m[i]
    scale = (((k + 1) / k) * v[ix]).sqrt()
    b = torch.distributions.StudentT(nu, m, scale).log_prob(m).sum(1) + l[ix]
    if n is not None:
        b += n[i].log()
    return [x.contiguous() for x in (m, 1 / (scale * nu.sqrt()), -0.5 * (nu + 1), b)]


def predict(x, args):
    require_backend()
    p, d = args[0].shape
    z = F.pad(x.contiguous(), (0, 0, 0, (-len(x)) % 8))
    o = z.new_empty((len(z), p))
    student[(p, len(z) // 8)](z, *args, o, d, p, triton.next_power_of_2(d), 8, num_warps=4)
    return o[: len(x)].logsumexp(1)


def bnp(x, idx, z, info):
    require_backend()
    t = sync()
    n = x.new_full((1000,), 100)
    u = x[idx.sort(1).values]
    sx = u.sum(1)
    ss = u.square().sum(1)
    del u
    mu = sx.sum(0) / n.sum()
    c = sx / n[:, None]
    v = (ss.sum(0) + torch.einsum("k,ki->i", n, c**2) - 2 * (c * sx).sum(0)) / n.sum()
    info.update(min_prior_variance=float(v.min()), dimension=len(mu))
    assert v.min() > 0, "invalid raw prior variance"
    grid = torch.logspace(-1, 0.75, 100, device="cuda")
    ll, k, nu, alpha = cd.em(
        n,
        sx,
        ss,
        torch.full_like(mu, 100),
        v,
        torch.full_like(mu, 0.04),
        mu,
        x.new_tensor(3.0),
        num_iter=100,
        gammaks=grid,
        pbar=False,
    )
    k, nu, alpha = [a[-1].cuda() for a in (k, nu, alpha)]
    ctr, _, w = cd.gammak_centers_weights(alpha, grid)
    prior = (nu, ctr[:, None] * v, k, mu, w.exp(), w)
    post = cd.compute_posterior_params(n, sx, ss, nu, v, k, mu, alpha, grid)
    a, b = prep(prior), prep(post, n)
    info.update(
        em_s=sync() - t,
        alpha=float(alpha),
        nu=nu.tolist(),
        kappa=k.tolist(),
        ll=ll,
        active=len(b[0]),
        prior_mean=mu.tolist(),
        prior_var=v.tolist(),
    )
    print("EM", info["em_s"], info["active"], flush=True)

    def score(h):
        return predict(h, b) - predict(h, a)

    ref = cd.compute_scores(prior, post, x[:4], Ns=n)
    acc = score(x[:4])
    info.update(source=ref.tolist(), fused=acc.tolist(), max_abs=float((ref - acc).abs().max()))
    assert torch.allclose(ref, acc, atol=0.05, rtol=1e-4), info["max_abs"]
    t = sync()
    res = blocks(score, z, 512)
    info["inference_s"] = sync() - t
    return res


def rmd(x, idx, z, info):
    require_backend()
    t = sync()
    x = x.double()
    n = x.new_full((1000,), 100)
    mu, L, c, J = compute_rmd_params(n, x[idx].sum(1), (x.T @ x)[None])
    CJ = c @ J

    def score(q):
        h = q.double()
        v = h @ J
        d = ((v * h).sum(1, keepdim=True) + (CJ * c).sum(1) - 2 * v @ c.T).min(1).values
        bg = torch.linalg.solve_triangular(L, (h - mu).T, upper=False).square().sum(0)
        return bg - d

    err = float((score(x[:4]) - rmd_score_fun(x[:4], c, J, mu, L)).abs().max())
    assert err < 1e-4
    out = blocks(score, z)
    info.update(max_abs=err, seconds=sync() - t)
    return out


def run(a, mode):
    require_backend()
    assert a in DEV and mode in ("raw", "L2", "auto")
    G.mkdir(parents=True, exist_ok=True)
    stem = str(G / f"v2_{a}_BNP-{mode}")
    d = data(a)
    x, z = d.x, test(a)
    if mode == "L2":
        x, z = normalize(x), normalize(z)
    if mode == "auto":
        from bnp4ood.openood_dataset_utils import auto_whiten

        x, tr = auto_whiten(x, d.y)
        z = tr(z)
    info = dict(mode=mode)
    out = {}
    for k, f in [("RMDS", rmd), ("BNP", bnp)]:
        info[k] = {}
        try:
            v = f(x, d.idx, z, info[k])
            assert v.isfinite().all()
            out[k + "-" + mode] = v.cpu().numpy()
        except Exception:
            info[k]["error"] = traceback.format_exc()
            print(info[k]["error"])
    np.savez(stem + ".npz", **out)
    save(stem + ".json", info)
    print(a, mode, list(out))


if __name__ == "__main__":
    run(*sys.argv[1:])
