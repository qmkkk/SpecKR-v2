"""Evaluate frozen detectors on new features or cached splits."""

import hashlib
import sys
import numpy as np
import torch
import torch.nn.functional as F
from g3common import (
    G,
    blocks,
    cache,
    digest,
    dist,
    headvals,
    load,
    normalize,
    proj,
    read,
    save,
    sha,
    signature,
    stage,
    sync,
)
from g3base import evalbase
from scipy.stats import spearmanr


@torch.no_grad()
def score_features(model, x):
    """Return ID-positive scores for a matrix of query features."""
    z = normalize(torch.as_tensor(x, device="cpu", dtype=torch.float64))
    q = proj(z, model["B"], model["T"], model["gamma"])
    e = (1 - q.square().sum(1)).clamp_min(0)
    return -(dist(q, model["prec"]) + e / model["cv"]["sigma2"]).sqrt()


def evaluate(a, seed, mode, expected):
    path = stage(a, seed, mode).with_suffix(".pt")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Fitted state checksum mismatch")
        f.seek(0)
        rec, state = torch.load(f, weights_only=True)
    assert digest(signature(a, seed, mode)) == digest(rec["signature"])
    manifest = read(G / (a + ".manifest"))
    assert manifest["model"] == rec["signature"]["model"]
    for name, h in manifest["files"].items():
        assert sha(cache(a) / name) == h, name
    rec.update(artifact=expected, inputs=digest(manifest))
    splits = manifest["splits"]
    z, l = [torch.cat([load(a, s, k) for s in splits]) for k in ("z", "logits")]
    out = {}
    u = normalize(z.double())
    start = sync()
    if "Linear" in state:
        hd = headvals(z, l, state["W"], state["b"], state["cut"], state["curve"])
        out.update(hd)
        for k in ["Raw", "Maha++", "Ridge++", "Linear"]:
            out[k] = -dist(z.double() if k == "Raw" else u, state[k]).sqrt()
    for name, m in state["maps"].items():
        t = sync()
        r = rec["maps"][name]
        q = proj(u, m["B"], m["T"], r["gamma"])
        e = (1 - q.square().sum(1)).clamp_min(0)
        w = e / r["cv"]["sigma2"]
        p = dist(q, m["prec"])
        out[name] = -(p + w).sqrt()
        r["inference_s"] = sync() - t
        out[name + ".span"] = -p.sqrt()
        out[name + ".old"] = -(p + e / r["refit"]["tau"]).sqrt()
        out[name + ".perp"] = -w.sqrt()
        if name == "SW":
            out["Centroid"] = -dist(q, (m["center"],)).sqrt()
            mu, V = m["global"]
            out["Global"] = -blocks(lambda h: ((h - mu) - ((h - mu) @ V) @ V.T).norm(dim=1), q)

            def standard(k):
                mn, sd = rec["cal"][k]
                return (out[k].double() - mn) / sd

            for k in ["SW", "Linear"]:
                for hdname in hd:
                    out[k + "+" + hdname] = standard(k) + standard(hdname)
        r["components"] = {}
        offset = 0
        for s, n in splits.items():
            x, y = [v[offset : offset + n].cpu().numpy() for v in (p, w)]
            r["components"][s] = dict(
                par=float(x.mean()),
                perp=float(y.mean()),
                capture=float(1 - y.mean() * r["cv"]["sigma2"]),
                ratio=float(y.std() / x.std()),
                rank_par=float(spearmanr(x, x + y).statistic),
                rank_perp=float(spearmanr(y, x + y).statistic),
                coverage=float((out[name][offset : offset + n] > r["threshold"]).double().mean()),
            )
            offset += n
        del q
    if "base" in state:
        evalbase(a, seed, z, l, rec, state, out, load(a, "val", "y", torch.long))
    rec.update(eval_s=sync() - start, eval_peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    return rec, {k: v.cpu().numpy() for k, v in out.items()}


if __name__ == "__main__":
    if sys.argv[1:] == ["--demo"]:
        from spec_fit import fit_features

        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(40)
        y = torch.arange(4).repeat_interleave(24)
        x = torch.randn(4, 12, generator=rng)[y] + 0.4 * torch.randn(96, 12, generator=rng)
        logits = 4 * F.one_hot(y, 4) + torch.rand(96, 4, generator=rng)
        model = fit_features(x, y, logits)
        scores = score_features(model, torch.randn(5, 12, generator=rng))
        print("Capture", model["cv"]["capture"], "rho", model["cv"]["rho"])
        print("ID scores", scores.tolist())
        sys.exit(0)
    a, s, mode, h = sys.argv[1:]
    with torch.no_grad():
        rec, out = evaluate(a, int(s), mode, h)
    rec["bytes"] = stage(a, s, mode).with_suffix(".pt").stat().st_size
    rec["score_hashes"] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in out.items()}
    for k, v in out.items():
        assert np.isfinite(v).all(), k
    stem = str(stage(a, s, mode))
    np.savez(stem + ".npz", **out)
    save(stem + ".json", rec)
    print("evaluated", stem, len(out), rec["seconds"], rec["eval_s"])
