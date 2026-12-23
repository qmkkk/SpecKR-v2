from pathlib import Path
import sys, os, json, hashlib, math, time
import numpy as np, torch
from torch.nn import functional as F

SRC = Path(__file__).resolve().parent
DATA = Path(os.environ.get("SPECKR_DATA_DIR", "./data"))
CACHE = DATA / "cache"
G = DATA / "results"
PROD = G / "prod"
ARCHES = ("rn", "mobile", "conv", "timm", "swag")
TEST = ["val", "ssb_hard", "ninco", "inaturalist", "sun", "places", "texture", "openimage_o"]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def normalize(x):
    return F.normalize(x, dim=1)


def blocks(fn, x, size=2048):
    return torch.cat([fn(h) for h in x.split(size)])


def sqmin(z, means, A=None):
    """Minimum squared distance to centers already transformed by A."""
    h = z if A is None else z @ A
    return (h.square().sum(1, keepdim=True) + means.square().sum(1) - 2 * h @ means.T).min(1)


def actscale(x, percentile):
    k = x.size(1) - round(x.size(1) * percentile / 100)
    top = x.topk(k, dim=1).values.sum(1, keepdim=True)
    return x * (x.sum(1, keepdim=True) / top).exp()


def pca(x, target):
    mean = x.mean(0)
    h = x - mean
    v, U = torch.linalg.eigh(h.T @ h / len(x))
    v = v.clamp_min(0).flip(0)
    q = int(torch.searchsorted(v.cumsum(0) / v.sum(), target)) + 1
    return mean, U[:, -q:], q


def kernel(x, B, g, hy=False):
    dot = x @ B.T
    dist = (x.square().sum(1, keepdim=True) + B.square().sum(1) - 2 * dot).clamp_min_(0)
    k = dist.mul_(-g).exp_()
    return (k + dot) * 0.5 if hy else k


REG = {
    "rn": (2048, "fc", "rn.pth", "ImageNet1K", "bilinear 256/224"),
    "timm": (768, "head", "timm.safetensors", "augreg IN21K ft IN1K", "bicubic 248/224 mean=sd=.5"),
    "swag": (
        768,
        "heads.head",
        "swag.pth",
        "SWAG E2E weak Instagram then IN1K, exposed",
        "bicubic 384",
    ),
    "conv": (
        1024,
        "classifier.2",
        "convnext_base-6075fbad.pth",
        "IN1K V1 ConvNeXt-B",
        "bilinear 232/224",
    ),
    "mobile": (
        1280,
        "classifier.1",
        "mobilenet_v2-b0353104.pth",
        "IN1K V1 MobileNetV2",
        "bilinear 256/224",
    ),
    "c100": (512, "fc", "best.ckpt", "OpenOOD CIFAR100 ResNet18 s0", "32 bilinear CIFAR100"),
}


def cache(a):
    assert a in REG
    return CACHE / a


def ckpt(a):
    return DATA / "weights" / REG[a][2]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def save(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, allow_nan=False))


def read(p):
    return json.loads(Path(p).read_text())


def load(a, s, k="z", dtype=torch.float32):
    return torch.tensor(
        np.load(cache(a) / s / (k + ".npy"), mmap_mode="r"), device="cuda", dtype=dtype
    )


def head(a):
    if a == "timm":
        from safetensors.torch import load_file

        d = load_file(str(ckpt(a)))
    else:
        d = torch.load(ckpt(a), map_location="cpu", weights_only=True)
    return tuple(d[REG[a][1] + "." + s].cuda().float() for s in ["weight", "bias"])


def source():
    return {
        p.name: sha(p)
        for p in [
            SRC / (n + ".py")
            for n in ("g3common", "spec_fit", "spec_eval", "v2spec", "g3base", "v2bnp")
        ]
    }


def signature(a, seed, mode):
    p = cache(a) / "train"
    return dict(
        arch=a,
        seed=seed,
        mode=mode,
        registry=REG[a],
        train={
            f: sha(p / f)
            for f in ["z.npy", "y.npy", "energy.npy", "pred.npy", "names.txt", "logits.npy"]
        },
        model=sha(ckpt(a)),
        code=source(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        device=torch.cuda.get_device_name(),
        protocol=sha(SRC / "g3protocol.json"),
    )


def partitions(y, C, seed):
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(y == i) for i in range(C)]
    assert sum(map(len, idx)) == len(y) and min(map(len, idx)) >= 3
    perm = [v[rng.random(len(v)).argsort()] for v in idx]
    return perm, [v[: 4 * len(v) // 5] for v in perm], [v[4 * len(v) // 5 :] for v in perm]


def tensor(x):
    return torch.as_tensor(x, device="cuda")


def fitcov(x, y, C):
    n = y.bincount(minlength=C)
    if n.min() == n.max():
        c = x[y.argsort(stable=True).view(C, -1)].mean(1)
    else:
        c = torch.stack([v.mean(0) for v in x[y.argsort(stable=True)].split(n.tolist())])
    r = x - c[y]
    v, U = torch.linalg.eigh(r.T @ r / len(x))
    assert v.min() > -1e-8
    return c, v.clamp_min(0), U


def proj(x, b, t, g):
    return blocks(lambda z: kernel(z, b, g) @ t, x)


def fitprec(x, y, C, log, q=None, labels=None, rho=None, canonical=False):
    c, v, u = fitcov(x, y, C)
    if q is not None:
        h = ((q - c[labels]) @ u).square().mean(0)
        losses = {}
        for r in [0.05, 0.1, 0.2]:
            w = v + v.mean() * r
            losses[r] = float(
                0.5 * ((h / w).sum() + w.log().sum() + len(v) * math.log(2 * math.pi))
            )
        rho = min(losses, key=losses.get)
        log["nll"] = losses
    tau = rho * v.mean()
    keep = v + tau > len(v) * torch.finfo(v.dtype).eps * v.max() if canonical else v + tau > 0
    a = u[:, keep] * (v[keep] + tau).rsqrt()
    log.update(
        tau=float(tau), rho=rho, deff=float((v[keep] / (v[keep] + tau)).sum()), rank=int(keep.sum())
    )
    return c @ a, a


def dist(z, prec):
    return blocks(lambda v: sqmin(v, *prec).values.clamp_min(0), z)


def headvals(z, l, W, b, cut, curve):
    return {
        "Energy": l.logsumexp(1),
        "ReAct": blocks(lambda h: F.linear(h.clamp_max(cut), W, b).logsumexp(1), z, 512),
        "RAS": blocks(
            lambda h: F.linear(
                torch.empty_like(h).scatter_(1, h.sort(1).indices, curve.expand_as(h)), W, b
            ).logsumexp(1),
            z,
            512,
        ),
    }


def moment(v):
    return [float(v.double().mean()), float(v.double().std(correction=0))]


def stage(a, seed, mode):
    return G / f"{a}-{seed}-{mode}"
