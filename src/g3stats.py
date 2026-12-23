"""Duplicate clustered paired Poisson bootstrap on the frozen seed-40 panel."""

import hashlib
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from g3data import measure, setup
from g3common import G, cache, digest, read, save, sha, stage, tensor
from scipy.stats import spearmanr
import gzip

PANEL = [
    "SW",
    "Linear",
    "KPCA-Nys",
    "KPCA-RFF",
    "SW.span",
    "Raw",
    "Maha++",
    "SR",
    "SCR",
    "SW+Energy",
    "Linear+Energy",
    "Energy",
]


def quant(x):
    return np.quantile(x, [0.025, 0.975, 0.05, 0.95], axis=0).tolist()


def boot(values, rows, clusters, near, far, reps=10000):
    # One row per replicate. Same random stream for every model and protocol.
    gen = torch.Generator(device="cuda").manual_seed(20261222)
    keys = list(values)
    datasets = [s for s in rows if s != "val"]
    o = np.concatenate([rows[s] for s in datasets])
    spans = np.cumsum([len(rows[s]) for s in datasets])
    idr = rows["val"]
    labels = tensor(clusters.astype(np.int64))
    maps = []
    for k in keys:
        x = values[k]
        order = idr[x[idr].argsort()]
        left, right = [np.searchsorted(x[order], x[o], side) for side in ("left", "right")]
        maps.append((labels[tensor(order)], tensor(left), tensor(right)))
    olab = labels[tensor(o)]
    sz = int(labels.max()) + 1
    allres = []

    def reduce(w):
        # Accumulate each dataset independently, including ties.
        return torch.stack(
            [
                z.sum(1, dtype=torch.float64)
                for z in w.split([len(rows[s]) for s in datasets], dim=1)
            ],
            1,
        )

    for start in range(0, reps, 128):
        b = min(128, reps - start)
        weights = torch.poisson(torch.ones((b, sz), device="cuda"), generator=gen)
        ow = weights.index_select(1, olab)
        den = reduce(ow)
        results = []
        for ilab, left, right in maps:
            cum = F.pad(weights.index_select(1, ilab).cumsum(1), (1, 0))
            n = cum[:, -1:]
            # ID-positive weighted ranks. A query exceeds the threshold iff its
            # strictly smaller ID mass exceeds the replicate index.
            lo = cum.index_select(1, left)
            hi = cum.index_select(1, right)
            auc = 1 - reduce(ow * (lo + hi)) / (2 * n * den)
            fpr = reduce(ow * (lo > torch.round(n.double() * 0.05))) / den
            results.append(torch.stack((auc, fpr), -1))
        allres.append(torch.stack(results, 1).cpu().numpy())
    z = np.concatenate(allres)
    assert np.isfinite(z).all()
    group = {s: z[:, :, j, :] for j, s in enumerate(datasets)}
    for g, ss in [("near", near), ("far", far)]:
        group[g] = z[:, :, [datasets.index(s) for s in ss]].mean(2)
    pairs = [("SW", k) for k in keys if k != "SW"] + [
        ("SW+Energy", k) for k in ["Energy", "Linear+Energy"]
    ]
    return {
        g: dict(
            ci={k: quant(arr[:, i]) for i, k in enumerate(keys)},
            paired={
                p + " vs " + q: quant(100 * (arr[:, keys.index(p)] - arr[:, keys.index(q)]))
                for p, q in pairs
            },
        )
        for g, arr in group.items()
    }


def aggregate(a):
    start = time.time()
    splits, masks, clusters, near, far = setup(a)
    keys = ["suite", "base"] + (["budget"] if a in ["rn", "timm"] else [])
    data = {}
    meta = {}
    for part in keys:
        stem = stage(a, 40, part)
        detail = read(stem.with_suffix(".json"))
        with np.load(stem.with_suffix(".npz")) as z:
            for k, v in z.items():
                assert hashlib.sha256(v.tobytes()).hexdigest() == detail["score_hashes"][k]
                data[k] = v
        meta[part] = detail
    panel = {
        k.replace("2000", "").replace("200", ""): v
        for k, v in data.items()
        if k.replace("2000", "").replace("200", "") in PANEL
    }
    assert set(panel) == set(PANEL), list(panel)
    bootstraps = {}
    for proto in ["full", "full-unique"] + ([] if a == "c100" else ["openood", "openood-unique"]):
        if proto not in masks:
            continue
        ms = masks[proto]
        f = far if not proto.startswith("openood") else ["inaturalist", "texture", "openimage_o"]
        bootstraps[proto] = boot(panel, ms, clusters, near, f)
        print(a, proto, "bootstrap", time.time() - start, flush=True)
    # Secondary sensitivity. ID classes, OOD content clusters; merge ID classes
    # connected by the same image rather than separating a duplicate.
    y = np.load(cache(a) / "val" / "y.npy")
    cl = clusters.copy()
    for h in np.unique(y):
        ix = np.flatnonzero(y == h)
        cl[np.isin(cl, cl[ix])] = cl[ix[0]]
    cl = np.unique(cl, return_inverse=True)[1]
    bootstraps["IDclass"] = boot(panel, masks["full"], cl, near, far)
    save(
        G / (a + "-bootstrap.json"),
        dict(
            intervals=bootstraps,
            seconds=time.time() - start,
            peak=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def points(a, seeds):
    splits, ms, cl, n, f = setup(a)
    result = dict(
        sizes={p: {k: len(v) for k, v in rows.items()} for p, rows in ms.items()},
        seeds={},
        meta={},
        files={},
        manifest=read(G / (a + ".manifest")),
    )
    for seed in seeds:
        stats = {}
        for part in ["suite", "base", "budget"]:
            stem = stage(a, seed, part)
            p = stem.with_suffix(".json")
            if not p.exists():
                assert part != "suite"
                continue
            rec = read(p)
            assert rec["inputs"] == digest(result["manifest"])
            rec["partition_hash"] = digest([rec["fit"], rec["hold"]])
            for k in ["fit", "hold"]:
                del rec[k]
            result["meta"][p.stem] = rec
            result["files"][p.name] = sha(p)
            q = stem.with_suffix(".npz")
            result["files"][q.name] = sha(q)
            with np.load(q) as scores:
                for k, v in scores.items():
                    assert rec["score_hashes"][k] == hashlib.sha256(v.tobytes()).hexdigest()
                    stats[k] = measure(v, ms, n, f)
        if seed > 40:
            for k in result["seeds"][40]:
                if (
                    k not in stats
                    and k
                    in ["KPCA-Nys", "KPCA-P90", "ActSub", "NCI", "KNN", "GradPCA", "SCALE", "ViM"]
                    or (seed > 40 and k.startswith(("BNP-", "RMDS-")))
                ):
                    stats[k] = result["seeds"][40][k]
        result["seeds"][seed] = stats
        print(a, seed, len(stats), flush=True)
    result["content_hashes"] = {s: sha(G / a / (s + ".sha")) for s in ["train"] + list(splits)}
    result["names"] = (cache(a) / "train" / "names.txt").read_text().splitlines()
    result["bootstrap"] = read(G / (a + "-bootstrap.json"))
    with gzip.open(G / (a + "-report.gz"), "wt") as file:
        json.dump(result, file, allow_nan=False)


if __name__ == "__main__":
    a, mode = sys.argv[1:3]
    if mode == "boot":
        aggregate(a)
    if mode == "points":
        points(a, [40] if a in ["rn", "timm"] else range(40, 45))
