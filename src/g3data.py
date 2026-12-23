"""Evaluation splits, content-based deduplication and ID-positive metrics."""

import numpy as np
from g3common import DATA, G, cache, read


def groups(a):
    return (
        (["cifar10", "tin"], ["svhn", "texture", "places365", "mnist"])
        if a == "c100"
        else (["ssb_hard", "ninco"], ["inaturalist", "sun", "places", "texture"])
    )


def setup(a):
    p = cache(a)
    splits = read(G / (a + ".manifest"))["splits"]
    off = 0
    ids = {}
    names = {}
    shaidx = {}
    allhash = []
    for s in ["train"] + list(splits):
        names[s] = (p / s / "names.txt").read_text().splitlines()
        h = {k[65:]: k[:64] for k in (G / a / (s + ".sha")).read_text().splitlines()}
        assert len(names[s]) == len(h) == len(set(names[s]))
        shaidx[s] = [h[v] for v in names[s]]
        if s == "train":
            continue
        ids[s] = np.arange(off, off + splits[s])
        off += splits[s]
        allhash.extend(shaidx[s])
    hashes = np.array(allhash)
    masks = {"full": ids}
    subset = DATA / "openood"
    if a != "c100" and subset.is_dir():
        rows = {}
        for s in ("val", *groups(a)[0], "inaturalist", "texture", "openimage_o"):
            wanted = set((subset / (s + ".txt")).read_text().splitlines())
            take = np.array([n in wanted for n in names[s]])
            if take.sum() != len(wanted) or not wanted:
                raise ValueError(f"Missing or unmatched subset names for {s}")
            rows[s] = ids[s][take]
        masks["openood"] = rows
        masks["id45"] = {**ids, "val": masks["openood"]["val"]}
        assert len(masks["openood"]["val"]) == 45000
    for proto, rows in list(masks.items()):
        seen = set(shaidx["train"])
        keep = {}
        for s in sorted(
            rows, key=lambda s: ["val", "ninco"].index(s) if s in ("val", "ninco") else 2
        ):
            selection = []
            for i in rows[s]:
                if hashes[i] not in seen:
                    selection.append(i)
                seen.add(hashes[i])
            keep[s] = np.array(selection)
        masks[proto + "-unique"] = keep
    n, f = groups(a)
    return splits, masks, np.unique(hashes, return_inverse=True)[1], n, f


def measure(x, masks, n, f):
    result = {}
    for proto, rows in masks.items():
        idv = np.sort(x[rows["val"]])
        t = idv[round(0.05 * len(idv))]
        d = {}
        for s, r in rows.items():
            if s == "val":
                continue
            v = x[r]
            auc = 1 - (
                np.searchsorted(idv, v, "left") + np.searchsorted(idv, v, "right")
            ).mean() / (2 * len(idv))
            d[s] = [float(auc), float(np.mean(v > t))]
        for k, ss in [
            ("near", n),
            (
                "far",
                ["inaturalist", "texture", "openimage_o"] if proto.startswith("openood") else f,
            ),
        ]:
            d[k] = np.mean([d[s] for s in ss], axis=0).tolist()
        d["tpr"] = float(np.mean(idv > t))
        d["threshold"] = float(t)
        result[proto] = d
    return result
