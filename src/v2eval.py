"""Evaluate representation ablations on the cached ID and OOD splits."""

import argparse
from scipy.stats import rankdata
from g3common import G, TEST, cache, hashlib, np, read, save
from g3data import setup, measure
from v2spec import DEV, PRIMARY, REPS


def stats(x):
    return dict(mean=float(x.mean()), sd=float(x.std()), min=float(x.min()), max=float(x.max()))


NEAR = ["ssb_hard", "ninco"]
FAR = ["inaturalist", "sun", "places", "texture"]


def diagnostics(p, w):
    result = {}
    for k, sets in {**{s: [s] for s in TEST}, "near": NEAR, "far": FAR}.items():
        u, v = [np.concatenate([x[s] for s in sets]) for x in [p, w]]
        c = np.corrcoef([rankdata(h) for h in [u + v, u, v]])
        result[k] = dict(
            par2=stats(u),
            perp2=stats(v),
            sd_ratio=float(v.std() / u.std()),
            full_par=float(c[0, 1]),
            full_perp=float(c[0, 2]),
            share=float((v / (u + v)).mean()),
        )
    return result


def run(a):
    splits, masks, _, near, far = setup(a)
    pre = str(G / f"v2_{a}_")

    def info(k):
        return read(pre + k + ".json")

    def rowset(v):
        return {k: v[ix] for k, ix in masks["full"].items()}

    raw = {}
    models = {}
    comp = {}
    for mode in ("raw", "L2", "auto"):
        path = G / f"v2_{a}_BNP-{mode}.npz"
        if path.exists():
            with np.load(path) as data:
                raw.update(dict(data))
    split = info("split")
    y, pred = [np.load(cache(a) / "train" / (f + ".npy")) for f in ("y", "pred")]
    assert np.all(np.bincount(y[split["hold"]]) == 20)
    for part in ["cv", "full"]:
        for sel in split[part].values():
            assert (
                len(set(sel)) == 2000
                and np.all(np.bincount(y[sel]) == 2)
                and np.all(y[sel] == pred[sel])
            )
            if part == "cv":
                assert not set(sel).intersection(split["hold"])
    for rep in REPS:
        models[rep] = rec = info(rep)
        with np.load(pre + rep + ".npz") as data:
            for k in data:
                if k.endswith("2"):
                    continue
                key = rep + "-" + k.replace("/", "-")
                raw[key] = data[k]
            for tag, m in rec["models"].items():
                key = rep + "-" + tag
                rec80 = m["cv"]
                assert float(min(rec80["nll"], key=rec80["nll"].get)) == m["refit"]["rho"]
                p, w = data[tag + "/par2"], data[tag + "/perp2"]
                assert np.allclose(p + w, raw[key + "-SW"] ** 2, rtol=1e-12)
                assert np.allclose(raw[key + "-RelSW"], raw[key + "-Rel"] - w)
                assert abs(rec80["mu"] / rec80["sigma2"] - rec80["rhat"]) < 1e-8
                comp[key] = diagnostics(rowset(p), rowset(w))

    metrics = {}
    hashes = {}
    for k, v in raw.items():
        assert v.shape == (sum(splits.values()),) and np.isfinite(v).all()
        hashes[k] = hashlib.sha256(v.tobytes()).hexdigest()
        rows = measure(v, masks, near, far)
        metrics[k] = {
            proto: {
                s: dict(auroc=d[0], fpr95=d[1]) for s, d in scores.items() if isinstance(d, list)
            }
            for proto, scores in rows.items()
        }
    paired = {}
    for rep, rec in models.items():
        for tag in rec["models"]:
            for kernel, linear in [
                ("SW", "CV"),
                ("span", "CV"),
                ("Hetero", "Hetero"),
                ("Rel", "RMD"),
                ("RelSW", "RMD"),
            ]:
                k = rep + "-" + tag + "-" + kernel
                ref = rep + "-" + linear
                paired[k] = dict(
                    control=ref,
                    delta={
                        proto: {
                            s: {m: row[m] - metrics[ref][proto][s][m] for m in ["auroc", "fpr95"]}
                            for s, row in rows.items()
                        }
                        for proto, rows in metrics[k].items()
                    },
                )

    save(
        pre + "metrics.json",
        dict(
            primary=PRIMARY,
            models=models,
            components=comp,
            scores=metrics,
            sha256_arrays=hashes,
            paired=paired,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=DEV)
    run(parser.parse_args().arch)
