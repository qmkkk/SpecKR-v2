"""Index SHA-256 image content for split deduplication and paired resampling."""

import argparse
import collections
import hashlib
import tarfile
import zipfile
from g3common import ARCHES, DATA, G, TEST, cache, ckpt, save, sha


def images(split):
    from prod_extract import TRAIN, VAL, index, zip_names

    if split == "train":
        with TRAIN.open("rb") as f:
            for _, offset, _ in index():
                f.seek(offset)
                with tarfile.open(fileobj=f, mode="r|") as tar:
                    for row in tar:
                        if row.name.lower().endswith((".jpeg", ".jpg")):
                            yield row.name, tar.extractfile(row).read()
    elif split == "val":
        with tarfile.open(VAL, "r|") as tar:
            for row in tar:
                if row.name.endswith(".JPEG"):
                    yield row.name, tar.extractfile(row).read()
    else:
        with zipfile.ZipFile(DATA / "ood_imgnet" / (split + ".zip")) as z:
            for name in zip_names(z):
                yield name, z.read(name)


def build(arch):
    out = G / arch
    out.mkdir(parents=True, exist_ok=True)
    p = cache(arch)
    splits = {}
    files = {}
    hist = {}
    for s in ["train"] + TEST:
        names = (p / s / "names.txt").read_text().splitlines()
        vals = {name: hashlib.sha256(b).hexdigest() for name, b in images(s)}
        if len(names) != len(vals) or set(names) != vals.keys():
            raise ValueError(f"Archive and cache differ for {s}")
        (out / (s + ".sha")).write_text("".join(vals[n] + " " + n + "\n" for n in names))
        hist[s] = collections.Counter(vals.values())
        if s != "train":
            splits[s] = len(names)
            for k in ("names.txt", "z.npy", "logits.npy", "y.npy"):
                files[s + "/" + k] = sha(p / s / k)
        print(s, len(names), "duplicates", len(names) - len(hist[s]), flush=True)
    cross = {
        s + "+" + t: len(hist[s].keys() & hist[t].keys())
        for i, s in enumerate(splits)
        for t in list(splits)[i + 1 :]
    }
    save(
        G / (arch + ".manifest"),
        dict(splits=splits, files=files, model=sha(ckpt(arch)), overlap=cross),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=ARCHES)
    build(parser.parse_args().arch)
