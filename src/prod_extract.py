"""Extract ImageNet and OOD features from local archives with frozen classifiers."""

import argparse
import io
import json
import os
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torchvision as tv
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from g3common import ARCHES, CACHE, DATA, REG, TEST, ckpt, sync
from types import SimpleNamespace

ImageFile.LOAD_TRUNCATED_IMAGES = True
TRAIN = DATA / "ILSVRC2012_img_train.tar"
VAL = DATA / "ILSVRC2012_img_val.tar"


def index():
    """Map lexicographically sorted WordNet IDs to nested tar offsets."""
    with tarfile.open(TRAIN, "r:") as tar:
        rows = sorted(
            (Path(x.name).stem, x.offset_data, x.size)
            for x in tar
            if x.isfile() and x.name.endswith(".tar")
        )
    if len(rows) != 1000:
        raise ValueError("Expected 1,000 class archives")
    return rows


def labels():
    y = np.loadtxt(DATA / "val_labels.txt", dtype=np.int64)
    if y.shape != (50000,) or y.min() != 0 or y.max() != 999:
        raise ValueError("Expected 50,000 zero-based class indices in validation filename order")
    return y


def zip_names(z):
    return sorted(
        n
        for n in z.namelist()
        if n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"))
        and not Path(n).name.startswith(".")
        and "__MACOSX" not in n
    )


def make_transform(arch: str):
    T = tv.transforms
    if arch in ("rn", "mobile"):
        return T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BILINEAR),
                T.CenterCrop(224),
                T.PILToTensor(),
            ]
        )
    if arch == "conv":
        return T.Compose(
            [
                T.Resize(232, interpolation=T.InterpolationMode.BILINEAR),
                T.CenterCrop(224),
                T.PILToTensor(),
            ]
        )
    if arch == "timm":
        return T.Compose(
            [
                T.Resize(248, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(224),
                T.PILToTensor(),
            ]
        )
    if arch == "swag":
        return T.Compose(
            [
                T.Resize(384, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(384),
                T.PILToTensor(),
            ]
        )
    raise ValueError(arch)


def load_model(arch: str):
    if arch == "rn":
        net = tv.models.resnet50()
        net.load_state_dict(torch.load(ckpt("rn"), map_location="cpu", weights_only=True))
        head = net.fc
    elif arch == "mobile":
        net = tv.models.mobilenet_v2()
        net.load_state_dict(torch.load(ckpt("mobile"), map_location="cpu", weights_only=True))
        head = net.classifier[1]
    elif arch == "conv":
        net = tv.models.convnext_base()
        net.load_state_dict(torch.load(ckpt("conv"), map_location="cpu", weights_only=True))
        head = net.classifier[2]
    elif arch == "timm":
        import timm

        net = timm.create_model(
            "vit_base_patch16_224.augreg_in21k_ft_in1k", checkpoint_path=str(ckpt("timm"))
        )
        head = net.head
    elif arch == "swag":
        net = tv.models.vit_b_16(image_size=384)
        net.load_state_dict(torch.load(ckpt("swag"), map_location="cpu", weights_only=True))
        head = net.heads.head
    else:
        raise ValueError(arch)
    buf = []
    head.register_forward_pre_hook(lambda m, x: buf.append(x[0]))
    net = net.eval().cuda()
    if arch in ("rn", "mobile", "conv"):
        net = net.to(memory_format=torch.channels_last)
    return net, buf


class FullTrainStream(IterableDataset):
    """Stream all 1,281,167 official ILSVRC2012 training images from nested tar."""

    def __init__(self, arch1: str, arch2: str = None):
        self.rows = index()
        self.n = 1281167
        self.t1 = make_transform(arch1)
        self.same = (arch2 is not None) and (set((arch1, arch2)) == {"rn", "mobile"})
        self.t2 = None if (arch2 is None or self.same) else make_transform(arch2)
        self.has2 = arch2 is not None

    def __iter__(self):
        w = get_worker_info() or SimpleNamespace(id=0, num_workers=1)
        with open(TRAIN, "rb", buffering=2 * 1024**2) as fp:
            for cls_id in range(w.id, 1000, w.num_workers):
                _, start, _ = self.rows[cls_id]
                fp.seek(start)
                with tarfile.open(fileobj=fp, mode="r|", bufsize=2 * 1024**2) as tar:
                    for x in tar:
                        if not x.name.lower().endswith((".jpeg", ".jpg")):
                            continue
                        b = tar.extractfile(x).read()
                        with Image.open(io.BytesIO(b)) as im:
                            rgb = im.convert("RGB")
                            x1 = self.t1(rgb)
                            if self.t2 is not None:
                                yield x1, self.t2(rgb), cls_id, x.name
                            else:
                                yield x1, cls_id, x.name


class EvalSplitStream(IterableDataset):
    """Stream val or OOD split for a single arch."""

    def __init__(self, split: str, arch: str):
        self.split = split
        self.t = make_transform(arch)
        if split == "val":
            self.y = labels()
            self.n = 50000
            with tarfile.open(VAL, "r|", bufsize=4 * 1024**2) as tar:
                self.images = [
                    (x.name, tar.extractfile(x).read()) for x in tar if x.name.endswith(".JPEG")
                ]
            assert len(self.images) == 50000
        else:
            self.path = DATA / "ood_imgnet" / (split + ".zip")
            with zipfile.ZipFile(self.path) as z:
                self.names = zip_names(z)
            self.n = len(self.names)

    def __iter__(self):
        w = get_worker_info() or SimpleNamespace(id=0, num_workers=1)
        if self.split == "val":
            for i in range(w.id, self.n, w.num_workers):
                name, b = self.images[i]
                with Image.open(io.BytesIO(b)) as im:
                    yield self.t(im.convert("RGB")), self.y[int(name[-13:-5]) - 1], name
        else:
            with zipfile.ZipFile(self.path) as z:
                for name in self.names[w.id :: w.num_workers]:
                    with Image.open(io.BytesIO(z.read(name))) as im:
                        yield self.t(im.convert("RGB")), -1, name


def norm_stats(arch: str):
    mean, std = (
        ([0.5] * 3, [0.5] * 3) if arch == "timm" else ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    )
    return (
        torch.tensor(mean, device="cuda", dtype=torch.float32)[None, :, None, None],
        torch.tensor(std, device="cuda", dtype=torch.float32)[None, :, None, None],
    )


@torch.inference_mode()
def extract_train_pair(arches: list[str], batch: int, workers: int):
    todo = [a for a in arches if not (CACHE / a / "train" / "info.json").exists()]
    if not todo:
        print(f"[SKIP] train already extracted for {arches}", flush=True)
        return
    arches = todo
    print(f"[EXTRACT-1.28M] {arches} batch={batch} workers={workers}", flush=True)
    t0 = sync()
    models = {a: load_model(a) for a in arches}
    stats = {a: norm_stats(a) for a in arches}
    n_tot = 1281167
    cols = {}
    for a in arches:
        p = CACHE / a / "train"
        p.mkdir(parents=True, exist_ok=True)
        cols[a] = dict(
            z=np.empty((n_tot, REG[a][0]), dtype=np.float16),
            logits=np.empty((n_tot, 1000), dtype=np.float16),
            y=np.empty(n_tot, dtype=np.int32),
            energy=np.empty(n_tot, dtype=np.float32),
            pred=np.empty(n_tot, dtype=np.int32),
        )
    ds = FullTrainStream(arches[0], arches[1] if len(arches) > 1 else None)
    loader = DataLoader(
        ds,
        batch_size=batch,
        num_workers=workers,
        pin_memory=True,
        prefetch_factor=2 if workers else None,
        in_order=False,
    )
    names = []
    pos = 0
    fwd_s = {a: 0.0 for a in arches}
    correct = {a: 0 for a in arches}
    torch.cuda.reset_peak_memory_stats()

    def run_fwd(a, pix, y_cpu, sl):
        net, buf = models[a]
        mu, sd = stats[a]
        ts = sync()
        x = (pix.cuda(non_blocking=True).float() / 255.0 - mu) / sd
        if a in ("rn", "mobile", "conv"):
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = net(x).float()
        z = buf.pop()
        pr = l.argmax(1)
        en = l.logsumexp(1)
        cols[a]["z"][sl] = z.half().cpu().numpy()
        cols[a]["logits"][sl] = l.half().cpu().numpy()
        cols[a]["y"][sl] = y_cpu.numpy()
        cols[a]["energy"][sl] = en.cpu().numpy()
        cols[a]["pred"][sl] = pr.cpu().numpy()
        correct[a] += int((pr.cpu() == y_cpu).sum().item())
        fwd_s[a] += sync() - ts

    for batch_tup in loader:
        if ds.t2 is not None:
            x1, x2, y_b, nm = batch_tup
            bs = len(y_b)
            sl = slice(pos, pos + bs)
            run_fwd(arches[0], x1, y_b, sl)
            run_fwd(arches[1], x2, y_b, sl)
        else:
            x1, y_b, nm = batch_tup
            bs = len(y_b)
            sl = slice(pos, pos + bs)
            for a in arches:
                run_fwd(a, x1, y_b, sl)
        names.extend(nm)
        pos += bs
        if pos % 100000 < bs or pos == n_tot:
            el = sync() - t0
            accs = " ".join(f"{a}={correct[a]/pos*100:.2f}%" for a in arches)
            print(f"  train {pos:,}/{n_tot:,} ({pos/el:.0f} img/s, {el:.1f}s) | {accs}", flush=True)

    assert pos == n_tot, f"Expected {n_tot}, got {pos}"
    elapsed = sync() - t0
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    for a in arches:
        p = CACHE / a / "train"
        for k, v in cols[a].items():
            assert np.isfinite(v).all(), f"{a} {k} non-finite"
            np.save(p / f"{k}.npy", v)
        (p / "names.txt").write_text("\n".join(names) + "\n")
        info = dict(
            n=n_tot,
            top1=float(correct[a] / n_tot),
            seconds=elapsed,
            forward_s=fwd_s[a],
            img_per_s=float(n_tot / elapsed),
            peak_MiB=peak_mib,
            batch=batch,
            workers=workers,
            amp="bf16",
        )
        (p / "info.json").write_text(json.dumps(info))
        print(f"[SAVED] {p} top1={info['top1']*100:.2f}% {info['img_per_s']:.0f} img/s", flush=True)
    del models, cols
    torch.cuda.empty_cache()


@torch.inference_mode()
def extract_eval_splits(arch: str, batch: int, workers: int):
    """Extract ID validation and OOD splits in a common archive order."""
    net, buf = load_model(arch)
    mu, sd = norm_stats(arch)
    for split in TEST:
        p = CACHE / arch / split
        if (p / "info.json").exists():
            continue
        t0 = sync()
        p.mkdir(parents=True, exist_ok=True)
        ds = EvalSplitStream(split, arch)
        order = [name for name, _ in ds.images] if split == "val" else ds.names
        idx_map = {n: i for i, n in enumerate(order)}
        assert ds.n == len(order)
        cols = dict(
            z=np.empty((ds.n, REG[arch][0]), dtype=np.float16),
            logits=np.empty((ds.n, 1000), dtype=np.float16),
            y=np.empty(ds.n, dtype=np.int32),
            energy=np.empty(ds.n, dtype=np.float32),
            pred=np.empty(ds.n, dtype=np.int32),
        )
        seen = set()
        loader = DataLoader(
            ds,
            batch_size=batch,
            num_workers=workers,
            pin_memory=True,
            prefetch_factor=2 if workers else None,
            in_order=False,
        )
        for pix, y_b, nm in loader:
            ix = [idx_map[v] for v in nm]
            seen.update(ix)
            x = (pix.cuda(non_blocking=True).float() / 255.0 - mu) / sd
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l = net(x).float()
            z = buf.pop()
            cols["z"][ix] = z.half().cpu().numpy()
            cols["logits"][ix] = l.half().cpu().numpy()
            cols["y"][ix] = y_b.numpy()
            cols["energy"][ix] = l.logsumexp(1).cpu().numpy()
            cols["pred"][ix] = l.argmax(1).cpu().numpy()
        assert len(seen) == ds.n
        for k, v in cols.items():
            assert np.isfinite(v).all()
            np.save(p / f"{k}.npy", v)
        (p / "names.txt").write_text("\n".join(order) + "\n")
        info = dict(
            n=ds.n,
            top1=float((cols["pred"] == cols["y"]).mean()) if split == "val" else None,
            seconds=sync() - t0,
        )
        (p / "info.json").write_text(json.dumps(info))
        print(
            f"  [EVAL-EXT] {arch} {split} n={ds.n} {info['seconds']:.1f}s top1={info['top1']}",
            flush=True,
        )
    del net
    torch.cuda.empty_cache()


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--arch", choices=ARCHES)
    group.add_argument("--pair", choices=["rn_mobile", "conv_timm", "swag"])
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    pairs = {"rn_mobile": ["rn", "mobile"], "conv_timm": ["conv", "timm"], "swag": ["swag"]}
    arches = pairs[args.pair] if args.pair else [args.arch]
    batch = min(
        {"rn": 1024, "mobile": 1024, "conv": 512, "timm": 512, "swag": 256}[a] for a in arches
    )
    extract_train_pair(arches, batch, args.workers)
    for arch in arches:
        extract_eval_splits(arch, batch, args.workers)


if __name__ == "__main__":
    main()
