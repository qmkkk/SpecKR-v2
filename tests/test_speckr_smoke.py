"""Numerical checks of the three identities and the public feature interface."""

import py_compile
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from g3common import dist, fitcov, fitprec, normalize, partitions, pca, proj
from prod_eval_arch import select_landmarks, mapping_nystrom
from spec_fit import calibrate_residual, fit_features, landmarks
from spec_eval import score_features
from g3data import measure

DT = torch.float64


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def sample():
    gen = torch.Generator().manual_seed(17)
    y = torch.repeat_interleave(torch.arange(4), torch.tensor([15, 18, 22, 25]))
    mu = torch.randn(4, 9, generator=gen, dtype=DT)
    x = mu[y] + 0.45 * torch.randn(len(y), 9, generator=gen, dtype=DT)
    logits = 4 * torch.nn.functional.one_hot(y, 4) + torch.rand(len(y), 4, generator=gen, dtype=DT)
    return x, y, logits


def test_theorem1_scatter_and_variance_retention():
    x, y, _ = sample()
    x = normalize(x)
    centers, v, u = fitcov(x, y, 4)
    within = (u * v) @ u.T
    offsets = centers - x.mean(0)
    between = (offsets.T * y.bincount()) @ offsets / len(x)
    h = x - x.mean(0)
    total = h.T @ h / len(x)
    torch.testing.assert_close(total, within + between)
    _, basis, k = pca(x, 0.90)
    P = basis @ basis.T

    def retention(cov):
        return torch.trace(P @ cov) / torch.trace(cov)

    alpha = between.trace() / total.trace()
    eta = retention(total)
    torch.testing.assert_close(eta, (1 - alpha) * retention(within) + alpha * retention(between))
    spectrum = torch.linalg.eigvalsh(total).flip(0)
    torch.testing.assert_close(eta, spectrum[:k].sum() / spectrum.sum())
    assert eta >= 0.9 and spectrum[: k - 1].sum() < 0.9 * spectrum.sum()
    residual = x - centers[y]
    retained = (residual @ basis).square().sum() / residual.square().sum()
    torch.testing.assert_close(retained, (eta - alpha * retention(between)) / (1 - alpha))


def test_theorem2_block_precision_and_orthogonal_scale():
    x, y, _ = sample()
    x = normalize(x)
    U = torch.linalg.qr(x[:9].T).Q
    V, R = U[:, :6], U[:, 6:]
    f = x @ V
    centers = torch.stack([f[y == i].mean(0) for i in range(4)])
    residual = f - centers[y]
    cov = residual.T @ residual / len(x)
    z = normalize(x.roll(1, 1))
    q = z @ V
    energy = (z @ R).square().sum(1)
    expected = energy.var(correction=0) / (2 * energy.mean())
    scales = []
    distances = []
    for rho in (0.05, 0.1, 0.2):
        info = {}
        prec = fitprec(f, y, 4, info, rho=rho)
        e, sigma2 = calibrate_residual(q, info)
        scales.append(sigma2)
        torch.testing.assert_close(e, energy)
        assert sigma2 == pytest.approx(float(expected), rel=1e-12)
        assert 2 * info["rhat"] * sigma2**2 == pytest.approx(float(energy.var(correction=0)))
        ridge = rho * cov.trace() / len(cov)
        block = V @ (cov + ridge * torch.eye(6, dtype=DT)) @ V.T + sigma2 * (R @ R.T)
        precision = torch.linalg.inv(block)
        a = V @ prec[1]
        torch.testing.assert_close(precision, a @ a.T + R @ R.T / sigma2)
        delta = z[:, None, :] - centers @ V.T
        direct = ((delta @ precision) * delta).sum(-1).amin(1)
        distances.append(dist(q, prec))
        torch.testing.assert_close(direct, distances[-1] + e / sigma2)
    assert len(set(scales)) == 1
    assert not torch.allclose(distances[0], distances[-1])


@pytest.mark.parametrize("rule", ["CSB", "SR"])
def test_theorem3_no_starvation(rule):
    x, y, logits = sample()
    y = y.numpy()
    pred = y.copy()
    energy = logits.logsumexp(1).numpy()
    for seed in range(40, 45):
        full, train, _ = partitions(y, 4, seed)
        pred = y.copy()
        for ids in train:
            pred[ids[0]] = (y[ids[0]] + 1) % 4
        for rows in (train, full):
            for budget in (4, 8, 11):
                args = (rows, rule, budget, seed, pred, y, energy, x)
                sel = landmarks(*args)
                np.testing.assert_array_equal(sel, select_landmarks(*args))
                counts = np.bincount(y[sel], minlength=4)
                assert len(set(sel)) == budget
                assert counts.min() >= 1 and np.ptp(counts) <= 1
                for i, row in enumerate(rows):
                    if rule == "CSB":
                        row = row[pred[row] == i]
                        row = row[np.argsort(energy[row], kind="stable")]
                    np.testing.assert_array_equal(sel[y[sel] == i], row[: counts[i]])
    pred[y == 1] = 0
    if rule == "CSB":
        with pytest.raises(ValueError, match="class 1"):
            landmarks(full, rule, 8, 40, pred, y, energy, x)


@pytest.mark.parametrize("rule", ["CSB", "SR"])
def test_train_refit_score(rule):
    x, y, logits = sample()
    model = fit_features(x, y, logits, rule)
    cv = model["cv"]
    assert cv["capture"] == pytest.approx(0.98, abs=1e-7)
    assert cv["rho"] == model["refit"]["rho"] == min(cv["nll"], key=cv["nll"].get)
    b = model["B"]
    t = mapping_nystrom(b, model["gamma"], {})
    f = proj(normalize(x), b, t, model["gamma"])
    query = x[:7].roll(2, 1)
    q = proj(normalize(query), b, t, model["gamma"])
    centers = torch.stack([f[y == i].mean(0) for i in range(4)])
    residual = f - centers[y]
    cov = residual.T @ residual / len(f)
    inverse = torch.linalg.inv(cov + model["refit"]["tau"] * torch.eye(len(b), dtype=DT))
    delta = q[:, None, :] - centers
    expected = ((delta @ inverse) * delta).sum(-1).amin(1) + (1 - q.square().sum(1)).clamp_min(
        0
    ) / cv["sigma2"]
    torch.testing.assert_close(score_features(model, query), -expected.sqrt())


def test_python_sources_compile():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for i, path in enumerate(ROOT.rglob("*.py")):
            if any(part in {".venv", "venv", ".git"} for part in path.relative_to(ROOT).parts):
                continue
            py_compile.compile(str(path), cfile=str(Path(tmp) / f"{i}.pyc"), doraise=True)


def test_metrics_use_id_positive_ranks_and_strict_threshold():
    ids = np.arange(20, dtype=float)
    near = np.array([0.0, 1.0, 2.0, 20.0])
    far = np.array([-2.0, -1.0])
    scores = np.concatenate([ids, near, far])
    rows = {"val": np.arange(20), "a": np.arange(20, 24), "b": np.arange(24, 26)}
    result = measure(scores, {"full": rows}, ["a"], ["b"])["full"]
    margins = ids[:, None] - near
    auc = (margins > 0).mean() + 0.5 * (margins == 0).mean()
    assert result["threshold"] == 1
    assert result["near"] == pytest.approx([auc, 0.5])
    assert result["far"] == [1.0, 0.0]
