# Spectral-Precision RKHS Operators for Post-Hoc Out-of-Distribution Detection

**SpecKR-v2** scores a frozen classifier's features using two distances. One measures how far a query lies from its nearest class in a Nyström approximation of the kernel space. The other measures how much of the query lies outside that span. Higher scores indicate stronger evidence for the in-distribution (ID) classes.

## Method

1. **Select landmarks.** Normalize features to unit length and split the training set 80/20 within each class. CSB-Nys selects two correctly classified examples per class in ascending log-sum-exp order. The stratified random (SR) control takes the same quota from a seeded permutation without filtering predictions.
2. **Match capture.** Bisect the RBF coefficient $\gamma$ until the mean held-out squared projection norm, capped at one, reaches $\eta_0 = 0.98$. The Nyström map floors Gram eigenvalues at $10^{-6}$.
3. **Fit spectral precision.** Minimize held-out Gaussian negative log-likelihood over $\rho \in \{0.05, 0.1, 0.2\}$. For within-class eigenvalues $\lambda_i$, use Tikhonov weights $1/(\lambda_i + \rho\bar\lambda)$.
4. **Calibrate the orthogonal component.** For residual energy $e = \max(0,1-\|q\|^2)$ of a projected feature $q$, the Satterthwaite–Welch estimate is $\sigma_\perp^2 = \mathrm{Var}(e)/(2\mathbb{E}[e])$. Both moments use the held-out training split, independently of $\rho$.

Refit landmarks, class means and within-class covariance on all training rows with the selected settings. The ID score combines the two terms under one square root.

$$
s(q)=-\sqrt{\min_c (q-\mu_c)^\top(\Sigma_W+\rho\bar\lambda I)^{-1}(q-\mu_c)+e/\sigma_\perp^2}.
$$

## Installation and CPU quickstart

Run from the repository root with Python 3.11 or newer. The synthetic demo fits the detector and prints the capture, selected shrinkage and five query scores. It requires no downloads beyond the Python dependencies.

```bash
python -m pip install -r requirements.txt
python src/spec_eval.py --demo
python -m pytest -q tests/test_speckr_smoke.py
```

For your own features, pass a floating-point training matrix of shape `[N, D]`, zero-based labels `[N]`, classifier logits `[N, C]` and queries `[M, D]`. Each class needs at least two eligible landmarks in the fitting split. Use nondegenerate features so the residual moments can be estimated.

```python
import sys
sys.path.insert(0, "src")
from spec_fit import fit_features
from spec_eval import score_features

model = fit_features(train_features, labels, logits, rule="CSB", seed=40)
scores = score_features(model, query_features)
```

## ImageNet evaluation

The full experiment uses CUDA with BF16 support, local data and separately obtained classifier weights. Set `SPECKR_DATA_DIR` to change the default `./data` directory. For ResNet-50, prepare these inputs under that directory.

- `weights/rn.pth` contains the torchvision ResNet-50 state dictionary.
- `ILSVRC2012_img_train.tar` contains one tar per class. `ILSVRC2012_img_val.tar` contains the validation images. Provide `val_labels.txt` with one zero-based label per line in validation filename order, using lexicographically sorted training class IDs.
- `ood_imgnet/` contains one ZIP per split named `ssb_hard.zip`, `ninco.zip`, `inaturalist.zip`, `sun.zip`, `places.zip`, `texture.zip` and `openimage_o.zip`.

```bash
python src/prod_extract.py --arch rn --workers 8
python src/g3hash.py rn
python src/prod_eval_arch.py rn
python src/compute_recovery_attr.py rn
```

Extraction writes features under `cache/`. Evaluation writes reports and seed-40 scores under `results/prod/`. AUROC treats ID as positive. FPR95 counts OOD scores strictly above the ID score at zero-based sorted index `round(0.05 * N)`. Near and far summaries average datasets equally.

Full and deduplicated splits run by default. Optional OpenOOD subsets use `openood/<split>.txt` with one exact archive member name per line for `val` (45,000 images), `ssb_hard`, `ninco`, `inaturalist`, `texture` and `openimage_o`. The optional BNP and RMDS comparisons require CUDA Triton and an importable `bnp4ood` package (revision `d2822e526ac4a7bc34633091b86a3ab58544cd56`).

## Repository structure

| Location | Purpose |
| --- | --- |
| `src/spec_fit.py`, `src/spec_eval.py` | Train-only calibration, refitting and frozen scoring |
| `src/prod_extract.py`, `src/prod_eval_arch.py` | ImageNet feature extraction and streaming evaluation |
| `src/g3*.py`, `src/g3protocol.json` | Operators, data splits, hashing, baselines, bootstrap and protocol |
| `src/v2*.py` | Representation ablations and optional comparisons on balanced caches of 100 examples per class |
| `src/compute_recovery_attr.py` | False positives recovered relative to global PCA and class centroids |
| `tests/test_speckr_smoke.py` | CPU checks of Theorems 1–3, fitting, scoring, metrics and syntax |

## License

[MIT License](LICENSE). Copyright (c) 2026 The Authors.
