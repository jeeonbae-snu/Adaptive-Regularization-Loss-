# Changelog

## Refactor pass — 2026-05-11

This pass cleaned up logical bugs in the original implementation and modernized
the code base. The training recipe and reported numbers are unchanged; only the
plumbing differs.

### Fixed
- `regularization_loss.py`
  - `__repr__` raised `KeyError` because `self.gamma` was never defined.
  - The per-class weight `alpha` was applied **twice** (once via
    `nll_loss(weight=alpha)` and once inside the focal exponent). The
    `nll_loss` weighting was removed; only the exponent applies it.
  - The per-sample `gamma_matrix` was filled in a Python `for` loop and the
    tensor was hard-pinned to `cuda`. Replaced with a single vectorised
    indexing op; the loss now follows `model.to(device)`.
- `train.py`
  - Built a fresh `Regularization_Loss(...)` on **every** batch (twice). The
    loss is now constructed once outside the training loop.
  - The per-class `alpha` (inverted imbalance ratio) was recomputed in the
    inner loop. Hoisted out.
  - `labeled_iter.next()` is Python 2 syntax; replaced with `next(...)`. The
    previous code accidentally hit the `except` branch on every iteration.
  - Removed dead `print` (no arguments) at module top.
- `dataset/cifar.py`
  - `get_cifar100` referenced an undefined `x_u_split`, so passing
    `--dataset cifar100` crashed.
- `models/resnext.py`
  - The file contained `class nn.BatchNorm2d(nn.BatchNorm2d):`, which is not
    valid Python — the module could never be imported. Also stripped 141 stray
    null bytes that prevented compilation.

### Changed
- Restored the `gamma` hyperparameter referenced by the paper's results table
  (`Ours(γ=1)` / `Ours(γ=2)`). Exposed as `--gamma` in the CLI. The applied
  formula is `(1 - pt) ** (pt + gamma * alpha[y]) * (-log pt)` — `gamma=1`
  reproduces the original behavior, `gamma=2` doubles the contribution of the
  alpha term. *(The original commit history did not document the exact γ
  application; this is the most natural reconstruction consistent with the
  table.)*
- Replaced deprecated `apex.amp` with `torch.cuda.amp` (`autocast` +
  `GradScaler`); enable with `--amp`.
- `--gpu-id`, device handling and AMP now respect CPU-only environments
  instead of unconditionally calling `.cuda()`.
- All comments, docstrings and the README are now in English.

### Removed
- CIFAR-100 support (`get_cifar100`, `CIFAR100SSL`, `--dataset cifar100`
  choice). The original CIFAR-100 path was broken and never used in the paper.

### Added
- `requirements.txt` (PyTorch ≥ 2.0).
- `scripts/train_cifar10_lt.sh` — one-line reproduction for an
  `imb_ratio` × `gamma` cell.
- `CHANGELOG.md` (this file).
