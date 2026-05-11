# Adaptive Regularization Loss for Class-Imbalanced Semi-Supervised Learning

A clean, modernized re-implementation of:

> **Adaptive Regularization Loss for Improving Quality of Pseudo-label in Class
> Imbalanced Semi-Supervised Learning** &mdash; KSC 2022.
> Author: Jeeun Bae. Advisor: Sung-ho Bae.
> (2022-2 Independent Advanced Study)

The loss is a Focal Loss variant whose exponent depends on **both** the
per-sample confidence and the per-class imbalance weight, so each sample is
regularized adaptively:

```
loss(x, y) = (1 - pt) ** (pt + gamma * alpha[y]) * (-log pt)
```

* `pt = softmax(x)[y]` &mdash; ground-truth confidence
* `alpha[y]` &mdash; pre-defined class weight (minority classes get the larger value)
* `gamma` &mdash; scalar that controls the contribution of `alpha[y]` (CLI flag `--gamma`)

When `gamma == 1` the formula reduces to the original implementation
(`Ours(gamma = 1)` in the paper); `gamma == 2` reproduces `Ours(gamma = 2)`.

## What changed in this refactor

This repository was originally a fork of
[kekmodel/FixMatch-pytorch](https://github.com/kekmodel/FixMatch-pytorch) with a
custom loss bolted on. The refactor focused on logic and modernization:

* **`regularization_loss.py`**
  * Vectorized the per-sample weight lookup (no more Python `for` loop).
  * Dropped the hard-coded `.cuda()` call &mdash; the loss now follows
    `model.to(device)` like any other `nn.Module`.
  * Fixed `__repr__` (it referenced an undefined `self.gamma`).
  * Removed the double-counted `alpha` weighting (it was applied both inside
    `nll_loss(weight=alpha)` and inside the focal exponent).
  * Restored the `gamma` hyperparameter referenced by the paper's results
    table.
* **`train.py`**
  * Replaced the deprecated `apex.amp` with `torch.cuda.amp`
    (`autocast` + `GradScaler`).
  * Built the loss module **once** outside the training loop instead of
    re-creating it on every batch.
  * Hoisted the per-class `alpha` computation out of the inner loop.
  * Fixed `labeled_iter.next()` (Python 2 syntax) &rarr; `next(labeled_iter)`.
  * Removed dead code (`print` with no arguments) and the broken CIFAR-100
    branch (it called an undefined `x_u_split`).
  * `device` / `args.device` is now respected throughout.
* **`dataset/cifar.py`**
  * Removed the broken CIFAR-100 path; only CIFAR-10 is supported.
* **Project plumbing**
  * Added `requirements.txt` for PyTorch &ge; 2.0.
  * Added `scripts/train_cifar10_lt.sh` to make the imbalance / gamma sweep
    one command.

## Project layout

```
.
├── train.py                  # FixMatch training loop with the new loss
├── regularization_loss.py    # Adaptive Regularization Loss
├── dataset/
│   ├── cifar.py              # CIFAR-10 LT dataset / FixMatch transforms
│   └── randaugment.py        # strong augmentation
├── models/
│   ├── wideresnet.py         # WRN-28-2 (default for CIFAR-10)
│   ├── resnext.py
│   └── ema.py                # EMA model wrapper
├── utils/misc.py             # AverageMeter, accuracy
├── scripts/train_cifar10_lt.sh
├── requirements.txt
└── README.md
```

## Requirements

```
python  >= 3.8
torch   >= 2.0
torchvision >= 0.15
numpy, tqdm, tensorboard, Pillow
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

Single command (one experiment):

```bash
python train.py \
    --dataset cifar10 \
    --arch wideresnet \
    --num-labeled 4000 \
    --batch-size 64 \
    --lr 0.03 \
    --expand-labels \
    --seed 5 \
    --label_ratio 20 \
    --num_max 1000 \
    --imb_ratio 100 \
    --imbalancetype long \
    --threshold 0.95 \
    --gamma 1.0 \
    --out results/imb100_g1
```

Helper script for the imbalance / gamma sweep:

```bash
bash scripts/train_cifar10_lt.sh 100 1 results/imb100_g1
bash scripts/train_cifar10_lt.sh 200 2 results/imb200_g2
```

To enable mixed-precision training, add `--amp`.

## Results (from the paper)

Setup: CIFAR-10 LT, 20% labeled, FixMatch + WRN-28-2, threshold = 0.95, all
other hyperparameters from the FixMatch paper.

Top-1 accuracy by loss vs. imbalance ratio:

|                | CE    | BCE   | Ours(gamma=1) | Ours(gamma=2) | Ours+ |
|:--------------:|:-----:|:-----:|:-------------:|:-------------:|:-----:|
| imb ratio 50   | 82.06 | 84.42 | 85.11         | 84.00         | 85.13 |
| imb ratio 100  | 73.17 | 76.61 | 79.17         | 78.37         | 80.00 |
| imb ratio 200  | 66.37 | 69.45 | 70.62         | 71.52         | 72.61 |

Pseudo-label quality at convergence (mean over &plusmn; 50 epochs):

|       | CE          | BCE         | Ours(gamma=1) | Ours(gamma=2) | Ours+ |
|:-----:|:-----------:|:-----------:|:-------------:|:-------------:|:-----:|
| APR   | 0.98 ± 0.02 | 0.85 ± 0.05 | 0.82 ± 0.06   | 0.77 ± 0.08   | 0.78 ± 0.08 |
| LER   | 0.755       | 0.9         | 0.96          | 1.03          | 1.05 |

* **APR** = average pass rate above the confidence threshold.
* **LER** = learning efficiency rate.

## References

* https://github.com/kekmodel/FixMatch-pytorch
* https://github.com/google-research/fixmatch
* https://github.com/ildoonet/pytorch-randaugment
* https://github.com/LeeHyuck/ABC
* https://github.com/AdeelH/pytorch-multi-class-focal-loss

## License

See `LICENSE`.
