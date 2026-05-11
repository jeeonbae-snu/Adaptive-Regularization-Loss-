"""Adaptive Regularization Loss.

A Focal Loss variant that puts both the per-sample confidence (``pt``)
and the per-class imbalance weight (``alpha[y]``) into the focal exponent,
so the regularization strength becomes adaptive on a sample-by-sample basis:

    loss(x, y) = (1 - pt) ** (pt + gamma * alpha[y]) * (-log pt)

where
    pt        = softmax(x)[y]                 # ground-truth confidence
    alpha[y]  = pre-defined weight of class y (typically larger for minority classes)
    gamma     = scalar that scales the contribution of the alpha term

Relation to the original implementation
---------------------------------------
* gamma == 0 : focal_term = (1 - pt) ** pt          # confidence-only regularization
* gamma == 1 : focal_term = (1 - pt) ** (pt + alpha) # equivalent to the original code
                                                     # ('Ours(gamma = 1)' in the paper)
* gamma == 2 : the alpha term contributes twice as much
                                                     # ('Ours(gamma = 2)' in the paper)

References
----------
- Focal Loss: https://arxiv.org/abs/1708.02002
- KSC2022   : "Adaptive Regularization Loss for Improving Quality of
               Pseudo-label in Class Imbalanced Semi-Supervised Learning"
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class RegularizationLoss(nn.Module):
    """Adaptive Regularization Loss.

    Args:
        alpha: Per-class weights of shape ``(C,)``. Usually the inverse of the
            class-imbalance ratio so that minority classes receive a larger
            value. ``None`` is treated as a vector of ones.
        gamma: Scalar that scales the contribution of ``alpha[y]`` inside the
            focal exponent. Defaults to ``1.0``.
        reduction: One of ``'mean'``, ``'sum'`` or ``'none'``.
        ignore_index: Class label to ignore when computing the loss.

    Shape:
        * ``input``  : ``(N, C)`` or ``(N, C, d1, ..., dK)``
        * ``target`` : ``(N,)``    or ``(N, d1, ..., dK)``
    """

    def __init__(
        self,
        alpha: Optional[Union[Tensor, Sequence[float]]] = None,
        gamma: float = 1.0,
        reduction: str = "mean",
        ignore_index: int = -100,
    ) -> None:
        if reduction not in ("mean", "sum", "none"):
            raise ValueError("reduction must be one of: 'mean', 'sum', 'none'.")

        super().__init__()

        if alpha is not None and not isinstance(alpha, Tensor):
            alpha = torch.as_tensor(alpha, dtype=torch.float32)

        # Register alpha as a buffer so it follows the module on ``.to(device)``.
        # The previous implementation hard-coded ``.cuda()`` and broke on CPU
        # or multi-GPU setups.
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None  # type: ignore[assignment]

        self.gamma = float(gamma)
        self.reduction = reduction
        self.ignore_index = ignore_index

    def __repr__(self) -> str:
        alpha_repr = (
            None if self.alpha is None else list(self.alpha.detach().cpu().numpy())
        )
        return (
            f"{type(self).__name__}("
            f"alpha={alpha_repr}, "
            f"gamma={self.gamma}, "
            f"reduction='{self.reduction}', "
            f"ignore_index={self.ignore_index})"
        )

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        # (N, C, d1, ..., dK) -> (N * d1 * ... * dK, C)
        if x.ndim > 2:
            c = x.shape[1]
            x = x.permute(0, *range(2, x.ndim), 1).reshape(-1, c)
            y = y.reshape(-1)

        unignored = y != self.ignore_index
        if not unignored.all():
            x = x[unignored]
            y = y[unignored]

        if y.numel() == 0:
            return x.new_zeros(())

        log_p = F.log_softmax(x, dim=-1)
        log_pt = log_p.gather(dim=-1, index=y.unsqueeze(-1)).squeeze(-1)
        pt = log_pt.exp()

        # Per-class weights: a single vectorised lookup, no Python loop.
        if self.alpha is not None:
            alpha_y = self.alpha.to(device=x.device, dtype=x.dtype)[y]
        else:
            alpha_y = torch.ones_like(pt)

        # Core formula: (1 - pt) ** (pt + gamma * alpha[y])
        focal_term = (1.0 - pt).clamp(min=0.0).pow(pt + self.gamma * alpha_y)

        # The original implementation applied ``alpha`` twice (once via
        # ``nll_loss(weight=alpha)`` and once inside ``focal_term``), which
        # double-counts the per-class weighting. We keep it only inside the
        # focal exponent to make the contribution explicit.
        loss = -focal_term * log_pt

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def regularization_loss(
    alpha: Optional[Union[Tensor, Sequence[float]]] = None,
    gamma: float = 1.0,
    reduction: str = "mean",
    ignore_index: int = -100,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> RegularizationLoss:
    """Factory for :class:`RegularizationLoss`.

    Accepts a list/tuple/tensor for ``alpha`` and casts it to the requested
    ``device`` / ``dtype`` before constructing the module.
    """
    if alpha is not None:
        if not isinstance(alpha, Tensor):
            alpha = torch.as_tensor(alpha)
        alpha = alpha.to(device=device, dtype=dtype)

    loss = RegularizationLoss(
        alpha=alpha,
        gamma=gamma,
        reduction=reduction,
        ignore_index=ignore_index,
    )
    return loss.to(device=device)


# Backwards-compatible alias for older code that imported ``Regularization_Loss``.
Regularization_Loss = RegularizationLoss
