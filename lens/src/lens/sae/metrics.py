"""Health metrics for SAE training — the numbers worth reporting.

- L0: average count of active features per token. Good SAEs on GPT-2
  small land roughly in the 20-100 range; near d_hidden means no
  sparsity, near 0 means the L1 penalty crushed everything.
- Variance explained: how much of the residual stream the
  reconstruction preserves (1.0 = perfect).
- Dead features: dictionary entries that never fire — wasted capacity.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def l0_norm(latents: torch.Tensor) -> float:
    """Mean number of nonzero latents per example."""
    return float((latents > 0).float().sum(dim=-1).mean())


@torch.no_grad()
def fraction_variance_explained(x: torch.Tensor, reconstruction: torch.Tensor) -> float:
    """1 - residual variance / total variance, computed per-batch."""
    residual = (x - reconstruction).pow(2).sum()
    total = (x - x.mean(dim=0)).pow(2).sum()
    return float(1.0 - residual / total.clamp_min(1e-12))


@torch.no_grad()
def dead_feature_mask(fire_counts: torch.Tensor) -> torch.Tensor:
    """Boolean mask of features that never fired in the tracked window."""
    return fire_counts == 0
