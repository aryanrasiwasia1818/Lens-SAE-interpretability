"""Device resolution: one place that decides cuda vs mps vs cpu."""

from __future__ import annotations

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Return the best available device, honoring an explicit request.

    "auto" prefers CUDA, then Apple Silicon (MPS), then CPU — so the same
    config runs unchanged on a gaming rig, a MacBook, or a bare laptop.
    """
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(name: str) -> torch.dtype:
    table = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if name not in table:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {sorted(table)}")
    return table[name]
