"""Disk-backed activation storage.

Millions of 768-dim float32 vectors don't fit in RAM on a laptop, so
activations stream to a numpy memmap during extraction and stream back
out in shuffled batches during SAE training. Metadata (shape, dtype,
model, hook point) travels alongside in meta.json so a store is
self-describing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


class ActivationWriter:
    """Append activations into a preallocated memmap, then finalize."""

    def __init__(self, path: str | Path, meta_path: str | Path, capacity: int, d_model: int) -> None:
        self.path = Path(path)
        self.meta_path = Path(meta_path)
        self.capacity = capacity
        self.d_model = d_model
        self.count = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._mmap = np.lib.format.open_memmap(
            self.path, mode="w+", dtype=np.float32, shape=(capacity, d_model)
        )

    @property
    def is_full(self) -> bool:
        return self.count >= self.capacity

    def append(self, batch: torch.Tensor) -> int:
        """Write a [n, d_model] batch; returns rows actually written."""
        if batch.ndim != 2 or batch.shape[1] != self.d_model:
            raise ValueError(f"Expected [n, {self.d_model}] batch, got {tuple(batch.shape)}")
        space = self.capacity - self.count
        if space <= 0:
            return 0
        rows = batch[:space].detach().to("cpu", torch.float32).numpy()
        self._mmap[self.count : self.count + len(rows)] = rows
        self.count += len(rows)
        return len(rows)

    def finalize(self, extra_meta: dict | None = None) -> None:
        self._mmap.flush()
        meta = {
            "n_activations": self.count,
            "capacity": self.capacity,
            "d_model": self.d_model,
            "dtype": "float32",
            **(extra_meta or {}),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2))


class ActivationStore:
    """Read-side view: shuffled minibatches over the memmap for training."""

    def __init__(self, path: str | Path, meta_path: str | Path) -> None:
        self.path = Path(path)
        meta = json.loads(Path(meta_path).read_text())
        self.n = int(meta["n_activations"])
        self.d_model = int(meta["d_model"])
        self.meta = meta
        # mode="r": training never mutates the corpus.
        self._mmap = np.load(self.path, mmap_mode="r")

    def __len__(self) -> int:
        return self.n

    def batches(
        self, batch_size: int, shuffle: bool = True, seed: int = 0, device: torch.device | None = None
    ) -> Iterator[torch.Tensor]:
        """Yield [batch_size, d_model] float32 tensors covering one epoch."""
        order = np.arange(self.n)
        if shuffle:
            np.random.default_rng(seed).shuffle(order)
        for start in range(0, self.n - batch_size + 1, batch_size):
            idx = np.sort(order[start : start + batch_size])  # sorted => faster memmap reads
            batch = torch.from_numpy(np.asarray(self._mmap[idx], dtype=np.float32))
            yield batch.to(device) if device is not None else batch

    def sample(self, n: int, seed: int = 0) -> torch.Tensor:
        """Uniform random sample of n activation vectors (for resampling)."""
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(self.n, size=min(n, self.n), replace=False))
        return torch.from_numpy(np.asarray(self._mmap[idx], dtype=np.float32))
