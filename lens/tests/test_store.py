"""Tests for the disk-backed activation store."""

import numpy as np
import torch

from lens.activations.store import ActivationStore, ActivationWriter


def make_store(tmp_path, n=100, d=8):
    writer = ActivationWriter(tmp_path / "a.npy", tmp_path / "meta.json", capacity=n, d_model=d)
    data = torch.arange(n * d, dtype=torch.float32).reshape(n, d)
    writer.append(data)
    writer.finalize()
    return ActivationStore(tmp_path / "a.npy", tmp_path / "meta.json"), data


def test_roundtrip(tmp_path):
    store, data = make_store(tmp_path)
    batch = next(store.batches(batch_size=100, shuffle=False))
    assert torch.allclose(batch, data)


def test_capacity_respected(tmp_path):
    writer = ActivationWriter(tmp_path / "a.npy", tmp_path / "meta.json", capacity=10, d_model=4)
    written = writer.append(torch.ones(25, 4))
    assert written == 10 and writer.is_full
    assert writer.append(torch.ones(5, 4)) == 0
    writer.finalize()
    assert ActivationStore(tmp_path / "a.npy", tmp_path / "meta.json").n == 10


def test_shuffled_batches_cover_epoch(tmp_path):
    store, _ = make_store(tmp_path, n=64, d=8)
    seen = torch.cat([b for b in store.batches(batch_size=16, shuffle=True, seed=7)])
    assert seen.shape == (64, 8)
    # Every original row appears exactly once (compare sorted first columns).
    assert torch.allclose(
        seen[:, 0].sort().values, torch.arange(0, 64 * 8, 8, dtype=torch.float32)
    )


def test_sample_shape(tmp_path):
    store, _ = make_store(tmp_path)
    assert store.sample(17).shape == (17, 8)


def test_writer_rejects_bad_shape(tmp_path):
    import pytest

    writer = ActivationWriter(tmp_path / "a.npy", tmp_path / "meta.json", capacity=10, d_model=4)
    with pytest.raises(ValueError):
        writer.append(torch.ones(5, 3))
