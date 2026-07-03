"""Unit tests for the SAE core — pure PyTorch, no model downloads."""

import torch
import pytest

from lens.sae.model import SparseAutoencoder


@pytest.fixture
def sae() -> SparseAutoencoder:
    torch.manual_seed(0)
    return SparseAutoencoder(d_model=16, d_hidden=64, l1_coefficient=1e-3)


def test_shapes(sae):
    x = torch.randn(8, 16)
    out = sae(x)
    assert out.latents.shape == (8, 64)
    assert out.reconstruction.shape == (8, 16)
    assert out.loss.ndim == 0


def test_latents_nonnegative(sae):
    out = sae(torch.randn(32, 16))
    assert (out.latents >= 0).all()


def test_decoder_unit_norm_after_init_and_renorm(sae):
    norms = sae.W_dec.data.norm(dim=1)
    assert torch.allclose(norms, torch.ones(64), atol=1e-5)
    sae.W_dec.data *= 3.0
    sae.renormalize_decoder()
    assert torch.allclose(sae.W_dec.data.norm(dim=1), torch.ones(64), atol=1e-5)


def test_parallel_grad_removal(sae):
    x = torch.randn(8, 16)
    sae(x).loss.backward()
    sae.remove_parallel_grads()
    # After projection, each grad row ⟂ its (unit-norm) decoder row.
    dots = (sae.W_dec.grad * sae.W_dec.data).sum(dim=1)
    assert torch.allclose(dots, torch.zeros(64), atol=1e-5)


def test_l1_scale_zero_reduces_to_mse(sae):
    x = torch.randn(8, 16)
    out = sae(x, l1_scale=0.0)
    assert torch.allclose(out.loss, out.mse_loss)


def test_training_reduces_loss(sae):
    """A few steps on toy sparse data should improve reconstruction."""
    torch.manual_seed(1)
    basis = torch.randn(5, 16)
    codes = torch.rand(256, 5) * (torch.rand(256, 5) > 0.7)
    data = codes @ basis
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)
    first = sae(data).mse_loss.item()
    for _ in range(200):
        out = sae(data)
        opt.zero_grad()
        out.loss.backward()
        sae.remove_parallel_grads()
        opt.step()
        sae.renormalize_decoder()
    assert sae(data).mse_loss.item() < first * 0.5


def test_save_load_roundtrip(tmp_path, sae):
    x = torch.randn(4, 16)
    expected = sae(x).reconstruction
    path = tmp_path / "sae.pt"
    sae.save(path)
    loaded = SparseAutoencoder.load(path)
    assert torch.allclose(loaded(x).reconstruction, expected, atol=1e-6)


def test_feature_direction_unit_norm(sae):
    assert abs(sae.feature_direction(3).norm().item() - 1.0) < 1e-5


def test_rejects_undercomplete():
    with pytest.raises(ValueError):
        SparseAutoencoder(d_model=64, d_hidden=16)
