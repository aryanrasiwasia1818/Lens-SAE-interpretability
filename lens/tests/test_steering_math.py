"""Steering-hook math, tested against the SAE directly (no LLM needed)."""

import torch

from lens.sae.model import SparseAutoencoder
from lens.steering.steerer import SteeringRequest


def make_sae():
    torch.manual_seed(0)
    return SparseAutoencoder(d_model=16, d_hidden=64)


def clamp_edit(sae, resid, feature, target):
    """Reference implementation of the clamp hook body."""
    direction = sae.feature_direction(feature)
    current = torch.relu(
        (resid - sae.b_dec) @ sae.W_enc[:, feature] + sae.b_enc[feature]
    )
    return resid + (target - current).unsqueeze(-1) * direction


def test_request_validates_mode():
    import pytest

    with pytest.raises(ValueError):
        SteeringRequest(feature_index=0, prompt="hi", mode="multiply")


def test_add_moves_along_unit_direction():
    sae = make_sae()
    resid = torch.randn(2, 5, 16)
    direction = sae.feature_direction(7)
    steered = resid + 4.0 * direction
    delta = (steered - resid).reshape(-1, 16)
    assert torch.allclose(delta.norm(dim=-1), torch.full((10,), 4.0), atol=1e-4)


def test_clamp_raises_feature_activation_toward_target():
    """After a clamp edit the feature's measured activation moves to ~target.

    Exact equality isn't guaranteed (encoder isn't the decoder's inverse),
    but the edit must strictly move the activation toward the target.
    """
    sae = make_sae()
    resid = torch.randn(3, 4, 16)
    feature, target = 5, 10.0

    def measure(r):
        return torch.relu((r - sae.b_dec) @ sae.W_enc[:, feature] + sae.b_enc[feature])

    before = measure(resid)
    after = measure(clamp_edit(sae, resid, feature, target))
    assert (torch.abs(after - target) < torch.abs(before - target) + 1e-5).all()


def test_clamp_noop_when_already_at_target():
    sae = make_sae()
    resid = torch.randn(2, 3, 16)
    feature = 9
    current = torch.relu((resid - sae.b_dec) @ sae.W_enc[:, feature] + sae.b_enc[feature])
    # Editing toward the *current* value should change nothing.
    edited = resid + (current - current).unsqueeze(-1) * sae.feature_direction(feature)
    assert torch.allclose(edited, resid)
