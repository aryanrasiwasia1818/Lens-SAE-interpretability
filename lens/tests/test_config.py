"""Tests for config loading and validation."""

import pytest

from lens.config import LensConfig, ModelConfig, SAEConfig


def test_defaults():
    cfg = LensConfig()
    assert cfg.d_hidden == 16 * 768


def test_yaml_roundtrip(tmp_path):
    cfg = LensConfig(run_name="test-run")
    path = tmp_path / "cfg.yaml"
    cfg.save(path)
    loaded = LensConfig.from_yaml(path)
    assert loaded == cfg


def test_underscored_ints_and_scientific_floats(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(
        "run_name: x\n"
        "data:\n  total_tokens: 4_000_000\n"
        "sae:\n  l1_coefficient: 3.0e-4\n"
    )
    cfg = LensConfig.from_yaml(path)
    assert cfg.data.total_tokens == 4_000_000
    assert abs(cfg.sae.l1_coefficient - 3e-4) < 1e-12


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("run_name: x\nsae:\n  not_a_field: 1\n")
    with pytest.raises(ValueError, match="not_a_field"):
        LensConfig.from_yaml(path)


def test_unknown_top_level_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("run_name: x\nbanana: 1\n")
    with pytest.raises(ValueError, match="banana"):
        LensConfig.from_yaml(path)


def test_validation():
    with pytest.raises(ValueError):
        ModelConfig(device="tpu")
    with pytest.raises(ValueError):
        SAEConfig(expansion_factor=0)
