"""Typed configuration for every stage of the Lens pipeline.

One YAML file drives the whole run. Each section maps to a frozen dataclass
so downstream code gets attribute access, validation, and IDE support
instead of dict-key roulette.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _coerce(cls: type, raw: dict[str, Any]) -> Any:
    """Build a dataclass from a dict, rejecting unknown keys loudly."""
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown key(s) {sorted(unknown)} for {cls.__name__}. Valid: {sorted(known)}")
    # YAML parses 4_000_000 as int but "1.0e-3" quirks can yield str; coerce numerics.
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in raw:
            continue
        value = raw[f.name]
        if f.type in ("int", int) and isinstance(value, str):
            value = int(value.replace("_", ""))
        elif f.type in ("float", float) and isinstance(value, (str, int)):
            value = float(value)
        kwargs[f.name] = value
    return cls(**kwargs)


@dataclass(frozen=True)
class ModelConfig:
    name: str = "gpt2"
    hook_point: str = "blocks.6.hook_resid_pre"
    d_model: int = 768
    device: str = "auto"
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if self.device not in ("auto", "cuda", "mps", "cpu"):
            raise ValueError(f"device must be auto|cuda|mps|cpu, got {self.device!r}")


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "NeelNanda/pile-10k"
    split: str = "train"
    text_column: str = "text"
    max_documents: int = 8000
    context_length: int = 128
    total_tokens: int = 4_000_000
    extraction_batch_size: int = 32
    exclude_bos: bool = True

    def __post_init__(self) -> None:
        if self.context_length < 2:
            raise ValueError("context_length must be >= 2")
        if self.total_tokens < self.context_length:
            raise ValueError("total_tokens must exceed context_length")


@dataclass(frozen=True)
class SAEConfig:
    expansion_factor: int = 16
    l1_coefficient: float = 3e-4
    normalize_decoder: bool = True
    tied_init: bool = True

    def __post_init__(self) -> None:
        if self.expansion_factor < 1:
            raise ValueError("expansion_factor must be >= 1")
        if self.l1_coefficient < 0:
            raise ValueError("l1_coefficient must be >= 0")


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 2048
    learning_rate: float = 1e-3
    epochs: int = 1
    lr_warmup_steps: int = 200
    l1_warmup_steps: int = 500
    dead_feature_window: int = 1000
    resample_dead_every: int = 3000
    log_every: int = 50
    checkpoint_every: int = 2000
    seed: int = 42

    def __post_init__(self) -> None:
        if self.batch_size < 1 or self.learning_rate <= 0 or self.epochs < 1:
            raise ValueError("batch_size/epochs must be >= 1 and learning_rate > 0")


@dataclass(frozen=True)
class AnalysisConfig:
    eval_tokens: int = 500_000
    top_k_examples: int = 20
    context_window: int = 12
    batch_size: int = 16
    min_density: float = 1e-6


@dataclass(frozen=True)
class SteeringConfig:
    max_new_tokens: int = 60
    temperature: float = 0.8
    default_strength: float = 8.0


@dataclass(frozen=True)
class LensConfig:
    """Root config. `d_hidden` and artifact paths are derived, not stored."""

    run_name: str = "default-run"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    sae: SAEConfig = field(default_factory=SAEConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)

    @property
    def d_hidden(self) -> int:
        return self.sae.expansion_factor * self.model.d_model

    @classmethod
    def from_yaml(cls, path: str | Path) -> "LensConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        sections = {
            "model": ModelConfig,
            "data": DataConfig,
            "sae": SAEConfig,
            "training": TrainingConfig,
            "analysis": AnalysisConfig,
            "steering": SteeringConfig,
        }
        kwargs: dict[str, Any] = {}
        if "run_name" in raw:
            kwargs["run_name"] = str(raw.pop("run_name"))
        for key, section_cls in sections.items():
            if key in raw:
                kwargs[key] = _coerce(section_cls, raw.pop(key) or {})
        if raw:
            raise ValueError(f"Unknown top-level key(s) in config: {sorted(raw)}")
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
