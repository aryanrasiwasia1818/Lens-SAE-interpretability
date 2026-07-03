"""RunPaths: every artifact of a run lives under runs/<run_name>/.

Centralizing paths means no stage ever hard-codes a filename, and the
viewer can discover completed runs by scanning one directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class RunPaths:
    """Filesystem layout for a single run."""

    def __init__(self, run_name: str, root: str | Path = "runs") -> None:
        self.root = Path(root) / run_name
        self.activations_dir = self.root / "activations"
        self.checkpoints_dir = self.root / "checkpoints"
        self.analysis_dir = self.root / "analysis"

    # -- files -------------------------------------------------------------
    @property
    def config_file(self) -> Path:
        return self.root / "config.yaml"

    @property
    def activations_file(self) -> Path:
        return self.activations_dir / "activations.npy"

    @property
    def activations_meta_file(self) -> Path:
        return self.activations_dir / "meta.json"

    @property
    def sae_weights_file(self) -> Path:
        return self.checkpoints_dir / "sae_final.pt"

    @property
    def training_log_file(self) -> Path:
        return self.checkpoints_dir / "metrics.jsonl"

    @property
    def features_file(self) -> Path:
        return self.analysis_dir / "features.json"

    # -- helpers -----------------------------------------------------------
    def create(self) -> "RunPaths":
        for d in (self.activations_dir, self.checkpoints_dir, self.analysis_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def write_json(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))

    def read_json(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text())

    @staticmethod
    def list_runs(root: str | Path = "runs") -> list[str]:
        root = Path(root)
        if not root.exists():
            return []
        return sorted(p.name for p in root.iterdir() if (p / "config.yaml").exists())
