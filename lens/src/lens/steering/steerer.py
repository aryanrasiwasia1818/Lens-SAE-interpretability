"""Stage 4: causal steering — the "Golden Gate Claude" move.

During generation, a hook edits the residual stream at the SAE's layer:

- "add"   : x' = x + strength * max_act * d_i
             (inject the feature's decoder direction)
- "clamp" : x' = x + (strength * max_act - f_i(x)) * d_i
             (pin the feature's activation at a target value, whether
             or not it was firing — closest to Anthropic's method)

where d_i is the unit-norm decoder direction and max_act is the
feature's observed maximum from analysis, so `strength` is in
interpretable units of "multiples of natural maximum".

Generating with and without the hook on the same prompt/seed makes the
comparison causal: the only difference is one feature's activation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from lens.config import LensConfig

if TYPE_CHECKING:  # heavy dep — only imported at runtime inside _load_model
    from transformer_lens import HookedTransformer
from lens.sae.model import SparseAutoencoder
from lens.utils import RunPaths, get_logger, resolve_device

logger = get_logger("lens.steer")


@dataclass(frozen=True)
class SteeringRequest:
    feature_index: int
    prompt: str
    strength: float = 8.0        # multiples of the feature's max activation
    mode: str = "clamp"          # "clamp" | "add"
    max_new_tokens: int = 60
    temperature: float = 0.8
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("clamp", "add"):
            raise ValueError("mode must be 'clamp' or 'add'")


@dataclass(frozen=True)
class SteeringResult:
    request: SteeringRequest
    baseline: str
    steered: str
    feature_label: str
    target_activation: float


class FeatureSteerer:
    """Generates baseline-vs-steered continuations for a single feature."""

    def __init__(
        self,
        cfg: LensConfig,
        paths: RunPaths,
        model: "HookedTransformer | None" = None,
        sae: SparseAutoencoder | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.device = resolve_device(cfg.model.device)
        self.model = model or self._load_model()
        self.sae = sae or SparseAutoencoder.load(paths.sae_weights_file, device=self.device)
        self.sae.eval()
        self._feature_meta = self._load_feature_meta()

    def _load_model(self) -> "HookedTransformer":
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(self.cfg.model.name, device=str(self.device))
        model.eval()
        return model

    def _load_feature_meta(self) -> dict[int, dict]:
        if not self.paths.features_file.exists():
            return {}
        payload = self.paths.read_json(self.paths.features_file)
        return {f["index"]: f for f in payload.get("features", [])}

    # -- hook construction ------------------------------------------------------
    def _steering_hook(self, request: SteeringRequest, target: float):
        direction = self.sae.feature_direction(request.feature_index).to(self.device)
        b_dec = self.sae.b_dec.detach()
        W_enc_col = self.sae.W_enc.detach()[:, request.feature_index]
        b_enc_f = float(self.sae.b_enc.detach()[request.feature_index])

        def hook(resid: torch.Tensor, hook) -> torch.Tensor:  # [batch, seq, d_model]
            if request.mode == "add":
                return resid + target * direction
            # clamp: measure the feature's current activation, then move it to target.
            current = torch.relu((resid - b_dec) @ W_enc_col + b_enc_f)  # [batch, seq]
            return resid + (target - current).unsqueeze(-1) * direction

        return hook

    # -- generation ------------------------------------------------------------
    @torch.no_grad()
    def _generate(self, request: SteeringRequest, steer: bool) -> str:
        torch.manual_seed(request.seed)  # same seed both runs => causal comparison
        tokens = self.model.to_tokens(request.prompt, prepend_bos=True)

        hooks = []
        if steer:
            meta = self._feature_meta.get(request.feature_index, {})
            max_act = float(meta.get("max_activation", 0.0)) or 1.0
            hooks = [(self.cfg.model.hook_point,
                      self._steering_hook(request, target=request.strength * max_act))]

        with self.model.hooks(fwd_hooks=hooks):
            output = self.model.generate(
                tokens,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                verbose=False,
            )
        return self.model.to_string(output[0, tokens.shape[1]:])

    def steer(self, request: SteeringRequest) -> SteeringResult:
        meta = self._feature_meta.get(request.feature_index, {})
        max_act = float(meta.get("max_activation", 0.0)) or 1.0
        logger.info(
            "Steering feature %d (%s) at %.1fx max activation [%s mode]",
            request.feature_index, meta.get("label", "unlabeled"),
            request.strength, request.mode,
        )
        return SteeringResult(
            request=request,
            baseline=self._generate(request, steer=False),
            steered=self._generate(request, steer=True),
            feature_label=meta.get("label", ""),
            target_activation=request.strength * max_act,
        )
