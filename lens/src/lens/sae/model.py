"""The sparse autoencoder, implemented from scratch in PyTorch.

Architecture (Anthropic "Towards Monosemanticity" style):

    f      = ReLU(W_enc @ (x - b_dec) + b_enc)      # latents, d_hidden
    x_hat  = W_dec @ f + b_dec                       # reconstruction

Loss = MSE(x, x_hat) + l1 * ||f||_1

Two details matter and are easy to get wrong:

1. Decoder columns are constrained to unit norm. Otherwise the model
   cheats the L1 penalty by shrinking latents and growing decoder
   weights. We renormalize after each optimizer step AND project the
   parallel component out of the gradient (`remove_parallel_grads`)
   so Adam's moment estimates don't fight the constraint.

2. b_dec is subtracted before encoding — it acts as a learned
   "center" of the activation distribution, so features encode
   deviation from typical activity rather than the mean itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEOutput:
    """Everything a training step or analysis pass needs, in one place."""

    reconstruction: torch.Tensor  # [batch, d_model]
    latents: torch.Tensor         # [batch, d_hidden]
    mse_loss: torch.Tensor        # scalar
    l1_loss: torch.Tensor         # scalar (unweighted sum of |latents|)
    loss: torch.Tensor            # scalar total


class SparseAutoencoder(nn.Module):
    """Overcomplete dictionary of interpretable directions in the residual stream."""

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        l1_coefficient: float = 3e-4,
        normalize_decoder: bool = True,
        tied_init: bool = True,
    ) -> None:
        super().__init__()
        if d_hidden < d_model:
            raise ValueError("SAE should be overcomplete: d_hidden >= d_model")
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.l1_coefficient = l1_coefficient
        self.normalize_decoder = normalize_decoder

        self.W_enc = nn.Parameter(torch.empty(d_model, d_hidden))
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.W_dec = nn.Parameter(torch.empty(d_hidden, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

        nn.init.kaiming_uniform_(self.W_dec, nonlinearity="relu")
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=1)
            if tied_init:
                # .contiguous() matters: a transposed-view clone keeps column-major
                # strides, which can route matmuls through a different (and on some
                # BLAS backends, lower-precision) kernel than a fresh contiguous
                # tensor — making save/load subtly non-reproducible.
                self.W_enc.data = self.W_dec.data.t().contiguous()
            else:
                nn.init.kaiming_uniform_(self.W_enc, nonlinearity="relu")

    # -- core --------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[.., d_model] -> non-negative latents [.., d_hidden]."""
        return F.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return latents @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor, l1_scale: float = 1.0) -> SAEOutput:
        """`l1_scale` lets the trainer warm the sparsity penalty in gently."""
        latents = self.encode(x)
        reconstruction = self.decode(latents)
        mse = F.mse_loss(reconstruction, x)
        l1 = latents.abs().sum(dim=-1).mean()
        loss = mse + self.l1_coefficient * l1_scale * l1
        return SAEOutput(reconstruction, latents, mse, l1, loss)

    # -- decoder norm constraint --------------------------------------------
    @torch.no_grad()
    def renormalize_decoder(self) -> None:
        """Force each dictionary direction back to unit norm (post-step)."""
        if self.normalize_decoder:
            self.W_dec.data = F.normalize(self.W_dec.data, dim=1)

    @torch.no_grad()
    def remove_parallel_grads(self) -> None:
        """Remove gradient components parallel to decoder rows (pre-step).

        Without this, the optimizer pushes along the norm direction each
        step and renormalization silently undoes it — Adam's momentum then
        accumulates a phantom gradient. Standard trick from Anthropic's
        SAE training writeups.
        """
        if not self.normalize_decoder or self.W_dec.grad is None:
            return
        W = F.normalize(self.W_dec.data, dim=1)
        parallel = (self.W_dec.grad * W).sum(dim=1, keepdim=True) * W
        self.W_dec.grad -= parallel

    # -- feature access -----------------------------------------------------
    def feature_direction(self, index: int) -> torch.Tensor:
        """Unit-norm residual-stream direction for one feature (used in steering)."""
        return F.normalize(self.W_dec[index].detach(), dim=0)

    # -- persistence ----------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "hparams": {
                    "d_model": self.d_model,
                    "d_hidden": self.d_hidden,
                    "l1_coefficient": self.l1_coefficient,
                    "normalize_decoder": self.normalize_decoder,
                },
            },
            path,
        )
        path.with_suffix(".json").write_text(
            json.dumps({"d_model": self.d_model, "d_hidden": self.d_hidden}, indent=2)
        )

    @classmethod
    def load(cls, path: str | Path, device: torch.device | str = "cpu") -> "SparseAutoencoder":
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        sae = cls(**payload["hparams"], tied_init=False)
        sae.load_state_dict(payload["state_dict"])
        return sae.to(device)
