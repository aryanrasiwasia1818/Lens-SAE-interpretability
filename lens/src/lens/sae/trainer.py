"""Stage 2: dictionary learning on the harvested activations.

The trainer owns the full loop: LR + L1 warmup, the decoder-norm
constraint dance (project grads, step, renormalize), dead-feature
tracking + resampling, JSONL metric logging, and checkpointing.
"""

from __future__ import annotations

import json
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from lens.activations.store import ActivationStore
from lens.config import LensConfig
from lens.sae.metrics import dead_feature_mask, fraction_variance_explained, l0_norm
from lens.sae.model import SparseAutoencoder
from lens.utils import RunPaths, get_logger, resolve_device

logger = get_logger("lens.train")


class SAETrainer:
    """Trains a SparseAutoencoder over an ActivationStore."""

    def __init__(self, cfg: LensConfig, paths: RunPaths) -> None:
        self.cfg = cfg
        self.paths = paths
        self.device = resolve_device(cfg.model.device)
        torch.manual_seed(cfg.training.seed)

        self.sae = SparseAutoencoder(
            d_model=cfg.model.d_model,
            d_hidden=cfg.d_hidden,
            l1_coefficient=cfg.sae.l1_coefficient,
            normalize_decoder=cfg.sae.normalize_decoder,
            tied_init=cfg.sae.tied_init,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.sae.parameters(), lr=cfg.training.learning_rate)
        # Fire counts within the current dead-feature window.
        self.fire_counts = torch.zeros(cfg.d_hidden, dtype=torch.long, device=self.device)
        self.step = 0

    # -- schedules -----------------------------------------------------------
    def _lr_scale(self) -> float:
        warmup = max(1, self.cfg.training.lr_warmup_steps)
        return min(1.0, (self.step + 1) / warmup)

    def _l1_scale(self) -> float:
        warmup = max(1, self.cfg.training.l1_warmup_steps)
        return min(1.0, (self.step + 1) / warmup)

    # -- dead-feature resampling ----------------------------------------------
    @torch.no_grad()
    def _resample_dead(self, store: ActivationStore) -> int:
        """Re-point dead dictionary entries at poorly reconstructed inputs.

        Anthropic-style resampling: dead decoder rows are reset toward
        activation vectors the SAE currently reconstructs worst (sampled
        proportional to squared error), encoder rows follow at reduced
        norm, and their Adam state is wiped so stale momentum doesn't
        immediately re-kill them.
        """
        dead = dead_feature_mask(self.fire_counts)
        n_dead = int(dead.sum())
        if n_dead == 0:
            return 0

        sample = store.sample(4096, seed=self.cfg.training.seed + self.step).to(self.device)
        out = self.sae(sample)
        errors = (sample - out.reconstruction).pow(2).sum(dim=-1)
        probs = (errors / errors.sum().clamp_min(1e-12)).cpu()
        picks = torch.multinomial(probs, n_dead, replacement=True)
        targets = sample[picks.to(self.device)]  # [n_dead, d_model]

        directions = F.normalize(targets - self.sae.b_dec, dim=-1)
        dead_idx = torch.nonzero(dead, as_tuple=True)[0]
        alive_enc_norm = self.sae.W_enc.data[:, ~dead].norm(dim=0).mean().clamp_min(1e-6)

        self.sae.W_dec.data[dead_idx] = directions
        self.sae.W_enc.data[:, dead_idx] = directions.t() * alive_enc_norm * 0.2
        self.sae.b_enc.data[dead_idx] = 0.0

        # Reset Adam moments for resampled params so old momentum doesn't drag them back.
        for param in (self.sae.W_dec, self.sae.W_enc, self.sae.b_enc):
            state = self.optimizer.state.get(param)
            if state:
                if param is self.sae.W_enc:
                    state["exp_avg"][:, dead_idx] = 0.0
                    state["exp_avg_sq"][:, dead_idx] = 0.0
                else:
                    state["exp_avg"][dead_idx] = 0.0
                    state["exp_avg_sq"][dead_idx] = 0.0

        self.fire_counts.zero_()
        logger.info("Resampled %d dead features at step %d", n_dead, self.step)
        return n_dead

    # -- main loop -------------------------------------------------------------
    def train(self, store: ActivationStore) -> SparseAutoencoder:
        cfg = self.cfg.training
        base_lr = cfg.learning_rate
        log_path = self.paths.training_log_file
        log_path.parent.mkdir(parents=True, exist_ok=True)
        steps_per_epoch = len(store) // cfg.batch_size
        total_steps = steps_per_epoch * cfg.epochs
        logger.info(
            "Training SAE: %s activations, d_hidden=%d, %d steps",
            f"{len(store):,}", self.cfg.d_hidden, total_steps,
        )

        start = time.time()
        with log_path.open("w") as log_file:
            progress = tqdm(total=total_steps, desc="training", unit="step")
            for epoch in range(cfg.epochs):
                batches = store.batches(
                    cfg.batch_size, shuffle=True, seed=cfg.seed + epoch, device=self.device
                )
                for batch in batches:
                    for group in self.optimizer.param_groups:
                        group["lr"] = base_lr * self._lr_scale()

                    out = self.sae(batch, l1_scale=self._l1_scale())
                    self.optimizer.zero_grad(set_to_none=True)
                    out.loss.backward()
                    self.sae.remove_parallel_grads()
                    self.optimizer.step()
                    self.sae.renormalize_decoder()

                    with torch.no_grad():
                        self.fire_counts += (out.latents > 0).long().sum(dim=0)

                    if self.step % cfg.log_every == 0:
                        record = {
                            "step": self.step,
                            "epoch": epoch,
                            "mse": float(out.mse_loss),
                            "l1": float(out.l1_loss),
                            "loss": float(out.loss),
                            "l0": l0_norm(out.latents),
                            "variance_explained": fraction_variance_explained(
                                batch, out.reconstruction
                            ),
                            "dead_features": int(dead_feature_mask(self.fire_counts).sum()),
                            "lr": self.optimizer.param_groups[0]["lr"],
                            "elapsed_s": round(time.time() - start, 1),
                        }
                        log_file.write(json.dumps(record) + "\n")
                        log_file.flush()
                        progress.set_postfix(
                            mse=f"{record['mse']:.4f}", l0=f"{record['l0']:.0f}",
                            fvu=f"{1 - record['variance_explained']:.3f}",
                        )

                    if (
                        cfg.resample_dead_every > 0
                        and self.step > 0
                        and self.step % cfg.resample_dead_every == 0
                        and self.step >= cfg.dead_feature_window
                    ):
                        self._resample_dead(store)

                    if cfg.checkpoint_every > 0 and self.step % cfg.checkpoint_every == 0 and self.step > 0:
                        self.sae.save(self.paths.checkpoints_dir / f"sae_step{self.step}.pt")

                    self.step += 1
                    progress.update(1)
            progress.close()

        self.sae.save(self.paths.sae_weights_file)
        logger.info("Saved final SAE to %s", self.paths.sae_weights_file)
        return self.sae
