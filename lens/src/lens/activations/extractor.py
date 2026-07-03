"""Stage 1: harvest residual-stream activations from the base model.

A TransformerLens hook captures the residual stream at one layer while
the frozen model reads real text. Activations stream straight to disk —
nothing accumulates in RAM, so `total_tokens` can exceed memory.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import torch
from tqdm import tqdm

from lens.activations.store import ActivationWriter

if TYPE_CHECKING:  # heavy dep — only imported at runtime inside _load_model
    from transformer_lens import HookedTransformer
from lens.config import LensConfig
from lens.utils import RunPaths, get_logger, resolve_device

logger = get_logger("lens.extract")


class TextTokenBatcher:
    """Tokenize a HF text dataset into fixed-length context windows.

    Documents are tokenized independently and chopped into
    `context_length` chunks (short tails are dropped) so every batch is a
    clean rectangle — no padding, no cross-document token bleed.
    """

    def __init__(self, model: "HookedTransformer", cfg: LensConfig) -> None:
        self.model = model
        self.cfg = cfg

    def _load_texts(self) -> Iterator[str]:
        from datasets import load_dataset

        d = self.cfg.data
        dataset = load_dataset(d.dataset, split=d.split, streaming=True)
        for i, row in enumerate(dataset):
            if i >= d.max_documents:
                break
            text = row.get(d.text_column, "")
            if isinstance(text, str) and text.strip():
                yield text

    def batches(self) -> Iterator[torch.Tensor]:
        """Yield [batch, context_length] int64 token tensors (BOS-prepended)."""
        d = self.cfg.data
        chunk, buffer = d.context_length, []
        for text in self._load_texts():
            tokens = self.model.to_tokens(text, prepend_bos=True)[0]  # [seq]
            for start in range(0, len(tokens) - chunk + 1, chunk):
                buffer.append(tokens[start : start + chunk])
                if len(buffer) == d.extraction_batch_size:
                    yield torch.stack(buffer)
                    buffer = []
        if buffer:
            yield torch.stack(buffer)


class ActivationExtractor:
    """Runs the frozen model over text and writes hook activations to disk."""

    def __init__(self, cfg: LensConfig, paths: RunPaths) -> None:
        self.cfg = cfg
        self.paths = paths
        self.device = resolve_device(cfg.model.device)

    def _load_model(self) -> "HookedTransformer":
        from transformer_lens import HookedTransformer

        logger.info("Loading %s on %s ...", self.cfg.model.name, self.device)
        model = HookedTransformer.from_pretrained(self.cfg.model.name, device=str(self.device))
        model.eval()
        for p in model.parameters():  # frozen: we only read activations
            p.requires_grad_(False)
        return model

    @torch.no_grad()
    def run(self) -> int:
        """Extract up to cfg.data.total_tokens activations. Returns count written."""
        cfg = self.cfg
        model = self._load_model()

        hook_point = cfg.model.hook_point
        if hook_point not in model.hook_dict:
            raise ValueError(
                f"Hook point {hook_point!r} not found in {cfg.model.name}. "
                f"Example valid points: blocks.<L>.hook_resid_pre / hook_resid_post"
            )

        writer = ActivationWriter(
            self.paths.activations_file,
            self.paths.activations_meta_file,
            capacity=cfg.data.total_tokens,
            d_model=cfg.model.d_model,
        )
        batcher = TextTokenBatcher(model, cfg)
        captured: list[torch.Tensor] = []

        def hook(tensor: torch.Tensor, hook) -> None:  # tensor: [batch, seq, d_model]
            acts = tensor[:, 1:, :] if cfg.data.exclude_bos else tensor
            captured.append(acts.reshape(-1, cfg.model.d_model))

        progress = tqdm(total=cfg.data.total_tokens, desc="extracting", unit="tok")
        for tokens in batcher.batches():
            if writer.is_full:
                break
            captured.clear()
            model.run_with_hooks(
                tokens.to(self.device),
                fwd_hooks=[(hook_point, hook)],
                return_type=None,  # skip logits: we only want the hook
            )
            written = writer.append(captured[0])
            progress.update(written)
        progress.close()

        writer.finalize(
            extra_meta={
                "model": cfg.model.name,
                "hook_point": hook_point,
                "dataset": cfg.data.dataset,
                "context_length": cfg.data.context_length,
                "exclude_bos": cfg.data.exclude_bos,
            }
        )
        logger.info("Wrote %s activations to %s", f"{writer.count:,}", self.paths.activations_file)
        if writer.count < cfg.data.total_tokens:
            logger.warning(
                "Corpus exhausted at %s/%s tokens — raise data.max_documents "
                "or lower data.total_tokens.", f"{writer.count:,}", f"{cfg.data.total_tokens:,}"
            )
        return writer.count
