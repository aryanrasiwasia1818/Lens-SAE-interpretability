"""Stage 3: figure out what each feature means.

Fresh text goes through model + SAE together; for every feature we keep
the top-k activating token positions (min-heaps, bounded memory) with
surrounding context, plus firing density. The result — features.json —
is the sole artifact the viewer needs to browse features.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import torch
from tqdm import tqdm

from lens.config import LensConfig

if TYPE_CHECKING:  # heavy dep — only imported at runtime inside _load_model
    from transformer_lens import HookedTransformer
from lens.features.labeler import HeuristicLabeler
from lens.sae.model import SparseAutoencoder
from lens.utils import RunPaths, get_logger, resolve_device

logger = get_logger("lens.analyze")


@dataclass
class Example:
    """One top-activating snippet for a feature."""

    activation: float
    max_token: str
    tokens: list[str]          # context window around the max token
    activations: list[float]   # per-token feature activation over the window
    max_index: int             # position of max token within the window


@dataclass
class FeatureRecord:
    index: int
    label: str = ""
    max_activation: float = 0.0
    density: float = 0.0       # fraction of tokens on which the feature fires
    examples: list[Example] = field(default_factory=list)


class FeatureAnalyzer:
    """Builds a FeatureRecord for every SAE feature from held-out text."""

    def __init__(self, cfg: LensConfig, paths: RunPaths, model: "HookedTransformer | None" = None) -> None:
        self.cfg = cfg
        self.paths = paths
        self.device = resolve_device(cfg.model.device)
        self.model = model or self._load_model()
        self.sae = SparseAutoencoder.load(paths.sae_weights_file, device=self.device)
        self.sae.eval()

    def _load_model(self) -> "HookedTransformer":
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(self.cfg.model.name, device=str(self.device))
        model.eval()
        return model

    def _eval_token_batches(self):
        """Fixed-length token batches from the *tail* of the corpus (held out).

        Extraction reads documents from the front; analysis skips past
        those so top examples aren't just memorized training activations.
        """
        from datasets import load_dataset

        d = self.cfg.data
        a = self.cfg.analysis
        dataset = load_dataset(d.dataset, split=d.split, streaming=True)
        rows = itertools.islice(dataset, d.max_documents, None)
        chunk, buffer, yielded_tokens = d.context_length, [], 0
        for row in rows:
            text = row.get(d.text_column, "")
            if not isinstance(text, str) or not text.strip():
                continue
            tokens = self.model.to_tokens(text, prepend_bos=True)[0]
            for start in range(0, len(tokens) - chunk + 1, chunk):
                buffer.append(tokens[start : start + chunk])
                if len(buffer) == a.batch_size:
                    yield torch.stack(buffer)
                    yielded_tokens += a.batch_size * chunk
                    buffer = []
                    if yielded_tokens >= a.eval_tokens:
                        return
        if buffer:
            yield torch.stack(buffer)

    @torch.no_grad()
    def run(self) -> dict:
        cfg, a = self.cfg, self.cfg.analysis
        d_hidden = self.sae.d_hidden
        # One bounded min-heap of (activation, counter, payload) per feature.
        heaps: list[list] = [[] for _ in range(d_hidden)]
        fire_counts = torch.zeros(d_hidden, device=self.device)
        max_acts = torch.zeros(d_hidden, device=self.device)
        total_tokens = 0
        counter = itertools.count()  # tie-breaker so heapq never compares payloads

        hook_point = cfg.model.hook_point
        progress = tqdm(desc="analyzing", unit="tok", total=a.eval_tokens)
        for tokens in self._eval_token_batches():
            tokens = tokens.to(self.device)
            _, cache = self.model.run_with_cache(
                tokens, names_filter=hook_point, return_type=None
            )
            acts = cache[hook_point]                     # [batch, seq, d_model]
            latents = self.sae.encode(acts)              # [batch, seq, d_hidden]

            fire_counts += (latents > 0).float().sum(dim=(0, 1))
            max_acts = torch.maximum(max_acts, latents.amax(dim=(0, 1)))
            total_tokens += tokens.numel()

            # Only features that beat their current heap floor need bookkeeping.
            batch_max, _ = latents.reshape(-1, d_hidden).max(dim=0)
            candidates = torch.nonzero(batch_max > 0, as_tuple=True)[0]
            for f in candidates.tolist():
                heap = heaps[f]
                floor = heap[0][0] if len(heap) == a.top_k_examples else 0.0
                fmap = latents[:, :, f]                  # [batch, seq]
                val, flat_idx = fmap.reshape(-1).max(dim=0)
                val = float(val)
                if val <= floor:
                    continue
                b, s = divmod(int(flat_idx), tokens.shape[1])
                lo = max(0, s - a.context_window)
                hi = min(tokens.shape[1], s + a.context_window + 1)
                window_tokens = [self.model.to_string(t) for t in tokens[b, lo:hi]]
                example = Example(
                    activation=val,
                    max_token=self.model.to_string(tokens[b, s]),
                    tokens=window_tokens,
                    activations=[round(float(x), 4) for x in fmap[b, lo:hi]],
                    max_index=s - lo,
                )
                entry = (val, next(counter), example)
                if len(heap) < a.top_k_examples:
                    heapq.heappush(heap, entry)
                else:
                    heapq.heappushpop(heap, entry)
            progress.update(tokens.numel())
        progress.close()

        labeler = HeuristicLabeler()
        records = []
        for f in range(d_hidden):
            examples = [e for _, _, e in sorted(heaps[f], key=lambda t: -t[0])]
            record = FeatureRecord(
                index=f,
                max_activation=float(max_acts[f]),
                density=float(fire_counts[f]) / max(total_tokens, 1),
                examples=examples,
            )
            record.label = labeler.label(record)
            records.append(record)

        alive = [r for r in records if r.density >= a.min_density]
        logger.info(
            "Analyzed %s tokens: %d/%d features alive (density >= %.0e)",
            f"{total_tokens:,}", len(alive), d_hidden, a.min_density,
        )
        payload = {
            "model": cfg.model.name,
            "hook_point": hook_point,
            "d_hidden": d_hidden,
            "eval_tokens": total_tokens,
            "n_alive": len(alive),
            "features": [asdict(r) for r in records if r.examples],
        }
        self.paths.write_json(self.paths.features_file, payload)
        logger.info("Wrote %s", self.paths.features_file)
        return payload
