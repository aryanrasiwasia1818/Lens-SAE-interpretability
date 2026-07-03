"""Auto-labeling: a cheap, offline heuristic that names most features well.

Monosemantic features usually fire on a recognizable trigger — the same
token, or a tight family of tokens. So the label is built from the
dominant max-tokens across a feature's top examples. Fully offline by
design; an LLM labeler can be layered on later without touching the
analyzer (labelers share the same one-method interface).
"""

from __future__ import annotations

from collections import Counter
from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:  # avoid circular import at runtime
    from lens.features.analyzer import FeatureRecord


class Labeler(Protocol):
    def label(self, record: "FeatureRecord") -> str: ...


class HeuristicLabeler:
    """Label = dominant trigger token(s) + a context hint."""

    def __init__(self, max_trigger_tokens: int = 3) -> None:
        self.max_trigger_tokens = max_trigger_tokens

    def label(self, record: "FeatureRecord") -> str:
        if not record.examples:
            return "(dead)"

        triggers = Counter(e.max_token.strip() or "<space>" for e in record.examples)
        top = triggers.most_common(self.max_trigger_tokens)
        n = len(record.examples)

        # Case 1: one token dominates -> token-level feature.
        if top[0][1] / n >= 0.6:
            return f"fires on '{top[0][0]}'"

        # Case 2: a small token *family* covers most examples. Each family
        # member must recur (count >= 2) — otherwise any 3 distinct one-off
        # tokens would masquerade as a family.
        family = [(t, c) for t, c in top if c >= 2]
        covered = sum(c for _, c in family)
        if family and covered / n >= 0.6:
            names = ", ".join(f"'{t}'" for t, _ in family)
            return f"fires on {names}"

        # Case 3: diffuse -> likely contextual; describe with common context words.
        words = Counter()
        for e in record.examples:
            for token in e.tokens:
                w = token.strip().lower()
                if len(w) > 3 and w.isalpha():
                    words[w] += 1
        common = [w for w, c in words.most_common(3) if c >= 2]
        if common:
            return "contextual: " + ", ".join(common)
        names = ", ".join(f"'{t}'" for t, _ in top)
        return f"mixed triggers ({names})"
