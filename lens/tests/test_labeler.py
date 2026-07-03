"""Tests for the heuristic feature labeler."""

from lens.features.analyzer import Example, FeatureRecord
from lens.features.labeler import HeuristicLabeler


def ex(max_token: str, tokens=None) -> Example:
    tokens = tokens or ["a", max_token, "b"]
    return Example(activation=1.0, max_token=max_token, tokens=tokens,
                   activations=[0.0, 1.0, 0.0], max_index=1)


def test_dominant_token():
    record = FeatureRecord(index=0, examples=[ex(" the")] * 8 + [ex(" a")] * 2)
    assert HeuristicLabeler().label(record) == "fires on 'the'"


def test_token_family():
    examples = [ex(" Monday")] * 3 + [ex(" Tuesday")] * 3 + [ex(" Friday")] * 3 + [ex(" x")]
    record = FeatureRecord(index=1, examples=examples)
    label = HeuristicLabeler().label(record)
    assert label.startswith("fires on") and "Monday" in label


def test_contextual_fallback():
    examples = [
        ex(t, tokens=["deep", "neural", "network", t]) for t in [" x", " y", " z", " q", " w"]
    ]
    record = FeatureRecord(index=2, examples=examples)
    assert HeuristicLabeler().label(record).startswith("contextual:")


def test_dead_feature():
    assert HeuristicLabeler().label(FeatureRecord(index=3)) == "(dead)"
