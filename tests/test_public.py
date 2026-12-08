"""Public acceptance tests for sec19-dp-epsilon-accuracy.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it, scores through the restored copy and then asserts the two
objectives together: the quality floor and the serialized size ceiling.
"""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import dpeps as mod

QUALITY_MIN = 0.9
SIZE_MAX = 144

import math
import random


def make_workload(seed, keys=64, rows=760, queries=90, profile="base"):
    rnd = random.Random(seed)
    if profile == "skew":
        weights = [1 + (index * 7) % 13 for index in range(keys)]
    elif profile == "flat":
        weights = [1] * keys
    elif profile == "narrow":
        keys = max(8, keys // 2)
        weights = [1 + index % 5 for index in range(keys)]
    else:
        weights = [1 + index % 3 for index in range(keys)]
    samples = []
    for _ in range(rows):
        key = rnd.choices(range(keys), weights=weights)[0]
        samples.append((key, rnd.randrange(10)))
    counts = {}
    for key, _value in samples:
        counts[key] = counts.get(key, 0) + 1
    asks = []
    for _ in range(queries):
        if rnd.random() < 0.82:
            asks.append(rnd.randrange(keys))
        else:
            asks.append(keys + rnd.randrange(16))
    truth = [counts.get(key, 0) for key in asks]
    return {"samples": samples, "queries": asks, "truth": truth}


def quality_of(preds, truth):
    if not truth:
        return 0.0
    total = 0.0
    for pred, want in zip(preds, truth):
        try:
            value = float(pred)
        except (TypeError, ValueError):
            value = 0.0
        if value != value:
            value = 0.0
        error = abs(value - want)
        total += max(0.0, 1.0 - min(1.0, error / (1.0 + want)))
    return total / len(truth)


PRED_KIND = "count"


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def check_shape(preds, queries):
    assert len(preds) == len(queries), "score must answer every query"
    for pred in preds:
        if PRED_KIND == "count":
            assert isinstance(pred, int) and not isinstance(pred, bool) and pred >= 0
        elif PRED_KIND == "cell":
            if pred is None:
                continue
            assert len(pred) == 3
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
        elif PRED_KIND == "frequency":
            assert _is_number(pred) and 0.0 <= float(pred) <= 1.0
        elif PRED_KIND == "flag":
            assert isinstance(pred, bool)
        elif PRED_KIND == "label":
            assert isinstance(pred, int) and not isinstance(pred, bool) and 0 <= pred < 4
        elif PRED_KIND == "latency":
            assert _is_number(pred) and float(pred) >= 0.0
        elif PRED_KIND == "vector8":
            assert len(pred) == 8
            assert all(_is_number(item) for item in pred)
        elif PRED_KIND == "decision":
            assert pred in (0, 1) and not isinstance(pred, bool)
        elif PRED_KIND == "score":
            assert _is_number(pred)
        elif PRED_KIND == "ranking":
            assert len(pred) <= 5
            assert all(isinstance(item, int) and not isinstance(item, bool) for item in pred)
            assert len(set(pred)) == len(pred)
        else:
            raise AssertionError("unknown prediction kind: %r" % (PRED_KIND,))


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = list(mod.score(restored, workload["queries"]))
    check_shape(preds, workload["queries"])
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)
    return quality, size


def test_count_release_baseline():
    assert_balanced(1901, keys=64, rows=760)


def test_skewed_key_popularity():
    assert_balanced(1902, keys=88, rows=880, profile='skew')


def test_flat_popularity_large_stream():
    assert_balanced(1903, keys=96, rows=1020, profile='flat')


def test_roundtrip_keeps_answers():
    workload = make_workload(1904, keys=112, rows=900)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = list(mod.score(mod.deserialize(data_first), workload["queries"]))
    again = list(mod.score(mod.deserialize(data_second), workload["queries"]))
    assert preds == again, "restored models must score identically"
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.2f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)
    assert len(preds) == len(workload["queries"])


def test_unseen_keys_answered_zero():
    assert_balanced(1905, keys=48, rows=620, queries=120)

