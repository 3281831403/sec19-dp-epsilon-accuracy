"""Benchmark harness for sec19-dp-epsilon-accuracy.

Run it from the repository root:

    python tools/bench.py --scale small
    python tools/bench.py --scale large

It prints the quality metric and the serialized model size for the selected
workload scale.  Standard library only, no network and no wall clock.
"""

import argparse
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


SCENARIOS = {
    "small": {'keys': 24, 'rows': 200, 'queries': 60},
    "large": {'keys': 112, 'rows': 1240, 'queries': 90},
}


def run(scale):
    workload = make_workload(41901, **SCENARIOS[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = list(mod.score(mod.deserialize(data), workload["queries"]))
    check_shape(preds, workload["queries"])
    quality = quality_of(preds, workload["truth"])
    return quality, len(data)


def main():
    parser = argparse.ArgumentParser(description="quality and size benchmark")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args()
    quality, size = run(args.scale)
    print("scale=%s quality=%.4f quality_min=%.2f" % (args.scale, quality, QUALITY_MIN))
    print("scale=%s size=%d size_max=%d" % (args.scale, size, SIZE_MAX))
    return 0


if __name__ == "__main__":
    sys.exit(main())
