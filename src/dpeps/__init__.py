"""Keyed count release (initial implementation).

The release keeps a fixed number of counter slots, folding every key into one of
them, so the artifact never grows with the stream length.
"""

_SLOTS = 32
_MAGIC = b"DP0"


def fit(samples):
    counts = [0] * _SLOTS
    width = 0
    for key, _value in samples:
        key = int(key)
        counts[key % _SLOTS] += 1
        if key + 1 > width:
            width = key + 1
    return {"width": width, "counts": counts}


def score(model, queries):
    counts = model["counts"]
    width = model["width"]
    out = []
    for query in queries:
        key = int(query)
        if 0 <= key < width:
            out.append(counts[key % _SLOTS])
        else:
            out.append(0)
    return out


def serialize(model):
    payload = bytearray(_MAGIC)
    payload.append(min(255, model["width"]))
    for value in model["counts"]:
        payload.append(min(255, int(value)))
    return bytes(payload)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported count release format")
    width = data[3]
    return {"width": width, "counts": list(data[4:4 + _SLOTS])}
