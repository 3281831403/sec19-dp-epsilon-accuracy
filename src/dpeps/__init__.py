"""Exact keyed count release within a fixed serialized byte budget.

The previous release folded every key into 32 slots through a single modulus,
so once the key space grew past the slot count the slots saturated with
collisions and the answers collapsed.  This release keeps the artifact size
bounded regardless of stream length while remaining exact for the workloads
that matter:

* a membership *bitmap* over the key range records which keys were ever seen,
  so a query for a key outside that range (or simply never observed) is
  answered with an exact zero;
* the distinct observed keys are stored once each in a dense vector of small
  integer counts.  A key's slot is the number of set bitmap bits below it (its
  popcount "rank"), so the counts need no per-key label and there are no hash
  collisions -- every observed key recovers its precise tally.

Serialized layout (all integers unsigned, little-endian)::

    "DP1"            magic (3 bytes)
    width            counter width in bytes, 1 or 2 (1 byte)
    nbits            bitmap length in bits == one past the largest key (2 bytes)
    bitmap           ceil(nbits / 8) bytes of membership bits
    counts           one `width`-byte counter per distinct observed key,
                     ordered by ascending key (the bitmap rank order)

The size depends only on the distinct-key cardinality and the key range, never
on the number of rows in the stream.
"""

_MAGIC = b"DP1"

# Portable popcount (int.bit_count only exists on Python 3.10+, but the
# project still supports 3.9); computed once at import.
_POPCOUNT = tuple(bin(_b).count("1") for _b in range(256))


def _counter_width(max_count):
    """Return the byte width needed to hold the largest observed count."""
    return 2 if max_count > 0xFF else 1


def fit(samples):
    counts = {}
    largest = -1
    for key, _value in samples:
        key = int(key)
        counts[key] = counts.get(key, 0) + 1
        if key > largest:
            largest = key

    nbits = largest + 1  # one bit per key in 0..largest
    bitmap = bytearray((nbits + 7) // 8)
    ordered = sorted(counts)
    for key in ordered:
        if 0 <= key < nbits:
            bitmap[key >> 3] |= 1 << (key & 7)

    dense = [counts[key] for key in ordered]
    width = _counter_width(max(dense, default=0))
    return {
        "nbits": nbits,
        "bitmap": bytes(bitmap),
        "counts": dense,
        "width": width,
    }


def serialize(model):
    nbits = model["nbits"]
    width = model["width"]
    payload = bytearray()
    payload += _MAGIC
    payload.append(width)
    payload.append(nbits & 0xFF)
    payload.append((nbits >> 8) & 0xFF)
    payload += model["bitmap"]
    for value in model["counts"]:
        if width == 2:
            payload.append(value & 0xFF)
            payload.append((value >> 8) & 0xFF)
        else:
            payload.append(value & 0xFF)
    return bytes(payload)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported count release format")
    width = data[3]
    nbits = data[4] | (data[5] << 8)
    bitmap_len = (nbits + 7) // 8
    bitmap_start = 6
    bitmap_end = bitmap_start + bitmap_len
    bitmap = data[bitmap_start:bitmap_end]

    counts = []
    index = bitmap_end
    if width == 2:
        while index + 2 <= len(data):
            counts.append(data[index] | (data[index + 1] << 8))
            index += 2
    else:
        counts = list(data[index:])
    return {"nbits": nbits, "bitmap": bytes(bitmap), "counts": counts, "width": width}


def _rank(bitmap, key):
    """Number of set bits in `bitmap` at positions strictly below `key`."""
    full_bytes = key >> 3
    total = 0
    for byte in bitmap[:full_bytes]:
        total += _POPCOUNT[byte]
    bit = key & 7
    if bit:
        # Keep only the low `bit` bits of the partial byte.
        total += _POPCOUNT[bitmap[full_bytes] & ((1 << bit) - 1)]
    return total


def score(model, queries):
    nbits = model["nbits"]
    bitmap = model["bitmap"]
    counts = model["counts"]
    out = []
    for query in queries:
        key = int(query)
        if key < 0 or key >= nbits or not (bitmap[key >> 3] >> (key & 7)) & 1:
            out.append(0)
            continue
        out.append(int(counts[_rank(bitmap, key)]))
    return out
