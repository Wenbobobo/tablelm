"""
64-bit SplitMix hashing, bit-identical between C++ (compiler) and NumPy (runtime).
Mirrors wtable/hash_ops.py from Kim-Ai-gpu/wtable-lm.
"""
import numpy as np

MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)
C1 = np.uint64(0x9E3779B97F4A7C15)
M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)


def splitmix64(x: np.ndarray) -> np.ndarray:
    """Vectorized 64-bit SplitMix finalizer (unsigned uint64 arithmetic)."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + C1
        z = (z ^ (z >> np.uint64(30))) * M1
        z = (z ^ (z >> np.uint64(27))) * M2
        z = z ^ (z >> np.uint64(31))
    return z


def hash_keys(channel_id: int, *arrays: np.ndarray) -> np.ndarray:
    """
    Combine a channel salt and 1..5 integer token/cluster arrays into a 64-bit hash.
    Bit-identical to C++ hash_keys_cpp.
    """
    with np.errstate(over="ignore"):
        h = splitmix64(np.full(arrays[0].shape, np.uint64(channel_id + 1), dtype=np.uint64))
        for arr in arrays:
            v = np.asarray(arr, dtype=np.uint64)
            h = splitmix64(h ^ (v + C1))
    return h


def hash_to_bucket_and_tag(h64: np.ndarray, num_buckets: int):
    """
    Map 64-bit hash to (bucket_idx, 32-bit non-zero tag).
    Tag 0 is reserved for empty slots.
    """
    buckets = (h64 & np.uint64(num_buckets - 1)).astype(np.int64)
    tags = (h64 >> np.uint64(32)).astype(np.uint32)
    tags = np.where(tags == 0, np.uint32(1), tags)
    return buckets, tags
