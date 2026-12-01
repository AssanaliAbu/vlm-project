"""Hamming distances between 256-bit dHashes (scripts/06_eval_hashes.py::dhash: 64 hex digits). CPU, numpy only.

`to_bytes(hashes)` -> uint8 [N, 32]; `min_dist(A, B)` -> for every row of A the minimum Hamming distance to any
row of B (and, with `return_b=True`, also for every row of B the minimum distance to any row of A), computed in
chunks so memory stays at about chunk x len(B) x 32 bytes.
"""

from collections.abc import Iterable

import numpy as np

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def to_bytes(hashes: Iterable[str]) -> np.ndarray:
    """64-hex-digit dHash strings -> uint8 array [N, 32] (one row of 32 bytes = 256 bits per hash)."""
    hashes = list(hashes)
    if not hashes:
        return np.zeros((0, 32), np.uint8)
    assert all(len(h) == 64 for h in hashes), "expected 64-hex-digit (256-bit) dHashes"
    return np.frombuffer(bytes.fromhex("".join(hashes)), dtype=np.uint8).reshape(len(hashes), 32)


def min_dist(
    A: np.ndarray, B: np.ndarray, chunk: int = 256, return_b: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """A uint8 [n, 32], B uint8 [m, 32] -> int16 [n] (and int16 [m] if return_b); 257 where the other side is empty."""
    n, m = len(A), len(B)
    da = np.full(n, 257, np.int16)
    db = np.full(m, 257, np.int16)
    if n == 0 or m == 0:
        return (da, db) if return_b else da
    for i in range(0, n, chunk):
        x = A[i : i + chunk]
        d = _POP[np.bitwise_xor(x[:, None, :], B[None, :, :])].sum(-1, dtype=np.int16)  # [c, m]
        da[i : i + chunk] = d.min(1)
        if return_b:
            np.minimum(db, d.min(0), out=db)
    return (da, db) if return_b else da


def popcount(A: np.ndarray) -> np.ndarray:
    """Number of set bits per row of a uint8 array [N, 32] -> int16 [N]."""
    return _POP[A].sum(-1, dtype=np.int16)
