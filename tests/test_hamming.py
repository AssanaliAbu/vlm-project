"""Image-hash distance used for de-duplication (src/merger/hamming.py; dHash from scripts/06_eval_hashes.py)."""

import numpy as np
import pytest

from merger.hamming import min_dist, popcount, to_bytes

ZERO = "0" * 64
ONES = "f" * 64


def test_identical_hashes_have_distance_zero() -> None:
    h = "0123456789abcdef" * 4
    assert min_dist(to_bytes([h]), to_bytes([h])).tolist() == [0]


def test_known_small_distances() -> None:
    A = to_bytes([ZERO])
    B = to_bytes(["0" * 63 + "1", "f" + "0" * 63, ONES])
    d = _pairwise(A, B)
    assert d.tolist() == [[1, 4, 256]]
    assert min_dist(A, B).tolist() == [1]
    assert popcount(B).tolist() == [1, 4, 256]


def _pairwise(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.array([[int(min_dist(a[None], b[None])[0]) for b in B] for a in A])


def test_symmetric_and_return_b() -> None:
    rng = np.random.default_rng(0)
    A = rng.integers(0, 256, (7, 32), dtype=np.uint8)
    B = rng.integers(0, 256, (5, 32), dtype=np.uint8)
    P = _pairwise(A, B)
    assert np.array_equal(P, _pairwise(B, A).T)
    da, db = min_dist(A, B, chunk=3, return_b=True)  # chunking must not change the result
    assert np.array_equal(da, P.min(1)) and np.array_equal(db, P.min(0))
    assert np.array_equal(min_dist(B, A), db)


def test_empty_side_gives_257() -> None:
    A = to_bytes([ZERO, ONES])
    assert to_bytes([]).shape == (0, 32)
    assert min_dist(A, to_bytes([])).tolist() == [257, 257]


def test_to_bytes_rejects_short_hashes() -> None:
    with pytest.raises(AssertionError):
        to_bytes(["abc"])


def test_dhash_of_identical_images_is_identical(script_function) -> None:
    Image = pytest.importorskip("PIL.Image")
    dhash = script_function("06_eval_hashes.py", "dhash", {"Image": Image})
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    a, b = Image.fromarray(arr), Image.fromarray(arr.copy())
    ha, hb = dhash(a), dhash(b)
    assert len(ha) == 64
    assert min_dist(to_bytes([ha]), to_bytes([hb])).tolist() == [0]
    # a horizontal gradient gets brighter to the right: every "left > right" bit is 0
    grad = Image.fromarray(np.tile(np.arange(0, 255, 3, dtype=np.uint8), (16, 1)))
    assert dhash(grad) == ZERO
    assert min_dist(to_bytes([dhash(grad.transpose(Image.FLIP_LEFT_RIGHT))]), to_bytes([ZERO])).tolist() == [256]
