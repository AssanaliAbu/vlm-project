"""Band selection of the gated zoom (src/merger/fovea.py::band_cells; the paper scripts call it with frac=0.25).

fovea.py imports transformers.masking_utils at module level (for the Fovea class), but band_cells and topk_cells
use only torch. They are therefore compiled from the source of fovea.py itself (ast, the module is not imported),
so these tests run, and test the current code, whether or not transformers is installed.
"""

import ast
from pathlib import Path

import pytest
import torch

FOVEA = Path(__file__).resolve().parents[1] / "src" / "merger" / "fovea.py"


def _load(*names: str) -> list:
    """The top-level functions `names` of fovea.py, compiled with only torch in their namespace."""
    tree = ast.parse(FOVEA.read_text(encoding="utf-8"), filename=str(FOVEA))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names), f"fovea.py: expected one def each of {names}"
    ns: dict = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(FOVEA), "exec"), ns)
    return [ns[n] for n in names]


band_cells, topk_cells = _load("band_cells", "topk_cells")


def _window_sums(score: torch.Tensor, k: int) -> list[float]:
    return [float(score[i : i + k].sum()) for i in range(score.numel() - k + 1)]


def test_band_maximises_window_sum_with_quarter_height() -> None:
    score = torch.tensor([0.1, 0.0, 0.2, 0.9, 0.8, 0.1, 0.0, 0.3, 0.2, 0.1, 0.0, 0.0])  # ch = 12
    m = band_cells(score, cw=5, frac=0.25)
    assert m.shape == (12, 5) and m.dtype == torch.bool
    rows = m.any(1).nonzero().flatten().tolist()
    assert rows == [2, 3, 4]  # round(0.25 * 12) = 3 contiguous rows; window sum 1.9 is the maximum
    assert bool(m[rows].all())  # full width
    assert int(m.sum()) == 3 * 5
    assert float(score[2:5].sum()) == pytest.approx(max(_window_sums(score, 3)))


@pytest.mark.parametrize("peak", [0, 1, 18, 19])
def test_band_stays_inside_the_image_at_the_edges(peak: int) -> None:
    score = torch.zeros(20)
    score[peak] = 1.0
    m = band_cells(score, cw=3, frac=0.25)
    rows = m.any(1).nonzero().flatten().tolist()
    assert len(rows) == 5
    assert rows == list(range(rows[0], rows[0] + 5))
    assert 0 <= rows[0] and rows[-1] <= 19
    assert peak in rows


@pytest.mark.parametrize("ch,expected", [(1, 1), (2, 1), (4, 1), (6, 2), (10, 2), (12, 3), (40, 10)])
def test_band_length_is_rounded_quarter_at_least_one(ch: int, expected: int) -> None:
    m = band_cells(torch.rand(ch), cw=2, frac=0.25)
    assert int(m.any(1).sum()) == expected


def test_band_tie_goes_to_topmost_window() -> None:
    m = band_cells(torch.ones(8), cw=1, frac=0.25)
    assert m[:, 0].tolist() == [True, True] + [False] * 6


def test_band_explicit_start() -> None:
    m = band_cells(torch.rand(8), cw=2, frac=0.25, start=5)
    assert m.any(1).nonzero().flatten().tolist() == [5, 6]


def test_topk_cells() -> None:
    score = torch.tensor([[0.1, 0.9], [0.5, 0.2]])
    assert topk_cells(score, 0.5).tolist() == [[False, True], [True, False]]
    assert int(topk_cells(score, 0.01).sum()) == 1
    assert int(topk_cells(score, 0.0).sum()) == 0
