"""Stock-line interpolation of the report (accuracy of the neighbouring stock budgets at a method's time).

The function lives only in scripts/59_paper_p1_summary.py (`stock_line`), which parses arguments and reads result
files at import time; the test compiles just that function from the unchanged script file (tests/conftest.py).
"""

import numpy as np
import pytest

T280, T560, T1120 = 100.0, 200.0, 400.0  # times (ms) of the three stock budgets
M280, M560, M1120 = 0.50, 0.70, 0.80  # their accuracies


@pytest.fixture
def stock_line(script_function):
    return script_function("59_paper_p1_summary.py", "stock_line", {"np": np})


def _line(f, t):
    return f(np.asarray(t, float), T280, T560, T1120, M280, M560, M1120)


def test_mid_points(stock_line) -> None:
    assert float(_line(stock_line, 150.0)) == pytest.approx(0.60)  # halfway 280 -> 560
    assert float(_line(stock_line, 300.0)) == pytest.approx(0.75)  # halfway 560 -> 1120
    assert float(_line(stock_line, 125.0)) == pytest.approx(0.55)  # lambda = 0.25


def test_end_points(stock_line) -> None:
    assert float(_line(stock_line, T280)) == pytest.approx(M280)
    assert float(_line(stock_line, T560)) == pytest.approx(M560)
    assert float(_line(stock_line, T1120)) == pytest.approx(M1120)


def test_outside_the_range_is_clamped(stock_line) -> None:
    assert float(_line(stock_line, 10.0)) == pytest.approx(M280)
    assert float(_line(stock_line, 1000.0)) == pytest.approx(M1120)


def test_vectorised(stock_line) -> None:
    out = _line(stock_line, [50.0, 150.0, 200.0, 300.0, 500.0])
    assert np.allclose(out, [0.50, 0.60, 0.70, 0.75, 0.80])


def test_matches_report_formula(stock_line) -> None:
    """A_stock(t) = (1 - lambda) A_lo + lambda A_hi, lambda = (t - t_lo) / (t_hi - t_lo)."""
    for t in np.linspace(T280, T1120, 23):
        lo, hi = ((T280, M280), (T560, M560)) if t <= T560 else ((T560, M560), (T1120, M1120))
        lam = (t - lo[0]) / (hi[0] - lo[0])
        assert float(_line(stock_line, t)) == pytest.approx((1 - lam) * lo[1] + lam * hi[1])
