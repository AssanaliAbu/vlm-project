"""Continuation / stopping rule of refiner run 4 (src/merger/plateau.py) on hand-made validation sequences.

Rule: improvement iff v < (1 - 0.005) * best; 4 non-improving points -> halve the learning rate; after the third
halving the next 4 non-improving points stop the arm ("converged"); a non-finite value stops it at once.
"""

import math
import random

import pytest

from merger.plateau import Plateau, cursor, init_best, pass_order, ramp_lr


def test_defaults_match_the_rule() -> None:
    p = Plateau(lr=3e-4)
    assert (p.rel, p.patience, p.max_halvings) == (0.005, 4, 3)


def test_improvement_threshold_is_strict_half_percent() -> None:
    p = Plateau(lr=1.0, best=1.0, best_step=0)
    assert p.update(0.9951, 1) == "no_improve"  # only 0.49% better
    assert p.update(0.995, 2) == "no_improve"  # exactly 0.5% better: not strictly below
    assert p.best == 1.0 and p.bad == 2
    assert p.update(0.99, 3) == "improved"
    assert (p.best, p.best_step, p.bad) == (0.99, 3, 0)


def test_first_point_without_history_is_an_improvement() -> None:
    p = Plateau(lr=1.0)
    assert p.update(5.0, 10) == "improved"
    assert p.best == 5.0


def test_full_plateau_halves_three_times_then_stops() -> None:
    p = Plateau(lr=8.0, best=1.0, best_step=0)
    events = [p.update(1.0, step) for step in range(1, 17)]
    assert events == (["no_improve"] * 3 + ["halved"]) * 3 + ["no_improve"] * 3 + ["stopped"]
    assert p.lr == 1.0  # 8 / 2**3: the third halving is the last one
    assert p.halvings == 3 and p.halve_steps == [4, 8, 12]
    assert p.stopped and p.stop_reason == "converged" and p.stop_step == 16
    assert p.n_points == 16
    with pytest.raises(AssertionError):
        p.update(0.5, 17)


def test_improvement_resets_patience_but_not_halvings() -> None:
    p = Plateau(lr=1.0, best=1.0, best_step=0)
    seq = [1.0, 1.0, 1.0, 1.0]  # -> halved
    seq += [1.0, 0.9]  # one bad point, then an improvement
    events = [p.update(v, i) for i, v in enumerate(seq, 1)]
    assert events == ["no_improve"] * 3 + ["halved", "no_improve", "improved"]
    assert p.lr == 0.5 and p.halvings == 1 and p.bad == 0 and p.best == 0.9


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None])
def test_non_finite_value_diverges(bad: float | None) -> None:
    p = Plateau(lr=1.0, best=1.0)
    assert p.update(bad, 7) == "diverged"
    assert p.stopped and p.stop_reason == "diverged" and p.stop_step == 7


def test_cap_stop_blocks_further_updates() -> None:
    """The pass / step cap is applied by scripts/89 through stop(step, "cap")."""
    p = Plateau(lr=1.0, best=1.0)
    p.update(0.5, 1)
    p.stop(2, "cap")
    assert p.stopped and p.stop_reason == "cap"
    with pytest.raises(AssertionError):
        p.update(0.1, 3)
    with pytest.raises(AssertionError):
        p.stop(3, "cap")


def test_state_round_trip() -> None:
    p = Plateau(lr=1.0, best=1.0)
    for i, v in enumerate([1.0] * 5 + [0.5], 1):
        p.update(v, i)
    q = Plateau(lr=123.0).load(p.state())
    assert q.state() == p.state()
    q.halve_steps.append(99)  # load() copies the list
    assert p.halve_steps == [4]


def test_init_best_lowest_finite_earliest_tie() -> None:
    hist = [
        {"step": 100, "val_kl": {"a": 0.30, "b": 1.0}},
        {"step": 200, "val_kl": {"a": float("nan"), "b": 0.9}},
        {"step": 300, "val_kl": {"a": 0.20}},
        {"step": 400, "val_kl": {"a": 0.20, "b": None}},
    ]
    assert init_best(hist, "a") == (0.20, 300)
    assert init_best(hist, "b") == (0.9, 200)
    assert init_best(hist, "missing") == (None, None)


def test_pass_order_and_cursor() -> None:
    assert pass_order(1, 6) == [0, 1, 2, 3, 4, 5]
    order = pass_order(3, 50)
    expected = list(range(50))
    random.Random(3).shuffle(expected)
    assert order == expected and sorted(order) == list(range(50))
    assert cursor(0, 10) == (2, 0, 2)
    assert cursor(25, 10) == (4, 5, 4)
    assert cursor(25, 10, first_pass=5) == (7, 5, 7)


def test_ramp_lr() -> None:
    assert ramp_lr(0, 1.0, 3.0, 4) == 1.5
    assert ramp_lr(3, 1.0, 3.0, 4) == 3.0
    assert ramp_lr(10, 1.0, 3.0, 4) == 3.0
    assert ramp_lr(0, 1.0, 3.0, 0) == 3.0
    assert math.isclose(ramp_lr(1, 0.0, 1.0, 4), 0.5)
