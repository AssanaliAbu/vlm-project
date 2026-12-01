"""Resume-check hash over the trainable state (src/merger/resume_hash.py)."""

import torch

from merger.resume_hash import state_hash, state_hash_ext


def _arm(seed: int = 0) -> dict:
    torch.manual_seed(seed)
    m = torch.nn.Linear(4, 3)
    return {"spec": "conv:0", "m": m, "opt": torch.optim.AdamW(m.parameters(), lr=1e-3)}


def _step(arm: dict) -> None:
    arm["m"](torch.ones(2, 4)).sum().backward()
    arm["opt"].step()
    arm["opt"].zero_grad()


def test_deterministic_and_hex() -> None:
    h1, h2 = state_hash([_arm()], 10, 5), state_hash([_arm()], 10, 5)
    assert h1 == h2 and len(h1) == 64
    int(h1, 16)


def test_changes_with_cursor_step_spec_and_weights() -> None:
    base = state_hash([_arm()], 10, 5)
    assert state_hash([_arm()], 11, 5) != base
    assert state_hash([_arm()], 10, 6) != base
    a = _arm()
    a["spec"] = "conv:1"
    assert state_hash([a], 10, 5) != base
    assert state_hash([_arm(seed=1)], 10, 5) != base


def test_optimiser_state_is_covered() -> None:
    a, b = _arm(), _arm()
    _step(a)
    _step(b)
    assert state_hash([a], 1, 1) == state_hash([b], 1, 1)
    a["opt"].state[a["m"].weight]["exp_avg"].add_(1e-3)
    assert state_hash([a], 1, 1) != state_hash([b], 1, 1)


def test_optimiser_second_moment_is_covered() -> None:
    a, b = _arm(), _arm()
    _step(a)
    _step(b)
    assert state_hash([a], 1, 1) == state_hash([b], 1, 1)
    a["opt"].state[a["m"].weight]["exp_avg_sq"].add_(1e-3)
    assert state_hash([a], 1, 1) != state_hash([b], 1, 1)


def test_arm_order_matters() -> None:
    a, b = _arm(0), _arm(1)
    b["spec"] = "attn:0"
    assert state_hash([a, b], 0, 0) != state_hash([b, a], 0, 0)


def test_ext_covers_extra_state() -> None:
    arms = [_arm()]
    e1 = {"plateau": {"conv:0": {"lr": 3e-4, "bad": 1}}, "pass": 2}
    e2 = {"pass": 2, "plateau": {"conv:0": {"bad": 1, "lr": 3e-4}}}  # same content, other key order
    assert state_hash_ext(arms, 0, 0, e1) == state_hash_ext(arms, 0, 0, e2)
    assert state_hash_ext(arms, 0, 0, e1) != state_hash_ext(arms, 0, 0, {**e1, "pass": 3})
    assert state_hash_ext(arms, 0, 0, e1) != state_hash(arms, 0, 0)
