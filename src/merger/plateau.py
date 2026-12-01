"""Refiner run 4 (2026-11-21): continuation with halving on plateau. Pure Python (no torch), CPU-testable.

Rule (notes/decisions.md, entry of 2026-11-21 on refiner run 4, "train to convergence"):
  * every arm starts the continuation at the learning rate `lr` (CONT_LR, default 3e-4), its "best so far" initialised
    from the phase-one validation history (lowest finite value);
  * at each continuation validation point an arm IMPROVES if its validation KL < (1 - rel) * best (rel = 0.005);
    then best = that value and the non-improving counter resets; otherwise the counter grows by one;
  * when the counter reaches `patience` (4): if fewer than `max_halvings` (3) halvings were made, lr is halved and the
    counter resets; otherwise the arm STOPS (reason "converged": patience exhausted at lr / 8);
  * a non-finite validation or training KL stops the arm at once (reason "diverged");
  * an arm still running when the step / pass cap ends the process gets reason "cap" ("NOT CONVERGED at cap"), or
    "time cap" when scripts/89's time guard ends it ("NOT CONVERGED at time cap"); a validation point forced off the grid
    (at the cap or by the time guard) never calls update();
  * CONVERGED therefore means: no 0.5% improvement over 4 consecutive points at each of four learning rates (the halving
    count is never reset), i.e. an improvement rate below about 0.125% per validation point.
`best` changes only on an improvement (the threshold reference); the reported checkpoint is chosen separately (lowest
validation KL over all points, scripts/95 select).

Passes: pass 1 is phase one (file order); continuation pass p >= 2 uses random.Random(p).shuffle(range(n_usable)),
identical for all arms; the first n_sched = (n_usable // accum) * accum positions are consumed (the < accum tail of
the permutation is not consumed in that pass).
"""

import math
import random


def pass_order(p: int, n: int) -> list[int]:
    """Index order (into the usable rows) of pass p (1-based). Pass 1 = file order."""
    idx = list(range(n))
    if p >= 2:
        random.Random(p).shuffle(idx)
    return idx


def cursor(seg_rows: int, n_sched: int, first_pass: int = 2) -> tuple[int, int, int]:
    """Rows consumed in the continuation -> (pass index, position within the pass, permutation seed)."""
    p = first_pass + seg_rows // n_sched
    return p, seg_rows % n_sched, p


def ramp_lr(seg_step: int, lr_from: float, lr_to: float, ramp: int) -> float:
    """Learning rate for continuation step seg_step (0-based: the step being taken). Linear from lr_from to lr_to
    over the first `ramp` steps (step ramp - 1 uses lr_to), then lr_to."""
    if ramp <= 0 or seg_step >= ramp:
        return lr_to
    return lr_from + (lr_to - lr_from) * (seg_step + 1) / ramp


class Plateau:
    """Per-arm continuation state machine (the rule in the module docstring): improvement threshold `rel`,
    `patience` non-improving points, then halve the learning rate; stop after `max_halvings` halvings."""

    FIELDS = (
        "lr",
        "best",
        "best_step",
        "bad",
        "halvings",
        "halve_steps",
        "stopped",
        "stop_reason",
        "stop_step",
        "n_points",
    )

    def __init__(
        self,
        lr: float,
        rel: float = 0.005,
        patience: int = 4,
        max_halvings: int = 3,
        best: float | None = None,
        best_step: int | None = None,
    ) -> None:
        self.rel, self.patience, self.max_halvings = rel, patience, max_halvings
        self.lr, self.best, self.best_step = lr, best, best_step
        self.bad, self.halvings, self.halve_steps = 0, 0, []
        self.stopped, self.stop_reason, self.stop_step, self.n_points = False, None, None, 0

    def state(self) -> dict:
        """JSON-serialisable snapshot of FIELDS (for the resume file)."""
        return {k: (list(getattr(self, k)) if k == "halve_steps" else getattr(self, k)) for k in self.FIELDS}

    def load(self, st: dict) -> "Plateau":
        """Restore FIELDS from a `state()` snapshot; returns self."""
        for k in self.FIELDS:
            setattr(self, k, list(st[k]) if k == "halve_steps" else st[k])
        return self

    def stop(self, step: int, reason: str) -> None:
        """Mark the arm stopped at `step` with `reason` (converged / diverged / cap / time cap)."""
        assert not self.stopped
        self.stopped, self.stop_reason, self.stop_step = True, reason, step

    def update(self, v: float | None, step: int) -> str:
        """One continuation validation point. -> event: improved | no_improve | halved | stopped | diverged."""
        assert not self.stopped, "update on a stopped arm"
        self.n_points += 1
        if v is None or not math.isfinite(v):
            self.stop(step, "diverged")
            return "diverged"
        if self.best is None or v < (1 - self.rel) * self.best:
            self.best, self.best_step, self.bad = v, step, 0
            return "improved"
        self.bad += 1
        if self.bad < self.patience:
            return "no_improve"
        if self.halvings < self.max_halvings:
            self.lr /= 2
            self.halvings += 1
            self.bad = 0
            self.halve_steps.append(step)
            return "halved"
        self.stop(step, "converged")
        return "stopped"


def init_best(history: list[dict], spec: str) -> tuple[float | None, int | None]:
    """Lowest finite validation KL of `spec` in a list of {"step", "val_kl": {spec: v}} records (tie -> earlier step)."""
    pts = [
        (h["val_kl"][spec], h["step"])
        for h in history
        if spec in h["val_kl"] and h["val_kl"][spec] is not None and math.isfinite(h["val_kl"][spec])
    ]
    if not pts:
        return None, None
    v, s = min(pts)
    return v, s
