"""Deterministic sha256 over trainable state (refiner run 3 resume check, 2026-11-21).

`state_hash(arms, n_used, step)`: arms in order; per arm its spec, then every parameter by name (raw bytes on CPU),
then for every parameter (same order) the optimiser state tensors step / exp_avg / exp_avg_sq (raw bytes on CPU, or a
marker if the parameter has no state yet); finally the row cursor and the step. Used by scripts/89: recorded when
resume.pt is written, recomputed from the restored objects right after loading, and compared (fatal on mismatch).
"""

import hashlib

import torch


def _bytes(t):
    t = t.detach() if torch.is_tensor(t) else torch.tensor(t)
    return t.cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""


def state_hash(arms: list[dict], n_used: int, step: int) -> str:
    """sha256 hex digest of the arms' parameters, optimiser state, row cursor and step (see module docstring)."""
    h = hashlib.sha256()
    for a in arms:
        h.update(f"arm:{a['spec']}".encode())
        named = list(a["m"].named_parameters())
        for name, p in named:
            h.update(f"param:{name}:{tuple(p.shape)}:{p.dtype}".encode())
            h.update(_bytes(p))
        for name, p in named:
            st = a["opt"].state.get(p)
            if not st:
                h.update(f"nostate:{name}".encode())
                continue
            for key in ("step", "exp_avg", "exp_avg_sq"):
                h.update(f"opt:{name}:{key}".encode())
                h.update(_bytes(st[key]))
    h.update(f"cursor:{int(n_used)}:step:{int(step)}".encode())
    return h.hexdigest()


def state_hash_ext(arms: list[dict], n_used: int, step: int, extra: dict) -> str:
    """Refiner run 4 (added 2026-11-21; state_hash above unchanged): state_hash plus a canonical JSON of the extra
    state (per-arm plateau state and learning rate, stopped flags, optimiser-step counts, pass index, position within
    the pass, permutation seed). Python's json writes floats with repr, so the encoding is exact."""
    import json

    h = hashlib.sha256()
    h.update(state_hash(arms, n_used, step).encode())
    h.update(json.dumps(extra, sort_keys=True, allow_nan=True, separators=(",", ":")).encode())
    return h.hexdigest()
