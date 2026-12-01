"""The YAML step launcher scripts/run_config.py, run as a subprocess on a temporary config and dummy script."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("yaml")  # the launcher reads configs with pyyaml (requirements.txt)

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts" / "run_config.py"

DUMMY = textwrap.dedent(
    """
    import argparse, json, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--files", nargs="*", default=[])
    a = ap.parse_args()
    env = {k: os.environ.get(k) for k in ("GIT_COMMIT", "PYTORCH_CUDA_ALLOC_CONF")}
    with open(a.out, "w") as f:
        json.dump({"files": a.files, "env": env}, f)
    """
)


def _setup(tmp_path: Path, args: str, extra_vars: str = "") -> tuple[Path, Path]:
    """Write the dummy script and a one-step config; return (config, marker file the step writes)."""
    script = tmp_path / "dummy.py"
    script.write_text(DUMMY, encoding="utf-8")
    marker = tmp_path / "marker.json"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        textwrap.dedent(
            f"""
            name: t
            vars:
              OUT: {marker}
              SCRIPT: {script}
            {extra_vars}
            steps:
              - name: one
                script: "${{SCRIPT}}"
                args: {args}
              - name: hand
                manual: true
                cmd: [sh, -c, "exit 7"]
            """
        ),
        encoding="utf-8",
    )
    return cfg, marker


def _run(cfg: Path, *extra: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(LAUNCHER), str(cfg), *extra], cwd=REPO, capture_output=True, text=True, env=env
    )


def test_substitution_and_dry_run_executes_nothing(tmp_path: Path) -> None:
    cfg, marker = _setup(tmp_path, '[--out, "${OUT}"]')
    r = _run(cfg, "--dry-run")
    assert r.returncode == 0, r.stderr
    assert f"--out {marker}" in r.stdout
    assert "[hand]" not in r.stdout  # manual steps run only with --only
    assert "dry run: nothing was executed" in r.stdout
    assert not marker.exists()


def test_real_run_passes_git_commit_and_allocator_setting(tmp_path: Path) -> None:
    import json

    cfg, marker = _setup(tmp_path, '[--out, "${OUT}"]')
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_COMMIT", "PYTORCH_CUDA_ALLOC_CONF")}
    env["GIT_COMMIT"] = "abc123"
    r = _run(cfg, env=env)
    assert r.returncode == 0, r.stderr
    got = json.loads(marker.read_text())["env"]
    assert got == {"GIT_COMMIT": "abc123", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert "# GIT_COMMIT=abc123 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in r.stdout


def test_set_single_and_repeated(tmp_path: Path) -> None:
    cfg, _ = _setup(tmp_path, '[--out, "${OUT}/${A}/${B}"]', extra_vars="  A: a0\n              B: b0")
    r = _run(cfg, "--dry-run", "--set", "A=a1")
    assert r.returncode == 0, r.stderr
    assert "/a1/b0" in r.stdout
    r = _run(cfg, "--dry-run", "--set", "A=a1", "--set", "B=b1")  # repeated --set: both apply
    assert r.returncode == 0, r.stderr
    assert "/a1/b1" in r.stdout
    r = _run(cfg, "--dry-run", "--set", "A=a2", "B=b2")
    assert "/a2/b2" in r.stdout


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--set", "A"], "expected NAME=VALUE"),
        (["--set", "=x"], "expected NAME=VALUE"),
        (["--set", "NOPE=1"], "not a variable"),
        (["--only", "nope"], "unknown step"),
    ],
)
def test_bad_command_line_exits_non_zero(tmp_path: Path, extra: list[str], message: str) -> None:
    cfg, marker = _setup(tmp_path, '[--out, "${OUT}"]', extra_vars="  A: a0")
    r = _run(cfg, "--dry-run", *extra)
    assert r.returncode != 0
    assert message in r.stderr
    assert not marker.exists()


def test_unknown_option_and_unknown_variable_exit_non_zero(tmp_path: Path) -> None:
    cfg, marker = _setup(tmp_path, '[--out, "${OUT}", --bogus, 1]')
    r = _run(cfg)  # a real run: validation happens before anything executes
    assert r.returncode != 0 and "does not declare option(s) ['--bogus']" in r.stderr
    assert not marker.exists()
    cfg, marker = _setup(tmp_path, '[--out, "${MISSING}"]')
    r = _run(cfg, "--dry-run")
    assert r.returncode != 0 and "unknown variable ${MISSING}" in r.stderr


def test_unmatched_checkpoint_globs_warn_but_do_not_fail(tmp_path: Path) -> None:
    args = '[--out, "${OUT}", --ckpt, "x=no/such/dir/*.pt", --files, {glob: "no/such/*.json"}]'
    cfg, _ = _setup(tmp_path, args)
    r = _run(cfg, "--dry-run")
    assert r.returncode == 0, r.stderr
    assert "WARNING [one] --ckpt x=no/such/dir/*.pt: matches no file" in r.stdout
    assert "WARNING [one] {glob: no/such/*.json} matches no file" in r.stdout


def test_absolute_glob_outside_the_repository(tmp_path: Path) -> None:
    import json

    for n in ("b.txt", "a.txt"):
        (tmp_path / n).write_text("x")
    cfg, marker = _setup(tmp_path, f'[--out, "${{OUT}}", --files, {{glob: "{tmp_path}/*.txt"}}]')
    r = _run(cfg)
    assert r.returncode == 0, r.stderr
    assert json.loads(marker.read_text())["files"] == [str(tmp_path / "a.txt"), str(tmp_path / "b.txt")]


def test_failing_step_stops_the_run(tmp_path: Path) -> None:
    cfg, _ = _setup(tmp_path, '[--out, "${OUT}"]')
    r = _run(cfg, "--only", "hand")
    assert r.returncode == 7
    assert "[hand] FAILED with exit code 7" in r.stderr
