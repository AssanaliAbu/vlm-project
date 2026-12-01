"""Run the steps of a YAML experiment config (configs/*.yaml) as subprocesses.

Each step is a Python script under the repository plus its argument list, or a plain command (`cmd`).
`${NAME}` in an argument is replaced by `vars.NAME` from the config (override with --set NAME=VALUE ...);
an argument written as {glob: PATTERN} expands to the sorted matching paths, as an unquoted shell
glob would. Before anything runs, every selected script must exist and every option it is given must be
declared by an `add_argument` call in that script (read with `ast`, no import, so no GPU is needed).
Not checked: positional sub-commands, required options, values, and `cmd` steps.
Checkpoint patterns (`--ckpt LABEL=GLOB`, `--ref_ckpts GLOB ...`, {glob: ...}) that match no file are
reported as WARNING lines; the run still goes on (an earlier step may create the files).
Steps marked `manual: true` run only when named with --only.
Every step runs from the repository root with GIT_COMMIT (default: `git rev-parse HEAD`; the scripts record it
in their meta files) and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (the allocator setting of the
reported runs and their peak-memory figures); values already set in the environment are kept.

Usage: python3 scripts/run_config.py configs/refiner_train.yaml [--dry-run] [--only STEP ...] [--set NAME=VALUE ...]
"""

from __future__ import annotations

import argparse
import ast
import glob
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
VAR = re.compile(r"\$\{(\w+)\}")
GLOB_OPTIONS = ("--ckpt", "--ref_ckpts")  # options whose values are checkpoint globs (scripts/40, scripts/89)


def substitute(text: str, variables: dict[str, str]) -> str:
    """Replace every ${NAME} in `text` by its value; an unknown name is an error."""

    def repl(m: re.Match[str]) -> str:
        if m.group(1) not in variables:
            raise SystemExit(f"unknown variable ${{{m.group(1)}}} in '{text}'")
        return variables[m.group(1)]

    return VAR.sub(repl, text)


def repo_relative(path: str) -> str:
    """`path` relative to the repository root when it lies inside it, else unchanged (absolute)."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return path


def expand_args(raw: list[Any], variables: dict[str, str], warnings: list[str] | None = None) -> list[str]:
    """Turn a YAML argument list into argv strings (variables substituted, {glob: ...} expanded).

    An unmatched {glob: ...} is kept as written (like bash) and, if `warnings` is given, reported there.
    """
    out: list[str] = []
    for a in raw:
        if isinstance(a, dict) and set(a) == {"glob"}:
            pattern = substitute(str(a["glob"]), variables)
            matches = sorted(glob.glob(str(ROOT / pattern)))  # an absolute pattern replaces ROOT
            if not matches and warnings is not None:
                warnings.append(f"{{glob: {pattern}}} matches no file")
            out += [repo_relative(m) for m in matches] or [pattern]
        elif isinstance(a, (str, int, float)) and not isinstance(a, bool):
            out.append(substitute(str(a), variables))
        else:
            raise SystemExit(f"unsupported argument {a!r} (use a string, a number or {{glob: PATTERN}})")
    return out


def missing_checkpoints(argv: list[str]) -> list[str]:
    """Warnings for the --ckpt LABEL=GLOB / --ref_ckpts GLOB ... values of `argv` that match no file."""
    out: list[str] = []
    opt = None
    for a in argv:
        if a.startswith("--"):
            opt = a if a in GLOB_OPTIONS else None
            continue
        if opt is None:
            continue
        pattern = a.split("=", 1)[1] if opt == "--ckpt" and "=" in a else a
        if not glob.glob(str(ROOT / pattern)):
            out.append(f"{opt} {a}: matches no file")
        if opt == "--ckpt":  # one value per --ckpt (action="append"); --ref_ckpts takes several
            opt = None
    return out


def declared_options(script: Path) -> set[str] | None:
    """Option strings ('--x', '-x') declared by add_argument calls in `script`; None if it has none."""
    opts: set[str] = set()
    found = False
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"), filename=str(script))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            found = True
            opts |= {c.value for c in node.args if isinstance(c, ast.Constant) and str(c.value).startswith("-")}
    return opts if found else None


def check_step(name: str, script: Path, argv: list[str]) -> str:
    """Fail if the script is missing or an option is not declared; return a short note for the log."""
    if not script.is_file():
        raise SystemExit(f"[{name}] script not found: {script}")
    opts = declared_options(script)
    if opts is None:
        return "no argparse in the script (positional sys.argv only): options not checked"
    bad = [a.split("=", 1)[0] for a in argv if a.startswith("-") and not re.fullmatch(r"-\d.*", a)]
    bad = [a for a in bad if a not in opts]
    if bad:
        raise SystemExit(f"[{name}] {repo_relative(str(script))} does not declare option(s) {bad}")
    return "options checked against the script's argparse"


def parse_sets(pairs: list[str], variables: dict[str, str], config: Path) -> None:
    """Apply --set NAME=VALUE overrides to `variables` in place (unknown name or missing '=' is an error)."""
    for kv in pairs:
        k, eq, v = kv.partition("=")
        if not eq or not k:
            raise SystemExit(f"--set {kv!r}: expected NAME=VALUE")
        if k not in variables:
            raise SystemExit(f"--set {k}: not a variable of {config} (known: {sorted(variables)})")
        variables[k] = v


def step_environment() -> dict[str, str]:
    """Environment of every step: GIT_COMMIT and PYTORCH_CUDA_ALLOC_CONF added unless already set."""
    env = dict(os.environ)
    if not env.get("GIT_COMMIT"):
        try:
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
            env["GIT_COMMIT"] = head.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            env["GIT_COMMIT"] = "unknown"  # not a git checkout (e.g. an unpacked archive)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def main() -> int:
    """Parse the command line, validate every selected step, then print and (unless --dry-run) run them."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, help="YAML file in configs/")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the commands, run nothing")
    ap.add_argument("--only", nargs="+", default=None, metavar="STEP", help="run only these steps (also manual ones)")
    ap.add_argument(
        "--set",
        nargs="+",
        action="extend",
        default=[],
        metavar="NAME=VALUE",
        help="override entries of the config's vars",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    variables = {k: str(v) for k, v in (cfg.get("vars") or {}).items()}
    parse_sets(args.set, variables, args.config)
    steps = cfg.get("steps") or []
    names = [s["name"] for s in steps]
    if args.only and (unknown := sorted(set(args.only) - set(names))):
        raise SystemExit(f"--only: unknown step(s) {unknown}; steps are {names}")
    selected = [s for s in steps if (s["name"] in args.only if args.only else not s.get("manual", False))]

    plan: list[tuple[str, list[str]]] = []
    warnings: list[str] = []
    for s in selected:  # validate everything before running anything
        step_warnings: list[str] = []
        argv = expand_args(s.get("args") or [], variables, step_warnings)
        if "script" in s:
            script = ROOT / substitute(s["script"], variables)
            note = check_step(s["name"], script, argv)
            step_warnings += missing_checkpoints(argv)
            plan.append((s["name"], [sys.executable, repo_relative(str(script)), *argv]))
        else:
            note = "plain command, not checked"
            plan.append((s["name"], expand_args(s["cmd"], variables)))
        print(f"# [{s['name']}] {note}", flush=True)
        warnings += [f"[{s['name']}] {w}" for w in step_warnings]

    for w in warnings:  # not fatal: an earlier step of the same run may write these files
        print(f"WARNING {w}", flush=True)
    env = step_environment()
    print(f"# config {args.config} ({cfg.get('name', '?')}): {len(plan)} step(s), seeds {cfg.get('seeds')}", flush=True)
    print(f"# GIT_COMMIT={env['GIT_COMMIT']} PYTORCH_CUDA_ALLOC_CONF={env['PYTORCH_CUDA_ALLOC_CONF']}", flush=True)
    for name, cmd in plan:
        print(f"\n[{name}] $ {shlex.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        rc = subprocess.call(cmd, cwd=ROOT, env=env)
        if rc != 0:
            print(f"[{name}] FAILED with exit code {rc}", file=sys.stderr)
            return rc
    print("\n# dry run: nothing was executed" if args.dry_run else "\n# all steps finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
