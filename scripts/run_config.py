"""Run the steps of a YAML experiment config (configs/*.yaml) as subprocesses.

Each step is a Python script under the repository plus its argument list, or a plain command (`cmd`).
`${NAME}` in an argument is replaced by `vars.NAME` from the config (override with --set NAME=VALUE);
an argument written as {glob: PATTERN} expands to the sorted matching paths, as an unquoted shell
glob would. Before anything runs, every script must exist and every option it is given must be
declared by an `add_argument` call in that script (read with `ast`, no import, so no GPU is needed).
Steps marked `manual: true` run only when named with --only.

Usage: python3 scripts/run_config.py configs/refiner_train.yaml [--dry-run] [--only STEP ...] [--set NAME=VALUE ...]
"""

from __future__ import annotations

import argparse
import ast
import glob
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
VAR = re.compile(r"\$\{(\w+)\}")


def substitute(text: str, variables: dict[str, str]) -> str:
    """Replace every ${NAME} in `text` by its value; an unknown name is an error."""

    def repl(m: re.Match[str]) -> str:
        if m.group(1) not in variables:
            raise SystemExit(f"unknown variable ${{{m.group(1)}}} in '{text}'")
        return variables[m.group(1)]

    return VAR.sub(repl, text)


def expand_args(raw: list[Any], variables: dict[str, str]) -> list[str]:
    """Turn a YAML argument list into argv strings (variables substituted, {glob: ...} expanded)."""
    out: list[str] = []
    for a in raw:
        if isinstance(a, dict) and set(a) == {"glob"}:
            pattern = substitute(str(a["glob"]), variables)
            matches = sorted(glob.glob(str(ROOT / pattern)))
            out += [str(Path(m).relative_to(ROOT)) for m in matches] or [pattern]  # unmatched: keep, like bash
        elif isinstance(a, (str, int, float)) and not isinstance(a, bool):
            out.append(substitute(str(a), variables))
        else:
            raise SystemExit(f"unsupported argument {a!r} (use a string, a number or {{glob: PATTERN}})")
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
        raise SystemExit(f"[{name}] {script.relative_to(ROOT)} does not declare option(s) {bad}")
    return "options checked against the script's argparse"


def main() -> int:
    """Parse the command line, validate every selected step, then print and (unless --dry-run) run them."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", type=Path, help="YAML file in configs/")
    ap.add_argument("--dry-run", action="store_true", help="validate and print the commands, run nothing")
    ap.add_argument("--only", nargs="+", default=None, metavar="STEP", help="run only these steps (also manual ones)")
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="override entries of the config's vars")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    variables = {k: str(v) for k, v in (cfg.get("vars") or {}).items()}
    for kv in args.set:
        k, _, v = kv.partition("=")
        if k not in variables:
            raise SystemExit(f"--set {k}: not a variable of {args.config} (known: {sorted(variables)})")
        variables[k] = v
    steps = cfg.get("steps") or []
    names = [s["name"] for s in steps]
    if args.only and (unknown := sorted(set(args.only) - set(names))):
        raise SystemExit(f"--only: unknown step(s) {unknown}; steps are {names}")
    selected = [s for s in steps if (s["name"] in args.only if args.only else not s.get("manual", False))]

    plan: list[tuple[str, list[str]]] = []
    for s in selected:  # validate everything before running anything
        argv = expand_args(s.get("args") or [], variables)
        if "script" in s:
            script = ROOT / substitute(s["script"], variables)
            note = check_step(s["name"], script, argv)
            plan.append((s["name"], [sys.executable, str(script.relative_to(ROOT)), *argv]))
        else:
            note = "plain command, not checked"
            plan.append((s["name"], expand_args(s["cmd"], variables)))
        print(f"# [{s['name']}] {note}", flush=True)

    print(f"# config {args.config} ({cfg.get('name', '?')}): {len(plan)} step(s), seeds {cfg.get('seeds')}", flush=True)
    for name, cmd in plan:
        print(f"\n[{name}] $ {shlex.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            print(f"[{name}] FAILED with exit code {rc}", file=sys.stderr)
            return rc
    print("\n# dry run: nothing was executed" if args.dry_run else "\n# all steps finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
