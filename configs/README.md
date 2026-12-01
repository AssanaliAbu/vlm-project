# configs/

One YAML file per reported experiment. Each file holds the exact settings of the run behind the report's numbers,
transcribed from the shell pipeline that ran it on RunPod (`scripts/run_*.sh`) and from the argparse defaults of the
scripts it called, and checked against the arguments the runs recorded (`meta.json`, `summary.json`, `logs/`).
`scripts/run_config.py` executes a file's steps in order:

```bash
python3 scripts/run_config.py configs/<file>.yaml --dry-run          # check and print the commands, run nothing
python3 scripts/run_config.py configs/<file>.yaml                    # run every step (GPU)
python3 scripts/run_config.py configs/<file>.yaml --only eval        # run selected steps (also "manual" ones)
python3 scripts/run_config.py configs/<file>.yaml --set RES=/tmp/x   # override an entry of `vars`
```

Before anything runs, the launcher checks the selected steps only: every script must exist, and every option it is
given must be declared by an `add_argument` call in that script (read from the source, so it works without a GPU or
the ML packages). It does not check positional sub-commands, required options, option values, or `cmd` steps.
Checkpoint patterns (`--ckpt LABEL=GLOB`, `--ref_ckpts`, `{glob: ...}`) that match no file are printed as WARNING
lines (dry run and real run); the run is not stopped, because an earlier step may create them. Every step gets
`GIT_COMMIT` (default `git rev-parse HEAD`; recorded in the scripts' meta files) and
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (the allocator setting of the reported runs), unless already set.
`--set` may be repeated or take several NAME=VALUE pairs.

| File | Pipeline it was transcribed from | Report table / figure it feeds | Reported hardware |
|---|---|---|---|
| `refiner_train.yaml` | `scripts/run_refiner3.sh` (commit `cb636fa`) | Table 1 (one-pass comparison in the text), phase one of the converged refiners; `outputs/results/refiner_run3/` | RTX PRO 4500 Blackwell Server Edition, 32 GB |
| `refiner_continue.yaml` | `scripts/run_refiner4.sh`, `PART=28k` (140: `e3bb6ed`, 280: `2379464`) | Table 1 (converged CNN / Transformer rows); `outputs/results/refiner_run4/` | 140: RTX PRO 4500 BSE; 280: RTX 5090 |
| `refiner_eval.yaml` | the `scripts/40_eval_transfer.py` calls of both pipelines + next-budget stock rows of `scripts/run_run2.sh` | Table 1 (all rows), "Refiner on Unseen Datasets", refiner module time; `summary.md` of runs 3 and 4 | as the two runs above |
| `zoom_validation.yaml` | `scripts/run_paper_p1.sh` (commit `4d34745`), device a (+ `timing_b` for device b) | Fig. 2, "Gated Zoom at Equal Time"; `outputs/results/paper_p1/` | a: RTX PRO 4500 BSE; b: RTX A4000 (timing only) |
| `zoom_test.yaml` | `scripts/run_paper_p6.sh` (commit `92ed847`) | Table 2 (hidden test sets); `outputs/results/paper_p6_test/` | RTX PRO 4500 BSE |

Run order for a full reproduction: `refiner_train` → `refiner_continue` → `refiner_eval`; `zoom_validation` →
`zoom_test` (independent of the refiner). `make train`, `make eval`, `make eval-release` and `make eval-test` call these (see `Makefile`).

## Keys

| Key | Meaning |
|---|---|
| `name` | Short name, printed by the launcher. |
| `model` | Hugging Face id of the frozen model (`google/gemma-4-E4B-it`; the pods used snapshot `4ecc2ba6…`). |
| `seeds` | Every seed the run depends on, stated explicitly (see "Seeds" below). Printed by the launcher. |
| `data_seed` | (`refiner_train`) seed of the stream shuffle in `scripts/06` / `43` and of the image split in `scripts/88` (`scripts/06` also uses it for the question choice and row shuffle; `scripts/43` uses a fixed `random.Random(1)` for those, see "Seeds"). |
| `hardware` | GPU of the reported run and recorded peak memory / time. Documentation only. |
| `settings` | The run's hyperparameters and data facts in readable form (learning rates, steps, batch, schedule, data mix and sha256 of the manifests, question counts, thresholds file and its sha256, original pod folders). Documentation only: the launcher does not read it; the values that matter are also in `steps`. |
| `vars` | Paths substituted into `${NAME}` in the step arguments; override with `--set NAME=VALUE`. Defaults write to `data/` and `outputs/repro/` (both git-ignored), so the rerun steps do not write into the reported `outputs/results/`. The one exception is the manual step `server_stats` of `zoom_test.yaml`: `scripts/78` takes no arguments, reads the server's per-sample downloads under `outputs/results/paper_p6_test/` and overwrites `server_stats.json` / `server_stats.md` there; it runs only when named with `--only server_stats`. |
| `steps` | Ordered list. Each step has a `name` and either `script` (a Python file, run with the current interpreter from the repository root) + `args`, or `cmd` (a plain command, used for `mkdir` / `cp` of logs between folders as the pipelines did). |
| `args` | Argument list. Strings and numbers are passed as they are (after `${…}` substitution). `{glob: PATTERN}` expands to the sorted matching files (where the pipeline used an unquoted shell glob). Quoted globs such as `"28kc=…/best/*_best.pt"` are passed literally: `scripts/40` and `scripts/89` expand them themselves. |
| `manual` | `true`: the step runs only when named with `--only` (second-GPU timing, statistics after the server upload). |

## What was left out of the pipelines, and why

- Pod machinery with no effect on results: commit-stamp check of the shipped `git archive`, hard-stop timers and the
  continuation's time guard (`--deadline_file`, `--reserve_s`; it never fired), GO files, cost projections, the
  self-tests and 1,000-row dry runs, smoke runs, `--threads` (set to the pod's CPU quota).
- Exact values kept even where they equal a default (`--n 2000`, `--fast_check 10`, `--chunk 6`); a few seeds equal
  to the default are written out (`--seed 0` in `scripts/06` / `43`) so that every seed option is visible (the fixed
  `random.Random(1)` inside `scripts/43` is not an option; it is listed under "Seeds").

## Inputs that are not produced by these configs

- Training data: The Cauldron subsets, streamed from the Hub by `scripts/06` / `43` (see `scripts/download_data.py`).
  Evaluation sets are streamed by `scripts/40`, `58`, `60`, `76`.
- De-duplication hash files (committed): `outputs/results/smoke_armA/data/eval_hashes.json`,
  `outputs/results/refiner_run2/dedup/hash_*.json`.
- Submission template of the test run (committed): `notes/samples/docvqa_task1_example.json`, the benchmark's
  example file with empty answers; `scripts/76` and `77` read it by default (`--example`).
- 4k reference checkpoints (rows `4k` / `4k1p`, and `--ref_ckpts` of training): run-1 Transformer and run-2 CNN
  finals in `outputs/ckpt_refiner/rung{140,280}/attn_[012]_final.pt` and
  `outputs/ckpt_refiner2/runA/rung{140_t560,280_t1120}/conv_[012]_final.pt` (git-ignored; shipped with the checkpoints).
- Run-2 rows that the summaries pair with (`--run2 outputs/results/refiner_run2`, committed).
- Validation-run thresholds for the test run: `outputs/results/paper_p1/thresholds.json` (sha256 `90b2d899…`,
  checked by `scripts/76` and `77`). The timing steps of `zoom_validation.yaml` use that run's own
  `${RES}/thresholds.json`, as the pipeline and `scripts/59 --stage final` did.

To evaluate the released checkpoints instead of retrained ones, `make eval-release` runs:
`python3 scripts/run_config.py configs/refiner_eval.yaml --set CK3=outputs/ckpt_refiner3 CK4_140=outputs/ckpt_refiner4/rung140 CK4_280=outputs/ckpt_refiner4/rung280 --only run4_eval_140 run4_transfer_140 run4_eval_280`
(the summary steps also need the training logs that the two training configs copy into `outputs/repro/…/train/`).

## Seeds

| Seed | Where |
|---|---|
| 0, 1, 2 | refiner initialisation, one arm per seed (`--arms conv:0 conv:1 conv:2 attn:0 attn:1 attn:2`) |
| 0 | `scripts/06 --seed 0`: stream shuffle, per-image QA choice and row shuffle of the 4,000-row base mix; `scripts/43 --seed 0`: stream shuffle only; held-out split by image (`scripts/88 --seed 0`) |
| 1 | `scripts/43`: per-image QA choice and shuffle of the new rows (`random.Random(1)`, fixed in the code, not an option) |
| p = 2, 3, … | row order of continuation pass p (`random.Random(p)` in `scripts/89 --schedule plateau`) |
| 0 | bootstrap resamples of the refiner summaries (`numpy.random.default_rng(0)`, 2,000 resamples) |
| 0 | zoom calibration stream (`the_cauldron … .shuffle(seed=0, buffer_size=1000)`, `random.Random(0)` in `scripts/58`) |
| 20261117 / 20261118 | timing samples of the validation / test run (`scripts/59` / `77 --stage sample`) |

Gemma runs in bfloat16 with greedy decoding; GPU kernels are not bit-deterministic across devices, so a rerun on
another GPU can differ in single answers (the zoom runs check agreement against the stored rows: `scripts/76 --mode smoke`).
