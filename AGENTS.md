# AGENTS.md

This file defines how coding agents should work in this FDVar scratch copy.

## Scope

These instructions apply to the repository rooted at:

`/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1`

The source reference copy is:

`/glade/u/home/zilumeng/SI_recon/FDVar/fdvar`

Treat the home-directory source copy as read-only unless the user explicitly
asks to modify it. All new pseudo-proxy experiments, scripts, configs, and
notes should be created or edited in this scratch copy.

Reference `paper/` when you are unfamiliar with the algorithm.

## Project Context

This project implements LMR4D/FDVar paleoclimate data assimilation using a LIM
prior and proxy observation operators. The main workflow is:

1. Generate or select proxy inputs.
2. Create an experiment YAML under `Final/config/`.
3. Run `run.py <config.yml>`.
4. Optionally run post-processing and verification scripts.

Important files:

- `run.py`: experiment driver.
- `da.py`: weak-constraint 4D-Var optimizer.
- `obs_operator.py`: proxy loading and observation operators.
- `pseudo_proxy/generate_pseudo_proxies.py`: pseudo-proxy generation.
- `analyze/`: local analysis and verification helper scripts.
- `analyze/figures/`: plotting outputs.
- `Final/config/*.yml`: experiment configurations.
- `Final/sub_fdvar_config.sh`: PBS submission wrapper.
- `paper/`: manuscript and project summary reference.

## Path Rules

- Prefer writing new experiment outputs under:
  `/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/Final/res/`
- Put reusable analysis, plotting, metric, and verification helper scripts
  under `analyze/`.
- Do not scatter one-off analysis scripts in the repository root. If a script
  is useful enough to keep, move it into `analyze/` and document its inputs.


## Job Submission Rules

Before submitting jobs from this copy, inspect `Final/sub_fdvar_config.sh`.
Submission scripts must call this scratch-copy driver:

`/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/run.py`

Do not submit expensive PBS jobs unless the user explicitly asks.

## Conda Environment Rules

- Use the `fdvar1` conda environment for all work in this repository.
- The `fdvar1` Python interpreter is:
  `/glade/work/zilumeng/conda-envs/fdvar1/bin/python`
- Prefer calling that interpreter directly for non-interactive checks, for
  example:
  `/glade/work/zilumeng/conda-envs/fdvar1/bin/python -m py_compile run.py da.py obs_operator.py`
- Local interactive commands should activate `fdvar1` before running project
  code.
- PBS scripts in this repository should use `conda activate fdvar1`.
- The old `fdvar` environment is only a cloning/reference source.

## Editing Rules

- Make focused edits only. Avoid broad refactors unless required.
- Preserve existing code style and config structure.
- Do not delete user files or previous experiment outputs without explicit
  confirmation.
- Use `rg` for searching.
- Use `apply_patch` for manual file edits.
- If a file is large or generated, inspect size before copying or editing.

## Git Rules

- Treat this directory as its own local Git repository, separate from the
  parent `SI_recon` repository and separate from the old source copy.
- Before editing, check `git status --short --branch` from this directory.
- Do not stage or commit files outside this repository.
- Do not commit generated results, cache files, job logs, NetCDF outputs, or
  large pseudo-proxy products unless the user explicitly asks.
- Keep source code, experiment YAMLs, manuscript notes, and lightweight metadata
  under version control.
- When adding a new pseudo-proxy experiment, commit the generator/config changes
  separately from any large generated data.
- Never run destructive Git commands such as `git reset --hard`, `git clean`,
  or checkout-based file reverts unless the user explicitly requests them.

## Pseudo-Proxy Experiment Rules

For a new pseudo-proxy type:

1. Keep generated pseudo-proxy data in `pseudo_proxy/<descriptive_name>/`.
2. Keep reusable code changes in `pseudo_proxy/generate_pseudo_proxies.py` or a
   clearly named helper module.
3. Add or copy a matching YAML in `Final/config/`.
4. Set `pseudo: True` in pseudo-proxy assimilation configs.
5. Keep a manifest when possible so truth, noise, and pseudo values can be
   audited later.

Use existing pseudo configs as templates:

- `Final/config/CESM_pseudoPAGES2k_ens001.yml`
