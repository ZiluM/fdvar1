# Independent Verification Design

## Goal

For each parent experiment, create repeated child experiments for independent verification:

- each child experiment re-runs assimilation
- only 80% of proxies are used in `loss()`
- 20% of proxies are randomly held out
- all proxies are still reconstructed in `post_verify.py`
- holdout proxies are flagged so they can be evaluated separately

The current child-experiment time window is fixed to:

- `start_time: -500-01`
- `end_time: 2020-12`

## Overall Approach

The implementation uses an explicit per-child manifest instead of modifying the original proxy databases.

Each child experiment has an `assimilation_manifest.json` that records:

- all proxy ids loaded by that experiment
- which proxies are `used_in_assimilation=true`
- which proxies are held out
- the split seed and metadata

This keeps the original parent experiment unchanged and makes every child split reproducible.

The holdout sampling is stratified by dataset:

- `pages2k`: drop 20%
- `past12k`: drop 20%
- `borehole`: drop 20%

## Files Changed

### [indp_verify.py](/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/indp_verify.py)

This is the generator for child experiments.

It does the following:

- reads [proxy_groups_5models.txt](/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/Final/res/proxy_groups_5models.txt)
- resolves each parent experiment config
- loads the parent observation set to discover the actual proxy list
- randomly samples a holdout subset
- writes, for each replicate:
  - `manifest`
  - child `config`
  - PBS job script
- writes `submit_all.sh` and `inventory.csv`

Generated setup files go under:

- `<parent_experiment>/indp_verify_setup/`

Child experiment outputs go under:

- `<parent_experiment>/indp_verify/rep_##/`

### [obs_operator.py](/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/obs_operator.py)

Added support for manifest-driven proxy filtering during assimilation.

Main changes:

- added `normalize_proxy_id()` for stable proxy ids across config, diagnostics, and boreholes
- `ObservationSet` can now read `assimilation_manifest_path`
- `ObservationSet` stores:
  - normalized proxy id
  - dataset name
  - whether each proxy is enabled in assimilation
- `ObservationOperator.loss()` now skips proxies that are disabled by the manifest

Effect:

- holdout proxies do not contribute to `J_o`
- used proxies still contribute normally

### [run.py](/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/run.py)

Added support for passing the manifest into `ObservationSet`.

Also copies the manifest into the child experiment output directory as:

- `assimilation_manifest.json`

This makes each child run self-contained.

### [post_verify.py](/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/post_verify.py)

Now reads the same manifest through `ObservationSet`.

Important behavior:

- `post_verify.py` still reconstructs all proxies
- output rows now record `used_in_assimilation` per proxy, not just per dataset type

This allows direct comparison between:

- proxies used in assimilation
- holdout proxies used only for independent verification

## Child Experiment Workflow

For one child experiment:

1. `indp_verify.py` loads the parent config
2. it loads the parent proxy set using `ObservationSet`
3. it samples a deterministic stratified 80/20 split by dataset
4. it writes:
   - `indp_verify_setup/manifests/rep_01.json`
   - `indp_verify_setup/configs/rep_01.yml`
   - `indp_verify_setup/jobs/rep_01.pbs`
5. the child config overrides:
   - `name`
   - `main_path`
   - `start_time`
   - `end_time`
   - `assimilation_manifest_path`
6. PBS runs:
   - `run.py`
   - `post_verify.py`
   - `post_verify_plot.py`

## Why This Design

This approach was chosen for stability:

- parent experiments are untouched
- original proxy databases are untouched
- each split is explicit and reproducible
- `run.py` default behavior stays the same when no manifest is provided
- `post_verify.py` remains aligned with the same proxy selection logic

## Current Time Window Policy

Independent-verification child experiments currently force:

- `-500-01` to `2020-12`

This is applied only to generated child configs.
Parent configs are not modified.

## Current Test Run

A test child experiment has already been generated and submitted for:

- `CCSM4_temp12k_12k_0-2000_all`

Current child:

- `rep_01`

This child uses:

- total proxies: `2890`
- used in assimilation: `2312`
- held out: `578`

It has completed successfully and has already passed:

- child config generation
- manifest generation
- `run.py` startup
- `ObservationSet` loading
- child output directory creation

## Notes

- The borehole loader already had some existing stations with `error='NAN'`; those are skipped by the original borehole logic and are not introduced by this new feature.
- `post_verify_plot.py` did not need code changes because it already respects the `used_in_assimilation` column when present.
- The generator currently reloads the full observation set for each parent experiment, so setup generation is not instant for large experiments.
