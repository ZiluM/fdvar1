# FDVar: CESM_st-500_proxyP3_T12k Experiment

This README describes what we are doing for:

- Config: `Final/config/CESM_st-500_proxyP3_T12k.yml`
- Experiment name: `CESM_st-500_proxyP3_T12k`
- Output root: `/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/Final/res/`

## What this run is doing

This run performs LIM-based 4D-Var assimilation from **-500-01 to 2020-12** using:

- Standard proxy database: enabled (`use_proxy: True`)
- Temp12k proxy database: enabled (`use_Temp12k_proxy: True`)
- Osman marine proxy database: disabled (`use_Osman_proxy: False`)
- Boreholes: disabled (`use_borehole: False`)

Optimization settings:

- Method: `LBFGS`
- `max_iter: 100`

Model/LIM source:

- LIM config: `/glade/u/home/zilumeng/SI_recon/ERES/lim/LIM_lite_de_ohc2000_cesm/config.yml`

Other key behavior from code + config:

- `Q_d` is symmetrized and corrected in `da.py` (negative eigenmodes handled and rescaled).
- Temp12k proxies are matched in anomaly space using a `0-2000` climatology treatment in `obs_operator.py`.
- Assimilation time is built at 3-month steps in `run.py`.

## How to run

```bash
cd /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1
python run.py Final/config/CESM_st-500_proxyP3_T12k.yml
```

## Runtime pipeline

1. `run.py` loads YAML and creates output folder:
   - `/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/Final/res/CESM_st-500_proxyP3_T12k/`
2. `ObservationSet` (`obs_operator.py`) loads LIM + enabled proxy datasets.
3. `ObservationOperator` builds forward operators and observation-error handling.
4. `Paleo4DVar` (`da.py`) minimizes:
   - background cost from `C0`, `Q_d`, and
   - observation mismatch cost from proxies.
5. Outputs are saved:
   - analysis PCs to NetCDF under `data/`
   - optimization log and loss-curve plot.

## Important files for this experiment

### Core
- `run.py`: orchestration, config parsing, output writing.
- `da.py`: 4D-Var implementation and optimizers.
- `obs_operator.py`: proxy loading, operator construction, and loss calculation.
- `utils.py`: save NetCDF and cost-history figure.

### Diagnostics / helper scripts
- `compare_sia_siv_versions.py`: compare `SIA/SIV` vs `SIA1/SIV1` versions.
- `test.py`: quick smoke test for observation operator loss.
- `test_ave.py`: tests for time-averaging utilities.
- `month_comb.py`: season-to-annual averaging utility experiments.

### Paper/post-processing (`Final/paper/`)
These scripts compare proxy groups/models and generate figure-ready outputs, including:

- Group index anomaly comparisons
- GMT low-pass and PSD diagnostics
- SIV annual and rolling-slope (`dSIV/dt`) diagnostics
- Figure 3/4/5/6 generation scripts

## Config snapshot (from `CESM_st-500_proxyP3_T12k.yml`)

- `start_time: -500-01`
- `end_time: 2020-12`
- `optimization_method: LBFGS`
- `max_iter: 100`
- `use_proxy: True`
- `use_Temp12k_proxy: True`
- `use_Osman_proxy: False`
- `use_borehole: False`
- `obs_path: /glade/u/home/zilumeng/SI_recon/NewOBS/new_obs/endAllJob_CESM_de_stsBased_gitstemp_lowRes`
- `Temp12k_proxy_path: /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/temp12k_cfr_proxydb_dedup_pages2k_anom0_2000.pkl`
- `tas_climatology_path: /glade/derecho/scratch/zilumeng/CMIP_LM/OBS/origin/Land_and_Ocean_LatLong_1.2x2.nc`

## Notes

- This experiment is **proxy-only (including Temp12k)**, no borehole assimilation.
- Many paths are absolute `/glade/...` paths, so portability requires path updates.
- `setup.py`, `utils_4d.py`, `example.py`, `plot_utils.py` in the root are currently empty placeholders.

## SedPSM PPE Integration

SedPSM is checked out as an ignored external reference repository:

```text
external/SedPSM
```

The FDVar observation operator can now load SedPSM PPE pseudoproxy pickles
directly through these config keys:

```yaml
use_SedPSM_proxy: True
SedPSM_experiment: 0
SedPSM_proxy_path: /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/external/SedPSM/data/PPE/pseudo_sedDB_0.pkl
SedPSM_root: /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/external/SedPSM
SedPSM_n_age_realizations: 1
```

Example configs are provided for PPE experiments 0-4:

```text
Final/config/CESM_pseudoSedPSM_exp0.yml
Final/config/CESM_pseudoSedPSM_exp1.yml
Final/config/CESM_pseudoSedPSM_exp2.yml
Final/config/CESM_pseudoSedPSM_exp3.yml
Final/config/CESM_pseudoSedPSM_exp4.yml
```

The SedPSM forward operator uses the experiment parameter bundles documented in
`external/SedPSM/docs/PPE/PPE_Baseline.md` and
`external/SedPSM/docs/PPE/PPE_Rundown.md`.
