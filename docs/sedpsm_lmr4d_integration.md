# SedPSM PPE Integration in LMR4D

This note documents how SedPSM pseudo-proxy experiments were connected to this
FDVar/LMR4D scratch copy.

## Source Data

SedPSM is cloned as an ignored external reference repository:

```text
external/SedPSM
```

The active SedPSM branch is:

```text
pytorch_age_model
```

The PPE inputs are:

```text
external/SedPSM/data/PPE/pseudo_sedDB_0.pkl
external/SedPSM/data/PPE/pseudo_sedDB_1.pkl
external/SedPSM/data/PPE/pseudo_sedDB_2.pkl
external/SedPSM/data/PPE/pseudo_sedDB_3.pkl
external/SedPSM/data/PPE/pseudo_sedDB_4.pkl
```

The SedPSM experiment definitions are documented in:

```text
external/SedPSM/docs/PPE/PPE_Baseline.md
external/SedPSM/docs/PPE/PPE_Rundown.md
```

Each `pseudo_sedDB_<n>.pkl` is a `sedPSM.MultipleRecord` containing 24 marine
sediment pseudo-proxy records. Records include:

- `time`: observation years
- `values`: propagated pseudo-proxy ensemble
- `meta`: site metadata such as `lat`, `lon`, `dataSetName`, and `proxy_type`

The current PPE proxy types are `MgCa` and `Uk37`.

## Experiment Mapping

The five SedPSM PPE experiments are mapped directly into LMR4D configs:

| Experiment | Config | SedPSM input | Main degradation |
| --- | --- | --- | --- |
| 0 | `Final/config/CESM_pseudoSedPSM_exp0.yml` | `pseudo_sedDB_0.pkl` | baseline annual sampling |
| 1 | `Final/config/CESM_pseudoSedPSM_exp1.yml` | `pseudo_sedDB_1.pkl` | realistic sampling |
| 2 | `Final/config/CESM_pseudoSedPSM_exp2.yml` | `pseudo_sedDB_2.pkl` | pessimistic archive |
| 3 | `Final/config/CESM_pseudoSedPSM_exp3.yml` | `pseudo_sedDB_3.pkl` | standard observation noise |
| 4 | `Final/config/CESM_pseudoSedPSM_exp4.yml` | `pseudo_sedDB_4.pkl` | age-model effect |

The configs are SedPSM-only assimilation examples:

```yaml
obs_path: null
borehole_temp_profile_path: null
use_proxy: False
use_borehole: False
use_Osman_proxy: False
use_Temp12k_proxy: False

use_SedPSM_proxy: True
SedPSM_experiment: 1
SedPSM_proxy_path: /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/external/SedPSM/data/PPE/pseudo_sedDB_1.pkl
SedPSM_root: /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/external/SedPSM
SedPSM_n_age_realizations: 1
```

## Code Entry Points

### `run.py`

`run.py` now passes SedPSM config keys into `ObservationSet`:

```python
SedPSM_path=config.get("SedPSM_proxy_path")
use_SedPSM_proxy=config.get("use_SedPSM_proxy", False)
SedPSM_experiment=config.get("SedPSM_experiment", 0)
SedPSM_root=config.get("SedPSM_root")
SedPSM_n_age_realizations=config.get("SedPSM_n_age_realizations", 1)
```

`obs_path` and `borehole_temp_profile_path` are now optional so SedPSM-only
runs do not need CFR or borehole inputs.

### `obs_operator.py`

The integration is implemented in `obs_operator.py`.

`SedPSMProxy` adapts a SedPSM `Record` to the fields LMR4D expects:

- `lat`, `lon`
- `time`
- `value`
- `R`
- `tags`
- `ptype`
- `dataset_name`

The stored SedPSM ensemble is reduced as follows:

- observation value: ensemble mean
- observation error `R`: ensemble variance, clamped to `1e-8`

`ObservationSet.load_SedPSM()` loads the pickle, wraps each SedPSM record, and
adds it into `self.proxies` with ids like:

```text
SedPSM_PPE1_Ocn-Philippines.Stott.2007
```

`ObservationOperator.loss()` detects `SedPSMProxy`, reconstructs local `tas`
from LMR4D PCs, builds a SedPSM `TensorClimate`, and calls:

```python
sedPSM_pytorch.run_pipeline(...)
```

The SedPSM model output is compared to the stored pseudo-proxy ensemble mean:

```text
J_sedpsm = 0.5 * sum((H(x) - y)^2 / R)
```

## SedPSM Parameter Bundles

The parameter selection follows SedPSM's PPE docs.

Sensor parameters are shared across experiments:

- `Uk37`: `proxy_type="Uk37"`, `calibration="bayspline"`
- `MgCa`: `proxy_type="MgCa"`, `calibration="baymag_lite"`

Most Mg/Ca records use `species="ruber"`. The Cariaco Basin record uses:

```python
species = "bulloides"
```

Archive parameters:

- experiments 0-1: optimistic archive
- experiments 2-4: pessimistic archive

Observation noise:

- experiments 0-2: low observation noise
- experiments 3-4: standard observation noise

Age model:

- experiments 0-3: no age model
- experiment 4: `age_model="baconish"`

Current config uses:

```yaml
SedPSM_n_age_realizations: 1
```

This keeps the DA path differentiable and computationally manageable. The
SedPSM docs describe larger age ensembles, but they are much more expensive and
not yet used in the LMR4D examples.

## Climate Signal Passed to SedPSM

LMR4D reconstructs anomalies in reduced PC space. For each SedPSM record:

1. EOF weights map PCs to local `tas`.
2. TAS climatology is loaded from `tas_climatology_path`.
3. Local `tas` passed to SedPSM is:

```text
local_tas = reconstructed_tas_anomaly + local_tas_climatology
```

SedPSM receives this as a `sedPSM_pytorch.TensorClimate`.

## Verification Performed

The following checks passed:

```bash
MPLCONFIGDIR=/glade/derecho/scratch/zilumeng/tmp/matplotlib \
/glade/work/zilumeng/conda-envs/fdvar1/bin/python -m py_compile run.py obs_operator.py da.py
```

All YAML files parse successfully.

Small SedPSM forward/backward tests passed for experiments 0-4:

```text
0 MgCa (3, 10) True
1 MgCa (3, 10) True
2 MgCa (3, 10) True
3 MgCa (3, 10) True
4 MgCa (3, 10) True
```

The final `True` means gradients flowed back through the SedPSM forward model.

A GPU job was submitted for the first SedPSM DA test:

```text
Job ID: 5463999.casper-pbs
Config: Final/config/CESM_pseudoSedPSM_exp1.yml
Script: Final/sub_fdvar_da_only.sh
Account: UWAS0162
Queue: nvgpu
```

## Current Limitations

- Full DA optimization with SedPSM has been submitted but not yet reviewed to
  completion.
- `SedPSM_n_age_realizations` is kept at `1` for now.
- SedPSM is used from `external/SedPSM` and is ignored by Git.
- The example configs are CESM LIM examples only.
- `Final/sub_fdvar_da_only.sh` runs only the DA stage. Post-processing scripts
  may need SedPSM-specific updates before being used with these configs.
