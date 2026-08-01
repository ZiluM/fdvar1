# Analysis Scripts

Put reusable analysis, plotting, metric, and verification helper scripts here.

Scripts in this directory should:

- use the `fdvar1` conda environment;
- read experiment outputs from `Final/res/`;
- write derived figures, tables, and lightweight metrics under the relevant
  experiment directory;
- avoid committing large generated outputs.

Current helpers:

- `prepare_icesm_tas_verify_reference.py`: fetches
  `iCESM_past1000historical/tas` through `cfr` and writes the quarterly
  2-degree TAS pattern plus GMT files used by SedPSM PPE verification.
- `check_sedpsm_icesm_correlation.py`: compares SedPSM PPE proxy records
  against the local iCESM TAS verification field.
