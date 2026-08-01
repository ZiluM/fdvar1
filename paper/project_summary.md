# LMR4D Project Summary

This repository develops **LMR4D**, a weak-constraint 4D-Var paleoclimate data-assimilation framework for reconstructing complete climate trajectories from proxy records with different temporal resolutions.

## Scientific Goal

The project asks whether a trajectory-based assimilation system can combine annual, low-frequency, and long-memory paleoclimate archives in one physically consistent reconstruction. The main demonstration reconstructs Common Era global mean temperature and upper-2000 m ocean heat content from primarily surface-temperature-sensitive proxy evidence.

The key proxy families are:

- **PAGES2k**: seasonally to annually resolved Common Era temperature-sensitive proxies.
- **Temp12k**: lower-frequency temperature constraints extending toward Holocene timescales.
- **Boreholes**: long-memory subsurface temperature profiles that integrate past surface-temperature history.

The broader aim is to infer slow coupled variables, especially ocean heat content, from multiscale surface-temperature proxy information through the covariance and dynamics of a coupled climate emulator.

## Core Method

The assimilation core is implemented in `da.py` as `Paleo4DVar`. The method uses a reduced-order Linear Inverse Model (LIM) as the dynamical prior:

```text
x_t = G x_{t-1} + n_t
```

The optimized control vector contains the initial state and model-error increments:

```text
v = [x0, n1, n2, ..., nT]
```

The system minimizes a weak-constraint 4D-Var objective:

```text
J = J_b + J_o
```

where `J_b` penalizes unrealistic initial states and model-error increments using the LIM covariances `C0` and `Q_d`, and `J_o` penalizes mismatch between reconstructed climate and proxy observations.

The weak-constraint formulation is important because the reconstruction window is long and the reduced-order emulator is imperfect. Instead of forcing all mismatch into the initial condition, the method explicitly estimates model-error increments through time.

## Runtime Pipeline

The main runtime workflow is:

1. `run.py` loads an experiment YAML config.
2. It builds the assimilation time axis at 3-month resolution.
3. `ObservationSet` in `obs_operator.py` loads the LIM, proxy databases, Temp12k records, and optional borehole profiles.
4. `ObservationOperator` maps reconstructed LIM PCs into proxy space.
5. `Paleo4DVar` minimizes the total cost function with LBFGS or Adam.
6. The optimized PC trajectory is saved to NetCDF under the experiment output directory.
7. `post_verify.py` forwards the reconstruction back into proxy space and writes verification diagnostics.

## Observation Operators

`obs_operator.py` handles the proxy-specific forward models:

- PAGES2k proxies use calibrated temperature-sensitive proxy system models in the reduced LIM space.
- Temp12k records are treated as direct low-frequency temperature anomaly targets, referenced to the 0-2000 CE climatology.
- Boreholes are modeled with a one-dimensional heat-conduction forward operator that maps surface-temperature history to present-day subsurface temperature anomalies.
- Marine `U37K` and `TEX86` proxies have BAYSpline/BAYSPAR-style forward-model support.

The observation loss skips proxies disabled by an optional assimilation manifest. This is used for independent holdout experiments.

## Experiment Groups

The final analysis compares proxy-assimilation groups across five model priors:

```text
G1: PAGES2k only
G2: PAGES2k + boreholes
G3: PAGES2k + Temp12k
G4: PAGES2k + Temp12k + boreholes
G5: Temp12k only / Holocene sensitivity
```

The main Common Era demonstration is G4, which combines annually resolved proxies, low-frequency Temp12k constraints, and long-memory borehole information.

The group comparisons isolate:

- the effect of borehole long-memory constraints,
- the effect of Temp12k low-frequency constraints,
- whether added proxy classes change GMT or OHC,
- whether added constraints improve verification without degrading annual-scale skill.

## Verification

The repository includes two verification paths:

- `post_verify.py` reconstructs every proxy in observation space and computes proxy-level diagnostics.
- `indp_verify.py` creates child experiments with deterministic 80/20 proxy holdout splits.

For independent verification, held-out proxies do not contribute to the assimilation loss, but they are still reconstructed afterward. This allows skill to be evaluated separately for proxies used in assimilation and proxies withheld from assimilation.

## Paper Products

The manuscript in `paper/LMR4D_ScienceAdvances.tex` presents LMR4D as a general multiscale paleoclimate data-assimilation framework. The supporting scripts in `Final/paper/` generate figure-ready diagnostics, including:

- proxy network summaries,
- GMT and OHC time series,
- comparisons among G1-G4 proxy groups,
- Little Ice Age temperature and OHC pattern differences,
- independent holdout verification,
- external GMT and OHC comparisons.

## One-Sentence Summary

This project builds and evaluates a LIM-based weak-constraint 4D-Var system that jointly assimilates PAGES2k, Temp12k, and borehole evidence to reconstruct physically consistent climate trajectories and diagnose Common Era temperature and ocean heat-content variability.
