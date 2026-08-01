#!/usr/bin/env python3
"""Compare SedPSM PPE proxies against a local iCESM TAS verification field."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from obs_operator import _sedpsm_experiment_params  # noqa: E402


def corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2)))


def year_coord(da: xr.DataArray) -> xr.DataArray:
    return xr.DataArray(
        np.array([int(t.dt.year) for t in da.time], dtype=int),
        dims=("time",),
        coords={"time": da.time},
        name="year",
    )


def load_sedpsm(sedpsm_root: Path):
    sys.path.insert(0, str(sedpsm_root.resolve()))
    import sedPSM_pytorch
    from sedPSM_pytorch.climate import TensorClimate

    return sedPSM_pytorch.run_pipeline, TensorClimate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, default=1)
    parser.add_argument(
        "--truth",
        type=Path,
        default=ROOT
        / "Final/res/verify_iCESM_tas/Pattern/iCESM_tas_sfc_850-1849_quarterly_2deg.nc",
    )
    parser.add_argument(
        "--sedpsm-root",
        type=Path,
        default=ROOT / "external/SedPSM",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "Final/res/sedpsm_icesm_correlation",
    )
    args = parser.parse_args()

    proxy_path = args.sedpsm_root / "data/PPE" / f"pseudo_sedDB_{args.experiment}.pkl"
    args.out.mkdir(parents=True, exist_ok=True)

    run_pipeline, TensorClimate = load_sedpsm(args.sedpsm_root)

    with proxy_path.open("rb") as f:
        proxy_db = pickle.load(f)

    tas = xr.open_dataset(args.truth)["tas"]
    if str(tas.attrs.get("units", "")).lower() in {"k", "kelvin"}:
        tas = tas - 273.15
        tas.attrs["units"] = "degC"
    tas_year = tas.groupby(year_coord(tas)).mean("time")

    rows = []
    for record in proxy_db:
        meta = dict(record.meta)
        dataset_name = meta["dataSetName"]
        proxy_type = meta["proxy_type"]
        lat = float(meta["lat"])
        lon = float(meta["lon"])
        obs_time = np.asarray(record.time, dtype=float)
        obs_value = np.asarray(record.select_member("mean").values, dtype=float)

        local_tas = tas_year.sel(lat=lat, lon=(lon % 360), method="nearest")
        climate_years = local_tas["year"].values.astype(float)
        overlap = (obs_time >= climate_years.min()) & (obs_time <= climate_years.max())
        obs_time_overlap = obs_time[overlap]
        obs_value_overlap = obs_value[overlap]

        local_at_obs = (
            local_tas.sel(year=obs_time_overlap.astype(int)).values.astype(float)
            if obs_time_overlap.size
            else np.array([], dtype=float)
        )

        params = _sedpsm_experiment_params(
            args.experiment,
            proxy_type,
            dataset_name,
            int(record.values.shape[1]) if np.ndim(record.values) == 2 else 1,
            n_age_realizations=1,
        )
        climate_torch = TensorClimate(
            values=torch.as_tensor(local_tas.values, dtype=torch.float64),
            years=climate_years,
            name="tas",
            units="degC",
            lat=lat,
            lon=lon,
        )
        _, final = run_pipeline(
            climate_torch,
            sample_timepoints=obs_time_overlap,
            **params,
        )
        model_value = final.select_member("mean").values.detach().cpu().numpy().astype(float)

        rows.append(
            {
                "experiment": args.experiment,
                "dataset": dataset_name,
                "proxy_type": proxy_type,
                "lat": lat,
                "lon": lon,
                "n_overlap": int(obs_time_overlap.size),
                "pseudo_vs_local_tas_corr": corr(obs_value_overlap, local_at_obs),
                "sedpsm_forward_vs_pseudo_corr": corr(model_value, obs_value_overlap),
                "sedpsm_forward_vs_pseudo_rmse": rmse(model_value, obs_value_overlap),
                "obs_start": float(obs_time_overlap.min()) if obs_time_overlap.size else np.nan,
                "obs_end": float(obs_time_overlap.max()) if obs_time_overlap.size else np.nan,
            }
        )

    df = pd.DataFrame(rows)
    out_csv = args.out / f"exp{args.experiment}_icesm_correlation.csv"
    df.to_csv(out_csv, index=False)

    summary = {
        "experiment": args.experiment,
        "n_records": int(len(df)),
        "median_pseudo_vs_local_tas_corr": float(df["pseudo_vs_local_tas_corr"].median()),
        "mean_pseudo_vs_local_tas_corr": float(df["pseudo_vs_local_tas_corr"].mean()),
        "median_sedpsm_forward_vs_pseudo_corr": float(df["sedpsm_forward_vs_pseudo_corr"].median()),
        "mean_sedpsm_forward_vs_pseudo_corr": float(df["sedpsm_forward_vs_pseudo_corr"].mean()),
        "median_sedpsm_forward_vs_pseudo_rmse": float(df["sedpsm_forward_vs_pseudo_rmse"].median()),
    }
    print(pd.Series(summary).to_string())
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
