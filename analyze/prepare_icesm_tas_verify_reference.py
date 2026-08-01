#!/usr/bin/env python3
"""Prepare iCESM TAS reference files for SedPSM PPE verification."""

from __future__ import annotations

import argparse
from pathlib import Path

import cfr
import numpy as np
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data/tas_sfc_Amon_iCESM_past1000historical_085001-200512.nc"
DEFAULT_TIME_TEMPLATE = (
    ROOT
    / "Final/res/CESM_pseudoSedPSM_exp1/verify_iCESM/Pattern/"
    / "iCESM_tsurf_850-1849_quarterly_2deg.nc"
)
DEFAULT_OUTPUT = ROOT / "Final/res/verify_iCESM_tas"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create quarterly 2-degree TAS pattern and GMT reference files from "
            "cfr iCESM_past1000historical/tas."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--time-template", type=Path, default=DEFAULT_TIME_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def ensure_source(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # cfr writes this file under ./data by default, so run from repo root.
    cfr.ClimateField().fetch("iCESM_past1000historical/tas")
    if not path.exists():
        raise FileNotFoundError(f"Expected cfr fetch output not found: {path}")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    pattern_dir = output / "Pattern"
    index_dir = output / "Index"
    pattern_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    ensure_source(source)

    tas = xr.open_dataset(source, decode_times=True)["tas"]
    template_time = xr.open_dataset(args.time_template, decode_times=True)["time"]
    quarterly = tas.sel(
        time=(
            (tas.time.dt.year >= 850)
            & (tas.time.dt.year <= 1849)
            & tas.time.dt.month.isin([1, 4, 7, 10])
        )
    )
    if quarterly.sizes["time"] != template_time.sizes["time"]:
        raise ValueError(
            f"Quarterly source length {quarterly.sizes['time']} does not match "
            f"template length {template_time.sizes['time']}"
        )

    quarterly = quarterly.assign_coords(time=template_time)
    tas_2deg = quarterly.interp(
        lat=np.arange(-89, 90, 2),
        lon=np.arange(0, 360, 2),
    ).astype("float32")
    tas_2deg.name = "tas"
    tas_2deg.attrs.update(
        {
            "long_name": (
                "iCESM past1000historical reference height temperature "
                "regridded for FDVar validation"
            ),
            "units": "K",
            "cell_methods": "time: mean",
            "source_file": str(source),
            "time_axis_source": str(args.time_template),
        }
    )

    pattern_path = pattern_dir / "iCESM_tas_sfc_850-1849_quarterly_2deg.nc"
    tas_2deg.to_dataset().to_netcdf(pattern_path)

    weights = xr.DataArray(
        np.cos(np.deg2rad(tas_2deg.lat)),
        dims="lat",
        coords={"lat": tas_2deg.lat},
    )
    gmt = tas_2deg.weighted(weights).mean(("lat", "lon")).astype("float32")
    gmt.name = "GMT"
    gmt.attrs.update(
        {
            "long_name": (
                "iCESM past1000historical global mean reference height "
                "temperature on FDVar validation grid"
            ),
            "units": "K",
            "source_file": str(pattern_path),
        }
    )
    index_path = index_dir / "GMT.nc"
    gmt.to_dataset().to_netcdf(index_path)

    print(f"Wrote {pattern_path}")
    print(f"Wrote {index_path}")


if __name__ == "__main__":
    main()
