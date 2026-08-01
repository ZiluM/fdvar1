#!/usr/bin/env python
"""Compare two SIA/SIV versions using annual means and a 0-2000 climatology."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


DEFAULT_INDEX_DIR = Path(
    "/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/Final/res/"
    "CCSM4_temp12k_12k_0-2000_all/index"
)

FILES = {"SIA": ("SIA_mean.nc", "SIA1_mean.nc"), "SIV": ("SIV_mean.nc", "SIV1_mean.nc")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare SIA/SIV two versions using annual means."
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory containing SIA_mean.nc, SIA1_mean.nc, SIV_mean.nc, SIV1_mean.nc.",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=0,
        help="Start year to plot.",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2000,
        help="End year to plot.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output figure path. Defaults to <index-dir>/sia_siv_annual_compare_0_2000.png.",
    )
    parser.add_argument(
        "--clim-start-year",
        type=int,
        default=0,
        help="Start year of the climatology baseline.",
    )
    parser.add_argument(
        "--clim-end-year",
        type=int,
        default=2000,
        help="End year of the climatology baseline.",
    )
    return parser.parse_args()


def load_annual_series(path: Path, var_name: str) -> dict[str, np.ndarray]:
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)
    ds = xr.open_dataset(path, decode_times=time_coder)
    try:
        time_values = ds["time"].values
        year_int = np.array([t.year for t in time_values], dtype=int)
        values = ds[var_name].values.astype(float)
    finally:
        ds.close()

    unique_years = np.unique(year_int)
    annual_values = np.array(
        [np.nanmean(values[year_int == year]) for year in unique_years],
        dtype=float,
    )
    return {
        "year": unique_years.astype(int),
        "value": annual_values,
    }


def subset_years(series: dict[str, np.ndarray], start_year: int, end_year: int) -> dict[str, np.ndarray]:
    mask = (series["year"] >= start_year) & (series["year"] <= end_year)
    if not np.any(mask):
        raise ValueError(f"No annual data found for years {start_year} to {end_year}.")
    return {"year": series["year"][mask], "value": series["value"][mask]}


def climatology(series: dict[str, np.ndarray], start_year: int, end_year: int) -> float:
    mask = (series["year"] >= start_year) & (series["year"] <= end_year)
    if not np.any(mask):
        raise ValueError(f"No climatology data found for years {start_year} to {end_year}.")
    return float(np.nanmean(series["value"][mask]))


def add_anomaly(series: dict[str, np.ndarray], climatology_value: float) -> dict[str, np.ndarray]:
    return {
        "year": series["year"].copy(),
        "value": series["value"].copy(),
        "anomaly": series["value"] - climatology_value,
        "climatology": climatology_value,
    }


def print_summary(name: str, series_a: dict[str, np.ndarray], series_b: dict[str, np.ndarray]) -> None:
    diff = series_b["value"] - series_a["value"]
    anomaly_diff = series_b["anomaly"] - series_a["anomaly"]
    print(f"\n{name} summary")
    print(f"  climatology(v0, 0-2000) = {series_a['climatology']:.4f}")
    print(f"  climatology(v1, 0-2000) = {series_b['climatology']:.4f}")
    print(
        "  annual mean version0: "
        f"min={np.nanmin(series_a['value']):.4f}, "
        f"max={np.nanmax(series_a['value']):.4f}, "
        f"mean={np.nanmean(series_a['value']):.4f}"
    )
    print(
        "  annual mean version1: "
        f"min={np.nanmin(series_b['value']):.4f}, "
        f"max={np.nanmax(series_b['value']):.4f}, "
        f"mean={np.nanmean(series_b['value']):.4f}"
    )
    print(
        "  diff(v1-v0): "
        f"min={np.nanmin(diff):.4f}, "
        f"max={np.nanmax(diff):.4f}, "
        f"mean={np.nanmean(diff):.4f}, "
        f"std={np.nanstd(diff):.4f}"
    )
    print(
        "  anomaly diff(v1-v0): "
        f"min={np.nanmin(anomaly_diff):.4f}, "
        f"max={np.nanmax(anomaly_diff):.4f}, "
        f"mean={np.nanmean(anomaly_diff):.4f}, "
        f"std={np.nanstd(anomaly_diff):.4f}"
    )


def plot_variable(
    ax_main: plt.Axes,
    ax_anom: plt.Axes,
    name: str,
    series_a: dict[str, np.ndarray],
    series_b: dict[str, np.ndarray],
) -> None:
    ax_main.plot(series_a["year"], series_a["value"], color="#1f77b4", lw=1.0, label=f"{name} v0")
    ax_main.plot(series_b["year"], series_b["value"], color="#d62728", lw=1.0, alpha=0.8, label=f"{name} v1")
    ax_main.axhline(series_a["climatology"], color="#1f77b4", lw=0.9, ls="--", alpha=0.8, label=f"{name} v0 clim")
    ax_main.axhline(series_b["climatology"], color="#d62728", lw=0.9, ls="--", alpha=0.8, label=f"{name} v1 clim")
    ax_main.set_title(f"{name} annual mean")
    ax_main.set_ylabel(name)
    ax_main.grid(True, alpha=0.3)
    ax_main.legend(frameon=False, loc="upper right")

    ax_anom.plot(series_a["year"], series_a["anomaly"], color="#1f77b4", lw=1.0, label=f"{name} v0 anomaly")
    ax_anom.plot(series_b["year"], series_b["anomaly"], color="#d62728", lw=1.0, alpha=0.8, label=f"{name} v1 anomaly")
    ax_anom.axhline(0.0, color="black", lw=0.8, alpha=0.7)
    ax_anom.set_title(f"{name} annual anomaly relative to 0-2000 climatology")
    ax_anom.set_ylabel("Anomaly")
    ax_anom.set_xlabel("Year")
    ax_anom.grid(True, alpha=0.3)


def main() -> None:
    args = parse_args()
    output = args.output or args.index_dir / f"sia_siv_annual_compare_{args.start_year}_{args.end_year}.png"

    sia_v0_all = load_annual_series(args.index_dir / FILES["SIA"][0], "SIA")
    sia_v1_all = load_annual_series(args.index_dir / FILES["SIA"][1], "SIA")
    siv_v0_all = load_annual_series(args.index_dir / FILES["SIV"][0], "SIV")
    siv_v1_all = load_annual_series(args.index_dir / FILES["SIV"][1], "SIV")

    sia_v0_clim = climatology(sia_v0_all, args.clim_start_year, args.clim_end_year)
    sia_v1_clim = climatology(sia_v1_all, args.clim_start_year, args.clim_end_year)
    siv_v0_clim = climatology(siv_v0_all, args.clim_start_year, args.clim_end_year)
    siv_v1_clim = climatology(siv_v1_all, args.clim_start_year, args.clim_end_year)

    sia_v0 = add_anomaly(subset_years(sia_v0_all, args.start_year, args.end_year), sia_v0_clim)
    sia_v1 = add_anomaly(subset_years(sia_v1_all, args.start_year, args.end_year), sia_v1_clim)
    siv_v0 = add_anomaly(subset_years(siv_v0_all, args.start_year, args.end_year), siv_v0_clim)
    siv_v1 = add_anomaly(subset_years(siv_v1_all, args.start_year, args.end_year), siv_v1_clim)

    print_summary("SIA", sia_v0, sia_v1)
    print_summary("SIV", siv_v0, siv_v1)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, 12),
        sharex=True,
        constrained_layout=True,
    )
    plot_variable(axes[0], axes[1], "SIA", sia_v0, sia_v1)
    plot_variable(axes[2], axes[3], "SIV", siv_v0, siv_v1)
    axes[3].set_xlim(args.start_year, args.end_year)

    fig.suptitle(
        f"SIA/SIV annual comparison for years {args.start_year}-{args.end_year} "
        f"(climatology: {args.clim_start_year}-{args.clim_end_year})",
        fontsize=15,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved figure to: {output}")


if __name__ == "__main__":
    main()
