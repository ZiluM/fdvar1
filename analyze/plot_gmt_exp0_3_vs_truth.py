#!/usr/bin/env python3
"""Plot SedPSM exp0-3 reconstructed GMT against iCESM ground truth."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
TRUTH_PATH = ROOT / "data/tas_sfc_Amon_iCESM_past1000historical_085001-200512.nc"
OUT_DIR = ROOT / "analyze/figures"
BASELINE = slice(850, 1849)
COMPARE = slice(850, 2000)


def year_coord(da: xr.DataArray) -> xr.DataArray:
    return xr.DataArray(
        np.array([int(t.dt.year) for t in da.time], dtype=int),
        dims=("time",),
        coords={"time": da.time},
        name="year",
    )


def annual_gmt_truth() -> xr.DataArray:
    tas = xr.open_dataset(TRUTH_PATH, decode_times=True)["tas"]
    tas = tas.sel(
        time=(
            (tas.time.dt.year >= COMPARE.start)
            & (tas.time.dt.year <= COMPARE.stop)
            & tas.time.dt.month.isin([1, 4, 7, 10])
        )
    )
    weights = xr.DataArray(
        np.cos(np.deg2rad(tas.lat)),
        dims="lat",
        coords={"lat": tas.lat},
    )
    gmt = tas.weighted(weights).mean(("lat", "lon"))
    annual = gmt.groupby(year_coord(gmt)).mean("time")
    annual = annual.rename({"year": "time"})
    annual = annual.assign_coords(time=annual.time.astype(int))
    return annual


def annual_gmt_recon(exp: int) -> xr.DataArray:
    path = ROOT / f"Final/res/CESM_pseudoSedPSM_exp{exp}/recon_sep1/index_ens_mean.nc"
    gmt = xr.open_dataset(path, decode_times=True)["GMT"]
    gmt = gmt.sel(
        time=(gmt.time.dt.year >= COMPARE.start) & (gmt.time.dt.year <= COMPARE.stop)
    )
    annual = gmt.groupby(year_coord(gmt)).mean("time")
    annual = annual.rename({"year": "time"})
    annual = annual.assign_coords(time=annual.time.astype(int))
    return annual


def anomaly(da: xr.DataArray) -> xr.DataArray:
    return da - da.sel(time=BASELINE).mean("time")


def corr(a: xr.DataArray, b: xr.DataArray) -> float:
    aa, bb = xr.align(a, b, join="inner")
    return float(xr.corr(aa, bb, dim="time").values)


def rmse(a: xr.DataArray, b: xr.DataArray) -> float:
    aa, bb = xr.align(a, b, join="inner")
    return float(np.sqrt(((aa - bb) ** 2).mean().values))


def running_mean(da: xr.DataArray, window: int = 31) -> xr.DataArray:
    return da.rolling(time=window, center=True, min_periods=max(3, window // 3)).mean()


def metric_row(metrics_df: pd.DataFrame, exp: int, smooth: bool) -> pd.Series:
    metric_type = "31yr_running_mean" if smooth else "raw_annual"
    return metrics_df.loc[
        (metrics_df["experiment"] == exp) & (metrics_df["metric_type"] == metric_type)
    ].iloc[0]


def plot_series(
    truth: xr.DataArray,
    recons: dict[int, xr.DataArray],
    metrics_df: pd.DataFrame,
    colors: dict[int, str],
    *,
    smooth: bool,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    transform = running_mean if smooth else lambda da: da
    ax.plot(
        truth.time,
        transform(truth),
        color="black",
        lw=2.6 if smooth else 1.8,
        alpha=1.0 if smooth else 0.9,
        label="Ground truth iCESM TAS",
        zorder=5,
    )

    for exp, series in recons.items():
        row = metric_row(metrics_df, exp, smooth)
        label = (
            f"Exp {exp} "
            f"(r={row['corr_850_2000']:.2f}, "
            f"RMSE={row['rmse_850_2000_K']:.2f} K)"
        )
        ax.plot(
            series.time,
            transform(series),
            color=colors[exp],
            lw=1.9 if smooth else 1.15,
            alpha=1.0 if smooth else 0.78,
            label=label,
        )

    ax.axhline(0, color="0.35", lw=0.8)
    ax.set_xlim(COMPARE.start, COMPARE.stop)
    ax.set_xlabel("Year")
    ax.set_ylabel("GMT anomaly (K)")
    ax.set_title("SedPSM PPE GMT Reconstructions vs iCESM Ground Truth")
    note = (
        "Annual means, 31-year running mean shown; anomalies relative to 850-1849."
        if smooth
        else "Annual means before smoothing; anomalies relative to 850-1849."
    )
    ax.text(
        0.01,
        0.02,
        note,
        transform=ax.transAxes,
        fontsize=9,
        color="0.25",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(True, color="0.88", lw=0.7)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_panel(
    truth: xr.DataArray,
    recons: dict[int, xr.DataArray],
    metrics_df: pd.DataFrame,
    colors: dict[int, str],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(18, 8.4),
        sharex=True,
        sharey="row",
        constrained_layout=False,
    )
    fig.subplots_adjust(top=0.82, bottom=0.08, left=0.055, right=0.995, hspace=0.38, wspace=0.08)

    for col, exp in enumerate(range(4)):
        series = recons[exp]
        raw_row = metric_row(metrics_df, exp, smooth=False)
        smooth_row = metric_row(metrics_df, exp, smooth=True)

        ax = axes[0, col]
        ax.plot(truth.time, truth, color="black", lw=1.35, alpha=0.9, label="Truth")
        ax.plot(series.time, series, color=colors[exp], lw=1.1, alpha=0.82, label=f"Exp {exp}")
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_title(
            f"Exp {exp} raw\n"
            f"r={raw_row['corr_850_2000']:.2f}, "
            f"RMSE={raw_row['rmse_850_2000_K']:.2f} K"
        )
        ax.grid(True, color="0.88", lw=0.7)

        ax = axes[1, col]
        ax.plot(
            truth.time,
            running_mean(truth),
            color="black",
            lw=2.0,
            alpha=0.95,
            label="Truth",
        )
        ax.plot(
            series.time,
            running_mean(series),
            color=colors[exp],
            lw=1.8,
            alpha=0.95,
            label=f"Exp {exp}",
        )
        ax.axhline(0, color="0.4", lw=0.7)
        ax.set_title(
            f"Exp {exp} 31-year rolling\n"
            f"r={smooth_row['corr_850_2000']:.2f}, "
            f"RMSE={smooth_row['rmse_850_2000_K']:.2f} K"
        )
        ax.grid(True, color="0.88", lw=0.7)
        ax.set_xlabel("Year")

    axes[0, 0].set_ylabel("Raw annual GMT anomaly (K)")
    axes[1, 0].set_ylabel("31-year GMT anomaly (K)")
    for ax in axes.ravel():
        ax.set_xlim(COMPARE.start, COMPARE.stop)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle(
        "SedPSM PPE GMT Reconstructions vs iCESM Ground Truth\n"
        "Annual anomalies relative to 850-1849, compared over 850-2000",
        y=0.99,
        fontsize=16,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    truth = anomaly(annual_gmt_truth())
    recons = {exp: anomaly(annual_gmt_recon(exp)) for exp in range(4)}

    metrics = []
    for exp, series in recons.items():
        metrics.append(
            {
                "experiment": exp,
                "metric_type": "raw_annual",
                "corr_850_2000": corr(series, truth),
                "rmse_850_2000_K": rmse(series, truth),
            }
        )
        metrics.append(
            {
                "experiment": exp,
                "metric_type": "31yr_running_mean",
                "corr_850_2000": corr(running_mean(series), running_mean(truth)),
                "rmse_850_2000_K": rmse(running_mean(series), running_mean(truth)),
            }
        )
    metrics_df = pd.DataFrame(metrics)
    metrics_path = OUT_DIR / "gmt_exp0_3_vs_ground_truth_850_2000_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    colors = {
        0: "#0072B2",
        1: "#D55E00",
        2: "#009E73",
        3: "#CC79A7",
    }

    out_path = OUT_DIR / "gmt_exp0_3_vs_ground_truth_850_2000.png"
    raw_out_path = OUT_DIR / "gmt_exp0_3_vs_ground_truth_850_2000_raw_annual.png"
    panel_out_path = OUT_DIR / "gmt_exp0_3_vs_ground_truth_850_2000_panel_2x4.png"
    plot_series(truth, recons, metrics_df, colors, smooth=True, out_path=out_path)
    plot_series(truth, recons, metrics_df, colors, smooth=False, out_path=raw_out_path)
    plot_panel(truth, recons, metrics_df, colors, panel_out_path)

    print(f"Wrote {out_path}")
    print(f"Wrote {raw_out_path}")
    print(f"Wrote {panel_out_path}")
    print(f"Wrote {metrics_path}")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
