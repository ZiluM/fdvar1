#!/usr/bin/env python3
"""Plot diagnostics for post_verify results.

Input is a `post_verify` directory (or experiment directory containing it).
The script recomputes per-proxy metrics from row-level files and enforces:
- correlation is computed only when sample size >= 10.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot histograms for post_verify results (corr/rmse/borehole rmse)."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to post_verify directory OR experiment directory that contains post_verify/.",
    )
    parser.add_argument(
        "--corr-min-n",
        type=int,
        default=10,
        help="Minimum number of points required to compute correlation (default: 10).",
    )
    return parser.parse_args()


def resolve_post_verify_dir(path: Path) -> Path:
    if path.is_dir() and (path / "reconstructed_proxies.csv").exists():
        return path
    cand = path / "post_verify"
    if cand.is_dir() and (cand / "reconstructed_proxies.csv").exists():
        return cand
    raise FileNotFoundError(
        f"Cannot find post_verify outputs under: {path}. "
        "Expected reconstructed_proxies.csv in <path>/ or <path>/post_verify/."
    )


def corr_with_min_n(obs: np.ndarray, rec: np.ndarray, min_n: int) -> float:
    m = np.isfinite(obs) & np.isfinite(rec)
    if m.sum() < min_n:
        return np.nan
    a = obs[m]
    b = rec[m]
    if np.allclose(np.nanstd(a), 0.0) or np.allclose(np.nanstd(b), 0.0):
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def aggregate_proxy(df: pd.DataFrame, corr_min_n: int) -> pd.DataFrame:
    rows = []
    group_cols = ["proxy_id", "dataset"]
    if "used_in_assimilation" in df.columns:
        group_cols.append("used_in_assimilation")

    for keys, g in df.groupby(group_cols):
        if len(group_cols) == 3:
            pid, ds, used_flag = keys
        else:
            pid, ds = keys
            used_flag = np.nan

        obs = g["obs_value"].to_numpy(dtype=float)
        rec = g["recon_value"].to_numpy(dtype=float)
        m = np.isfinite(obs) & np.isfinite(rec)
        n = int(m.sum())
        if n == 0:
            continue

        obs = obs[m]
        rec = rec[m]
        res = rec - obs

        rows.append(
            {
                "proxy_id": str(pid),
                "dataset": str(ds),
                "used_in_assimilation": used_flag,
                "n": n,
                "rmse": float(np.sqrt(np.mean(res**2))),
                "mae": float(np.mean(np.abs(res))),
                "bias": float(np.mean(res)),
                "corr": corr_with_min_n(obs, rec, corr_min_n),
            }
        )

    return pd.DataFrame(rows)


def plot_hist_by_dataset(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    xlabel: str,
    out_path: Path,
    bins: int = 40,
) -> None:
    datasets = sorted(df["dataset"].dropna().unique().tolist())
    if not datasets:
        return

    n_panels = len(datasets)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4.5), squeeze=False)
    axes = axes.ravel()

    for i, ds in enumerate(datasets):
        sub = df[df["dataset"] == ds]
        vals = sub[value_col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        ax = axes[i]
        if vals.size > 0:
            ax.hist(vals, bins=bins, alpha=0.8, edgecolor="black")
            ax.axvline(np.mean(vals), color="red", linestyle="--", linewidth=1.2, label=f"mean={np.mean(vals):.3f}")
            ax.legend(loc="best", fontsize=8)
        ax.set_title(f"{ds} (n={vals.size})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pages2k_corr_by_assim_flag(
    proxy_stats: pd.DataFrame,
    out_path: Path,
    corr_min_n: int,
    bins: int = 40,
) -> None:
    sub = proxy_stats[
        (proxy_stats["dataset"] == "pages2k")
        & np.isfinite(proxy_stats["corr"])
        & proxy_stats["used_in_assimilation"].isin([True, False])
    ].copy()
    if sub.empty:
        return

    labels = [
        (True, "Assimilated"),
        (False, "Held-out"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), squeeze=False)
    axes = axes.ravel()

    for ax, (flag, label) in zip(axes, labels):
        vals = sub.loc[sub["used_in_assimilation"] == flag, "corr"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            ax.hist(vals, bins=bins, alpha=0.8, edgecolor="black")
            ax.axvline(np.mean(vals), color="red", linestyle="--", linewidth=1.2, label=f"mean={np.mean(vals):.3f}")
            ax.legend(loc="best", fontsize=8)
        ax.set_title(f"{label} pages2k (n={vals.size})")
        ax.set_xlabel("Correlation")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)

    fig.suptitle(f"pages2k Correlation by Assimilation Flag (n >= {corr_min_n})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    pv_dir = resolve_post_verify_dir(args.input_path)

    proxy_csv = pv_dir / "reconstructed_proxies.csv"
    borehole_csv = pv_dir / "reconstructed_boreholes.csv"
    fig_dir = pv_dir / "fig"
    fig_dir.mkdir(parents=True, exist_ok=True)

    proxy_df = pd.read_csv(proxy_csv)
    if proxy_df.empty:
        raise ValueError(f"No proxy rows found in {proxy_csv}")

    proxy_stats = aggregate_proxy(proxy_df, corr_min_n=args.corr_min_n)
    proxy_stats_path = pv_dir / "proxy_stats_recomputed.csv"
    proxy_stats.to_csv(proxy_stats_path, index=False)

    # Proxy RMSE histogram (pages2k / past12k)
    plot_hist_by_dataset(
        proxy_stats,
        value_col="rmse",
        title="Proxy RMSE Distribution (per proxy)",
        xlabel="RMSE",
        out_path=fig_dir / "hist_proxy_rmse.png",
    )

    # Proxy correlation histogram with min-n rule
    corr_df = proxy_stats[np.isfinite(proxy_stats["corr"])].copy()
    plot_hist_by_dataset(
        corr_df,
        value_col="corr",
        title=f"Proxy Correlation Distribution (n >= {args.corr_min_n})",
        xlabel="Correlation",
        out_path=fig_dir / "hist_proxy_corr.png",
    )

    plot_pages2k_corr_by_assim_flag(
        proxy_stats=proxy_stats,
        out_path=fig_dir / "hist_pages2k_corr_assimilated_vs_holdout.png",
        corr_min_n=args.corr_min_n,
    )

    # Temp12k subset in 0..2000 CE
    t12k_0_2000 = proxy_df[
        (proxy_df["dataset"] == "past12k")
        & (proxy_df["time"] >= 0.0)
        & (proxy_df["time"] <= 2000.0)
    ].copy()
    if not t12k_0_2000.empty:
        t12k_stats = aggregate_proxy(t12k_0_2000, corr_min_n=args.corr_min_n)
    else:
        t12k_stats = pd.DataFrame(
            columns=["proxy_id", "dataset", "used_in_assimilation", "n", "rmse", "mae", "bias", "corr"]
        )
    t12k_stats_path = pv_dir / "temp12k_0_2000_stats_recomputed.csv"
    t12k_stats.to_csv(t12k_stats_path, index=False)

    if not t12k_stats.empty:
        plot_hist_by_dataset(
            t12k_stats,
            value_col="rmse",
            title="Temp12k (0-2000 CE) RMSE Distribution (per proxy)",
            xlabel="RMSE",
            out_path=fig_dir / "hist_temp12k_0_2000_rmse.png",
        )
        t12k_corr = t12k_stats[np.isfinite(t12k_stats["corr"])].copy()
        plot_hist_by_dataset(
            t12k_corr,
            value_col="corr",
            title=f"Temp12k (0-2000 CE) Correlation Distribution (n >= {args.corr_min_n})",
            xlabel="Correlation",
            out_path=fig_dir / "hist_temp12k_0_2000_corr.png",
        )

    # Borehole RMSE distribution
    if borehole_csv.exists() and borehole_csv.stat().st_size > 1:
        bh_df = pd.read_csv(borehole_csv)
    else:
        bh_df = pd.DataFrame()

    if not bh_df.empty:
        bh_stats = aggregate_proxy(bh_df.assign(dataset="borehole"), corr_min_n=args.corr_min_n)
        bh_stats_path = pv_dir / "borehole_stats_recomputed.csv"
        bh_stats.to_csv(bh_stats_path, index=False)

        vals = bh_stats["rmse"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        if vals.size > 0:
            ax.hist(vals, bins=40, alpha=0.85, edgecolor="black")
            ax.axvline(np.mean(vals), color="red", linestyle="--", linewidth=1.2, label=f"mean={np.mean(vals):.3f}")
            ax.legend(loc="best", fontsize=9)
        ax.set_title("Borehole RMSE Distribution (per borehole station)")
        ax.set_xlabel("RMSE")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "hist_borehole_rmse.png", dpi=180)
        plt.close(fig)
    else:
        bh_stats_path = pv_dir / "borehole_stats_recomputed.csv"
        pd.DataFrame(columns=["proxy_id", "dataset", "used_in_assimilation", "n", "rmse", "mae", "bias", "corr"]).to_csv(
            bh_stats_path, index=False
        )

    print(f"[OK] Post-verify dir: {pv_dir}")
    print(f"[OK] Saved: {proxy_stats_path}")
    print(f"[OK] Saved: {bh_stats_path}")
    print(f"[OK] Saved: {t12k_stats_path}")
    print(f"[OK] Saved figures in: {fig_dir}")
    print(
        f"[INFO] Correlation computed only for records with n >= {args.corr_min_n}. "
        f"Valid corr count={np.isfinite(proxy_stats['corr']).sum()} / {len(proxy_stats)}"
    )


if __name__ == "__main__":
    main()
