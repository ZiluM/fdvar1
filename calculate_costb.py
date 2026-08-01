#!/usr/bin/env python3
"""Calculate background cost (cost_b) as a function of assimilation time.

This script reads one FDVar experiment config YAML, locates the experiment result
(NetCDF containing `pcs`), reconstructs background increments, and writes
`cost_b` time series to the experiment folder.
"""

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute cost_b(t) from an FDVar experiment config."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to FDVar experiment config YAML (the one used by run.py).",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional explicit state NetCDF path. If omitted, auto-pick latest data/*.nc.",
    )
    parser.add_argument(
        "--out-name",
        type=str,
        default="cost_b_by_time.nc",
        help="Output NetCDF file name under <experiment>/cost_b/.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def locate_experiment_data_file(experiment_dir: Path, explicit_file: Path | None) -> Path:
    if explicit_file is not None:
        if not explicit_file.exists():
            raise FileNotFoundError(f"State file not found: {explicit_file}")
        return explicit_file

    data_dir = experiment_dir / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"Experiment data directory not found: {data_dir}")

    nc_files = sorted(
        data_dir.glob("*.nc"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not nc_files:
        raise FileNotFoundError(f"No NetCDF files found in: {data_dir}")

    # Pick latest file that contains variable `pcs`.
    for path in nc_files:
        try:
            ds = xr.open_dataset(path)
            try:
                if "pcs" in ds:
                    return path
            finally:
                ds.close()
        except Exception:
            continue

    raise RuntimeError(f"No readable NetCDF with variable 'pcs' found in: {data_dir}")


def correct_qd_like_da(qd: np.ndarray) -> np.ndarray:
    """Apply same Q_d correction strategy as da.py (symmetrize + truncate negatives + rescale)."""
    qd = 0.5 * (qd + qd.T)
    w, v = np.linalg.eigh(qd)

    idx = np.argsort(w)[::-1]
    w = w[idx]
    v = v[:, idx]

    pos = w > 0
    if np.any(~pos):
        w_pos = w[pos]
        v_pos = v[:, pos]
        trace_old = np.sum(w)
        trace_pos = np.sum(w_pos)
        scale = (trace_old / trace_pos) if trace_pos > 0 else 1.0
        w_new = w_pos * scale
        qd = (v_pos * w_new) @ v_pos.T
        qd = 0.5 * (qd + qd.T)

    return qd


def safe_inverse(a: np.ndarray, name: str) -> np.ndarray:
    try:
        return np.linalg.inv(a)
    except np.linalg.LinAlgError:
        print(f"[WARN] {name} is singular/ill-conditioned, using pseudo-inverse.")
        return np.linalg.pinv(a)


def compute_costb_timeseries(
    pcs: np.ndarray,
    G: np.ndarray,
    C0_inv: np.ndarray,
    Qd_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-step and cumulative cost_b for each ensemble.

    Parameters
    ----------
    pcs : (time, ens, pc)
    G : (pc, pc)
    C0_inv : (pc, pc)
    Qd_inv : (pc, pc)

    Returns
    -------
    increment : (time, ens)
    cumulative : (time, ens)
    """
    n_time, n_ens, n_pc = pcs.shape
    if G.shape != (n_pc, n_pc):
        raise ValueError(
            f"Dimension mismatch: pcs pc_dim={n_pc}, but G shape={G.shape}"
        )

    increment = np.zeros((n_time, n_ens), dtype=np.float64)

    for e in range(n_ens):
        x = pcs[:, e, :]  # (time, pc)
        x0 = x[0]
        increment[0, e] = 0.5 * float(x0 @ C0_inv @ x0)

        if n_time > 1:
            # n_t = x_t - G x_{t-1}
            model_step = x[:-1] @ G.T
            noise = x[1:] - model_step
            qnoise = noise @ Qd_inv.T
            increment[1:, e] = 0.5 * np.sum(noise * qnoise, axis=1)

    cumulative = np.cumsum(increment, axis=0)
    return increment, cumulative


def main() -> None:
    args = parse_args()

    cfg = load_yaml(args.config)
    experiment_dir = Path(cfg["main_path"]) / cfg["name"]
    if not experiment_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")

    state_file = locate_experiment_data_file(experiment_dir, args.state_file)
    print(f"[INFO] Using state file: {state_file}")

    lim_cfg = load_yaml(Path(cfg["lim_config"]))
    lim_model_path = Path(lim_cfg["main_path"]) / lim_cfg["name"] / "model.pkl"
    if not lim_model_path.exists():
        raise FileNotFoundError(f"LIM model not found: {lim_model_path}")

    with lim_model_path.open("rb") as f:
        lim = pickle.load(f)

    G = np.asarray(lim.G_1, dtype=np.float64)
    Q_d_raw = np.asarray(lim.Q_d, dtype=np.float64)
    C0 = np.asarray(lim.C0, dtype=np.float64)

    Q_d = correct_qd_like_da(Q_d_raw)
    C0_inv = safe_inverse(C0, "C0")
    Qd_inv = safe_inverse(Q_d, "Q_d(corrected)")

    ds_state = xr.open_dataset(state_file)
    try:
        if "pcs" not in ds_state:
            raise KeyError(f"Variable 'pcs' not found in {state_file}")

        pcs = ds_state["pcs"].values
        time_vals = ds_state["time"].values

        if pcs.ndim == 2:
            pcs = pcs[:, None, :]
        elif pcs.ndim != 3:
            raise ValueError(f"Expected pcs to be 2D/3D, got shape {pcs.shape}")

        increment, cumulative = compute_costb_timeseries(pcs, G, C0_inv, Qd_inv)

        if "ens_num" in ds_state.coords:
            ens_vals = ds_state["ens_num"].values
        else:
            ens_vals = np.arange(pcs.shape[1], dtype=np.int64)

        out_ds = xr.Dataset(
            data_vars={
                "cost_b_increment": (("time", "ens_num"), increment),
                "cost_b_cumulative": (("time", "ens_num"), cumulative),
            },
            coords={
                "time": time_vals,
                "ens_num": ens_vals,
            },
            attrs={
                "description": "Background cost by assimilation time (not optimization iteration).",
                "state_file": str(state_file),
                "config_file": str(args.config),
                "formula": "Jb(0)=0.5*x0^T*C0^-1*x0; Jb(t)=0.5*n_t^T*Qd^-1*n_t, n_t=x_t-G*x_{t-1}",
                "note": "Q_d correction follows da.py (symmetrize + truncate negative eigenmodes + trace rescale).",
            },
        )

        out_dir = experiment_dir / "cost_b"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_nc = out_dir / args.out_name
        out_ds.to_netcdf(out_nc)

        # Keep a copy of this script under experiment/cost_b for reproducibility.
        script_src = Path(__file__).resolve()
        script_dst = out_dir / script_src.name
        shutil.copy2(script_src, script_dst)
        print(f"[OK] Saved: {script_dst}")

        # Save quick-look figure if matplotlib is available.
        out_png = out_dir / "cost_b_by_time.png"
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
            t = time_vals.astype(float)
            for i, ens in enumerate(ens_vals):
                axes[0].plot(t, increment[:, i], lw=1.0, label=f"ens {ens}")
                axes[1].plot(t, cumulative[:, i], lw=1.2, label=f"ens {ens}")

            axes[0].set_ylabel("cost_b increment")
            axes[1].set_ylabel("cost_b cumulative")
            axes[1].set_xlabel("Assimilation time (year-fraction)")
            axes[0].grid(True, alpha=0.25)
            axes[1].grid(True, alpha=0.25)
            axes[0].set_title("Background Cost vs Assimilation Time")
            if len(ens_vals) <= 10:
                axes[0].legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(out_png, dpi=180)
            plt.close(fig)
            print(f"[OK] Saved: {out_png}")
        except ModuleNotFoundError:
            print("[WARN] matplotlib not installed; skip plotting PNG.")

        print(
            "[INFO] Final cumulative cost_b per ensemble: "
            + ", ".join([f"ens{ens}={cumulative[-1, i]:.6e}" for i, ens in enumerate(ens_vals)])
        )
    finally:
        ds_state.close()


if __name__ == "__main__":
    main()
