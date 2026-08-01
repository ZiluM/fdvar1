#!/usr/bin/env python3
"""Post verification: forward reconstructed state to proxy space and compare.

Scope requested by user:
- Include: borehole, pages2k(CFR), past12k(Temp12k)
- Exclude: Osman proxies / BAYS marine forward-model branch
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml
from cfr import ProxyRecord
from ce_val.borehole_temp_profiles import BoreholeTempProfile

from obs_operator import (
    ObservationSet,
    _conduction_fm_pytorch,
    average_to_observation_times,
    baseline_period,
    compute_annual_mean_for_combo_2d,
    normalize_proxy_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forward reconstructed PCs to proxy space and compare with original proxies."
    )
    parser.add_argument("config", type=Path, help="Experiment config YAML used by run.py")
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional explicit reconstructed state file. Default: latest <exp>/data/*.nc with variable pcs",
    )
    parser.add_argument(
        "--ens-idx",
        type=int,
        default=0,
        help="Ensemble index from pcs(time, ens_num, pc_num). Default: 0",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def locate_state_file(experiment_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"state file not found: {explicit}")
        return explicit

    data_dir = experiment_dir / "data"
    nc_files = sorted(data_dir.glob("*.nc"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in nc_files:
        try:
            ds = xr.open_dataset(p)
            ok = "pcs" in ds
            ds.close()
            if ok:
                return p
        except Exception:
            continue
    raise FileNotFoundError(f"cannot find a NetCDF with variable 'pcs' in {data_dir}")


def setup_logger(out_dir: Path) -> logging.Logger:
    logger = logging.getLogger("post_verify")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(out_dir / "post_verify.log", mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def to_float_np(x: torch.Tensor | np.ndarray | list) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(float)
    return np.asarray(x, dtype=float)


def corr_safe(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return np.nan
    if np.allclose(np.nanstd(a), 0.0) or np.allclose(np.nanstd(b), 0.0):
        return np.nan
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def build_observation_set(cfg: dict, logger: logging.Logger) -> ObservationSet:
    # Verification mode: try to load all requested proxy families if data path exists.
    # Assimilation-time on/off flags are handled separately as metadata columns.
    cfr_path = cfg.get("obs_path")
    temp12k_path = cfg.get("Temp12k_proxy_path", None)
    borehole_path = cfg.get("borehole_temp_profile_path", None)

    return ObservationSet(
        logger=logger,
        lim_config_path=cfg["lim_config"],
        cfr_path=cfr_path,
        btp_path=borehole_path,
        use_borehole=bool(borehole_path),
        use_proxy=bool(cfr_path),
        use_Osman_proxy=False,
        Osman_CFR_path=cfg.get("Osman_proxy_path"),
        Temp12k_CFR_path=temp12k_path,
        use_Temp12k_proxy=bool(temp12k_path),
        u37_calibration_json=cfg.get("u37_calibration_json"),
        tex86_calibration_json=cfg.get("tex86_calibration_json"),
        proxy_error_meta_csv=cfg.get("proxy_error_meta_csv"),
        assimilation_manifest_path=cfg.get("assimilation_manifest_path"),
    )


def main() -> None:
    args = parse_args()

    cfg = load_yaml(args.config)
    exp_dir = Path(cfg["main_path"]) / cfg["name"]
    if not exp_dir.exists():
        raise FileNotFoundError(f"experiment directory not found: {exp_dir}")

    state_file = locate_state_file(exp_dir, args.state_file)

    out_dir = exp_dir / "post_verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir)

    # Keep script/config snapshots for reproducibility.
    shutil.copy2(Path(__file__).resolve(), out_dir / "post_verify.py")
    shutil.copy2(args.config, out_dir / "config_used.yml")

    logger.info(f"Experiment: {cfg['name']}")
    logger.info(f"State file: {state_file}")
    logger.info(
        "Assimilation usage flags from config: use_proxy=%s, use_Temp12k_proxy=%s, use_borehole=%s",
        bool(cfg.get("use_proxy", True)),
        bool(cfg.get("use_Temp12k_proxy", False)),
        bool(cfg.get("use_borehole", True)),
    )

    ds_state = xr.open_dataset(state_file)
    try:
        pcs = ds_state["pcs"].values
        assim_time = ds_state["time"].values.astype(float)
    finally:
        ds_state.close()

    if pcs.ndim == 2:
        pcs = pcs[:, None, :]
    if pcs.ndim != 3:
        raise ValueError(f"pcs must be 2D or 3D; got shape {pcs.shape}")

    if args.ens_idx < 0 or args.ens_idx >= pcs.shape[1]:
        raise IndexError(f"ens-idx {args.ens_idx} out of range [0, {pcs.shape[1]-1}]")

    x = pcs[:, args.ens_idx, :].astype(np.float32)  # (time, K)
    x_torch = torch.tensor(x, dtype=torch.float32)
    assim_torch = torch.tensor(assim_time, dtype=torch.float32)

    obs_set = build_observation_set(cfg, logger)
    obs_set.transform_weights()
    seasonalities = obs_set.resolution

    used_in_assim_default = {
        "pages2k": bool(cfg.get("use_proxy", True)),
        "past12k": bool(cfg.get("use_Temp12k_proxy", False)),
        "borehole": bool(cfg.get("use_borehole", True)),
    }

    rows = []
    bh_rows = []
    skipped = []

    for pid, proxy in obs_set.proxies.items():
        pid_clean = normalize_proxy_id(pid, proxy)
        used_in_assim = obs_set.is_proxy_enabled(pid)
        # Skip Osman/BAYS branch as requested.
        if isinstance(proxy, ProxyRecord) and obs_set._is_bays_proxy(proxy):
            skipped.append({"pid": pid_clean, "reason": "bays_or_osman_skipped", "ptype": getattr(proxy, "ptype", "")})
            continue

        seasonality = seasonalities[pid]
        years, annual_mean = compute_annual_mean_for_combo_2d(x_torch, assim_torch, seasonality)

        w_np, b_np = obs_set._transform_weights[pid]
        w = torch.tensor(w_np, dtype=torch.float32)
        b = torch.tensor(b_np, dtype=torch.float32)

        proxy_output = annual_mean @ w + b  # annual modeled value in proxy space

        if isinstance(proxy, BoreholeTempProfile):
            logging_year = int(proxy.logging_year)
            profile_hat = _conduction_fm_pytorch(
                surf_temp=proxy_output.squeeze(),
                year=years,
                z=torch.tensor(proxy.depths, dtype=torch.float32),
                kappa=1e-6,
                logging_year=logging_year,
                ref=baseline_period,
                device="cpu",
            )

            obs_v = to_float_np(proxy.temperatures)
            recon_v = to_float_np(profile_hat)
            depth_v = to_float_np(proxy.depths)
            m = np.isfinite(obs_v) & np.isfinite(recon_v)

            for d, ov, rv in zip(depth_v[m], obs_v[m], recon_v[m]):
                bh_rows.append(
                    {
                        "proxy_id": pid_clean,
                        "dataset": "borehole",
                        "used_in_assimilation": used_in_assim,
                        "logging_year": logging_year,
                        "depth_m": float(d),
                        "obs_value": float(ov),
                        "recon_value": float(rv),
                        "residual": float(rv - ov),
                        "lat": float(proxy.lat),
                        "lon": float(proxy.lon),
                    }
                )
            continue

        if not isinstance(proxy, ProxyRecord):
            skipped.append({"pid": pid_clean, "reason": "unknown_proxy_type", "ptype": str(type(proxy))})
            continue

        obs_time = torch.tensor(proxy.time, dtype=torch.float32)
        obs_value = torch.tensor(proxy.value, dtype=torch.float32)

        if "Temp12k" in proxy.tags:
            # Same treatment as loss(): compare in anomaly space (remove 0-2000 climatology).
            clim_mask = (years >= 0) & (years <= 2000)
            if torch.any(clim_mask):
                clim = torch.mean(proxy_output[clim_mask]).detach()
            else:
                clim = torch.tensor(float("nan"), dtype=torch.float32)

            recon_avg, recon_time = average_to_observation_times(
                x=proxy_output,
                time=years,
                y_time=obs_time,
                dt=proxy.dt,
            )
            recon_avg = recon_avg - clim

            # Align to obs times like loss() does.
            mask_da = torch.isin(recon_time, obs_time)
            mask_obs = torch.isin(obs_time, recon_time)
            recon_final = recon_avg[mask_da]
            time_final = recon_time[mask_da]
            obs_final = obs_value[mask_obs]
            dataset_name = "past12k"

        elif "low_res" in proxy.tags:
            recon_avg, recon_time = average_to_observation_times(
                x=proxy_output,
                time=years,
                y_time=obs_time,
                dt=proxy.dt,
            )
            mask_da = torch.isin(recon_time, obs_time)
            mask_obs = torch.isin(obs_time, recon_time)
            recon_final = recon_avg[mask_da]
            time_final = recon_time[mask_da]
            obs_final = obs_value[mask_obs]
            dataset_name = "pages2k"

        else:
            mask_da = torch.isin(years, obs_time)
            mask_obs = torch.isin(obs_time, years)
            recon_final = proxy_output[mask_da]
            time_final = years[mask_da]
            obs_final = obs_value[mask_obs]
            dataset_name = "pages2k"

        recon_np = to_float_np(recon_final)
        obs_np = to_float_np(obs_final)
        time_np = to_float_np(time_final)
        m = np.isfinite(recon_np) & np.isfinite(obs_np)

        for tt, ov, rv in zip(time_np[m], obs_np[m], recon_np[m]):
            rows.append(
                {
                    "proxy_id": pid_clean,
                    "dataset": dataset_name,
                    "used_in_assimilation": used_in_assim,
                    "time": float(tt),
                    "obs_value": float(ov),
                    "recon_value": float(rv),
                    "residual": float(rv - ov),
                    "lat": float(proxy.lat),
                    "lon": float(proxy.lon),
                    "ptype": str(getattr(proxy, "ptype", "unknown")),
                }
            )

    rec_df = pd.DataFrame(rows)
    bh_df = pd.DataFrame(bh_rows)
    skipped_df = pd.DataFrame(skipped)

    rec_path = out_dir / "reconstructed_proxies.csv"
    bh_path = out_dir / "reconstructed_boreholes.csv"
    skip_path = out_dir / "skipped_proxies.csv"

    rec_df.to_csv(rec_path, index=False)
    bh_df.to_csv(bh_path, index=False)
    skipped_df.to_csv(skip_path, index=False)

    summary_rows = []

    if not rec_df.empty:
        for (pid, dataset, used_flag), g in rec_df.groupby(["proxy_id", "dataset", "used_in_assimilation"]):
            obs = g["obs_value"].to_numpy(dtype=float)
            rec = g["recon_value"].to_numpy(dtype=float)
            res = rec - obs
            summary_rows.append(
                {
                    "proxy_id": pid,
                    "dataset": dataset,
                    "used_in_assimilation": bool(used_flag),
                    "n": int(obs.size),
                    "rmse": float(np.sqrt(np.nanmean(res**2))),
                    "mae": float(np.nanmean(np.abs(res))),
                    "bias": float(np.nanmean(res)),
                    "corr": corr_safe(obs, rec),
                }
            )

    if not bh_df.empty:
        for pid, g in bh_df.groupby("proxy_id"):
            obs = g["obs_value"].to_numpy(dtype=float)
            rec = g["recon_value"].to_numpy(dtype=float)
            res = rec - obs
            summary_rows.append(
                {
                    "proxy_id": pid,
                    "dataset": "borehole",
                    "used_in_assimilation": bool(g["used_in_assimilation"].iloc[0]) if "used_in_assimilation" in g.columns else used_in_assim_default["borehole"],
                    "n": int(obs.size),
                    "rmse": float(np.sqrt(np.nanmean(res**2))),
                    "mae": float(np.nanmean(np.abs(res))),
                    "bias": float(np.nanmean(res)),
                    "corr": corr_safe(obs, rec),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "proxy_verification_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    overall = {
        "experiment": cfg["name"],
        "state_file": str(state_file),
        "ens_idx": int(args.ens_idx),
        "assimilation_usage_flags": used_in_assim_default,
        "n_recon_rows_proxy": int(len(rec_df)),
        "n_recon_rows_borehole": int(len(bh_df)),
        "n_skipped": int(len(skipped_df)),
        "n_unique_proxy_pages2k_past12k": int(rec_df["proxy_id"].nunique()) if not rec_df.empty else 0,
        "n_unique_borehole": int(bh_df["proxy_id"].nunique()) if not bh_df.empty else 0,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2)

    logger.info(f"Saved: {rec_path}")
    logger.info(f"Saved: {bh_path}")
    logger.info(f"Saved: {skip_path}")
    logger.info(f"Saved: {summary_path}")
    logger.info(f"Saved: {out_dir / 'summary.json'}")
    logger.info(
        "Done. pages2k/past12k rows=%d, borehole rows=%d, skipped=%d",
        len(rec_df),
        len(bh_df),
        len(skipped_df),
    )


if __name__ == "__main__":
    main()
