#!/usr/bin/env python3
"""Generate PAGES2k-like, Temp12k-like, and borehole-like pseudo proxies.

The default setup uses CESM-LME ensemble member 001 as the truth and writes
outputs that can be consumed by the existing FDVar ObservationSet:

- PAGES2k-like proxies: CFR ReconJob directory, loaded via ``obs_path``.
- Temp12k-like proxies: pickled CFR ProxyDatabase, loaded via
  ``Temp12k_proxy_path``.
- Borehole-like proxies: pickled list of xarray station datasets, loaded via
  ``borehole_temp_profile_path``.

Run in the fdvar1 environment, for example:

    source ~/.bashrc
    conda activate fdvar1
    export MPLCONFIGDIR=/glade/derecho/scratch/zilumeng/tmp/matplotlib
    python pseudo_proxy/generate_pseudo_proxies.py
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_CESM_LME_ROOT = Path("/glade/derecho/scratch/zilumeng/CMIP_LM/CESM_LME")
DEFAULT_PAGES2K_CFR = Path(
    "/glade/u/home/zilumeng/SI_recon/NewOBS/new_obs/endAllJob_CESM_de_stsBased_gitstemp_lowRes"
)
DEFAULT_TEMP12K_PKL = ROOT / "temp12k_cfr_proxydb_dedup_pages2k_anom0_2000.pkl"
DEFAULT_BOREHOLE_PKL = Path(
    "/glade/u/home/zilumeng/SI_recon/FDVar/ce_val/data/boreholes/"
    "Cuesta-Valero_2021/CV21_profile_perturbations_with_error0_backward.pkl"
)
DEFAULT_OUT_DIR = ROOT / "pseudo_proxy" / "cesm_lme_001_0850_2000_1"

TARGET_START = 850
TARGET_END = 2000
MIN_R = 1.0e-8
ANNUAL_MONTHS = tuple(range(1, 13))
BOREHOLE_BASELINE_PERIOD = (1300, 1700)


@dataclass
class LocalSeries:
    years: np.ndarray
    months: np.ndarray
    values: np.ndarray

    @property
    def yearfrac(self) -> np.ndarray:
        return self.years.astype(float) + (self.months.astype(float) - 0.5) / 12.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CESM-LME ensemble-001 pseudo proxies for FDVar."
    )
    parser.add_argument("--cesm-lme-root", type=Path, default=DEFAULT_CESM_LME_ROOT)
    parser.add_argument("--ensemble", default="001")
    parser.add_argument("--start-year", type=int, default=TARGET_START)
    parser.add_argument("--end-year", type=int, default=TARGET_END)
    parser.add_argument("--pages2k-cfr", type=Path, default=DEFAULT_PAGES2K_CFR)
    parser.add_argument("--temp12k-pkl", type=Path, default=DEFAULT_TEMP12K_PKL)
    parser.add_argument("--borehole-pkl", type=Path, default=DEFAULT_BOREHOLE_PKL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--max-temp12k", type=int, default=None)
    parser.add_argument("--max-boreholes", type=int, default=None)
    parser.add_argument(
        "--use-clean",
        action="store_true",
        help="Write clean truth values without adding Gaussian noise.",
    )
    return parser.parse_args()


def _finite_variance(r: Any, shape: tuple[int, ...] | int) -> np.ndarray:
    if isinstance(shape, int):
        shape = (shape,)
    arr = np.asarray(r, dtype=float)
    if arr.ndim == 0:
        arr = np.full(shape, float(arr), dtype=float)
    else:
        arr = np.broadcast_to(arr, shape).astype(float).copy()
    arr[~np.isfinite(arr)] = np.nan
    arr = np.where(arr > MIN_R, arr, MIN_R)
    return arr


def _add_noise(
    truth: np.ndarray,
    variance: Any,
    rng: np.random.Generator,
    noise_scale: float,
    use_clean: bool,
) -> tuple[np.ndarray, np.ndarray]:
    var = _finite_variance(variance, truth.shape)
    if use_clean:
        noise = np.zeros_like(truth, dtype=float)
    else:
        noise = rng.normal(loc=0.0, scale=np.sqrt(var) * noise_scale, size=truth.shape)
    out = truth.astype(float) + noise
    out[~np.isfinite(truth)] = np.nan
    noise[~np.isfinite(truth)] = np.nan
    return out, noise


def _time_year_month(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    if "date" in ds:
        date = np.asarray(ds["date"].values).astype(int)
        return date // 10000, (date % 10000) // 100

    time = ds["time"]
    try:
        years = np.asarray(time.dt.year.values).astype(int)
        months = np.asarray(time.dt.month.values).astype(int)
        return years, months
    except Exception:
        pass

    values = np.asarray(time.values)
    units = str(time.attrs.get("units", ""))
    if "since" not in units:
        raise ValueError("Cannot infer years/months from time coordinate.")
    base = units.split("since", 1)[1].strip().split()[0]
    base_year = int(base.split("-")[0])
    month_index = np.arange(values.size)
    years = base_year + month_index // 12
    months = month_index % 12 + 1
    return years.astype(int), months.astype(int)


def _find_truth_files(root: Path, variable: str, ensemble: str) -> list[Path]:
    patterns = {
        "tas": [
            root / "origin" / "tas" / f"*{ensemble}*.TREFHT.085001-184912.nc",
            root / "origin" / "tas" / f"*{ensemble}*.TREFHT.185001-200512.nc",
        ],
        "tos": [
            root / "origin" / "tos" / f"*{ensemble}*.SST.085001-184912.nc",
            root / "origin" / "tos" / f"*{ensemble}*.SST.185001-200512.nc",
        ],
    }
    out: list[Path] = []
    for pattern in patterns[variable]:
        matches = sorted(pattern.parent.glob(pattern.name))
        if not matches:
            raise FileNotFoundError(f"No truth file matched {pattern}")
        out.append(matches[0])
    return out


def _var_name(variable: str) -> str:
    return {"tas": "TREFHT", "tos": "SST"}[variable]


def _normalize_lon(lon: float) -> float:
    return float(lon) % 360.0


def _select_site(da: xr.DataArray, lat: float, lon: float) -> xr.DataArray:
    lon = _normalize_lon(lon)
    if "lat" in da.coords and "lon" in da.coords and da["lat"].ndim == 1 and da["lon"].ndim == 1:
        lat_values = np.asarray(da["lat"].values, dtype=float)
        lon_values = np.asarray(da["lon"].values, dtype=float) % 360.0
        lat_idx = int(np.nanargmin(np.abs(lat_values - float(lat))))
        dlon = np.minimum(np.abs(lon_values - lon), 360.0 - np.abs(lon_values - lon))
        lon_idx = int(np.nanargmin(dlon))
        return da.isel(lat=lat_idx, lon=lon_idx)

    lat_name = "TLAT" if "TLAT" in da.coords else "ULAT"
    lon_name = "TLONG" if "TLONG" in da.coords else "ULONG"
    grid_lat = da[lat_name]
    grid_lon = da[lon_name] % 360.0
    dlon = np.minimum(np.abs(grid_lon - lon), 360.0 - np.abs(grid_lon - lon))
    dist2 = (grid_lat - float(lat)) ** 2 + dlon**2
    flat_idx = int(np.nanargmin(dist2.values))
    ij = np.unravel_index(flat_idx, dist2.shape)
    dims = grid_lat.dims
    return da.isel({dims[0]: ij[0], dims[1]: ij[1]})


class TruthSampler:
    def __init__(self, root: Path, ensemble: str, start_year: int, end_year: int):
        self.root = root
        self.ensemble = ensemble
        self.start_year = int(start_year)
        self.end_year = int(end_year)
        self._datasets: dict[str, list[xr.Dataset]] = {}
        self._series_cache: dict[tuple[str, float, float], LocalSeries] = {}

    def close(self) -> None:
        for datasets in self._datasets.values():
            for ds in datasets:
                ds.close()

    def _open(self, variable: str) -> list[xr.Dataset]:
        if variable not in self._datasets:
            datasets = []
            for path in _find_truth_files(self.root, variable, self.ensemble):
                datasets.append(xr.open_dataset(path, decode_times=False))
            self._datasets[variable] = datasets
        return self._datasets[variable]

    def local_series(self, variable: str, lat: float, lon: float) -> LocalSeries:
        cache_key = (variable, round(float(lat), 4), round(_normalize_lon(float(lon)), 4))
        if cache_key in self._series_cache:
            return self._series_cache[cache_key]

        vals = []
        years = []
        months = []
        for ds in self._open(variable):
            y, m = _time_year_month(ds)
            da = _select_site(ds[_var_name(variable)].squeeze(drop=True), lat, lon)
            arr = np.asarray(da.values, dtype=float).reshape(-1)
            keep = (y >= self.start_year) & (y <= self.end_year)
            vals.append(arr[keep])
            years.append(y[keep])
            months.append(m[keep])

        values = np.concatenate(vals)
        yall = np.concatenate(years)
        mall = np.concatenate(months)
        order = np.lexsort((mall, yall))
        values = values[order]
        yall = yall[order]
        mall = mall[order]

        clim = np.full(12, np.nan)
        for month in range(1, 13):
            clim[month - 1] = np.nanmean(values[mall == month])
        anom = values - clim[mall - 1]
        series = LocalSeries(years=yall, months=mall, values=anom)
        self._series_cache[cache_key] = series
        return series


def _annual_value(series: LocalSeries, year: int, months: list[int] | None = None) -> float:
    months = months or list(ANNUAL_MONTHS)
    pieces = []
    for month in months:
        yy = year
        mm = int(month)
        if mm < 0:
            yy = year - 1
            mm = abs(mm)
        mask = (series.years == yy) & (series.months == mm)
        if np.any(mask):
            pieces.append(float(np.nanmean(series.values[mask])))
    if not pieces:
        return np.nan
    return float(np.nanmean(pieces))


def _annual_series(series: LocalSeries, months: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    years = np.arange(series.years.min(), series.years.max() + 1, dtype=int)
    values = np.array([_annual_value(series, int(y), months=months) for y in years], dtype=float)
    keep = np.isfinite(values)
    return years[keep].astype(float), values[keep]


def _window_average(years: np.ndarray, values: np.ndarray, center: float, dt: float) -> float:
    half = max(float(dt) / 2.0, 0.5)
    mask = (years >= center - half) & (years <= center + half)
    if not np.any(mask):
        return np.nan
    return float(np.nanmean(values[mask]))


def _conduction_forward_numpy(
    surf_temp: np.ndarray,
    year: np.ndarray,
    depth: np.ndarray,
    logging_year: int,
    kappa: float = 1.0e-6,
    ref: tuple[int, int] | None = BOREHOLE_BASELINE_PERIOD,
) -> np.ndarray:
    surf_temp = np.asarray(surf_temp, dtype=np.float64)
    year = np.asarray(year, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64)
    if ref is not None:
        mask = (year >= ref[0]) & (year <= ref[1])
        if np.any(mask):
            surf_temp = surf_temp - np.nanmean(surf_temp[mask])

    keep = year <= logging_year
    surf_temp = surf_temp[keep]
    year = year[keep]
    if surf_temp.size == 0:
        return np.full(depth.shape, np.nan, dtype=float)

    order = np.argsort(year)
    surf_temp = surf_temp[order]
    year = year[order]
    surf_rev = surf_temp[::-1]
    age = logging_year - year[::-1]
    years2sec = 365.25 * 24 * 60 * 60

    z = depth[:, None]
    t = age[None, :]
    eta = z / (2.0 * np.sqrt(kappa * t * years2sec + 1.0e-16))
    eta = np.where(t > 0, eta, np.inf)
    from scipy.special import erfc

    kern = erfc(eta)
    profile = surf_rev[0] * kern[:, 0]
    if surf_rev.size > 1:
        age_minus_1 = age[1:] - 1.0
        eta_m = z / (2.0 * np.sqrt(kappa * age_minus_1[None, :] * years2sec + 1.0e-16))
        eta_m = np.where(age_minus_1[None, :] > 0, eta_m, np.inf)
        kern_m = erfc(eta_m)
        profile = profile + np.sum(surf_rev[1:][None, :] * (kern[:, 1:] - kern_m), axis=1)
    return profile.astype(float)


def _proxy_observation_variable(proxy: Any) -> str:
    ptype = str(getattr(proxy, "ptype", "")).lower()
    tags = getattr(proxy, "tags", set())
    if "ocean" in tags or "marine" in ptype or "coral" in ptype:
        return "tos"
    try:
        df = proxy.psm.calib_details["df"]
        var_name = str(df.columns[1]).lower()
        if var_name in {"sst", "tos"}:
            return "tos"
    except Exception:
        pass
    return "tas"


def _proxy_psm_value(proxy: Any, local_anom: np.ndarray) -> np.ndarray:
    try:
        df = proxy.psm.calib_details["df"]
        obs_var = df.columns[1]
        params = proxy.psm.model.params
        slope = float(params[obs_var])
        intercept = float(params["Intercept"])
        return slope * local_anom + intercept
    except Exception:
        return local_anom


def _set_proxy_value(proxy: Any, time: np.ndarray, value: np.ndarray, extra_tags: set[str]) -> Any:
    out = proxy.copy() if hasattr(proxy, "copy") else copy.deepcopy(proxy)
    out.time = np.asarray(time, dtype=float)
    out.value = np.asarray(value, dtype=float)
    out.tags = set(getattr(out, "tags", set())) | set(extra_tags)
    return out


def generate_pages2k(
    pages2k_cfr: Path,
    sampler: TruthSampler,
    rng: np.random.Generator,
    max_pages: int | None,
    noise_scale: float,
    use_clean: bool,
) -> tuple[Any, pd.DataFrame]:
    import cfr

    job = cfr.ReconJob()
    job.load(str(pages2k_cfr))
    pdb = job.proxydb.filter(by="tag", keys=["calibrated"])

    rows = []
    records = {}
    items = list(pdb.records.items())
    if max_pages is not None:
        items = items[:max_pages]

    for i, (pid, proxy) in enumerate(items, start=1):
        if i == 1 or i % 50 == 0 or i == len(items):
            print(f"[pages2k] {i}/{len(items)}", flush=True)
        variable = _proxy_observation_variable(proxy)
        series = sampler.local_series(variable, proxy.lat, proxy.lon)
        obs_time = np.asarray(proxy.time, dtype=float)
        keep = (obs_time >= sampler.start_year) & (obs_time <= sampler.end_year)
        obs_time = obs_time[keep]
        if obs_time.size == 0:
            continue

        seasonality = getattr(proxy, "seasonality", None)
        truth_local = np.array(
            [_annual_value(series, int(np.floor(t)), months=seasonality) for t in obs_time],
            dtype=float,
        )
        truth_proxy = _proxy_psm_value(proxy, truth_local)
        noisy, noise = _add_noise(
            truth_proxy,
            getattr(proxy, "R", np.nanvar(truth_proxy)),
            rng,
            noise_scale=noise_scale,
            use_clean=use_clean,
        )
        valid = np.isfinite(noisy) & np.isfinite(truth_proxy)
        obs_time = obs_time[valid]
        truth_proxy = truth_proxy[valid]
        noisy = noisy[valid]
        noise = noise[valid]
        if obs_time.size == 0:
            continue

        out_proxy = _set_proxy_value(proxy, obs_time, noisy, {"pseudo", "calibrated"})
        records[pid] = out_proxy
        for t, clean, eps, value in zip(obs_time, truth_proxy, noise, noisy):
            print(f"[pages2k] proxy_id={pid} time={t:.2f} truth={clean:.2f} noise={eps:.2f} pseudo={value:.2f}")
            
            rows.append(
                {
                    "dataset": "pages2k",
                    "proxy_id": str(pid),
                    "time": float(t),
                    "truth_value": float(clean),
                    "noise": float(eps),
                    "value": float(value),
                    "R": float(np.asarray(getattr(proxy, "R", np.nan)).mean()),
                    "variable": variable,
                    "lat": float(proxy.lat),
                    "lon": float(proxy.lon),
                    "ptype": str(getattr(proxy, "ptype", "unknown")),
                }
            )

    out_pdb = copy.deepcopy(pdb)
    out_pdb.records = records
    out_pdb.nrec = len(records)
    out_pdb.pids = list(records.keys())
    out_job = cfr.ReconJob()
    out_job.proxydb = out_pdb
    return out_job, pd.DataFrame(rows)


def generate_temp12k(
    temp12k_pkl: Path,
    sampler: TruthSampler,
    rng: np.random.Generator,
    max_temp12k: int | None,
    noise_scale: float,
    use_clean: bool,
) -> tuple[Any, pd.DataFrame]:
    with temp12k_pkl.open("rb") as f:
        pdb = pickle.load(f)

    rows = []
    records = {}
    items = list(pdb.records.items())
    if max_temp12k is not None:
        items = items[:max_temp12k]

    for i, (pid, proxy) in enumerate(items, start=1):
        if i == 1 or i % 50 == 0 or i == len(items):
            print(f"[temp12k] {i}/{len(items)}", flush=True)
        series = sampler.local_series("tas", proxy.lat, proxy.lon)
        years, annual = _annual_series(series, months=getattr(proxy, "seasonality", None))
        obs_time = np.asarray(proxy.time, dtype=float)
        keep = (obs_time >= sampler.start_year) & (obs_time <= sampler.end_year)
        obs_time = obs_time[keep]
        if obs_time.size == 0:
            continue

        dt = float(getattr(proxy, "dt", 1.0))
        truth = np.array([_window_average(years, annual, float(t), dt) for t in obs_time], dtype=float)
        noisy, noise = _add_noise(
            truth,
            getattr(proxy, "R", np.nanvar(truth)),
            rng,
            noise_scale=noise_scale,
            use_clean=use_clean,
        )
        valid = np.isfinite(noisy) & np.isfinite(truth)
        obs_time = obs_time[valid]
        truth = truth[valid]
        noisy = noisy[valid]
        noise = noise[valid]
        if obs_time.size == 0:
            continue

        out_proxy = _set_proxy_value(proxy, obs_time, noisy, {"pseudo", "Temp12k"})
        records[pid] = out_proxy
        for t, clean, eps, value in zip(obs_time, truth, noise, noisy):
            rows.append(
                {
                    "dataset": "past12k",
                    "proxy_id": str(pid),
                    "time": float(t),
                    "truth_value": float(clean),
                    "noise": float(eps),
                    "value": float(value),
                    "R": float(np.asarray(getattr(proxy, "R", np.nan)).mean()),
                    "variable": "tas",
                    "lat": float(proxy.lat),
                    "lon": float(proxy.lon),
                    "ptype": str(getattr(proxy, "ptype", "unknown")),
                    "dt": dt,
                }
            )

    out_pdb = copy.deepcopy(pdb)
    out_pdb.records = records
    out_pdb.nrec = len(records)
    out_pdb.pids = list(records.keys())
    return out_pdb, pd.DataFrame(rows)


def generate_boreholes(
    borehole_pkl: Path,
    sampler: TruthSampler,
    rng: np.random.Generator,
    max_boreholes: int | None,
    noise_scale: float,
    use_clean: bool,
) -> tuple[list[xr.Dataset], pd.DataFrame]:
    with borehole_pkl.open("rb") as f:
        stations = pickle.load(f)

    out = []
    rows = []
    if max_boreholes is not None:
        stations = stations[:max_boreholes]

    for i, station in enumerate(stations, start=1):
        if i == 1 or i % 50 == 0 or i == len(stations):
            print(f"[borehole] {i}/{len(stations)}", flush=True)
        lat = float(station["lat"].values)
        lon = float(station["lon"].values)
        logging_year = int(station["logging_year"].values)
        depth = np.asarray(station["depth"].values, dtype=float)
        if "depths" in station["error"].coords:
            src_depth = np.asarray(station.coords["depths"].values, dtype=float)
            src_error = np.asarray(station["error"].values, dtype=float)
            m = np.isfinite(src_depth) & np.isfinite(src_error)
            error = np.interp(depth, src_depth[m], src_error[m], left=np.nan, right=np.nan)
        elif "depth" in station["error"].coords:
            src_depth = np.asarray(station.coords["depth"].values, dtype=float)
            src_error = np.asarray(station["error"].values, dtype=float)
            m = np.isfinite(src_depth) & np.isfinite(src_error)
            error = np.interp(depth, src_depth[m], src_error[m], left=np.nan, right=np.nan)
        else:
            error = np.asarray(station["error"].values, dtype=float)
        if error.shape != depth.shape:
            error = np.full(depth.shape, float(np.nanmean(error)), dtype=float)

        series = sampler.local_series("tas", lat, lon)
        years, annual = _annual_series(series, months=None)
        valid = (years >= sampler.start_year) & (years <= min(logging_year, sampler.end_year))
        years_use = years[valid]
        annual_use = annual[valid]
        if years_use.size == 0:
            continue

        truth = _conduction_forward_numpy(
            surf_temp=annual_use,
            year=years_use,
            depth=depth,
            logging_year=logging_year,
            kappa=1.0e-6,
            ref=BOREHOLE_BASELINE_PERIOD,
        )
        noisy, noise = _add_noise(
            truth,
            error,
            rng,
            noise_scale=noise_scale,
            use_clean=use_clean,
        )
        valid = np.isfinite(noisy) & np.isfinite(truth)
        if not np.any(valid):
            continue
        truth = truth[valid]
        noisy = noisy[valid]
        noise = noise[valid]
        depth_valid = depth[valid]
        error_valid = error[valid]

        ds = station.copy(deep=True)
        if not np.all(valid):
            ds = ds.isel(depth=np.where(valid)[0])
        ds["perturbation"] = xr.DataArray(noisy, coords=ds["perturbation"].coords, dims=ds["perturbation"].dims)
        ds["pseudo_truth_perturbation"] = xr.DataArray(
            truth, coords=ds["perturbation"].coords, dims=ds["perturbation"].dims
        )
        ds["pseudo_noise"] = xr.DataArray(noise, coords=ds["perturbation"].coords, dims=ds["perturbation"].dims)
        ds.attrs = dict(ds.attrs)
        ds.attrs["pseudo_proxy"] = "CESM_LME_ensemble_truth"
        out.append(ds)

        station_id = str(station["station_id"].values)
        for z, clean, eps, value, r in zip(depth_valid, truth, noise, noisy, error_valid):
            rows.append(
                {
                    "dataset": "borehole",
                    "proxy_id": station_id,
                    "depth_m": float(z),
                    "truth_value": float(clean),
                    "noise": float(eps),
                    "pseudo_value": float(value),
                    "R": float(r),
                    "variable": "tas",
                    "lat": lat,
                    "lon": lon,
                    "logging_year": logging_year,
                }
            )

    return out, pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    sampler = TruthSampler(
        root=args.cesm_lme_root,
        ensemble=args.ensemble,
        start_year=args.start_year,
        end_year=args.end_year,
    )

    try:
        pages_job, pages_meta = generate_pages2k(
            args.pages2k_cfr,
            sampler,
            rng,
            max_pages=args.max_pages,
            noise_scale=args.noise_scale,
            use_clean=args.use_clean,
        )
        temp_pdb, temp_meta = generate_temp12k(
            args.temp12k_pkl,
            sampler,
            rng,
            max_temp12k=args.max_temp12k,
            noise_scale=args.noise_scale,
            use_clean=args.use_clean,
        )
        boreholes, bore_meta = generate_boreholes(
            args.borehole_pkl,
            sampler,
            rng,
            max_boreholes=args.max_boreholes,
            noise_scale=args.noise_scale,
            use_clean=args.use_clean,
        )
    finally:
        sampler.close()

    pages_dir = args.out_dir / "pages2k_like_cfr"
    pages_dir.mkdir(parents=True, exist_ok=True)
    pages_job.save(str(pages_dir), verbose=True)

    temp_path = args.out_dir / "temp12k_like_proxydb.pkl"
    with temp_path.open("wb") as f:
        pickle.dump(temp_pdb, f)

    borehole_path = args.out_dir / "borehole_like_profiles.pkl"
    with borehole_path.open("wb") as f:
        pickle.dump(boreholes, f)

    meta = pd.concat([pages_meta, temp_meta, bore_meta], ignore_index=True)
    meta_path = args.out_dir / "pseudo_proxy_manifest.csv"
    meta.to_csv(meta_path, index=False)

    config_snippet = {
        "obs_path": str(pages_dir),
        "Temp12k_proxy_path": str(temp_path),
        "borehole_temp_profile_path": str(borehole_path),
        "use_proxy": True,
        "use_Temp12k_proxy": True,
        "use_borehole": True,
        "use_Osman_proxy": False,
        "start_time": f"{args.start_year}-01",
        "end_time": f"{args.end_year}-12",
        "pseudo": True,
        "pseudo_truth": f"CESM_LME_ensemble_{args.ensemble}",
        "pseudo_proxy_manifest": str(meta_path),
    }
    with (args.out_dir / "config_snippet.yml").open("w", encoding="utf-8") as f:
        for key, value in config_snippet.items():
            f.write(f"{key}: {value}\n")

    summary = {
        "pages2k_records": int(len(pages_job.proxydb.records)),
        "temp12k_records": int(len(temp_pdb.records)),
        "borehole_records": int(len(boreholes)),
        "manifest_rows": int(len(meta)),
        "seed": int(args.seed),
        "noise_scale": float(args.noise_scale),
        "use_clean": bool(args.use_clean),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[OK] PAGES2k-like CFR: {pages_dir}")
    print(f"[OK] Temp12k-like pickle: {temp_path}")
    print(f"[OK] Borehole-like pickle: {borehole_path}")
    print(f"[OK] Manifest: {meta_path}")


if __name__ == "__main__":
    main()
