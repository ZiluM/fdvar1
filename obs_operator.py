import torch
import torch.nn as nn
import numpy as np
from typing import Callable, Optional, Tuple, Dict, Any, Callable
import warnings
import cfr
import sys
sys.path.append("/glade/derecho/scratch/zilumeng/SI_recon/LIM/")
import yaml
import pickle
import lim_utils
import xarray as xr
from dataclasses import dataclass
from pathlib import Path
# tqdm for progress bars
from tqdm import tqdm
from typing import Union
from ce_val.borehole_temp_profiles import BoreholeTempProfile
from cfr import ProxyRecord
import os
import json
import pandas as pd


year_i = 1300
year_f = 1700
baseline_period = (year_i, year_f)

U37K_SCALE = 1.0 / 3.13
TEX86_SCALE = 1.0 / 1.36
ANNUAL_MONTHS = [-12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]


@dataclass
class SedPSMProxy:
    """Adapter for SedPSM PPE records used by the FDVar observation operator."""

    pid: str
    record: Any
    experiment: int
    source_path: str

    def __post_init__(self) -> None:
        self.meta = dict(getattr(self.record, "meta", {}))
        self.lat = float(self.meta["lat"])
        self.lon = float(self.meta["lon"])
        self.ptype = str(self.meta.get("proxy_type", getattr(self.record, "name", "")))
        self.dataset_name = str(
            self.meta.get("dataSetName")
            or self.meta.get("dataset_name")
            or self.pid
        )
        self.time = np.asarray(self.record.time, dtype=float)
        selected = self.record.select_member("mean")
        self.value = np.asarray(selected.values, dtype=np.float32)
        values = np.asarray(self.record.values, dtype=float)
        if values.ndim == 2 and values.shape[1] > 1:
            r = np.nanvar(values, axis=1).astype(np.float32)
        else:
            r = np.full(self.time.shape, 1.0e-6, dtype=np.float32)
        self.R = np.where(np.isfinite(r) & (r > 1.0e-8), r, 1.0e-8).astype(np.float32)
        self.tags = {"SedPSM", f"SedPSM_PPE_{int(self.experiment)}"}
        self.seasonality = ANNUAL_MONTHS
        self.nens = int(values.shape[1]) if values.ndim == 2 else 1

def cox_de_boor_basis(x: torch.Tensor, knots: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate B-spline basis matrix B(x) with shape (n_points, n_basis)."""
    x = x.reshape(-1)
    n_basis = knots.numel() - degree - 1
    if n_basis <= 0:
        raise ValueError("Invalid knots/degree for spline basis.")

    B = []
    for i in range(n_basis):
        left = knots[i]
        right = knots[i + 1]
        bi = ((x >= left) & (x < right)).to(x.dtype)
        B.append(bi)
    B = torch.stack(B, dim=1)
    B[x == knots[-1], -1] = 1.0

    for k in range(1, degree + 1):
        Bk = []
        for i in range(n_basis):
            denom1 = knots[i + k] - knots[i]
            denom2 = knots[i + k + 1] - knots[i + 1]
            term1 = torch.zeros_like(x)
            term2 = torch.zeros_like(x)
            if float(denom1) != 0.0:
                term1 = (x - knots[i]) / denom1 * B[:, i]
            if float(denom2) != 0.0 and i + 1 < B.shape[1]:
                term2 = (knots[i + k + 1] - x) / denom2 * B[:, i + 1]
            Bk.append(term1 + term2)
        B = torch.stack(Bk, dim=1)
    return B

@dataclass
class U37KCalib:
    degree: int
    knots: list
    coef_mean: list
    coef_sd: list
    residual_sd: float


@dataclass
class TEX86Calib:
    beta0_mean: float
    beta1_mean: float
    beta0_sd: float
    beta1_sd: float
    residual_sd: float
    
    
class U37KBAYSplineTorch(nn.Module):
    def __init__(self, calib: U37KCalib, device: str = "cpu") -> None:
        super().__init__()
        self.degree = int(calib.degree)
        self.register_buffer("knots", torch.tensor(calib.knots, dtype=torch.float32, device=device))
        self.register_buffer("coef_mean", torch.tensor(calib.coef_mean, dtype=torch.float32, device=device))
        self.register_buffer("coef_var", torch.tensor(np.square(calib.coef_sd), dtype=torch.float32, device=device))
        self.residual_var = float(calib.residual_sd) ** 2

    def forward(self, sst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = cox_de_boor_basis(sst, self.knots, self.degree)
        hx = B @ self.coef_mean
        var = (B.pow(2) @ self.coef_var) + self.residual_var
        return hx, var


class TEX86BAYSPARTorch(nn.Module):
    def __init__(self, calib: TEX86Calib, device: str = "cpu") -> None:
        super().__init__()
        self.beta0_mean = torch.tensor(calib.beta0_mean, dtype=torch.float32, device=device)
        self.beta1_mean = torch.tensor(calib.beta1_mean, dtype=torch.float32, device=device)
        self.beta0_var = float(calib.beta0_sd) ** 2
        self.beta1_var = float(calib.beta1_sd) ** 2
        self.residual_var = float(calib.residual_sd) ** 2

    def forward(self, sst: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hx = self.beta0_mean + self.beta1_mean * sst
        var = self.beta0_var + (sst.pow(2) * self.beta1_var) + self.residual_var
        return hx, var
    
    
def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _ensure_sedpsm_imports(sedpsm_root: Optional[str] = None):
    root = Path(sedpsm_root) if sedpsm_root is not None else _project_root() / "external" / "SedPSM"
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"SedPSM repository not found: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import sedPSM_pytorch
    from sedPSM_pytorch.climate import TensorClimate

    return sedPSM_pytorch.run_pipeline, TensorClimate


def _sedpsm_experiment_params(
    experiment: int,
    proxy_type: str,
    dataset_name: str,
    nens: int,
    n_age_realizations: int = 1,
) -> Dict[str, Any]:
    proxy_type_norm = str(proxy_type).lower()
    if proxy_type_norm == "uk37":
        sensor = {
            "proxy_type": "Uk37",
            "calibration": "bayspline",
            "output_units": "proxy",
            "nens": int(nens),
            "sample_params": True,
            "sample_noise": True,
            "propagate_ensemble": True,
        }
    elif proxy_type_norm == "mgca":
        species = "bulloides" if dataset_name == "Ocn-CariacoBasin.Black.2007" else "ruber"
        sensor = {
            "proxy_type": "MgCa",
            "calibration": "baymag_lite",
            "output_units": "proxy",
            "species": species,
            "nens": int(nens),
            "sample_params": True,
            "sample_noise": True,
            "propagate_ensemble": True,
        }
    else:
        raise ValueError(f"Unsupported SedPSM proxy_type: {proxy_type}")

    if int(experiment) in (0, 1):
        archive = {
            "bio_depth": 0.5,
            "sed_acc_rate": 200,
            "layer_width": 1.0,
            "n_samples": np.inf,
        }
    else:
        archive = {
            "bio_depth": 5,
            "sed_acc_rate": 100,
            "layer_width": 1.0,
            "n_samples": np.inf,
        }

    if int(experiment) in (0, 1, 2):
        obs = {
            "sigma_meas": 1.0e-5,
            "sigma_ind": 0.0 if proxy_type_norm == "uk37" else 0.02,
            "scale_noise": True,
            "n_replicates": 1,
            "seed": 42,
        }
    else:
        obs = {
            "sigma_meas": 0.23 if proxy_type_norm == "uk37" else 0.26,
            "sigma_ind": 0.0 if proxy_type_norm == "uk37" else 2.0,
            "scale_noise": True,
            "n_replicates": 1,
            "seed": 42,
        }

    age = {}
    if int(experiment) == 4:
        age = {
            "age_model": "baconish",
            "bacon_kwargs": {"n_tie_points": 4, "age_err": 40.0},
            "n_age_realizations": int(n_age_realizations),
        }

    return {**sensor, **archive, **obs, **age}


def _to_clean_scalar_str(x: object) -> str:
    """Convert wrapped scalar-like objects to stable plain strings."""
    if hasattr(x, "values"):
        try:
            v = x.values
            if np.ndim(v) == 0:
                return str(np.asarray(v).item())
        except Exception:
            pass
    if hasattr(x, "item"):
        try:
            return str(x.item())
        except Exception:
            pass
    s = str(x)
    if "\n" in s:
        s = s.splitlines()[0].strip()
    return s


def normalize_proxy_id(pid: object, proxy: object) -> str:
    """Normalize proxy identifiers for manifests and diagnostics."""
    if isinstance(proxy, BoreholeTempProfile):
        if hasattr(proxy, "station_id"):
            return _to_clean_scalar_str(getattr(proxy, "station_id"))
        return _to_clean_scalar_str(pid)
    return _to_clean_scalar_str(pid)

def _safe_time_bounds(proxy) -> Optional[np.ndarray]:
    if hasattr(proxy, "time_bnds_ce"):
        tb = np.asarray(proxy.time_bnds_ce, dtype=float)
        if tb.ndim == 2 and tb.shape[1] == 2 and tb.shape[0] == len(proxy.time):
            lo = np.minimum(tb[:, 0], tb[:, 1])
            hi = np.maximum(tb[:, 0], tb[:, 1])
            return np.column_stack([lo, hi])
    return None


def _average_to_time_bounds_robust(
    x: torch.Tensor,
    years: torch.Tensor,
    time_bounds: Optional[torch.Tensor],
    obs_times: torch.Tensor,
    max_extrapolation: float = 100.0,  # 最大允许外推距离（年）
    warn_extrapolation: bool = True,
    logger = None
) -> torch.Tensor:
    """
    改进版本的时间边界平均函数，更好地处理范围外的情况
    
    Parameters
    ----------
    max_extrapolation : float
        允许的最大外推距离（年）。超过此距离返回NaN
    warn_extrapolation : bool
        是否对外推发出警告
    """
    out = []
    extrapolation_flags = []
    
    data_min = years.min()
    data_max = years.max()
    
    if time_bounds is not None and time_bounds.ndim == 2 and time_bounds.shape[0] == obs_times.shape[0]:
        for i in range(obs_times.shape[0]):
            lo = torch.minimum(time_bounds[i, 0], time_bounds[i, 1])
            hi = torch.maximum(time_bounds[i, 0], time_bounds[i, 1])
            mask = (years >= lo) & (years <= hi)
            
            if torch.any(mask):
                # 有数据在时间边界内，正常平均
                out.append(x[mask].mean())
                extrapolation_flags.append(False)
            else:
                # 没有数据在时间边界内，需要外推
                obs_time = obs_times[i]
                
                # 计算距离数据范围的距离
                if obs_time < data_min:
                    distance = data_min - obs_time
                elif obs_time > data_max:
                    distance = obs_time - data_max
                else:
                    # 观测时间在数据范围内，但时间边界外，使用最近邻
                    j = torch.argmin(torch.abs(years - obs_time))
                    out.append(x[j])
                    extrapolation_flags.append(False)
                    continue
                
                if distance <= max_extrapolation:
                    # 允许的外推范围内
                    j = torch.argmin(torch.abs(years - obs_time))
                    out.append(x[j])
                    extrapolation_flags.append(True)
                    
                    if warn_extrapolation and logger is not None:
                        logger.warning(
                            f"Extrapolating observation at {obs_time:.1f} "
                            f"by {distance:.1f} years (using nearest point at {years[j]:.1f})"
                        )
                else:
                    # 超出允许的外推范围，返回NaN
                    out.append(torch.tensor(float('nan'), device=x.device, dtype=x.dtype))
                    extrapolation_flags.append(True)
                    
                    if warn_extrapolation and logger is not None:
                        logger.error(
                            f"Observation at {obs_time:.1f} is {distance:.1f} years "
                            f"outside data range [{data_min:.1f}, {data_max:.1f}]. "
                            f"Exceeds max_extrapolation={max_extrapolation}. Returning NaN."
                        )
    else:
        # 没有时间边界，使用点对点匹配
        for i in range(obs_times.shape[0]):
            obs_time = obs_times[i]
            j = torch.argmin(torch.abs(years - obs_time))
            closest_year = years[j]
            distance = torch.abs(obs_time - closest_year)
            
            if distance <= max_extrapolation:
                out.append(x[j])
                extrapolation_flags.append(distance > 0.5)  # 如果距离>0.5年就标记为外推
            else:
                out.append(torch.tensor(float('nan'), device=x.device, dtype=x.dtype))
                extrapolation_flags.append(True)
                
                if warn_extrapolation and logger is not None:
                    logger.error(
                        f"Observation at {obs_time:.1f} requires extrapolation of "
                        f"{distance:.1f} years. Exceeds max_extrapolation={max_extrapolation}. "
                        f"Returning NaN."
                    )
    
    return torch.stack(out)


def _load_calib(path: str, kind: str):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if kind == "u37":
        return U37KCalib(
            degree=int(d["degree"]),
            knots=list(d["knots"]),
            coef_mean=list(d["coef_mean"]),
            coef_sd=list(d["coef_sd"]),
            residual_sd=float(d["residual_sd"]),
        )
    if kind == "tex":
        return TEX86Calib(
            beta0_mean=float(d["beta0_mean"]),
            beta1_mean=float(d["beta1_mean"]),
            beta0_sd=float(d["beta0_sd"]),
            beta1_sd=float(d["beta1_sd"]),
            residual_sd=float(d["residual_sd"]),
        )
    raise ValueError(f"Unknown calibration kind: {kind}")

def _conduction_fm_pytorch(surf_temp: Union[np.ndarray, 'torch.Tensor'], 
                          year: Union[np.ndarray, 'torch.Tensor'], 
                          z: Union[np.ndarray, 'torch.Tensor'], 
                          kappa: float = 1e-6, 
                          logging_year: Optional[int] = None, 
                          ref: Optional[Union[Tuple, int, float]] = None,
                          device: str = 'cpu') -> 'torch.Tensor':
    """
    PyTorch implementation of vectorized 1D heat conduction forward model.
    
    This version uses PyTorch tensors for automatic differentiation support
    and GPU acceleration while maintaining mathematical equivalence to the
    NumPy vectorized version.
    
    Parameters
    ----------
    surf_temp : array-like or torch.Tensor
        Surface temperature anomalies in K/°C
    year : array-like or torch.Tensor
        Time array in years CE
    z : array-like or torch.Tensor
        Depth values in meters
    kappa : float
        Thermal diffusivity in m²/s
    logging_year : int, optional
        Year when borehole was logged
    ref : tuple, int, float, optional
        Reference period for anomalies
    device : str
        Device to run computation on ('cpu', 'cuda', etc.)
        
    Returns
    -------
    torch.Tensor
        Temperature profile at depths z
    """
    try:
        import torch
    except ImportError:
        raise ImportError("PyTorch is required for _conduction_fm_pytorch")
    
    # Convert inputs to PyTorch tensors
    if isinstance(surf_temp, np.ndarray):
        surf_temp = torch.from_numpy(surf_temp.copy()).float().to(device)
    elif not isinstance(surf_temp, torch.Tensor):
        surf_temp = torch.tensor(surf_temp, dtype=torch.float32, device=device)
    else:
        surf_temp = surf_temp.float().to(device)
        
    if isinstance(year, np.ndarray):
        year = torch.from_numpy(year.copy()).float().to(device)
    elif not isinstance(year, torch.Tensor):
        year = torch.tensor(year, dtype=torch.float32, device=device)
    else:
        year = year.float().to(device)
        
    if isinstance(z, np.ndarray):
        z = torch.from_numpy(z.copy()).float().to(device)
    elif not isinstance(z, torch.Tensor):
        z = torch.tensor(z, dtype=torch.float32, device=device)
    else:
        z = z.float().to(device)
    
    if logging_year is None:
        logging_year = year.max().item()
    
    # Compute anomalies relative to reference
    if ref is not None:
        if isinstance(ref, tuple):
            mask = (year >= ref[0]) & (year <= ref[1])
            idx = torch.where(mask)[0]
            if len(idx) == 0:
                raise ValueError(f"No data found in reference period {ref}")
            surf_temp_a = surf_temp - surf_temp[idx].mean()
            ref_min_idx = torch.searchsorted(year, torch.tensor(min(ref), device=device), side='left').item()
        elif isinstance(ref, (int, float)):
            idx = torch.argmin(torch.abs(year - ref))
            surf_temp_a = surf_temp - surf_temp[idx]
            ref_min_idx = torch.searchsorted(year, torch.tensor(ref, device=device), side='left').item()
        else:
            raise ValueError(f"Reference is of unknown type {type(ref)}")
    else:
        surf_temp_a = surf_temp
        ref_min_idx = 0
    
    # Align arrays to time before logging year
    log_idx = torch.searchsorted(year, torch.tensor(logging_year, device=device), side='right').item()
    surf_temp_r = torch.flip(surf_temp_a[ref_min_idx:log_idx], dims=[0])
    year_r = logging_year - torch.flip(year[ref_min_idx:log_idx], dims=[0])
    nt = len(year_r)
    
    if nt == 0:
        raise ValueError("No valid time points found")
    
    # Convert years to seconds
    years2sec = 365.25 * 24 * 60 * 60
    
    # Create broadcasting shapes: z[:, None] and year_r[None, :]
    z_expanded = z.unsqueeze(1)  # Shape: (nz, 1)
    year_r_expanded = year_r.unsqueeze(0)  # Shape: (1, nt)
    
    # Handle zero depths separately to avoid division by zero
    zero_depth_mask = (z == 0)
    
    # For non-zero depths, compute eta values using broadcasting
    # Compute eta for all depth-time combinations
    eta = z_expanded / (2 * torch.sqrt(kappa * year_r_expanded * years2sec + 1e-16))
    
    # Handle cases where year_r might be 0 or negative
    valid_time_mask = year_r_expanded > 0
    eta = torch.where(valid_time_mask, eta, torch.tensor(float('inf'), device=device))
    
    # Compute kernels using erfc
    kern = torch.where(zero_depth_mask.unsqueeze(1), 
                      torch.ones(1, device=device), 
                      torch.erfc(eta))
    
    # Initialize temperature profile
    temp_profile = torch.zeros_like(z)
    
    # First term contribution (t=0)
    temp_profile += surf_temp_r[0] * kern[:, 0]
    
    # Remaining terms (t=1 to nt-1)
    if nt > 1:
        # Compute eta for (year_r - 1) for the difference terms
        year_r_minus_1 = year_r[1:] - 1  # Only for t >= 1
        year_r_minus_1_expanded = year_r_minus_1.unsqueeze(0)  # Shape: (1, nt-1)
        
        eta_minus_1 = z_expanded / (2 * torch.sqrt(kappa * year_r_minus_1_expanded * years2sec + 1e-16))
        valid_time_minus_1_mask = year_r_minus_1_expanded > 0
        eta_minus_1 = torch.where(valid_time_minus_1_mask, eta_minus_1, torch.tensor(float('inf'), device=device))
        
        kern_minus_1 = torch.where(zero_depth_mask.unsqueeze(1), 
                                  torch.ones(1, device=device), 
                                  torch.erfc(eta_minus_1))
        
        # Compute kernel differences and sum weighted contributions
        kern_diff = kern[:, 1:] - kern_minus_1  # Shape: (nz, nt-1)
        temp_contributions = surf_temp_r[1:].unsqueeze(0) * kern_diff  # Broadcasting
        temp_profile += torch.sum(temp_contributions, dim=1)
    
    return temp_profile

def compute_annual_mean_for_combo_2d(
    x: torch.Tensor,
    time: torch.Tensor,
    month_combo: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Computes annual means for a single month combination from a seasonal time series.
    This function handles both 1D (time,) and 2D (time, num) input tensors for x.
    It pads the beginning by REPEATING the first year's seasonal values.
    """
    # --- 1. Input Validation ---
    if not all(isinstance(arg, torch.Tensor) for arg in [x, time]):
        raise TypeError("Inputs 'x' and 'time' must be torch.Tensor.")
    if x.dim() not in [1, 2]:
        raise ValueError("Input tensor 'x' must be 1D or 2D.")
    if time.dim() != 1:
        raise ValueError("Input tensor 'time' must be 1D.")
    if x.shape[0] != len(time):
        raise ValueError("The time dimension of 'x' must have the same length as 'time'.")
    if x.shape[0] % 4 != 0:
        raise ValueError("The time dimension of 'x' must be a multiple of 4.")
    if x.shape[0] < 4:
         raise ValueError("Input 'x' must have at least one full year of data.")

    # --- Handle 1D input by temporarily making it 2D for consistent logic ---
    is_1d_input = (x.dim() == 1)
    if is_1d_input:
        x = x.unsqueeze(1) # Shape becomes (time, 1)

    # --- 2. Setup and Padding Strategy ---
    all_years = torch.floor(time[::4]).long()
    target_years = all_years
    
    # Pad by repeating the first year's data across all `num` columns
    padding = x[:4, :] 
    x_padded = torch.cat([padding, x], dim=0)

    # --- 3. Build Weight Vector (w) ---
    # This part is identical, as the temporal weights are the same for all columns.
    month_to_season_map = {
        -12: (0, 0), 1: (0, 0), 2: (0, 0),
          3: (0, 1), 4: (0, 1), 5: (0, 1),
          6: (0, 2), 7: (0, 2), 8: (0, 2),
          9: (0, 3), 10:(0, 3), 11:(0, 3),
         -9: (-1, 3), -10: (-1, 3), -11: (-1, 3),
         -6: (-1, 2), -7: (-1, 2),  -8: (-1, 2),
    }
    w = torch.zeros(8, dtype=x.dtype, device=x.device)
    required_seasons = set()
    for month in month_combo:
        required_seasons.add(month_to_season_map[month])
    num_seasons_in_avg = len(required_seasons)
    if num_seasons_in_avg > 0:
        weight = 1.0 / num_seasons_in_avg
        for year_offset, season_idx in required_seasons:
            window_idx = (year_offset + 1) * 4 + season_idx
            w[window_idx] = weight

    # --- 4. Unfold and Batched Matrix Multiplication ---
    # `unfold` on dim 0 of a (time, num) tensor creates a (n_years, num, 8) tensor.
    # Each "slice" along the `num` dimension is an (n_years, 8) matrix.
    X_unfolded = x_padded.unfold(dimension=0, size=8, step=4)
    
    # This is a batched matrix-vector multiplication.
    # PyTorch broadcasts `w` to apply to the last dimension of X_unfolded.
    # Shape: (n_years, num, 8) @ (8,) -> (n_years, num)
    y = X_unfolded @ w

    # --- 5. Finalize Output Shape ---
    # If the original input was 1D, squeeze the result back to 1D.
    if is_1d_input:
        y = y.squeeze(1)

    return target_years, y




def get_index4proxy(lat,lon,lats=np.arange(-89,90,2),lons=np.arange(0,360,2),logger=None):
    lat_idx = np.abs(lats - lat).argmin()
    lon_idx = np.abs(lons - lon).argmin()
    if logger is not None:
        logger.info("Proxy Location: lat_idx: {}, lon_idx: {}, depature: {}".format(lat_idx,lon_idx, np.sqrt((lats[lat_idx] - lat)**2 + (lons[lon_idx] - lon)**2)))
    return lat_idx, lon_idx

class ObservationSet(object):
    """Class for managing observation sets."""
    
    def __init__(self, logger: Optional[Any] = None, lim_config_path: Optional[str] = None, cfr_path: Optional[str] = None,
                 btp_path: Optional[str] = None, use_borehole: bool = True, use_proxy: bool = True,
                 u37_calibration_json: Optional[str] = None, tex86_calibration_json: Optional[str] = None,
                 proxy_error_meta_csv: Optional[str] = None, Osman_CFR_path: Optional[str] = None, use_Osman_proxy: bool = True,
                 Temp12k_CFR_path: Optional[str] = None, use_Temp12k_proxy: bool = True,
                 assimilation_manifest_path: Optional[str] = None,
                 SedPSM_path: Optional[str] = None, use_SedPSM_proxy: bool = False,
                 SedPSM_experiment: int = 0, SedPSM_root: Optional[str] = None,
                 SedPSM_n_age_realizations: int = 1):
        self.proxydatabases = {}
        self.proxies = {}
        self.use_borehole = use_borehole
        self.use_proxy = use_proxy
        self.logger = logger
        self.lim_config_path = lim_config_path
        self.cfr_path = cfr_path
        root = _project_root()
        self.u37_calibration_json = u37_calibration_json or str(root / "u37k_bayspline_ersst5_calibration.json")
        self.tex86_calibration_json = tex86_calibration_json or str(root / "tex86_bayspar_ersst5_calibration.json")
        self.proxy_error_meta_csv = proxy_error_meta_csv
        self.sedpsm_root = SedPSM_root
        self.sedpsm_experiment = int(SedPSM_experiment)
        self.sedpsm_n_age_realizations = int(SedPSM_n_age_realizations)
        self.assimilation_manifest_path = assimilation_manifest_path
        self.assimilation_manifest = None
        self.proxy_id_normalized = {}
        self.proxy_dataset = {}
        self.assimilation_enabled_by_pid = {}
        # self.sst_var_name = sst_var_name
        if Osman_CFR_path is not None and use_Osman_proxy:
            self.load_Osman_CFR(Osman_CFR_path, verbose=(logger is not None))
        if cfr_path is not None and use_proxy:
            self.load_CFR(cfr_path, verbose=(logger is not None))
        if Temp12k_CFR_path is not None and use_Temp12k_proxy:
            self.load_Temp12k(Temp12k_CFR_path, verbose=(logger is not None))
        self.load_lim(lim_config_path, verbose=(logger is not None)) if lim_config_path is not None else None
        self.K = self.pc_ls.shape[1]
        if btp_path is not None and use_borehole:
            self.load_borehole(btp_path, verbose=(logger is not None))
        if SedPSM_path is not None and use_SedPSM_proxy:
            self.load_SedPSM(
                SedPSM_path,
                experiment=self.sedpsm_experiment,
                sedpsm_root=SedPSM_root,
                verbose=(logger is not None),
            )
        self._finalize_proxy_metadata()
        self._apply_assimilation_manifest()
        if self.logger is not None:
            logger.info(f"ObservationSet initialized with LIM config: {lim_config_path}")
            logger.info(f"Number of PCs (K): {self.K}")
            logger.info(f"Number of proxies + boreholes loaded: {len(self.proxies)}")
            logger.info(f"Number of proxies enabled in assimilation: {sum(bool(v) for v in self.assimilation_enabled_by_pid.values())}")
        
    def load_lim(self, path: str, verbose: bool = False):
        with open(path, 'r') as stream: lim_config = yaml.safe_load(stream)
        LIM_save_path = lim_config['main_path'] + lim_config['name'] + "/" + "model.pkl"
        with open(LIM_save_path, 'rb') as f: LIM = pickle.load(f)
        if verbose and self.logger is not None:
            self.logger.info(f"Loaded LIM model from {LIM_save_path}, Model type {type(LIM)}")
        # ============= Load EOF and PC ================
        pc_ls,eof_ls = lim_utils.load_pcs(lim_config['build_dir'],lim_config['vars_info'])
        if verbose and self.logger is not None:
            self.logger.info("pcs_ls shape: {}".format(pc_ls.shape))
            self.logger.info("eof_ls shape: {}".format(len(eof_ls)))
        self.LIM = LIM
        self.pc_ls = pc_ls
        # self.eof_ls = eof_ls
        eof_dc = {}
        for idx, (var_name, info) in enumerate(lim_config['vars_info'].items()):
            eof_dc[var_name] = eof_ls[idx]
        self.eof_dc = eof_dc
        self.lim_config = lim_config
        self.dynamcs_matrixs = {
            "G": LIM.G_1,
            "Q_d": LIM.Q_d, 
            "C0": LIM.C0
        }
        # load transform weights for all proxies
        # self.transform_weights()
        
    def load_CFR(self, path: str, verbose: bool = False):
        obs_job = cfr.ReconJob()
        obs_job.load(path)
        self.proxydatabases['CFR'] = obs_job.proxydb.filter(by='tag',keys=["calibrated"])
        if verbose and self.logger is not None:
            self.logger.info(f"Loaded CFR observation database from {path}")
            self.logger.info(f" CFR Database Info: {self.proxydatabases['CFR'].type_dict}")
        for pid, proxy in self.proxydatabases['CFR'].records.items():
            self.proxies[pid] = proxy
            
    def load_Temp12k(self, path: str, verbose: bool = False):
        obs_job = cfr.ReconJob()
        obs_job.proxydb = pickle.load(open(path, 'rb'))
        self.proxydatabases['Temp12k'] = obs_job.proxydb # Temp12k CFR database is already filtered to only include calibrated proxies, so no need to filter again
        self.proxydatabases['Temp12k'] = self.proxydatabases['Temp12k'].slice([-12000,2000]) # slice to 2kyr before and after present, since we only reconstruct the last 2kyr
        if verbose and self.logger is not None:
            self.logger.info(f"Loaded Temp12k CFR observation database from {path}")
            self.logger.info(f" Temp12k CFR Database Info: {self.proxydatabases['Temp12k'].type_dict}")
        for pid, proxy in self.proxydatabases['Temp12k'].records.items():
            proxy.tags.add("Temp12k") # add tag for Temp12k proxies
            self.proxies[pid] = proxy
            # check if sussessfully loaded and sliced by checking time range of each proxy
            if 'Temp12k' not in proxy.tags:
                if self.logger is not None:
                    self.logger.warning(f"Proxy {pid} does not have Temp12k tag after loading, check if it is correctly loaded and sliced.")
            
    def load_Osman_CFR(self, path: str, verbose: bool = False):
        obs_job = cfr.ReconJob()
        obs_job.proxydb = pickle.load(open(path, 'rb'))
        self.proxydatabases['Osman_CFR'] = obs_job.proxydb # Osman CFR database is already filtered to only include calibrated proxies, so no need to filter again
        if verbose and self.logger is not None:
            self.logger.info(f"Loaded Osman CFR observation database from {path}")
            self.logger.info(f" Osman CFR Database Info: {self.proxydatabases['Osman_CFR'].type_dict}")
        for pid, proxy in self.proxydatabases['Osman_CFR'].records.items():
            self.proxies[pid] = proxy

    def load_SedPSM(
        self,
        path: str,
        experiment: int,
        sedpsm_root: Optional[str] = None,
        verbose: bool = False,
    ):
        _ensure_sedpsm_imports(sedpsm_root)
        with open(path, "rb") as f:
            sed_db = pickle.load(f)
        self.proxydatabases["SedPSM"] = sed_db
        if verbose and self.logger is not None:
            self.logger.info(f"Loaded SedPSM PPE database from {path}")
            self.logger.info(f" SedPSM PPE record count: {len(sed_db)}")
        for idx, record in enumerate(sed_db):
            meta = dict(getattr(record, "meta", {}))
            dataset_name = meta.get("dataSetName") or meta.get("dataset_name") or f"record_{idx:03d}"
            pid = f"SedPSM_PPE{int(experiment)}_{dataset_name}"
            self.proxies[pid] = SedPSMProxy(
                pid=pid,
                record=record,
                experiment=int(experiment),
                source_path=str(path),
            )
            

    def load_borehole(self, path: str, verbose: bool = False):
        with open(path, 'rb') as f:
            btp_dataset = pickle.load(f)
        if verbose and self.logger is not None:
            self.logger.info("Loading processed borehole dataset...")
            self.logger.info(f"Dataset Number: {len(btp_dataset)}")
        step = 5
        z_common = np.arange(100, 300 + step, step) # start from 20m to 300m, every 5m, meaning update temporal scale larger than 100years
        self.proxydatabases['borehole'] = btp_dataset
        self.z_common = z_common
        # error_path = '/glade/u/home/zilumeng/SI_recon/FDVar/ce_val/notebooks/error_data2/'
        
        # Create Proxy objects for each borehole profile
        for station in tqdm(btp_dataset, desc="Processing stations"):
            # if os.path.exists(error_path + f"{station}.nc"):
            btp = station
            obs_profile = BoreholeTempProfile(
                depths = btp.depth.values,
                temperatures = btp["perturbation"].values,   # ✅ 只取 perturbation
                lat = float(btp.lat.values),
                lon = float(btp.lon.values),
                logging_year = int(btp.logging_year.values),
                station_id = btp.station_id,
                region = str(btp.region.values)
            )
            # obs_profile = obs_profile.remove_nans(min_points=5)
            obs_profile = obs_profile.interpolate_to_depths(z_common)
            # obs_profile = obs_profile.remove_nans(min_points=5)
            # error = xr.open_dataarray(error_path + f"{station}.nc")
            error = btp['error']
            # error = error.compute()
            error = xr.DataArray(
                error.values, 
                coords=error.coords, 
                dims=error.dims, 
                attrs=error.attrs,
                name=error.name
            )
            # --- FIX END ---
            # print(error)
            # if str(error.item()) == 'NAN':
            #     continue
            # print(error)
            try:
                error = error.interp(depths=z_common)
            except Exception as e:
                print(f"Error interpolating depths for station {station}: {e}")
                continue
            # remove nan values from error and obs_profile
            mask = ~np.isnan(error.values) & ~np.isnan(obs_profile.temperatures)
            # print(mask)
            error = error.values[mask]
            obs_profile = obs_profile.interpolate_to_depths(z_common[mask])
            # print(f"Station {station}: after masking, number of depth points: {len(obs_profile.temperatures), len(error)}")
            # if True in np.isnan(error): 
            #     # pose a warning
            #     print(f"NaN values found in error profile for station {station} after interpolation, sum {np.sum(np.isnan(error.values))}.")
            # if True in np.isnan(obs_profile.temperatures): 
            #     # pose a warning
            #     print(f"NaN values found in temperature profile for station {station} after interpolation, sum {np.sum(np.isnan(obs_profile.temperatures))}.")
            # check depths
            # if len(error.depths.values) != len(obs_profile.depths):
                # raise ValueError(f"Error depths length {len(error.depths.values)} does not match obs_profile depths length {len(obs_profile.depths)} for station {station}")
            # obs_profile['R'] = float(error.values)
            # print(error.values.shape, )
            obs_profile = obs_profile.assign_attrs(R=np.array(error))  # assign variance
            
            # obs_profile.assign_attrs(R=np.array(error.values))
            self.proxies[str(station.station_id)] = obs_profile
            # if len()
            # else:
            #     if self.logger is not None:
            #         self.logger.warning(f"Error file for station {station} not found at {error_path + f'{station}.nc'}. Skipping this station.")

    def _infer_dataset_name(self, proxy: Any) -> str:
        if isinstance(proxy, SedPSMProxy):
            return "sedpsm"
        if isinstance(proxy, BoreholeTempProfile):
            return "borehole"
        if isinstance(proxy, ProxyRecord) and "Temp12k" in getattr(proxy, "tags", set()):
            return "past12k"
        return "pages2k"

    def _finalize_proxy_metadata(self) -> None:
        self.proxy_id_normalized = {}
        self.proxy_dataset = {}
        self.assimilation_enabled_by_pid = {}
        for pid, proxy in self.proxies.items():
            self.proxy_id_normalized[pid] = normalize_proxy_id(pid, proxy)
            self.proxy_dataset[pid] = self._infer_dataset_name(proxy)
            self.assimilation_enabled_by_pid[pid] = True

    def _apply_assimilation_manifest(self) -> None:
        if self.assimilation_manifest_path is None:
            return
        manifest_path = Path(self.assimilation_manifest_path)
        if not manifest_path.exists():
            raise FileNotFoundError(f"assimilation manifest not found: {manifest_path}")

        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assimilation_manifest = manifest

        enabled_ids = set()
        disabled_ids = set()
        for row in manifest.get("proxies", []):
            pid = str(row.get("proxy_id"))
            if bool(row.get("used_in_assimilation", False)):
                enabled_ids.add(pid)
            else:
                disabled_ids.add(pid)

        if not enabled_ids and manifest.get("used_proxy_ids"):
            enabled_ids = {str(pid) for pid in manifest.get("used_proxy_ids", [])}
        if not disabled_ids and manifest.get("held_out_proxy_ids"):
            disabled_ids = {str(pid) for pid in manifest.get("held_out_proxy_ids", [])}

        unknown_ids = sorted((enabled_ids | disabled_ids) - set(self.proxy_id_normalized.values()))
        if unknown_ids and self.logger is not None:
            self.logger.warning(
                "Assimilation manifest contains %d proxy ids not present in this observation set. Example=%s",
                len(unknown_ids),
                unknown_ids[:5],
            )

        for pid, pid_norm in self.proxy_id_normalized.items():
            if enabled_ids:
                self.assimilation_enabled_by_pid[pid] = pid_norm in enabled_ids
            elif disabled_ids:
                self.assimilation_enabled_by_pid[pid] = pid_norm not in disabled_ids
            else:
                self.assimilation_enabled_by_pid[pid] = True

    def is_proxy_enabled(self, pid: str) -> bool:
        return bool(self.assimilation_enabled_by_pid.get(pid, True))

    @property
    def lat_lon(self) -> Dict[str, np.ndarray]:
        """Returns latitude and longitude of observations."""
        self._lat_lon = {}
        for pid, proxy in self.proxies.items():
            lat = proxy.lat
            lon = proxy.lon
            self._lat_lon[pid] = np.array([lat, lon])
        return self._lat_lon
    
    @property
    def resolution(self) -> Dict[str, str]:
        """Returns spatial resolution of observations."""
        self._resolution = {}
        for pid, proxy in self.proxies.items():
            if isinstance(proxy, BoreholeTempProfile):
                self._resolution[pid] = [-12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            elif isinstance(proxy, SedPSMProxy):
                self._resolution[pid] = ANNUAL_MONTHS
            elif self._is_bays_proxy(proxy):
                self._resolution[pid] = [-12 , 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            elif 'Temp12k' in proxy.tags:
                self._resolution[pid] = proxy.seasonality
            else:
                self._resolution[pid] = proxy.psm.calib_details['seasonality']
        return self._resolution
    
    def transform_weights(self) -> Dict[str, np.ndarray]:
        """Returns transform weights for observations.
        Dict[proxy_id, weights array]: 
            weights set: (weights, bias) ((K,),(1,)) for transforming state vector to observation space.
            obs_y = weights @ state_vector + bias
            weights = slope_from_PSM * eofs_weights
            bias = intercept_from_PSM
        """
        self._transform_weights = {}
        for pid, proxy in self.proxies.items():
            weights, bias = self.transform_weight(pid)
            self._transform_weights[pid] = (weights, bias)
        return self._transform_weights
        
    def transform_weight(self, pid: str) -> Tuple[np.ndarray, np.ndarray]:
        """Returns transform weights for a given proxy id.
        
        Args:
            pid: Proxy ID.
        Returns:
            weights: Weights array of shape (K,).
            bias: Bias array of shape (1,).
        """
        proxy = self.proxies[pid]
        # if isinstance(proxy, BoreholeTempProfile):
        #     borehole_flag = True
        # else:
        #     borehole_flag = False
        if isinstance(proxy, SedPSMProxy):
            lat, lon = proxy.lat, proxy.lon
            observation_variable = "tas"
            eofs_weights = self.get_eofs_weights(lat, lon, observation_variable=observation_variable)
            weights = eofs_weights
            bias = 0.0
        elif not isinstance(proxy, BoreholeTempProfile) and (not self._is_bays_proxy(proxy)):
            if 'Temp12k' not in proxy.tags:
                observation_variable = proxy.psm.calib_details['df'].columns[1]
                lat, lon = proxy.lat, proxy.lon
                model = proxy.psm.model # smf.ols 
                slope = model.params[observation_variable]
                intercept = model.params['Intercept']
                eofs_weights = self.get_eofs_weights(lat, lon, observation_variable) # (K,)
                weights = slope * eofs_weights
                bias = intercept
            elif 'Temp12k' in proxy.tags:
                observation_variable = 'tas'
                lat, lon = proxy.lat, proxy.lon
                slope = 1.0
                intercept = 0.0
                eofs_weights = self.get_eofs_weights(lat, lon, observation_variable='tas') # (K,)
                weights = slope * eofs_weights
                bias = intercept
        elif self._is_bays_proxy(proxy):
            lat, lon = proxy.lat, proxy.lon
            observation_variable = "tas"
            eofs_weights = self.get_eofs_weights(lat, lon, observation_variable=observation_variable)
            weights = eofs_weights
            bias = 0.0
        else: # borehole
            lat, lon = proxy.lat, proxy.lon
            eofs_weights = self.get_eofs_weights(lat, lon, observation_variable='tas') # (K,)
            weights = eofs_weights
            bias = 0.0
        return weights, bias
    
    def _is_bays_proxy(self, proxy: Any) -> bool:
        return isinstance(proxy, ProxyRecord) and getattr(proxy, "ptype", "") in {"marine.UK37", "marine.TEX86"}
    
    # def resolve_sst_var_name(self) -> str:
    #     if self.sst_var_name is not None:
    #         return self.sst_var_name
    #     for cand in ("sst", "tos", "tas"):
    #         if cand in self.lim_config["vars_info"]:
    #             return cand
    #     raise ValueError(
    #         f"No SST-like variable found in LIM vars_info keys={list(self.lim_config['vars_info'].keys())}. "
    #         "Please set sst_var_name in config."
    #     )
        

    def get_eofs_weights(self, lat, lon, observation_variable) -> np.ndarray:
        """Get EOF weights for a given location and observation variable.
        
        Args:
            lat: Latitude of the observation.
            lon: Longitude of the observation.
            observation_variable: Variable name in the model (e.g., 'tas').
        Returns:
            eofs_weights: EOF weights array of shape (K,).
        """
        weights = np.zeros(self.K)
        lat_idx, lon_idx = get_index4proxy(lat,lon)
        start_idx_weights = 0
        for var_name, info in self.lim_config['vars_info'].items():
            num = info['num'] # number of EOFs for this variable
            if var_name == observation_variable:
                eof = self.eof_dc[var_name] 
                eof_weight = eof.decoder_point_weights(idxs=(lat_idx, lon_idx), pcs_num=num) # (num,)
                weights[start_idx_weights:start_idx_weights+num] = eof_weight
            start_idx_weights += num
        return weights
    
    def proxy_errors(self) -> Dict[str, float]:
        """Returns proxy errors for observations.
        Dict[proxy_id, error_value]: 
            error_value: standard deviation of proxy errors.
        """
        self._proxy_errors = {}
        for pid, proxy in self.proxies.items():
            if isinstance(proxy, SedPSMProxy):
                self._proxy_errors[pid] = proxy.R
            elif not isinstance(proxy, BoreholeTempProfile):
                self._proxy_errors[pid] = proxy.R
            else:
                self._proxy_errors[pid] = np.array(proxy.attrs['R'])
        return self._proxy_errors

    


class ObservationOperator(object):
    """Base class for observation operators.
    All calculations are done in torch.Tensor format.
    """

    def __init__(self, observation_set: ObservationSet, assimilation_time: torch.Tensor,K: int, logger: Optional[Any] = None,
                 device: str = 'cpu',SST_climatology_path: Optional[str] = None, tas_climatology_path: Optional[str] = None):
        self.observation_set = observation_set
        self.assimilation_time = assimilation_time.to(device)
        logger.info(f"SST climatology path: {SST_climatology_path}")
        self.tas_climatology = None
        # if SST_climatology_path is not None and 
        #     self.sst_climatology = xr.open_dataset(SST_climatology_path)['tas_mean']
        #     self.sst_climatology = self.sst_climatology.loc['1970':'2000'].mean(dim='time')  # climatology for 1950-1980
        #     self.bays_obs_climate_on_device = {}
        if tas_climatology_path is not None:
            da = xr.open_dataset(tas_climatology_path)['climatology']
            self.tas_climatology = da
        self.N_t = assimilation_time.shape[0] # of assimilation times
        self.device = device
        self.K = K  # state vector dimension (PC numbers)
        self.logger = logger
        # put the weights of proxies on device
        self.observation_set.transform_weights()
        self.weights_on_device = {}
        for pid, (weight, bias) in self.observation_set._transform_weights.items():
            weight_tensor = torch.tensor(weight, dtype=torch.float32, device=device)
            bias_tensor = torch.tensor(bias, dtype=torch.float32, device=device)
            self.weights_on_device[pid] = (weight_tensor, bias_tensor)
        # load observation times for all proxies
        self.obs_times_on_device = {}
        for pid, proxy in self.observation_set.proxies.items():
            if isinstance(proxy, BoreholeTempProfile):
                obs_time = torch.tensor(proxy.logging_year, dtype=torch.int32, device=device)
            else:
                obs_time = torch.tensor(proxy.time, dtype=torch.float32, device=device)
            self.obs_times_on_device[pid] = obs_time
        # load proxy values for all proxies on device
        self.proxy_values_on_device = {}
        for pid, proxy in self.observation_set.proxies.items():
            if isinstance(proxy, BoreholeTempProfile):
                values = torch.tensor(proxy.temperatures, dtype=torch.float32, device=device)
            else:
                values = torch.tensor(proxy.value, dtype=torch.float32, device=device)
            self.proxy_values_on_device[pid] = values
        # load proxy errors for all proxies on device
        self.proxy_errors_on_device = {}
        for pid, error in self.observation_set.proxy_errors().items():
            # print(f"Loading proxy error for {pid}: {error}")
            error_tensor = torch.tensor(error, dtype=torch.float32, device=device)
            self.proxy_errors_on_device[pid] = error_tensor

        # BAYS settings for marine UK37/TEX86
        self.u37_model = None
        self.tex86_model = None
        self.bays_time_bnds_on_device = {}
        self.bays_obs_errors_on_device = {}
        self._init_bays_models()
        self._init_bays_observation_metadata()
        self._init_temp12k_climatology_on_device(proxies=self.observation_set.proxies)
        self._init_sedpsm_models()
        self._init_sedpsm_observation_metadata()
        # load SST climatology if needed for BAYS proxies
        
    def _load_tas_climatology_on_device(self, proxy) -> Optional[torch.Tensor]:
        if self.tas_climatology is None:
            raise ValueError("TAS climatology is not loaded, cannot load TAS climatology on device.")
        lat = proxy.lat
        lon = proxy.lon
        seasonality = proxy.seasonality if hasattr(proxy, "seasonality") else [-12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] # default to all seasons if not specified
        months = [np.abs(s) - 1 for s in seasonality]
        tas_clim = self.tas_climatology.loc[months].sel(lat=lat, lon=lon, method="nearest").mean(dim='month_number').values.astype(np.float32)
        if np.isnan(tas_clim):
            raise ValueError(f"TAS climatology value is NaN for proxy at lat {lat}, lon {lon}. Check if the climatology dataset covers this location.")
        return torch.tensor(tas_clim, dtype=torch.float32, device=self.device)
    
    def _init_temp12k_climatology_on_device(self, proxies) -> Optional[torch.Tensor]:
        self.temp12k_climatology_on_device = {}
        for pid, proxy in proxies.items():
            if isinstance(proxy, ProxyRecord):
                if 'Temp12k' in proxy.tags:
                    self.temp12k_climatology_on_device[pid] = self._load_tas_climatology_on_device(proxy)

    def _init_sedpsm_models(self) -> None:
        self.sedpsm_run_pipeline = None
        self.sedpsm_TensorClimate = None
        has_sedpsm = any(isinstance(proxy, SedPSMProxy) for proxy in self.observation_set.proxies.values())
        if not has_sedpsm:
            return
        self.sedpsm_run_pipeline, self.sedpsm_TensorClimate = _ensure_sedpsm_imports(
            self.observation_set.sedpsm_root
        )

    def _init_sedpsm_observation_metadata(self) -> None:
        self.sedpsm_obs_climate_on_device = {}
        for pid, proxy in self.observation_set.proxies.items():
            if not isinstance(proxy, SedPSMProxy):
                continue
            if self.tas_climatology is not None:
                self.sedpsm_obs_climate_on_device[pid] = self._load_tas_climatology_on_device(proxy)
            else:
                self.sedpsm_obs_climate_on_device[pid] = torch.tensor(0.0, dtype=torch.float32, device=self.device)


    def _init_bays_models(self) -> None:
        has_bays = any(self.observation_set._is_bays_proxy(proxy) for proxy in self.observation_set.proxies.values())
        if not has_bays:
            return
        u37_cal = _load_calib(self.observation_set.u37_calibration_json, kind="u37")
        tex_cal = _load_calib(self.observation_set.tex86_calibration_json, kind="tex")
        self.u37_model = U37KBAYSplineTorch(u37_cal, device=self.device)
        self.tex86_model = TEX86BAYSPARTorch(tex_cal, device=self.device)

    def _init_bays_observation_metadata(self) -> None:
        meta_df = None
        meta_path = self.observation_set.proxy_error_meta_csv
        if meta_path is not None and Path(meta_path).exists():
            meta_df = pd.read_csv(meta_path)
            if "year_bp" in meta_df.columns and "time_ce" not in meta_df.columns:
                meta_df["time_ce"] = 1950.0 - pd.to_numeric(meta_df["year_bp"], errors="coerce")
            if "proxy_type" in meta_df.columns and "ptype" not in meta_df.columns:
                meta_df["ptype"] = meta_df["proxy_type"].astype(str).str.lower().map(
                    {"u37k": "marine.UK37", "tex86": "marine.TEX86"}
                )
        for pid, proxy in self.observation_set.proxies.items():
            if not self.observation_set._is_bays_proxy(proxy):
                continue
            tb = _safe_time_bounds(proxy)
            if tb is not None:
                self.bays_time_bnds_on_device[pid] = torch.tensor(tb, dtype=torch.float32, device=self.device)
            else:
                self.bays_time_bnds_on_device[pid] = None

            nobs = len(proxy.time)
            meas = np.zeros(nobs, dtype=np.float32)
            repr_e = np.zeros(nobs, dtype=np.float32)
            if meta_df is not None and {"pid", "time_ce"}.issubset(meta_df.columns):
                sub = meta_df[meta_df["pid"].astype(str) == str(pid)].copy()
                if len(sub) > 0:
                    sub_t = pd.to_numeric(sub["time_ce"], errors="coerce").to_numpy(dtype=float)
                    obs_t = np.asarray(proxy.time, dtype=float)
                    for i, t in enumerate(obs_t):
                        j = np.nanargmin(np.abs(sub_t - t)) if np.any(np.isfinite(sub_t)) else None
                        if j is not None:
                            if "measurement_error" in sub.columns:
                                m = pd.to_numeric(sub.iloc[j]["measurement_error"], errors="coerce")
                                meas[i] = 0.0 if not np.isfinite(m) else float(m)
                            if "representation_error" in sub.columns:
                                r = pd.to_numeric(sub.iloc[j]["representation_error"], errors="coerce")
                                repr_e[i] = 0.0 if not np.isfinite(r) else float(r)
            self.bays_obs_errors_on_device[pid] = (
                torch.tensor(meas, dtype=torch.float32, device=self.device),
                torch.tensor(repr_e, dtype=torch.float32, device=self.device),
            )
            # load SST climatology if needed for this proxy
            if self.sst_climatology is not None:
                self.bays_obs_climate_on_device[pid] = 20
                # torch.tensor(
                #     self.sst_climatology.interp(lat=proxy.lat, lon=proxy.lon).values.astype(np.float32),
                #     dtype=torch.float32,
                #     device=self.device
                # )
                

    def loss(self, x: torch.Tensor, logger, verbose: bool = False) -> torch.Tensor:
        """
        x: State vector, N_t * K, original shape (N_t, K)
        Returns: Observational loss
        """
        x_rehaped = x.reshape(self.N_t, self.K)
        seasonalities = self.observation_set.resolution
        loss_sum = torch.tensor(0.0, device=self.device)
        loss_Nproxy = torch.tensor(0.0, device=self.device)
        loss_LNproxy = torch.tensor(0.0, device=self.device)
        loss_borehole = torch.tensor(0.0, device=self.device)
        loss_sedpsm = torch.tensor(0.0, device=self.device)
        for pid, proxy in self.observation_set.proxies.items():
            if not self.observation_set.is_proxy_enabled(pid):
                continue
            seasonality = seasonalities[pid]
            target_years, annual_mean = compute_annual_mean_for_combo_2d(x_rehaped, self.assimilation_time, seasonality) # assimilation_time/4, K: PCs
            # map from PCs to observation space
            weights, bias = self.weights_on_device[pid]
            proxy_output = annual_mean @ weights + bias # assimilation_time/4, K @ (K,) -> assimilation_time/4, 1
            # mask_out 
            obs_time = self.obs_times_on_device[pid]
            if isinstance(proxy, SedPSMProxy):
                if self.sedpsm_run_pipeline is None or self.sedpsm_TensorClimate is None:
                    raise RuntimeError("SedPSM models were not initialized.")
                tas_clim = self.sedpsm_obs_climate_on_device.get(
                    pid, torch.tensor(0.0, dtype=torch.float32, device=self.device)
                )
                tas_local = (proxy_output + tas_clim).to(torch.float64)
                climate_torch = self.sedpsm_TensorClimate(
                    values=tas_local,
                    years=target_years.detach().cpu().numpy(),
                    name="tas",
                    units="degC",
                    lat=proxy.lat,
                    lon=proxy.lon,
                )
                params = _sedpsm_experiment_params(
                    proxy.experiment,
                    proxy.ptype,
                    proxy.dataset_name,
                    proxy.nens,
                    n_age_realizations=self.observation_set.sedpsm_n_age_realizations,
                )
                _, sedpsm_final = self.sedpsm_run_pipeline(
                    climate_torch,
                    sample_timepoints=obs_time.detach().cpu().numpy(),
                    **params,
                )
                y_hat = sedpsm_final.select_member("mean").values.to(self.device).to(torch.float32)
                model_time = torch.tensor(sedpsm_final.time, dtype=torch.float32, device=self.device)
                mask_model, mask_obs = self.match_time(model_time, obs_time)
                y_hat = y_hat[mask_model]
                proxy_values = self.proxy_values_on_device[pid][mask_obs]
                R = self.proxy_errors_on_device[pid][mask_obs]
                valid_mask = torch.isfinite(y_hat) & torch.isfinite(proxy_values) & torch.isfinite(R) & (R > 0)
                y_hat = y_hat[valid_mask]
                proxy_values = proxy_values[valid_mask]
                R = torch.clamp(R[valid_mask], min=1.0e-8)
                if logger is not None and verbose:
                    logger.info(f"SedPSM Proxy ID: {pid}, Number of observations used in loss: {y_hat.shape[0]}")
                loss_proxy = 1 / 2 * torch.sum((y_hat - proxy_values) ** 2 / R)
                loss_sum += loss_proxy
                loss_Nproxy += loss_proxy
                loss_sedpsm += loss_proxy
            elif isinstance(proxy, ProxyRecord):
                if self.observation_set._is_bays_proxy(proxy):
                    # print(f"Processing BAYS proxy ID: {pid} with type {proxy.ptype}")
                    sst_years, sst_annual = compute_annual_mean_for_combo_2d(
                        x_rehaped, self.assimilation_time, ANNUAL_MONTHS
                    )
                    print(self.bays_obs_climate_on_device.get(pid, torch.tensor(0.0, device=self.device)))
                    sst_local = sst_annual @ weights + bias + self.bays_obs_climate_on_device.get(pid, torch.tensor(0.0, device=self.device))
                    obs_sst = _average_to_time_bounds_robust(
                        x=sst_local,
                        years=sst_years.to(torch.float32),
                        time_bounds=self.bays_time_bnds_on_device.get(pid, None),
                        obs_times=obs_time.to(torch.float32),
                        logger=logger,
                    )
                    # mask nan values in obs_sst
                    valid_mask = ~torch.isnan(obs_sst)
                    obs_sst = obs_sst[valid_mask]
                    obs_time = obs_time[valid_mask]
                    
                    # print(f"BAYS proxy ID: {pid}, obs_time: {obs_time}")
                    # mask_da, mask_obs = self.match_time(target_years, obs_time) # 
                    if proxy.ptype == "marine.UK37":
                        y_hat, var_bays = self.u37_model(obs_sst)
                        scale = U37K_SCALE
                    elif proxy.ptype == "marine.TEX86":
                        y_hat, var_bays = self.tex86_model(obs_sst)
                        scale = TEX86_SCALE
                    else:
                        continue
                    var_det = var_bays.detach()
                    meas, repr_e = self.bays_obs_errors_on_device.get(
                        pid,
                        (
                            torch.zeros_like(obs_sst, device=self.device),
                            torch.zeros_like(obs_sst, device=self.device),
                        ),
                    )
                    meas = meas[valid_mask]
                    repr_e = repr_e[valid_mask]
                    base_r = self.proxy_errors_on_device[pid]
                    if base_r.dim() == 0:
                        base_r = base_r.expand_as(obs_sst)
                    R = scale * var_det + meas.pow(2) + repr_e.pow(2) + base_r
                    R = torch.clamp(R, min=1e-8)
                    print(f"BAYS Proxy ID: {pid}, obs_time: {obs_time}, obs_sst: {obs_sst}, y_hat: {y_hat}, R: {R}")
                    proxy_values = self.proxy_values_on_device[pid].to(torch.float32)
                    proxy_values = proxy_values[valid_mask]
                    if logger is not None and verbose:
                        logger.info(f"BAYS Proxy ID: {pid}, Number of observations used in loss: {y_hat.shape[0]}")
                    loss_proxy = 1/2 * torch.sum((y_hat - proxy_values)**2 / R)
                    loss_sum += loss_proxy
                    loss_Nproxy += loss_proxy
                # continue # for testing purpose
                elif 'low_res' not in proxy.tags and 'Temp12k' not in proxy.tags:
                    mask_da, mask_obs = self.match_time(target_years, obs_time) # assimilation_time/4, bool
                    proxy_output_masked = proxy_output[mask_da] # n_obs, 1
                    proxy_values = self.proxy_values_on_device[pid][mask_obs]
                    R = self.proxy_errors_on_device[pid] # error variance
                    if logger is not None and verbose:
                        logger.info(f"Proxy ID: {pid}, Number of observations used in loss: {proxy_output_masked.shape[0]}")
                    # compute loss
                    loss_proxy = 1/2 * torch.sum((proxy_output_masked - proxy_values)**2) / R
                    loss_sum += loss_proxy
                    loss_Nproxy += loss_proxy
                elif 'Temp12k' in proxy.tags:
                    # ============== TESTING ================
                    # proxy_output_masked = proxy_output_masked + self.temp12k_climatology_on_device[pid] # add climatology back to the model output since Temp12k proxies are already anomalies, and we want to compare in the original space
                    # use 0 ~ 2000 climatelology
                    # target_years, annual_mean
                    climatology_year_mask = (target_years >= 0 ) & (target_years <= 2000) 
                    proxy_output_clim = proxy_output[climatology_year_mask]
                    proxy_output_clim = torch.mean(proxy_output_clim)
                    proxy_output_clim = proxy_output_clim.detach()
                    proxy_output_masked, proxy_output_time = average_to_observation_times(
                        x=proxy_output,
                        time = target_years,
                        y_time = obs_time,
                        dt = proxy.dt
                    )
                    # mius the climatology to get anomalies, since Temp12k proxies are already anomalies, we want to compare in the anomaly space
                    proxy_output_masked = proxy_output_masked - proxy_output_clim
                    # ============== END TESTING ================
                    nan_mask = torch.isnan(proxy_output_masked)
                    if nan_mask.sum() != 0:
                        print(f"Temp12k Proxy ID: {pid}, NaN values in proxy_output_masked.")
                        print(proxy_output_masked, proxy_output_time)
                    if torch.isnan(self.temp12k_climatology_on_device[pid]).sum() != 0:
                        print(f"Temp12k Proxy ID: {pid}, NaN values in temp12k_climatology_on_device.")
                        print(self.temp12k_climatology_on_device[pid])

                    # print(proxy_output_masked, proxy_output_time)
                    # print(obs_time, proxy.dt)
                    mask_da, mask_obs = self.match_time(proxy_output_time, obs_time)
                    # check Nan values in proxy_output_masked
                    nan_mask = torch.isnan(proxy_output_masked)
                    if nan_mask.sum() == 0:
                        pass
                    else:
                        print(f"Temp12k Proxy ID: {pid}, Number of NaN values in proxy_output_masked: {nan_mask.sum().item()} out of {len(proxy_output_masked)}")
                    
                    proxy_output_masked = proxy_output_masked[mask_da]
                    proxy_output_time = proxy_output_time[mask_da]
                    proxy_values = self.proxy_values_on_device[pid][mask_obs]
                    proxy_values_nan_mask = torch.isnan(proxy_values)
                    if proxy_values_nan_mask.sum() == 0:
                        pass
                    else:
                        print(f"Temp12k Proxy ID: {pid}, Number of NaN values in proxy_values: {proxy_values_nan_mask.sum().item()} out of {len(proxy_values)}")
                    R = self.proxy_errors_on_device[pid] # error variance
                    if logger is not None and verbose:
                        logger.info(f"Low-res Proxy ID: {pid}, Number of observations used in loss: {proxy_output_masked.shape[0]}")
                    # compute loss
                    loss_proxy = 1/2 * torch.sum((proxy_output_masked - proxy_values)**2) / R
                    loss_sum += loss_proxy
                    loss_LNproxy += loss_proxy
                elif 'low_res' in proxy.tags:
                    proxy_output_masked, proxy_output_time = average_to_observation_times(
                        x=proxy_output,
                        time = target_years,
                        y_time = obs_time,
                        dt = proxy.dt
                    )
                    # print(proxy_output_masked, proxy_output_time)
                    # print(obs_time, proxy.dt)
                    mask_da, mask_obs = self.match_time(proxy_output_time, obs_time)
                    proxy_output_masked = proxy_output_masked[mask_da]
                    proxy_output_time = proxy_output_time[mask_da]
                    proxy_values = self.proxy_values_on_device[pid][mask_obs]
                    R = self.proxy_errors_on_device[pid] # error variance
                    if logger is not None and verbose:
                        logger.info(f"Low-res Proxy ID: {pid}, Number of observations used in loss: {proxy_output_masked.shape[0]}")
                    # compute loss
                    loss_proxy = 1/2 * torch.sum((proxy_output_masked - proxy_values)**2) / R
                    loss_sum += loss_proxy
                    loss_LNproxy += loss_proxy

            elif isinstance(proxy, BoreholeTempProfile):
                # borehole
                logging_year = obs_time.item()
                forwarded_profile = _conduction_fm_pytorch(
                    surf_temp=proxy_output.squeeze(), 
                    year=target_years,
                    z=torch.tensor(proxy.depths, dtype=torch.float32, device=self.device),
                    kappa=1e-6,
                    logging_year=logging_year,
                    ref=baseline_period,
                    # ref = None, # since the proxy values are already anomalies, no need to compute anomalies again
                    device=self.device
                )
                proxy_values = self.proxy_values_on_device[pid]

                R = self.proxy_errors_on_device[pid] # error variance
                # if logger is not None and verbose:
                    # logger.info(f"Borehole ID: {pid}, Number of depth points used in loss: {forwarded_profile.shape[0]}")
                # compute loss
                # mask nan values
                valid_mask = ~torch.isnan(proxy_values).to(self.device)
                # check device
                # logger.info(f"Device of forwarded_profile: {forwarded_profile.device}, Device of proxy_values: {proxy_values.device}, Device of valid_mask: {valid_mask.device}")
                forwarded_profile = forwarded_profile[valid_mask]
                proxy_values = proxy_values[valid_mask]
                R = R[valid_mask]
                loss_proxy = 1/2 * torch.sum((forwarded_profile - proxy_values)**2 / R)
                # print(f"Borehole ID: {str(pid)}, Loss contribution: {float(loss_proxy.item())}")
                loss_sum += loss_proxy
                loss_borehole += loss_proxy
        if logger is not None:
            logger.info(f"Total observational loss: {float(loss_sum.item())}")
            logger.info(f"  - From proxies: {float(loss_Nproxy.item())}")
            logger.info(f"  - From SedPSM: {float(loss_sedpsm.item())}")
            logger.info(f"  - From boreholes: {float(loss_borehole.item())}")
            logger.info(f"  - From low-res proxies: {float(loss_LNproxy.item())}")
        return loss_sum

    def match_time(self, da_time, obs_time: torch.Tensor) -> torch.Tensor:
        """
        Match observation times to assimilation times.

        This function finds which of the `assimilation_time` steps have a corresponding
        observation in `obs_time`.

        Args:
            obs_time: Observation times, shape (N_obs,), int, e.g., torch.tensor([801, 803])

        Returns:
            mask1: Boolean tensor of shape (N_t,), where each element indicates whether the corresponding
                   assimilation time has an observation.
            mask2: Boolean tensor of shape (N_obs,), where each element indicates whether the corresponding
                   observation time is present in the assimilation times.
        """
        # Ensure obs_time is on the same device as assimilation_time
        obs_time = obs_time.to(self.device)

        # Use torch.isin to find which elements of assimilation_time are present in obs_time.
        # This is highly optimized and returns a boolean tensor of the same shape
        # as the first argument (self.assimilation_time).
        mask1 = torch.isin(da_time, obs_time)
        mask2 = torch.isin(obs_time, da_time)
        
        return mask1, mask2

def average_to_observation_times(
    x: torch.Tensor,
    time: torch.Tensor,
    y_time: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Averages climate states to match observation time points with their resolution.
    
    This function takes climate states at regular time intervals and averages them
    over windows centered on observation times to match the temporal resolution
    of the observations. Uses vectorized operations for efficiency.
    
    Parameters
    ----------
    x : torch.Tensor
        Climate states with shape (time,) for 1D or (time, dim) for 2D.
    time : torch.Tensor
        Time axis for x, e.g., [1950, 1951, 1952, ...], shape (time,).
    y_time : torch.Tensor
        Observation time points, e.g., [1950, 1955, 1961, 1964, ...], shape (n_obs,).
    dt : float
        Temporal resolution/window size for averaging around each observation time.
        
    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        averaged_values: Averaged climate states at observation times, 
                        shape (n_obs,) or (n_obs, dim).
        valid_obs_times: Observation times that had sufficient data for averaging,
                        shape (n_valid_obs,).
    """
    # Input validation
    if not all(isinstance(arg, torch.Tensor) for arg in [x, time, y_time]):
        raise TypeError("All inputs must be torch.Tensor.")
    
    if x.dim() not in [1, 2]:
        raise ValueError("Input tensor 'x' must be 1D or 2D.")
        
    if time.dim() != 1:
        raise ValueError("Time tensor must be 1D.")
        
    if y_time.dim() != 1:
        raise ValueError("Observation time tensor must be 1D.")
        
    if x.shape[0] != time.shape[0]:
        raise ValueError("First dimension of x must match length of time.")
    
    device = x.device
    dtype = x.dtype
    
    # Handle 1D input by temporarily making it 2D
    is_1d_input = (x.dim() == 1)
    if is_1d_input:
        x = x.unsqueeze(1)  # Shape becomes (time, 1)
    
    n_obs = y_time.shape[0]
    n_time = time.shape[0]
    n_dim = x.shape[1]
    
    # Define averaging window half-width
    half_window = dt / 2.0
    
    # Create broadcasting arrays for vectorized comparison
    # time_expanded: (1, n_time), y_time_expanded: (n_obs, 1)
    time_expanded = time.unsqueeze(0)  # Shape: (1, n_time)
    y_time_expanded = y_time.unsqueeze(1)  # Shape: (n_obs, 1)
    
    # Compute window bounds for all observation times at once
    window_start = y_time_expanded - half_window  # Shape: (n_obs, 1)
    window_end = y_time_expanded + half_window    # Shape: (n_obs, 1)
    
    # Create mask matrix: (n_obs, n_time)
    # Each row i indicates which time points fall within window i
    in_window_matrix = (time_expanded >= window_start) & (time_expanded <= window_end)
    
    # Count valid time points for each observation window
    valid_counts = torch.sum(in_window_matrix, dim=1)  # Shape: (n_obs,)
    valid_obs_mask = valid_counts > 0
    
    # Initialize output tensor
    averaged_values = torch.zeros(n_obs, n_dim, device=device, dtype=dtype)
    
    if torch.any(valid_obs_mask):
        # Convert boolean mask to float for weighted averaging
        weights_matrix = in_window_matrix.float()  # Shape: (n_obs, n_time)
        
        # Normalize weights by the number of valid points in each window
        # Add small epsilon to avoid division by zero
        weights_matrix = weights_matrix / (valid_counts.unsqueeze(1) + 1e-10)
        
        # Set weights to zero where there are no valid points
        weights_matrix[~valid_obs_mask] = 0.0
        
        # Perform batched matrix multiplication for averaging
        # weights_matrix @ x: (n_obs, n_time) @ (n_time, n_dim) -> (n_obs, n_dim)
        averaged_values = weights_matrix @ x
    
    # Filter to only valid observations
    averaged_values = averaged_values[valid_obs_mask]
    valid_obs_times = y_time[valid_obs_mask]
    
    # Convert back to 1D if input was 1D
    if is_1d_input:
        averaged_values = averaged_values.squeeze(1)
    
    return averaged_values, valid_obs_times

def average_to_observation_times_numpy(
    x: np.ndarray,
    time: np.ndarray,
    y_time: np.ndarray,
    dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    NumPy version: Averages climate states to match observation time points with their resolution.
    
    This function takes climate states at regular time intervals and averages them
    over windows centered on observation times to match the temporal resolution
    of the observations. Uses vectorized NumPy operations for efficiency.
    
    Parameters
    ----------
    x : np.ndarray
        Climate states with shape (time,) for 1D or (time, dim) for 2D.
    time : np.ndarray
        Time axis for x, e.g., [1950, 1951, 1952, ...], shape (time,).
    y_time : np.ndarray
        Observation time points, e.g., [1950, 1955, 1961, 1964, ...], shape (n_obs,).
    dt : float
        Temporal resolution/window size for averaging around each observation time.
        
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        averaged_values: Averaged climate states at observation times, 
                        shape (n_obs,) or (n_obs, dim).
        valid_obs_times: Observation times that had sufficient data for averaging,
                        shape (n_valid_obs,).
    """
    # Input validation
    if not all(isinstance(arg, np.ndarray) for arg in [x, time, y_time]):
        raise TypeError("All inputs must be np.ndarray.")
    
    if x.ndim not in [1, 2]:
        raise ValueError("Input array 'x' must be 1D or 2D.")
        
    if time.ndim != 1:
        raise ValueError("Time array must be 1D.")
        
    if y_time.ndim != 1:
        raise ValueError("Observation time array must be 1D.")
        
    if x.shape[0] != time.shape[0]:
        raise ValueError("First dimension of x must match length of time.")
    
    # Handle 1D input by temporarily making it 2D
    is_1d_input = (x.ndim == 1)
    if is_1d_input:
        x = x[:, np.newaxis]  # Shape becomes (time, 1)
    
    n_obs = y_time.shape[0]
    n_time = time.shape[0]
    n_dim = x.shape[1]
    
    # Define averaging window half-width
    half_window = dt / 2.0
    
    # Create broadcasting arrays for vectorized comparison
    # time_expanded: (1, n_time), y_time_expanded: (n_obs, 1)
    time_expanded = time[np.newaxis, :]  # Shape: (1, n_time)
    y_time_expanded = y_time[:, np.newaxis]  # Shape: (n_obs, 1)
    
    # Compute window bounds for all observation times at once
    window_start = y_time_expanded - half_window  # Shape: (n_obs, 1)
    window_end = y_time_expanded + half_window    # Shape: (n_obs, 1)
    
    # Create mask matrix: (n_obs, n_time)
    # Each row i indicates which time points fall within window i
    in_window_matrix = (time_expanded >= window_start) & (time_expanded <= window_end)
    
    # Count valid time points for each observation window
    valid_counts = np.sum(in_window_matrix, axis=1)  # Shape: (n_obs,)
    valid_obs_mask = valid_counts > 0
    
    # Initialize output array
    averaged_values = np.zeros((n_obs, n_dim), dtype=x.dtype)
    
    if np.any(valid_obs_mask):
        # Convert boolean mask to float for weighted averaging
        weights_matrix = in_window_matrix.astype(float)  # Shape: (n_obs, n_time)
        
        # Normalize weights by the number of valid points in each window
        # Add small epsilon to avoid division by zero
        weights_matrix = weights_matrix / (valid_counts[:, np.newaxis] + 1e-10)
        
        # Set weights to zero where there are no valid points
        weights_matrix[~valid_obs_mask] = 0.0
        
        # Perform batched matrix multiplication for averaging
        # weights_matrix @ x: (n_obs, n_time) @ (n_time, n_dim) -> (n_obs, n_dim)
        averaged_values = weights_matrix @ x
    
    # Filter to only valid observations
    averaged_values = averaged_values[valid_obs_mask]
    valid_obs_times = y_time[valid_obs_mask]
    
    # Convert back to 1D if input was 1D
    if is_1d_input:
        averaged_values = averaged_values.squeeze(1)
    
    return averaged_values, valid_obs_times
