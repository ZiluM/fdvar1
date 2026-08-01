import yaml
import os, sys
import shutil
import slim
import pickle
import numpy as np
import cfr
import pandas as pd
import xarray as xr
import functools
from obs_operator import ObservationSet, ObservationOperator
import torch
from da import Paleo4DVar
from utils import save_da_result, plot_loss_history

sys.path.append("/glade/derecho/scratch/zilumeng/SI_recon/LIM/")

import lim_utils

yml_path = sys.argv[1]
with open(yml_path, "r") as stream:
    config = yaml.safe_load(stream)

main_path = config["main_path"] + "/" + config["name"] + "/"
config["main_path1"] = main_path

# ================== Create folder and save config ==================
if not os.path.exists(main_path):
    os.makedirs(main_path)
else:
    print("The folder already exists, please change the name in the yml file.")
    # break the running
    sys.exit(1)

# Create sub-folders
if not os.path.exists(main_path + "pic/"):
    os.makedirs(main_path + "pic/")
if not os.path.exists(main_path + "data/"):
    os.makedirs(main_path + "data/")
os.system("cp {} {}".format(yml_path, main_path + "config.yml"))
manifest_path = config.get("assimilation_manifest_path")
if manifest_path and os.path.exists(manifest_path):
    shutil.copy2(manifest_path, main_path + "assimilation_manifest.json")
logger = slim.get_logger(save_path=main_path + "log.txt", mode="w")
logger.info(" Start DA experiment: {}".format(config["name"]))
# ================== set device ==================
if torch.cuda.is_available():
    device = "cuda:0"
    torch.cuda.set_device(0)
    logger.info("Using GPU: {}".format(torch.cuda.get_device_name(0)))
else:
    device = "cpu"
    logger.info("Using CPU")


# ================= initialize variables ===================

dt_month = 1 / 12
start_time = config["start_time"]
use_borehole = bool(config.get("use_borehole", True))
parts = start_time.split("-")
if start_time.startswith("-"):
    # Handles cases like "-2000-01" -> ['', '2000', '01']
    start_year = -int(parts[1])
    start_month = int(parts[2])
else:
    # Handles cases like "1990-01" -> ['1990', '01']
    start_year = int(parts[0])
    start_month = int(parts[1])
start_time = start_year + dt_month * (start_month - 1 + 0.5)
end_time = config["end_time"]
end_year, end_month = int(end_time.split("-")[0]), int(end_time.split("-")[1])
end_time = end_year + dt_month * (end_month - 1 + 0.5)
# assimilation_time = torch.arange(700 + 0.5 * 1 / 12, 2001, 3 / 12)
assimilation_time = torch.arange(start_time, end_time + 1e-6, 3 / 12)
assimilation_time = assimilation_time.to(device)

logger.info(
    "DA start time: {}, end time: {}, total steps: {}".format(
        assimilation_time[0].item(),
        assimilation_time[-1].item(),
        len(assimilation_time),
    )
)

# ============= Load data =================

obs_set = ObservationSet(
    logger=logger,
    lim_config_path=config["lim_config"],
    cfr_path=config.get("obs_path"),
    btp_path=config.get("borehole_temp_profile_path"),
    use_borehole=use_borehole,
    use_proxy=config.get("use_proxy", True),
    use_Osman_proxy=config.get("use_Osman_proxy", True),
    u37_calibration_json=config.get("u37_calibration_json"),
    tex86_calibration_json=config.get("tex86_calibration_json"),
    proxy_error_meta_csv=config.get("proxy_error_meta_csv"),
    Osman_CFR_path=config.get("Osman_proxy_path"),
    Temp12k_CFR_path=config.get("Temp12k_proxy_path", None),
    use_Temp12k_proxy=config.get("use_Temp12k_proxy", False),
    assimilation_manifest_path=config.get("assimilation_manifest_path"),
    SedPSM_path=config.get("SedPSM_proxy_path"),
    use_SedPSM_proxy=config.get("use_SedPSM_proxy", False),
    SedPSM_experiment=config.get("SedPSM_experiment", 0),
    SedPSM_root=config.get("SedPSM_root"),
    SedPSM_n_age_realizations=config.get("SedPSM_n_age_realizations", 1),
)
obs_operator = ObservationOperator(
    observation_set=obs_set,
    assimilation_time=assimilation_time,
    logger=logger,
    K=obs_set.K,
    device=device,
    SST_climatology_path=config.get("SST_climatology_path"),
    tas_climatology_path = config.get("tas_climatology_path", None),
)

# ============= Load DA config =================

optimization_method = config.get("optimization_method", "LBFGS")
max_iter = config.get("max_iter", 100)
jb_weight = config.get("jb_weight", 1.0)



da = Paleo4DVar(
    G=obs_set.dynamcs_matrixs["G"],
    Q_d_original=obs_set.dynamcs_matrixs["Q_d"],
    C0=obs_set.dynamcs_matrixs["C0"],
    loss_H=obs_operator.loss,
    jb_weight=jb_weight,
    device=device,
    logger=logger,
    dtype=torch.float32,
)

result = da.assimilate(
    N_t=len(assimilation_time),
    x0_background=None,
    optimizer=optimization_method,
    max_iter=max_iter,
)


# ==================== save the results ====================
x_analysis = result["x_analysis"]
x_analysis = x_analysis.reshape(len(assimilation_time), obs_set.K)
x_analysis = np.expand_dims(x_analysis, axis=1)  # expand on 2-axis-> time, 1, pc_num
save_da_result(
    x_analysis, assimilation_time.detach().cpu().numpy(), main_path, logger=logger
)

# ==================== analyze the cost history ====================

cost_history = result["cost_history"]
cost_o_history = result.get("cost_o_history", None)
cost_b_history = result.get("cost_b_history", None)
plot_loss_history(cost_history, cost_b_history, cost_o_history, main_path=main_path)
