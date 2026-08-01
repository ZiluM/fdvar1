from obs_operator import ObservationSet, ObservationOperator
import logging
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

obs_set = ObservationSet(logger=logger, lim_config_path='/glade/u/home/zilumeng/SI_recon/ERES/lim/LIM_lite_new/config.yml', cfr_path='/glade/u/home/zilumeng/SI_recon/NewOBS/data/endAllJob_CCSM4_node_stsBased', btp_path="/glade/u/home/zilumeng/SI_recon/FDVar/ce_val/data/boreholes/CV21_profile_perturbations.nc")

weights = obs_set.transform_weights()
# print("Transform weights:", weights)

obss = ObservationOperator(observation_set=obs_set, assimilation_time=torch.arange(800 + 0.5 * 1/12, 2000, 3/12), logger=logger, K=obs_set.K)
loss = obss.loss(torch.randn(len(obss.assimilation_time) * obss.K, dtype=torch.float32, device='cpu'),logger=logger)
print("Computed loss:", loss.item())

# for pid, (weight, bias) in weights.items():
    # print(f"Proxy ID: {pid}, Weights: {weight}, Bias: {bias}")