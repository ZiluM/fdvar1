#!/bin/bash -l
set -euo pipefail

cd /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1

config_path="/glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/Final/config/CESM_pseudoPAGES2k_ens001.yml"
job_name="FDV_CESM_pP2k001"

if [[ ! -f "${config_path}" ]]; then
  echo "Missing config: ${config_path}" >&2
  exit 1
fi

echo "Submitting ${job_name}: ${config_path}"
qsub -A UWAS0162 -N "${job_name}" -v CONFIG_PATH="${config_path}" Final/sub_fdvar_config.sh
