#!/bin/bash -l
#PBS -A UWAS0162
#PBS -l select=1:ncpus=1:mpiprocs=1:mem=80GB
#PBS -l walltime=04:00:00
#PBS -q casper
#PBS -j oe
#PBS -m abe

set -euo pipefail

config_path="${1:-${CONFIG_PATH:-}}"
if [[ -z "${config_path}" ]]; then
    echo "Usage: qsub -v CONFIG_PATH=<config_path> sub_fdvar_post_config.sh"
    exit 1
fi

module load conda
conda activate fdvar1

cd /glade/u/home/zilumeng/SI_recon/DA

python3 recon_sep_mean.py "${config_path}"
python3 verify_series_mean.py "${config_path}"
python3 verify_pattern.py "${config_path}"
