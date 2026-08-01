#!/bin/bash -l
#PBS -A UWAS0140
#PBS -l select=1:ncpus=1:mpiprocs=1:ngpus=1:mem=80GB:gpu_type=a100
#PBS -l walltime=12:00:00
#PBS -q casper
#PBS -j oe
#PBS -m abe

set -euo pipefail

config_path="${1:-${CONFIG_PATH:-}}"
if [[ -z "${config_path}" ]]; then
    echo "Usage: qsub -v CONFIG_PATH=<config_path> sub_fdvar_config.sh"
    exit 1
fi

module load conda
conda activate fdvar1

python3 /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1/run.py "${config_path}"

cd /glade/u/home/zilumeng/SI_recon/DA

python3 recon_sep_mean.py "${config_path}"
python3 verify_series_mean.py "${config_path}"
python3 verify_pattern.py "${config_path}"
# python3 /glade/u/home/zilumeng/SI_recon/DA/cal_SIASIV.py "${config_path}"
