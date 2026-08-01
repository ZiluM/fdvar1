# Pseudo Proxy Experiments

This directory contains utilities for generating pseudo proxies for FDVar.

## Current Design

The generator uses **CESM-LME ensemble member 001** as the truth over:

```text
850-01 to 2000-12
```

It creates one combined pseudo-proxy experiment with:

- PAGES2k-like proxies
- Temp12k-like proxies
- borehole-like proxies

The main target for the experiment is evaluating reconstruction skill for **sea ice volume (SIV)**, while the assimilated pseudo proxies remain temperature-like, matching the existing LMR4D observation operators.

## Noise Model

The generated pseudo observations use:

```text
pseudo_value = truth_forward_model + epsilon
epsilon ~ N(0, R)
```

where `R` is taken from the original proxy object:

- PAGES2k-like: original CFR proxy `R`
- Temp12k-like: original Temp12k proxy `R`
- borehole-like: original depth-dependent borehole `error`

The script also writes clean truth and noise realizations to `pseudo_proxy_manifest.csv`.

## Run

Use the `fdvar` environment:

```bash
cd /glade/derecho/scratch/zilumeng/SI_recon/FDVar/fdvar1
source ~/.bashrc
conda activate fdvar1
export MPLCONFIGDIR=/glade/derecho/scratch/zilumeng/tmp/matplotlib

python pseudo_proxy/generate_pseudo_proxies.py
```

For a small format test:

```bash
python pseudo_proxy/generate_pseudo_proxies.py \
  --max-pages 5 \
  --max-temp12k 5 \
  --max-boreholes 3 \
  --out-dir /glade/derecho/scratch/zilumeng/tmp/pseudo_test
```

## Outputs

By default, outputs are written to:

```text
pseudo_proxy/cesm_lme_001_0850_2000/
```

Important files:

- `pages2k_like_cfr/`: CFR ReconJob directory for `obs_path`
- `temp12k_like_proxydb.pkl`: Temp12k-like CFR ProxyDatabase pickle
- `borehole_like_profiles.pkl`: borehole-like profile pickle
- `pseudo_proxy_manifest.csv`: clean truth, noise, pseudo value, and metadata
- `config_snippet.yml`: YAML settings to paste into an FDVar config
- `summary.json`: count summary

## FDVar Config Snippet

The generated `config_snippet.yml` sets:

```yaml
obs_path: <out-dir>/pages2k_like_cfr
Temp12k_proxy_path: <out-dir>/temp12k_like_proxydb.pkl
borehole_temp_profile_path: <out-dir>/borehole_like_profiles.pkl
use_proxy: True
use_Temp12k_proxy: True
use_borehole: True
use_Osman_proxy: False
start_time: 850-01
end_time: 2000-12
pseudo: True
```

Use this with an existing CESM FDVar config and then verify SIV against CESM-LME ensemble 001 truth.
