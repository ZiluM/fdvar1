"""Run the legacy CCSM4 forecast verification without retraining the LIM."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

LEGACY_LIM_UTILS = Path("/glade/derecho/scratch/zilumeng/SI_recon/LIM")
if str(LEGACY_LIM_UTILS) not in sys.path:
    sys.path.insert(0, str(LEGACY_LIM_UTILS))

import lim_utils  # noqa: E402
import slim  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(config["main_path"]) / config["name"]
    model_path = output_dir / "model.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    logger = slim.get_logger(save_path=str(output_dir / "log.txt"), mode="w")
    with model_path.open("rb") as stream:
        model = pickle.load(stream)
    logger.info("Loaded corrected model from %s", model_path)

    pcs, eofs = lim_utils.load_pcs(config["build_dir"], config["vars_info"])
    logger.info("Legacy EOF PC array shape: %s", pcs.shape)
    verification = lim_utils.load_verify(
        config["verify_dir"],
        config["vars_info"],
        eofs,
        config["verify_number"],
        logger,
    )
    encoded = lim_utils.encoder(verification, eofs, config["vars_info"], logger)
    leads = np.arange(1, int(config["lead_time"]) + 1)
    forecast_pcs = model.forecast(encoded, fcast_leads=leads, use_h5=False)
    logger.info("Forecasted PC shape: %s", forecast_pcs.shape)
    decoded = lim_utils.decoder(forecast_pcs, eofs, config["vars_info"], logger)
    correlations = lim_utils.test_correlation(
        verification, decoded, config["vars_info"], logger
    )
    with (output_dir / "corrs.pkl").open("wb") as stream:
        pickle.dump(correlations, stream)
    logger.info("Saved correlations to %s", output_dir / "corrs.pkl")
    lim_utils.plot_corrs(correlations, f"{output_dir}/", config["vars_info"], logger)


if __name__ == "__main__":
    main()
