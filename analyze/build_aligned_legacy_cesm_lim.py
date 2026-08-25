"""Build a legacy slim.LIM after aligning CESM-LME members across variables."""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml
import slim

SSNLIM_ROOT = Path("/glade/work/zilumeng/SSNLIM")
if str(SSNLIM_ROOT) not in sys.path:
    sys.path.insert(0, str(SSNLIM_ROOT))

import EOF  # noqa: E402,F401  Required when unpickling legacy EOF objects.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    return parser.parse_args()


def aligned_pcs(config: dict) -> tuple[np.ndarray, dict[str, list[int]]]:
    alignment = config["training_alignment"]
    member_length = int(alignment["samples_per_member"])
    member_ids = [int(value) for value in alignment["target_member_order"]]
    orders = {
        name: [int(value) for value in values]
        for name, values in alignment["legacy_source_member_order"].items()
    }
    sample_count = member_length * len(member_ids)
    state_count = sum(int(info["num"]) for info in config["vars_info"].values())
    result = np.empty((sample_count, state_count), dtype=np.float64)

    offset = 0
    build_dir = Path(config["build_dir"])
    for name, info in config["vars_info"].items():
        eof_path = build_dir / info["file_name"]
        with eof_path.open("rb") as stream:
            eof = pickle.load(stream)
        count = int(info["num"])
        pcs = np.asarray(eof.pc[:count].real)
        if pcs.shape != (count, sample_count):
            raise ValueError(f"unexpected PC shape for {name}: {pcs.shape}")
        if sorted(orders[name]) != member_ids:
            raise ValueError(f"legacy member order for {name} is not a permutation")
        for source_index, member in enumerate(orders[name]):
            source = slice(source_index * member_length, (source_index + 1) * member_length)
            target_index = member_ids.index(member)
            target = slice(target_index * member_length, (target_index + 1) * member_length)
            result[target, offset : offset + count] = pcs[:, source].T
        offset += count
        del eof, pcs
        gc.collect()
    return result, orders


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_dir = Path(config["main_path"]) / config["name"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.config.resolve() != (output_dir / "config.yml").resolve():
        raise ValueError("config must be stored in the configured output directory")

    pcs, source_orders = aligned_pcs(config)
    member_length = int(config["training_alignment"]["samples_per_member"])
    valid = (np.arange(pcs.shape[0] - 1) + 1) % member_length != 0
    x0 = pcs[:-1][valid]
    x1 = pcs[1:][valid]
    model = slim.LIM(x0, tau1_data=x1, fit_noise=True)
    model.save_precalib(output_dir / "model.pkl")

    eigenvalues = np.linalg.eigvals(model.G_1)
    metadata = {
        "schema_version": 1,
        "training_samples": int(pcs.shape[0]),
        "state_dimension": int(pcs.shape[1]),
        "lagged_pairs": int(x0.shape[0]),
        "excluded_member_boundaries": int((~valid).sum()),
        "target_member_order": config["training_alignment"]["target_member_order"],
        "legacy_source_member_order": source_orders,
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "negative_real_eigenvalues": int(
            np.sum((np.abs(eigenvalues.imag) < 1e-10) & (eigenvalues.real < 0))
        ),
        "continuous_operator_max_imaginary": float(np.max(np.abs(model.L.imag))),
        "qd_min_eigenvalue": float(np.linalg.eigvalsh(model.Q_d).min()),
    }
    (output_dir / "build_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
