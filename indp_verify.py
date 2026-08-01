#!/usr/bin/env python3
"""Generate independent-verification subexperiments.

Each child experiment re-runs assimilation using a random 80% proxy subset and
holds out the remaining 20% for independent verification.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import zlib
from pathlib import Path
from typing import Any

import yaml

from obs_operator import ObservationSet, normalize_proxy_id


ROOT = Path(__file__).absolute().parent
DEFAULT_GROUP_FILE = ROOT / "Final" / "res" / "proxy_groups_5models.txt"
DEFAULT_CONFIG_DIR = ROOT / "Final" / "config"
DEFAULT_TEMPLATE = ROOT / "Final" / "sub1.sh"
RUN_PY = ROOT / "run.py"
POST_VERIFY_PY = ROOT / "post_verify.py"
POST_VERIFY_PLOT_PY = ROOT / "post_verify_plot.py"
CHILD_START_TIME = "-500-01"
CHILD_END_TIME = "2020-12"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate independent-verification child experiments and PBS scripts."
    )
    parser.add_argument(
        "--group-file",
        type=Path,
        default=DEFAULT_GROUP_FILE,
        help="Experiment group mapping file. Default: Final/res/proxy_groups_5models.txt",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="Directory containing parent experiment YAML files.",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help="PBS template script used as the job header/environment template.",
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=20,
        help="Number of child experiments per parent experiment.",
    )
    parser.add_argument(
        "--holdout-frac",
        type=float,
        default=0.2,
        help="Fraction of proxies to hold out in each child experiment.",
    )
    parser.add_argument(
        "--seed-base",
        type=int,
        default=20260310,
        help="Base seed used to derive deterministic replicate seeds.",
    )
    parser.add_argument(
        "--experiments",
        nargs="*",
        default=None,
        help="Optional explicit parent experiment names to generate. Default: all experiments in the group file.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional model names to include, e.g. CCSM4 CESM MPI MRI MPI2.",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="Optional group names to include, e.g. G1_noBO_noT12k G4_BO_plus_T12k.",
    )
    parser.add_argument(
        "--overwrite-setup",
        action="store_true",
        help="Overwrite generated setup files under each parent experiment. Existing child experiment outputs are never removed.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_group_file(path: Path) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    current_model: str | None = None
    current_group: str | None = None

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("Proxy grouping") or line.startswith("Groups:"):
                continue
            if line.startswith("[") and line.endswith("]"):
                current_model = line[1:-1].strip()
                current_group = None
                continue
            if line.startswith("G") and "(" in line and line.endswith("):"):
                current_group = line.split()[0]
                continue
            if line.startswith("- "):
                if current_model is None or current_group is None:
                    raise ValueError(f"Malformed group file near line: {raw.rstrip()}")
                entries.append(
                    {
                        "model": current_model,
                        "group": current_group,
                        "experiment": line[2:].strip(),
                    }
                )
    return entries


def filter_entries(
    entries: list[dict[str, str]],
    experiments: list[str] | None,
    models: list[str] | None,
    groups: list[str] | None,
) -> list[dict[str, str]]:
    out = []
    exp_set = set(experiments or [])
    model_set = set(models or [])
    group_set = set(groups or [])
    for row in entries:
        if exp_set and row["experiment"] not in exp_set:
            continue
        if model_set and row["model"] not in model_set:
            continue
        if group_set and row["group"] not in group_set:
            continue
        out.append(row)
    return out


def resolve_config_path(config_dir: Path, experiment: str) -> Path:
    cand = config_dir / f"{experiment}.yml"
    if cand.exists():
        return cand
    model = experiment.split("_", 1)[0]
    fallback_names = []
    if experiment.endswith("temp12k_12k_0-2000_all"):
        fallback_names.extend(
            [
                f"{model}_12k_all.yml",
                f"{model}_temp12k_12k_all.yml",
                f"{model}_temp12k_all.yml",
            ]
        )
    elif experiment.endswith("temp12k_12k_all"):
        fallback_names.extend(
            [
                f"{model}_12k_all.yml",
                f"{model}_temp12k_all.yml",
            ]
        )
    for name in fallback_names:
        alt = config_dir / name
        if alt.exists():
            return alt
    raise FileNotFoundError(f"Cannot find config for experiment {experiment}: expected {cand}")


def build_observation_set(cfg: dict[str, Any]) -> ObservationSet:
    return ObservationSet(
        logger=None,
        lim_config_path=cfg["lim_config"],
        cfr_path=cfg.get("obs_path"),
        btp_path=cfg.get("borehole_temp_profile_path"),
        use_borehole=bool(cfg.get("use_borehole", True)),
        use_proxy=bool(cfg.get("use_proxy", True)),
        use_Osman_proxy=bool(cfg.get("use_Osman_proxy", False)),
        Osman_CFR_path=cfg.get("Osman_proxy_path"),
        Temp12k_CFR_path=cfg.get("Temp12k_proxy_path"),
        use_Temp12k_proxy=bool(cfg.get("use_Temp12k_proxy", False)),
        u37_calibration_json=cfg.get("u37_calibration_json"),
        tex86_calibration_json=cfg.get("tex86_calibration_json"),
        proxy_error_meta_csv=cfg.get("proxy_error_meta_csv"),
    )


def collect_proxy_rows(obs_set: ObservationSet) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_norm: dict[str, str] = {}
    for pid, proxy in obs_set.proxies.items():
        pid_norm = normalize_proxy_id(pid, proxy)
        if pid_norm in seen_norm:
            raise ValueError(
                f"Duplicate normalized proxy_id detected: {pid_norm} "
                f"(original ids: {seen_norm[pid_norm]} and {pid})"
            )
        seen_norm[pid_norm] = str(pid)
        rows.append(
            {
                "proxy_id": pid_norm,
                "original_pid": str(pid),
                "dataset": obs_set.proxy_dataset.get(pid, "unknown"),
                "proxy_type": type(proxy).__name__,
                "lat": float(getattr(proxy, "lat", float("nan"))),
                "lon": float(getattr(proxy, "lon", float("nan"))),
            }
        )
    rows.sort(key=lambda row: row["proxy_id"])
    return rows


def compute_holdout_count(n_proxy: int, holdout_frac: float) -> int:
    if n_proxy <= 1 or holdout_frac <= 0:
        return 0
    n_holdout = int(round(n_proxy * holdout_frac))
    n_holdout = max(1, n_holdout)
    n_holdout = min(n_proxy - 1, n_holdout)
    return n_holdout


def deterministic_seed(seed_base: int, experiment: str, replicate_index: int) -> int:
    return int(seed_base + zlib.crc32(experiment.encode("utf-8")) + replicate_index)


def sample_manifest(
    proxy_rows: list[dict[str, Any]],
    holdout_frac: float,
    seed: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    import numpy as np

    rng = np.random.default_rng(seed)
    n_proxy = len(proxy_rows)

    dataset_to_indices: dict[str, list[int]] = {}
    for idx, row in enumerate(proxy_rows):
        dataset = str(row.get("dataset", "unknown"))
        dataset_to_indices.setdefault(dataset, []).append(idx)

    held_out_idx: set[int] = set()
    dataset_counts: dict[str, dict[str, int]] = {}
    for dataset, idxs in sorted(dataset_to_indices.items()):
        n_dataset = len(idxs)
        n_holdout = compute_holdout_count(n_dataset, holdout_frac)
        if n_holdout > 0:
            chosen = rng.choice(idxs, size=n_holdout, replace=False).tolist()
            held_out_idx.update(chosen)
        dataset_counts[dataset] = {
            "n_total": int(n_dataset),
            "n_holdout": int(n_holdout),
            "n_used": int(n_dataset - n_holdout),
        }

    proxies = []
    used_ids = []
    held_out_ids = []
    for idx, row in enumerate(proxy_rows):
        used = idx not in held_out_idx
        out_row = dict(row)
        out_row["used_in_assimilation"] = used
        proxies.append(out_row)
        if used:
            used_ids.append(out_row["proxy_id"])
        else:
            held_out_ids.append(out_row["proxy_id"])

    return {
        "schema_version": 1,
        "kind": "independent_proxy_split",
        "seed": int(seed),
        "holdout_fraction": float(holdout_frac),
        "n_total": int(n_proxy),
        "n_used": int(len(used_ids)),
        "n_held_out": int(len(held_out_ids)),
        "used_proxy_ids": used_ids,
        "held_out_proxy_ids": held_out_ids,
        "dataset_counts": dataset_counts,
        "metadata": metadata,
        "proxies": proxies,
    }


def write_yaml(path: Path, data: dict[str, Any], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite-setup: {path}")
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def write_json(path: Path, data: dict[str, Any], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite-setup: {path}")
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def build_child_config(
    parent_cfg: dict[str, Any],
    parent_name: str,
    parent_exp_dir: Path,
    child_name: str,
    manifest_path: Path,
    replicate_index: int,
    seed: int,
    holdout_frac: float,
) -> tuple[dict[str, Any], Path]:
    child_main_path = parent_exp_dir / "indp_verify"
    child_cfg = copy.deepcopy(parent_cfg)
    child_cfg["main_path"] = str(child_main_path)
    child_cfg["name"] = child_name
    child_cfg["start_time"] = CHILD_START_TIME
    child_cfg["end_time"] = CHILD_END_TIME
    child_cfg["assimilation_manifest_path"] = str(manifest_path)
    child_cfg["independent_verification"] = {
        "enabled": True,
        "parent_experiment": parent_name,
        "replicate_index": int(replicate_index),
        "seed": int(seed),
        "holdout_fraction": float(holdout_frac),
        "time_window": {"start_time": CHILD_START_TIME, "end_time": CHILD_END_TIME},
    }
    child_cfg["parent_experiment_name"] = parent_name
    child_cfg["parent_experiment_path"] = str(parent_exp_dir)
    child_exp_dir = child_main_path / child_name
    return child_cfg, child_exp_dir


def extract_template_prefix(template_path: Path) -> list[str]:
    lines = template_path.read_text(encoding="utf-8").splitlines()
    prefix: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("config_path=") or stripped.startswith("python3 ") or stripped.startswith("cd "):
            break
        prefix.append(line)
    if not prefix:
        raise ValueError(f"Template {template_path} did not yield a usable prefix.")
    return prefix


def build_job_script(prefix_lines: list[str], config_path: Path, child_exp_dir: Path, job_name: str) -> str:
    lines = []
    replaced_job_name = False
    for line in prefix_lines:
        if line.startswith("#PBS -N "):
            lines.append(f"#PBS -N {job_name}")
            replaced_job_name = True
        else:
            lines.append(line)
    if not replaced_job_name:
        lines.insert(1, f"#PBS -N {job_name}")
    lines.append(f'config_path="{config_path}"')
    lines.append("")
    lines.append(f"python3 {RUN_PY} $config_path")
    lines.append("")
    lines.append(f"python3 {POST_VERIFY_PY} $config_path")
    lines.append("")
    lines.append(f'python3 {POST_VERIFY_PLOT_PY} "{child_exp_dir}"')
    lines.append("")
    return "\n".join(lines) + "\n"


def write_text(path: Path, text: str, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file without --overwrite-setup: {path}")
    path.write_text(text, encoding="utf-8")


def generate_for_parent(
    row: dict[str, str],
    config_dir: Path,
    template_prefix: list[str],
    n_repeats: int,
    holdout_frac: float,
    seed_base: int,
    overwrite_setup: bool,
) -> list[dict[str, Any]]:
    experiment = row["experiment"]
    config_path = resolve_config_path(config_dir, experiment)
    parent_cfg = load_yaml(config_path)
    parent_exp_dir = Path(parent_cfg["main_path"]) / parent_cfg["name"]
    setup_root = parent_exp_dir / "indp_verify_setup"
    configs_dir = setup_root / "configs"
    manifests_dir = setup_root / "manifests"
    jobs_dir = setup_root / "jobs"

    obs_set = build_observation_set(parent_cfg)
    proxy_rows = collect_proxy_rows(obs_set)
    if len(proxy_rows) < 2:
        raise ValueError(f"Parent experiment {experiment} has fewer than 2 assimilated proxies; cannot create holdout splits.")

    generated_rows: list[dict[str, Any]] = []
    qsub_lines = ["#!/bin/bash", "set -euo pipefail", ""]

    for rep in range(1, n_repeats + 1):
        child_name = f"rep_{rep:02d}"
        seed = deterministic_seed(seed_base, experiment, rep)
        manifest = sample_manifest(
            proxy_rows=proxy_rows,
            holdout_frac=holdout_frac,
            seed=seed,
            metadata={
                "model": row["model"],
                "group": row["group"],
                "parent_experiment": experiment,
                "parent_config_path": str(config_path),
                "replicate_index": rep,
            },
        )
        manifest_path = manifests_dir / f"{child_name}.json"
        child_cfg, child_exp_dir = build_child_config(
            parent_cfg=parent_cfg,
            parent_name=experiment,
            parent_exp_dir=parent_exp_dir,
            child_name=child_name,
            manifest_path=manifest_path,
            replicate_index=rep,
            seed=seed,
            holdout_frac=holdout_frac,
        )
        child_cfg_path = configs_dir / f"{child_name}.yml"
        job_path = jobs_dir / f"{child_name}.pbs"
        job_name = f"FDV_{experiment[:8]}_iv{rep:02d}"

        if child_exp_dir.exists():
            raise FileExistsError(
                f"Child experiment output already exists and will not be overwritten: {child_exp_dir}"
            )

        write_json(manifest_path, manifest, overwrite=overwrite_setup)
        write_yaml(child_cfg_path, child_cfg, overwrite=overwrite_setup)
        write_text(
            job_path,
            build_job_script(template_prefix, child_cfg_path, child_exp_dir, job_name),
            overwrite=overwrite_setup,
        )
        qsub_lines.append(f'qsub "{job_path}"')

        generated_rows.append(
            {
                "model": row["model"],
                "group": row["group"],
                "parent_experiment": experiment,
                "replicate": rep,
                "seed": seed,
                "n_total": manifest["n_total"],
                "n_used": manifest["n_used"],
                "n_held_out": manifest["n_held_out"],
                "config_path": str(child_cfg_path),
                "manifest_path": str(manifest_path),
                "job_path": str(job_path),
                "child_experiment_dir": str(child_exp_dir),
            }
        )

    write_text(setup_root / "submit_all.sh", "\n".join(qsub_lines) + "\n", overwrite=overwrite_setup)
    inventory_path = setup_root / "inventory.csv"
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    with inventory_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(generated_rows[0].keys()))
        writer.writeheader()
        writer.writerows(generated_rows)

    return generated_rows


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.holdout_frac < 1.0):
        raise ValueError("--holdout-frac must be in [0, 1).")
    if args.n_repeats <= 0:
        raise ValueError("--n-repeats must be positive.")

    entries = parse_group_file(args.group_file)
    entries = filter_entries(entries, args.experiments, args.models, args.groups)
    if not entries:
        raise ValueError("No parent experiments selected.")

    template_prefix = extract_template_prefix(args.template)
    all_rows: list[dict[str, Any]] = []
    for row in entries:
        generated = generate_for_parent(
            row=row,
            config_dir=args.config_dir,
            template_prefix=template_prefix,
            n_repeats=args.n_repeats,
            holdout_frac=args.holdout_frac,
            seed_base=args.seed_base,
            overwrite_setup=args.overwrite_setup,
        )
        all_rows.extend(generated)

    print(f"[OK] Generated {len(all_rows)} child experiments across {len(entries)} parent experiments.")
    print(f"[INFO] Holdout fraction: {args.holdout_frac:.3f}, repeats per parent: {args.n_repeats}")
    if all_rows:
        print(f"[INFO] Example child config: {all_rows[0]['config_path']}")
        print(f"[INFO] Example child output dir: {all_rows[0]['child_experiment_dir']}")


if __name__ == "__main__":
    main()
