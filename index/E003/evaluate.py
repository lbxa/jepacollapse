"""Summarize saved E003 screens and compare each available pair offline."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from eval.artifacts import previous_result
from physics_hjepa.trace import HASH_UPDATES, save_report


# Control, loader workers, L1 frame chunk, activation checkpointing.
SCREENS = {
    "baseline": (None, 0, 8, True),
    "workers4": ("baseline", 4, 8, True),
    "workers4-chunk32": ("workers4", 4, 32, True),
    "workers4-no-checkpoint": ("workers4", 4, 8, False),
}


@dataclass
class Screen:
    summary: dict
    fixed_config: dict
    updates: list
    validation_ids: list


def read_updates(path):
    # A requeued job can append another observation of a step after restart.
    with path.open() as stream:
        by_step = {row["step"]: row for row in map(json.loads, stream)}
    if set(by_step) != set(range(1, 2189)):
        raise ValueError("Expected all 2,188 optimizer updates.")
    updates = [by_step[i] for i in range(1, 2189)]
    for row in updates:
        size = 3 if row["step"] % 1094 == 0 else 4
        if (len(row["windows"]) != 2 * size or len(row["crops"]) != size
                or any(len(c) != 2 for c in row["crops"])
                or not math.isfinite(row["wait_s"]) or row["wait_s"] < 0
                or not {"train/lr", "train/loss"} <= row.keys()
                or not all(math.isfinite(v) for k, v in row.items() if k.startswith("train/"))):
            raise ValueError(f"Invalid training trace at update {row['step']}.")
    for epoch in (updates[:1094], updates[1094:]):
        if len({tuple(w) for row in epoch for w in row["windows"]}) != 8750:
            raise ValueError("Expected 8,750 unique training windows per epoch.")
    return updates


def screen_result(root, case):
    """Use the saved run identity even when the output directory has moved."""
    folder = root / case
    launch = json.loads((folder / "launch.json").read_text())
    if not launch["git_commit"] or "A100" not in launch["gpu"]:
        raise ValueError("Expected a recorded training revision and A100 GPU.")

    # Remove only the case-specific fields before checking the common workload.
    cfg = launch.pop("config")
    run = cfg.pop("run_id")
    cfg.pop("out_path")
    cfg.pop("results_path", None)
    train, model = cfg["train"], cfg["model"]
    _, workers, chunk, checkpoint = SCREENS[case]
    settings = (train.pop("num_workers", 0), train.pop("prefetch_factor", None),
                model["levels"][0].pop("encoder_batch_size"), model.pop("checkpoint_encoder"))
    if settings != (workers, 2 if workers else None, chunk, checkpoint):
        raise ValueError(f"Unexpected loader or encoder settings for {case}.")

    result = previous_result(folder / "results.tsv", run)
    if not result or result["status"] != "completed":
        raise ValueError(f"No completed result for {run}.")
    if (result["steps"], result["seed"]) != ("2188", "0") or train["seed"] != 0:
        raise ValueError("Expected 2,188 updates at seed 0.")

    probes = folder / "probes" / run
    events = [json.loads(line) for line in (probes / "evaluations.jsonl").read_text().splitlines()]
    if [row["train/step"] for row in events] not in ([2188], [0, 2188]):
        raise ValueError("Expected a final evaluation and optional untrained baseline.")
    metrics = events[-1]
    if not metrics["selection/eligible"]:
        raise ValueError("Ineligible final evaluation.")
    for level in (1, 2):
        if (metrics[f"selection/level_{level}_collapsed"]
                or metrics[f"collapse/level_{level}_num_windows"] != 1200):
            raise ValueError(f"Invalid validation at level {level}.")
    with np.load(probes / "collapse_2188.npz") as archive:
        ids = archive["ids_val"].tolist()
    if len(ids) != 1200 or len(set(ids)) != 1200:
        raise ValueError("Expected 1,200 unique validation windows.")
    for name in ("model.pt", "embeddings.npz"):
        if not (probes / name).stat().st_size:
            raise ValueError(f"Empty {name}.")

    updates = read_updates(folder / "updates.jsonl")
    linear, knn = metrics["val/linear_mse"], metrics["val/knn_mse"]
    wall = float(result["wall_minutes"])
    evaluation = sum(row["compute/eval_seconds"] for row in events)
    seconds = wall * 60 - evaluation
    if seconds <= 0 or evaluation < 0 or not all(map(math.isfinite, (seconds, linear, knn))):
        raise ValueError("Invalid timing or probe scores.")
    summary = dict(**launch, case=case, run=run, training_s=seconds, eval_s=evaluation, wall_minutes=wall,
                   mean_mse=(linear + knn) / 2, linear_mse=linear, knn_mse=knn,
                   peak_gb=float(result["peak_vram_gb"]), wait_s=sum(u["wait_s"] for u in updates),
                   final_loss=updates[-1]["train/loss"],
                   collapse={k: v for k, v in metrics.items() if k.startswith("collapse/")})
    return Screen(summary, cfg, updates, ids)


def matched_updates(control, trial):
    """Check paired training inputs and return the largest absolute loss difference."""
    if not control or len(control) != len(trial):
        raise ValueError("Different numbers of optimizer updates.")
    for left, right in zip(control, trial, strict=True):
        for key in ("step", "windows", "crops", "train/lr", "input_sha256"):
            if left[key] != right[key]:
                raise ValueError(f"Unmatched {key} at update {left['step']}")
        if not left["crops"] or len(left["windows"]) != 2 * len(left["crops"]):
            raise ValueError("Incomplete microbatch trace.")
        if left["step"] <= HASH_UPDATES and len(left["input_sha256"]) != len(left["crops"]):
            raise ValueError("Missing input hashes.")
    return max(abs(a["train/loss"] - b["train/loss"]) for a, b in zip(control, trial, strict=True))


def screen_comparison(control, trial):
    a, b = control.summary, trial.summary
    for field in ("git_commit", "script_sha256", "gpu", "torch"):
        if a.get(field) != b.get(field):
            raise ValueError(f"Unmatched {field}.")
    if control.fixed_config != trial.fixed_config:
        raise ValueError("Other training settings changed.")
    if control.validation_ids != trial.validation_ids:
        raise ValueError("Validation windows differ.")
    delta = matched_updates(control.updates, trial.updates)
    revision = {key: a[key] for key in ("git_commit", "script_sha256") if key in a}
    return dict(**revision, control=a, trial=b, max_abs_loss_delta=delta,
                speedup=a["training_s"] / b["training_s"], mse_delta=b["mean_mse"] - a["mean_mse"])


def report_screens(root):
    """A missing run or unmatched pair leaves other summaries and comparisons available."""
    screens = {}
    for case, (control, *_) in SCREENS.items():
        try:
            screen = screen_result(root, case)
            summary = screen.summary
            save_report(root / case / "summary.json", summary)
            screens[case] = screen
            print(f"{case} trained in {summary['training_s'] / 60:.2f} min, "
                  f"mean validation MSE {summary['mean_mse']:.6f}")
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, IndexError, TypeError) as error:
            print(f"{case} unavailable: {error}")
            continue
        if control is None:
            continue
        if control not in screens:
            print(f"{case} vs {control} unavailable: missing control")
            continue
        try:
            report = screen_comparison(screens[control], screen)
            save_report(root / case / "comparison.json", report)
            print(f"{case} vs {control}: {report['speedup']:.3f}x, "
                  f"mean validation MSE change {report['mse_delta']:+.6f}")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"{case} vs {control} unavailable: {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Group directory containing the E003 case directories")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"No such directory: {args.root}")
    report_screens(args.root)
