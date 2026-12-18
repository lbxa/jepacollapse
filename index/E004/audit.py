"""Check paired E004/E005 runs and print one TSV row per checkpoint and level."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

from eval.artifacts import previous_result
from eval.collapse import is_collapsed


STEPS = (0, 547, 1094, 1641, 2188)
PROBES = ("linear_mse", "knn_mse", "linear_mse_alpha", "linear_mse_zeta", "knn_mse_alpha", "knn_mse_zeta")


def training_order(path):
    # A requeue can replay updates after the last restart checkpoint.
    with path.open() as stream:
        updates = {row["step"]: (row["windows"], row["train/lr"]) for row in map(json.loads, stream)}
    if updates.keys() != set(range(1, STEPS[-1] + 1)):
        raise ValueError(f"{path}: expected 2,188 optimizer updates")
    for start in (1, 1095):
        windows = [tuple(w) for i in range(start, start + 1094) for w in updates[i][0]]
        if len(windows) != 8750 or len(set(windows)) != 8750:
            raise ValueError(f"{path}: expected 8,750 distinct windows per epoch")
    return updates


def level_metrics(stats, scores, trajectories):
    # rms_std is per coordinate. Compare the full RMS distance with the RMS vector length.
    variance = stats["embedding_dim"] * stats["rms_std"] ** 2
    length = math.hypot(stats["embedding_norm_mean"], stats["embedding_norm_std"])
    if stats["num_windows"] != 1200 or scores.shape != (1200, 3) or not np.isfinite(scores).all():
        raise ValueError("Expected three finite PCA coordinates per validation window")
    # Subtract a common origin so a constant projection has exactly zero variance.
    scores = scores - scores[0]
    projected = scores.var(axis=0).sum()
    within = 0.
    for indices in trajectories:
        group = scores[indices]
        within += np.square(group - group.mean(axis=0)).sum()
    return dict(
        rms_std=stats["rms_std"], relative_spread=math.sqrt(variance) / length if length else None,
        covariance_rank=stats["covariance_rank"], collapsed=is_collapsed(stats),
        temporal_effective_rank=stats["temporal_effective_rank"],
        prediction_mse=stats["prediction_mse"], persistence_mse=stats["persistence_mse"],
        projected_fraction=projected / variance if variance else None,
        within_projected_fraction=within / (len(scores) * projected) if projected else None,
    )


def validation_windows():
    reference = Path(__file__).with_name("e001_scores.tsv")
    with reference.open() as stream:
        samples = {r["window_id"]: (float(r["alpha"]), float(r["zeta"]))
                   for r in csv.DictReader(stream, delimiter="\t")}
    groups = {}
    for i, name in enumerate(samples):
        groups.setdefault(name.rsplit(":", 1)[0], []).append(i)
    if len(samples) != 1200 or len(groups) != 24:
        raise ValueError("Expected 1,200 E001 validation windows across 24 trajectories")
    return list(samples), np.array(list(samples.values())), list(groups.values())


def checkpoint_rows(probes, launch, status, reference):
    ids, labels, groups = reference
    cfg = launch["config"]
    with (probes / "evaluations.jsonl").open() as stream:
        events = {e["train/step"]: e for e in map(json.loads, stream)}
    if events.keys() != set(STEPS):
        raise ValueError(f"{probes}: unexpected diagnostic schedule")
    initial = {}
    depth = len(cfg["model"]["levels"])
    for step in STEPS:
        event = events[step]
        final = step == STEPS[-1]
        if any(k.startswith("val/") for k in event) != final:
            raise ValueError(f"{probes}: expected probes only at the final update")
        if final and event["selection/eligible"] != (status == "completed"):
            raise ValueError(f"{probes}: eligibility disagrees with the run status")
        with np.load(probes / f"collapse_{step}.npz") as archive:
            if int(archive["train/step"]) != step or archive["ids_val"].tolist() != ids:
                raise ValueError(f"{probes} step {step}: unmatched checkpoint or validation IDs")
            np.testing.assert_allclose(archive["y_val"], labels)
            for level in range(1, depth + 1):
                prefix = f"collapse/level_{level}_"
                stats = {k.removeprefix(prefix): v for k, v in event.items() if k.startswith(prefix)}
                metrics = level_metrics(stats, archive[f"level_{level}/scores"], groups)
                spread = metrics["relative_spread"]
                base = initial.setdefault(level, spread)
                initial_probe = step == 0 and "untrained/linear_mse" in event
                top = (final or initial_probe) and level == depth
                group = "untrained" if initial_probe else "val"
                errors = {k: event[f"{group}/{k}"] if top else None for k in PROBES}
                mean = (errors["linear_mse"] + errors["knn_mse"]) / 2 if top else None
                yield dict(run_id=cfg["run_id"], job=launch["job"], git_commit=launch["git_commit"],
                           seed=cfg["train"]["seed"], experiment=cfg["experiment"],
                           step=step, level=level, status=status, **metrics,
                           retention=spread / base if base and spread is not None else None,
                           **errors, mean_mse=mean)


def audit(folders):
    reference = validation_windows()
    orders, rows, seen = {}, [], set()
    revision = None
    for folder in folders:
        launch = json.loads((folder / "launch.json").read_text())
        cfg = launch["config"]
        seed, run = cfg["train"]["seed"], cfg["run_id"]
        key = (seed, cfg["experiment"])
        if key in seen:
            raise ValueError(f"{run}: duplicate seed and experiment, choose one attempt per pair")
        seen.add(key)
        result = previous_result(folder / "results.tsv", run)
        if not result or result["status"] not in ("completed", "collapsed"):
            raise ValueError(f"{run}: incomplete attempt")
        if (result["seed"], result["steps"]) != (str(seed), str(STEPS[-1])):
            raise ValueError(f"{run}: unexpected seed or step count")
        revision = revision or launch["git_commit"]
        if not revision or launch["git_commit"] != revision:
            raise ValueError(f"{run}: missing or unmatched training revision")
        order = training_order(folder / "updates.jsonl")
        if order != orders.setdefault(seed, order):
            raise ValueError(f"{run}: unmatched window order or learning rates for seed {seed}")

        rows.extend(checkpoint_rows(folder / "probes" / run, launch, result["status"], reference))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="Run directories containing launch.json")
    rows = audit(parser.parse_args().folders)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
