"""Rebuild the E010 tables from Burst array 83765. No model or test data is loaded."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from eval.collapse import is_collapsed
from physics_hjepa.run_config import load_run


HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[1] / "configs/e010"
REVISION = "306ef0b498d4d8bfeb689c5dd7582ed93959fcc8"
STEPS = (0, 547, 1094, 1641, 2188)
KS = (5, 10, 20, 50)
GEOMETRY = (
    "covariance_rank", "rms_std", "zero_spread", "temporal_variance_ratio",
    "temporal_delta_rms", "temporal_effective_rank", "prediction_mse", "persistence_mse",
)


def training_trace(path, depth):
    """Compare every window, rate and available input hash, keeping crop draws separate."""
    digest = hashlib.sha256()
    crops = []
    windows = set()
    with path.open() as stream:
        for step, row in enumerate(map(json.loads, stream), 1):
            if step != row["step"] or step != row["train/step"]:
                raise ValueError(f"{path}: missing or repeated update at {step}")
            if not all(math.isfinite(v) for k, v in row.items() if k.startswith("train/")):
                raise ValueError(f"{path}: nonfinite training metric at {step}")
            batches = 3 if step % 1094 == 0 else 4
            if len(row["windows"]) != 2 * batches or len(row["crops"]) != batches:
                raise ValueError(f"{path}: unexpected batch size at {step}")
            if any(len(draw) != depth for draw in row["crops"]):
                raise ValueError(f"{path}: missing crop starts at {step}")
            if len(row["input_sha256"]) != (batches if step <= 16 else 0):
                raise ValueError(f"{path}: unexpected input hash coverage at {step}")
            crops.extend(row["crops"])
            inputs = [row["windows"], row["train/lr"], row["input_sha256"]]
            digest.update(json.dumps(inputs, sort_keys=True).encode())
            windows.update(map(tuple, row["windows"]))
            if step % 1094 == 0:
                if len(windows) != 8750:
                    raise ValueError(f"{path}: expected 8,750 distinct windows per epoch")
                windows.clear()
    if len(crops) != 8750 or windows:
        raise ValueError(f"{path}: incomplete two-epoch trace")
    return digest.hexdigest(), np.array(crops)


def validation_set(path, step):
    with np.load(path) as data:
        ids, labels = data["ids_val"].tolist(), data["y_val"]
        if int(data["train/step"]) != step or labels.shape != (1200, 2):
            raise ValueError(f"{path}: wrong checkpoint or label shape")
        samples = tuple(zip(ids, map(tuple, labels.tolist()), strict=True))
    if len(set(ids)) != 1200 or len({i.rsplit(":", 1)[0] for i in ids}) != 24:
        raise ValueError(f"{path}: expected 1,200 windows from 24 trajectories")
    return samples


def readout(event, level, depth):
    step = event["train/step"]
    split = "val" if step else "untrained"
    prefix = f"{split}/level_{level}_"
    scores = {k.removeprefix(prefix): v for k, v in event.items() if k.startswith(prefix)}
    stats = {k: event[f"collapse/level_{level}_{k}"] for k in GEOMETRY}
    if not all(map(math.isfinite, (*scores.values(), *stats.values()))):
        raise ValueError(f"Nonfinite metric at step {step}, L{level}")
    if event[f"collapse/level_{level}_num_windows"] != 1200 or is_collapsed(stats):
        raise ValueError(f"Incomplete or collapsed readout at step {step}, L{level}")
    if step and (not event["selection/eligible"] or event[f"selection/level_{level}_collapsed"]):
        raise ValueError(f"Rejected checkpoint at step {step}, L{level}")
    for name in ("linear_mse", "knn_mse", "constant_mse", *(f"knn_mse_k{k}" for k in KS)):
        if scores[name] != (scores[f"{name}_alpha"] + scores[f"{name}_zeta"]) / 2:
            raise ValueError(f"Target mean mismatch for {name} at step {step}, L{level}")
    if scores["mean_mse"] != (scores["linear_mse"] + scores["knn_mse"]) / 2:
        raise ValueError(f"Probe mean mismatch at step {step}, L{level}")
    k = min(KS, key=lambda n: scores[f"knn_mse_k{n}"])
    if scores["knn_k"] != k or any(scores[f"knn_mse{s}"] != scores[f"knn_mse_k{k}{s}"]
                                   for s in ("", "_alpha", "_zeta")):
        raise ValueError(f"Unexpected kNN choice at step {step}, L{level}")
    if level == depth:
        for key in ("linear_mse", "knn_mse"):
            if event[f"{split}/{key}"] != scores[key]:
                raise ValueError(f"Top-level {key} mismatch at step {step}")
        if step and event["selection/mean_mse"] != scores["mean_mse"]:
            raise ValueError(f"Selection score mismatch at step {step}")
    return {**scores, **stats}


def collect(root, files):
    reference, traces, starts = None, {}, {}
    summaries, runs, rows = [], [], []
    # Array order puts each single-level control before the matching two-level runs.
    for path in sorted(files, key=lambda p: int(p.name.split("-")[0])):
        task = int(path.name.split("-")[0])
        spec = load_run(path)
        seed = spec.train.seed
        name = spec.experiment
        run = f"hjepa-e010-83765-seed{seed}-{name}"
        folder = root / f"seed{seed}" / name
        launch = json.loads((folder / "launch.json").read_text())
        expected = spec.trainer_config(Path(launch["config"]["out_path"]), run)
        if launch["config"] != expected.model_dump(mode="json", exclude_unset=True):
            raise ValueError(f"{run}: launch does not match {path}")
        if launch["git_commit"] != REVISION or launch["gpu"] != "NVIDIA A100-SXM4-40GB":
            raise ValueError(f"{run}: unexpected training revision or GPU")

        with (folder / "results.tsv").open() as stream:
            result, = csv.DictReader(stream, delimiter="\t")
        if (result["run_id"], result["seed"], result["steps"], result["status"]) != (
            run, str(seed), str(STEPS[-1]), "completed"
        ):
            raise ValueError(f"{run}: missing or incomplete result")
        summaries.append(result)
        contexts = tuple(level.context for level in spec.model.levels)
        depth = len(contexts)
        trace, crops = training_trace(folder / "updates.jsonl", depth)
        if traces.setdefault(seed, trace) != trace:
            raise ValueError(f"{run}: training order, learning rates or inputs differ within seed")
        starts[seed, contexts] = crops[:, 0]
        control = starts[seed, contexts[:1]]
        short = starts[seed, (contexts[0], 3)] if depth == 2 else None

        probes = folder / "probes" / run
        events = list(map(json.loads, (probes / "evaluations.jsonl").read_text().splitlines()))
        if tuple(e["train/step"] for e in events) != STEPS:
            raise ValueError(f"{run}: missing, repeated or unexpected evaluations")
        best = min(events[1:], key=lambda e: e["selection/mean_mse"])["train/step"]
        identity = dict(task=task, run_id=run, seed=seed, contexts="/".join(map(str, contexts)))
        runs.append(dict(
            **identity, job=launch["job"], gpu=launch["gpu"], git_commit=launch["git_commit"],
            inputs_and_lr_sha256=trace, crops_sha256=hashlib.sha256(crops.astype("<i8").tobytes()).hexdigest(),
            microbatches=len(crops), l1_matches_single=int((crops[:, 0] == control).sum()),
            l1_matches_short_l2=int((crops[:, 0] == short).sum()) if short is not None else None,
            untrained_seconds=events[0]["compute/eval_seconds"],
            eval_seconds=sum(e["compute/eval_seconds"] for e in events), selected_step=best,
        ))
        baselines = {}
        for event in events:
            step = event["train/step"]
            samples = validation_set(probes / f"collapse_{step}.npz", step)
            reference = reference or samples
            if samples != reference:
                raise ValueError(f"{run}: unmatched validation IDs or labels at step {step}")
            for level in range(1, depth + 1):
                scores = readout(event, level, depth)
                initial = baselines.setdefault(level, scores)
                changes = {f"delta_{k}": v - initial[k] for k, v in scores.items()
                           if k.startswith(("linear_mse", "knn_mse", "mean_mse"))}
                selected = step == best and level == depth
                if selected and any(float(result[k]) != scores[k] for k in
                                    ("linear_mse", "knn_mse", "covariance_rank", "rms_std")):
                    raise ValueError(f"{run}: results.tsv disagrees with selected step {best}")
                rows.append(dict(**identity, step=step, level=level, selected=selected, **scores, **changes))
    return summaries, runs, rows


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="E010/83765 directory on Burst or a copy")
    args = parser.parse_args()
    summaries, runs, rows = collect(args.root, CONFIGS.glob("*.yaml"))
    if [r["task"] for r in runs] != list(range(18)) or len({r["run_id"] for r in runs}) != 18 or len(rows) != 150:
        raise ValueError("Expected 18 distinct runs and 150 readouts")
    save(HERE / "results.tsv", summaries)
    save(HERE / "runs.tsv", runs)
    save(HERE / "diagnostics.tsv", rows)


if __name__ == "__main__":
    main()
