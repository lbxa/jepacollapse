"""Audit completed tasks from E011 array 84579 and rebuild its local evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from index.E010.audit import STEPS, readout, save, training_trace, validation_set
from physics_hjepa.run_config import load_run


HERE = Path(__file__).resolve().parent
CONFIGS = HERE.parents[1] / "configs/e011"
REVISION = "b3a5c105aa3f2fcfeed6825cd26f8f93a9fe8f8c"


def collect(root, tasks):
    summaries, runs, rows = [], [], []
    validation = None
    traces, starts, losses, scores = {}, {}, {}, {}
    for task in sorted(tasks):
        path, = CONFIGS.glob(f"{task}-*.yaml")
        spec = load_run(path)
        seed, arm = spec.train.seed, spec.experiment
        depth = len(spec.model.levels)
        folder = root / f"seed{seed}" / arm
        run = f"hjepa-e011-84579-seed{seed}-{arm}"
        launch = json.loads((folder / "launch.json").read_text())
        expected = spec.trainer_config(Path(launch["config"]["out_path"]), run)
        if launch["config"] != expected.model_dump(mode="json", exclude_unset=True):
            raise ValueError(f"{run}: launch differs from {path}")
        if launch["git_commit"] != REVISION or launch["gpu"] != "NVIDIA A100-SXM4-40GB":
            raise ValueError(f"{run}: unexpected revision or GPU")
        with (folder / "results.tsv").open() as stream:
            result, = csv.DictReader(stream, delimiter="\t")
        if (result["run_id"], result["seed"], result["steps"], result["status"]) != (
            run, str(seed), str(STEPS[-1]), "completed"
        ):
            raise ValueError(f"{run}: mismatched result")
        summaries.append(result)
        trace, crops = training_trace(folder / "updates.jsonl", depth)
        if traces.setdefault(seed, trace) != trace:
            raise ValueError(f"{run}: window order, learning rates or input hashes differ")
        for level, draws in enumerate(crops.T, 1):
            if not np.array_equal(starts.setdefault((seed, level), draws), draws):
                raise ValueError(f"{run}: unmatched L{level} crops")
        with (folder / "updates.jsonl").open() as stream:
            loss = np.array([json.loads(line)["train/level_1_loss"] for line in stream])
        if arm in ("single", "stop") and not np.array_equal(losses.setdefault(seed, loss), loss):
            raise ValueError(f"{run}: single and stop L1 losses diverged")

        probes = folder / "probes" / run
        events = list(map(json.loads, (probes / "evaluations.jsonl").read_text().splitlines()))
        if tuple(e["train/step"] for e in events) != STEPS:
            raise ValueError(f"{run}: incomplete or repeated evaluations")
        best = min(events[1:], key=lambda e: e["selection/mean_mse"])["train/step"]
        identity = dict(task=task, run_id=run, seed=seed, arm=arm)
        runs.append(dict(
            **identity, job=launch["job"], gpu=launch["gpu"], git_commit=launch["git_commit"],
            inputs_and_lr_sha256=trace, microbatches=len(crops),
            l1_crops_sha256=hashlib.sha256(crops[:, 0].astype("<i8").tobytes()).hexdigest(),
            l1_loss_sha256=hashlib.sha256(loss.astype("<f8").tobytes()).hexdigest(),
            untrained_seconds=events[0]["compute/eval_seconds"], selected_step=best,
        ))
        for event in events:
            step = event["train/step"]
            samples = validation_set(probes / f"collapse_{step}.npz", step)
            validation = validation or samples
            if samples != validation:
                raise ValueError(f"{run}: unmatched validation IDs or labels at {step}")
            for level in range(1, depth + 1):
                values = readout(event, level, depth)
                scores[seed, arm, step, level] = values
                initial = scores[seed, arm, 0, level]
                changes = {f"delta_{k}": v - initial[k] for k, v in values.items()
                           if k.startswith(("linear_mse", "knn_mse", "mean_mse"))}
                selected = step == best and level == depth
                if selected and any(float(result[k]) != values[k] for k in
                                    ("linear_mse", "knn_mse", "covariance_rank", "rms_std")):
                    raise ValueError(f"{run}: results.tsv differs from selected checkpoint")
                rows.append(dict(**identity, step=step, level=level, selected=selected,
                                 **values, **changes))
    check_controls(scores)
    return summaries, runs, rows


def check_controls(scores):
    for (seed, arm, step, level), values in scores.items():
        if level == 1 and (step == 0 or arm == "stop"):
            if values != scores[seed, "single", step, 1]:
                raise ValueError(f"Seed {seed}: {arm} differs from single at {step}")
        if level == 2 and arm in ("identity", "prediction", "regularization"):
            # Dense probes see identical states, but forecast intervals differ.
            l1 = scores[seed, arm, step, 1]
            if any(v != l1[k] for k, v in values.items() if k.startswith(("knn_", "linear_"))):
                raise ValueError(f"Seed {seed}: {arm} readouts differ at {step}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Burst E011/84579 directory or local copy")
    parser.add_argument("tasks", type=int, nargs="+", choices=range(18),
                        help="completed tasks, including the single control for each seed")
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("duplicate tasks")
    summaries, runs, rows = collect(args.root, args.tasks)
    save(HERE / "results.tsv", summaries)
    save(HERE / "runs.tsv", runs)
    save(HERE / "diagnostics.tsv", rows)
