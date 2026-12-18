"""Run a standalone H-JEPA YAML file, or inspect files without starting training."""

import argparse
import fcntl
import os
from pathlib import Path
import sys
from uuid import uuid4

from .run_config import RunConfig, load_run


def plan_runs(paths: list[Path]) -> tuple[dict[Path, RunConfig], list[str]]:
    """Isolate unreadable files and keep conflicting runs out of the same output directory."""
    runs: dict[Path, RunConfig] = {}
    errors = []
    destinations = {}
    for path in paths:
        try:
            spec = load_run(path)
        except (OSError, ValueError) as error:
            errors.append(str(error))
            continue
        key = (spec.train.seed, spec.experiment)
        if key in destinations:
            other = destinations[key]
            runs.pop(other, None)
            errors.append(f"{path} and {other} have the same seed and experiment")
            continue
        destinations[key] = path
        runs[path] = spec
    return runs, errors


def show_plan(paths: list[Path]) -> None:
    runs, errors = plan_runs(paths)
    print("file\tseed\texperiments\tcontexts\tcollapse_every\tprobe_every\tprobe_all_levels")
    for path, spec in runs.items():
        contexts = "/".join(str(level.context) for level in spec.model.levels)
        print(path, spec.train.seed, ",".join(spec.experiment_ids), contexts,
              spec.train.collapse_every, spec.train.probe_every, spec.train.probe_all_levels, sep="\t")
    if errors:
        raise ValueError("\n".join(errors))


def run(spec: RunConfig, root: Path, group: str, *, check_config: bool) -> None:
    from eval.artifacts import previous_result
    from .train_hjepa import train

    seed = f"seed{spec.train.seed}"
    run_id = f"{group}-{seed}-{spec.experiment}"
    output = root / seed / spec.experiment
    cfg = spec.trainer_config(output, run_id)
    if check_config:
        train(cfg, check_config=True)
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another attempt is running in {output}") from None
        previous = previous_result(cfg.results_path, run_id)
        if previous and previous["status"] in ("completed", "collapsed"):
            print(f"Skipping finished run {run_id}")
            return
        os.environ.update(
            WANDB_RUN_GROUP=group, WANDB_RUN_ID=run_id, WANDB_NAME=run_id,
            WANDB_DIR=str(output), WANDB_RESUME="allow",
        )
        print(f"Run {run_id} in {output}", flush=True)
        train(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Read the selected files and print their settings")
    mode.add_argument("--ready-files", action="store_true", help="Print only runnable, nonconflicting file paths")
    mode.add_argument("--check-config", action="store_true", help="Check the data and model without training")
    parser.add_argument("--root", type=Path, help="Output directory for this group")
    parser.add_argument("--group", help="Run group shared by the Slurm array")
    args = parser.parse_args()
    try:
        if args.plan:
            show_plan(args.files)
            return
        if args.ready_files:
            runs, errors = plan_runs(args.files)
            for error in errors:
                print(error, file=sys.stderr)
            for path in runs:
                print(path)
            return
        if len(args.files) != 1:
            parser.error("Training takes exactly one run file")
        spec = load_run(args.files[0])
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from eval.environment import EnvironmentConfigError

    group = args.group or f"hjepa-{uuid4().hex[:12]}"
    root = args.root or Path("checkpoints") / group
    try:
        run(spec, root, group, check_config=args.check_config)
    except EnvironmentConfigError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
