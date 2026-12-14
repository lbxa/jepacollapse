"""Submit individual NYU Burst jobs for the H-JEPA controls from the repository root."""

import argparse
from pathlib import Path
import shlex
import subprocess

from physics_jepa.utils.hydra import compose


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/train_activematter_hjepa_controls.yaml"
SCRIPT = "scripts/active_matter/run_hjepa_control.slurm"


def main(argv=None):
    study = compose(str(CONFIG))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=list(study.batches))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("experiment", nargs="?", choices=list(study.variants))
    selection.add_argument("--all", action="store_true", help="submit one separate job per variant")
    parser.add_argument("--dry-run", action="store_true", help="print the sbatch commands without submitting")
    parser.add_argument("--resume-job", type=int, help="reuse one interrupted job's checkpoint and W&B ID")
    args = parser.parse_args(argv)
    if args.resume_job is not None and (args.all or args.resume_job < 1):
        parser.error("--resume-job needs a single experiment and its original job ID")

    # Resolve the whole selection before submitting the first job.
    commands = []
    for variant in study.variants if args.all else [args.experiment]:
        cfg = compose(str(CONFIG), [f"batch={args.batch}", f"experiment={variant}", "~launch"])
        command = ["sbatch", f"--job-name={args.batch}-{cfg.train.run_name}", SCRIPT, args.batch, variant]
        if args.resume_job is not None:
            command.append(str(args.resume_job))
        commands.append(command)

    for command in commands:
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
