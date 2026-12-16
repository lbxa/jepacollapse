"""Check H-JEPA restart replay with serial loading and four workers on Burst."""

import argparse
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from physics_hjepa.trace import ReplayComplete, TrainingTrace, hardware_info, save_report
from physics_hjepa.train_hjepa import train
from physics_jepa.utils.hydra import compose
from .evaluate import matched_updates


def _updates(cfg, *, resumed):
    stream = StringIO()
    trace = TrainingTrace(cfg.train, stream, stop=5)
    try:
        train(cfg, trace=trace)
    except ReplayComplete:
        if trace.resumed != resumed:
            raise RuntimeError("Unexpected resume loader path.")
    else:
        raise RuntimeError("Training ended before the restart check finished.")
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    expected = [4, 5] if resumed else [1, 2, 3, 4, 5]
    if [row["step"] for row in rows] != expected or any(len(row["windows"]) != 8 for row in rows):
        raise ValueError(f"Expected updates {expected} with eight windows each.")
    return rows


def _replay(cfg):
    """Save at update 3, continue through 5, then repeat updates 4 and 5."""
    original = _updates(cfg, resumed=False)
    saved = torch.load(Path(cfg.out_path) / "restart.pt", map_location="cpu", weights_only=True)
    if saved["evaluation"]["steps"] != 3 or saved["scheduler"]["idx"] != 3:
        raise ValueError("Expected a mid-epoch checkpoint at update 3.")
    replay = _updates(cfg, resumed=True)
    delta = matched_updates(original[3:], replay)
    return dict(checkpoint_step=3, original=original, replay=replay, max_abs_loss_delta=delta)


def check_restart(cfg, root):
    """Use private checkpoints for each loader and retain only the comparison."""
    if (cfg.train.num_workers, cfg.train.prefetch_factor) != (4, 2):
        raise ValueError("The E003 restart check needs four workers and prefetch factor 2.")
    hardware = hardware_info()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as work:
        workers = deepcopy(cfg)
        workers.train.restart_every = 3
        workers.train.wandb = False
        workers.results_path = None  # Disable evaluation, result rows and uploads.
        workers.out_path = str(Path(work) / "workers4")
        serial = deepcopy(workers)
        serial.train.num_workers = 0
        serial.train.prefetch_factor = None
        serial.out_path = str(Path(work) / "serial")
        control = _replay(serial)
        trial = _replay(workers)

    delta = matched_updates(control["original"], trial["original"])
    report = {**hardware, **trial, "serial": control, "serial_workers_max_abs_loss_delta": delta}
    save_report(root / "restart.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    cfg = compose(args.config)
    if (cfg.train.device != "cuda" or not os.getenv("SLURM_JOB_ID")
            or not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name()):
        parser.error("E003 restart diagnostics require a Burst A100 allocation.")
    report = check_restart(cfg, args.root)
    print("Serial and four-worker inputs matched for five updates and both replays of updates 4 and 5.")
    print(f"Maximum absolute loss differences were {report['serial']['max_abs_loss_delta']} for serial replay, "
          f"{report['max_abs_loss_delta']} for four-worker replay and "
          f"{report['serial_workers_max_abs_loss_delta']} between loaders.")


if __name__ == "__main__":
    main()
