"""Train a hierarchy of convolutional JEPAs on video clips."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch.nn.parallel import DistributedDataParallel

from .data import get_dataset
from .hjepa import HierarchicalJEPA
from .hjepa_multihorizon import MultiHorizonJEPA
from .train import Trainer
from .hjepa_cpu import enable_cpu_convolutions
from physics_jepa.utils.hydra import compose


class HJepaTrainer(Trainer):
    """Train the encoder and predictor at each level of a JEPA hierarchy."""

    def __init__(self, cfg, *, optimize_cpu=False, **kwargs):
        if cfg.dataset.get("target_gap", 0) != 0:
            raise ValueError("Set dataset.target_gap=0 to train on contiguous clips.")
        super().__init__(cfg, **kwargs)
        self.optimize_cpu = optimize_cpu or self.train_cfg.get("optimize_cpu", False)
        if "long_forecast" in cfg.model and cfg.tracking.evaluation.get("test_at_end", False):
            self.test_dataset = get_dataset(
                cfg.dataset.name, cfg.dataset.num_frames, split="test", data_dir=cfg.dataset.get("data_dir"),
                resolution=cfg.dataset.resolution, offset=cfg.dataset.offset, min_resolution=cfg.dataset.min_resolution,
            )

    def get_model_components(self):
        model_type = MultiHorizonJEPA if "long_forecast" in self.cfg.model else HierarchicalJEPA
        if (
            model_type is MultiHorizonJEPA
            and self.device.type == "cuda"
            and self.train_cfg.get("precision") == "bf16"
            and not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise ValueError("This preset uses BF16. Select a GPU with native BF16 support, such as an L4.")
        model = model_type(self.cfg).to(self.device)
        if self.optimize_cpu and self.device.type == "cpu":
            enable_cpu_convolutions(model)
        if self.world_size > 1:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            model = DistributedDataParallel(model, device_ids=device_ids)
        return [model], None

    def step(self, batch, model_components, loss_fn, device, log=False):
        (model,) = model_components
        observed, future = (batch[key].to(device) for key in ("context", "target"))
        if "long_forecast" in self.cfg.model:
            return model(observed, future)
        return model(torch.cat((observed, future), dim=2))


HierarchicalJepaTrainer = HJepaTrainer


def stage_restart(source: Path, cfg) -> None:
    """Import a full epoch checkpoint once, preserving newer Slurm progress on requeue."""
    destination = Path(cfg.train.restart_path)
    if destination.exists():
        return
    state = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    saved = state["config"]
    current = OmegaConf.to_container(cfg, resolve=True)
    # Only storage paths and W&B routing may differ between machines.
    for key in ("out_path", "cache_path"):
        saved[key] = current[key]
    saved["train"]["restart_path"] = current["train"]["restart_path"]
    for key in ("entity", "project"):
        if key not in current["tracking"]:
            saved["tracking"].pop(key, None)
    if saved != current:
        raise ValueError(f"Checkpoint does not match the requested experiment, seed or settings: {source}")
    if not 0 < state["next_epoch"] < cfg.train.num_epochs:
        raise ValueError(f"No partially completed training schedule in {source}")

    state["out_path"] = str(destination.parent / "weights")
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".importing")
    torch.save(state, pending)
    pending.replace(destination)
    print(f"Imported {source} through epoch {state['next_epoch']}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="experiment YAML")
    parser.add_argument("overrides", nargs="*", help="Hydra key=value overrides")
    parser.add_argument("--dry_run", action="store_true", help="report losses locally")
    parser.add_argument("--check-config", action="store_true", help="inspect data and parameter count on CPU")
    parser.add_argument("--import-restart", type=Path, help="initialize a new restart path from another machine")
    args = parser.parse_args(argv)

    cfg = compose(args.config, args.overrides)
    OmegaConf.update(cfg, "dry_run", args.dry_run, force_add=True)
    if args.check_config:
        HJepaTrainer.check_config(cfg)
    else:
        if args.import_restart:
            stage_restart(args.import_restart, cfg)
        HJepaTrainer(cfg).train()


if __name__ == "__main__":
    main()
