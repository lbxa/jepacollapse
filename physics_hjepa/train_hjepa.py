"""Train H-JEPA on contiguous Active Matter clips."""

import argparse
from itertools import islice
from math import ceil, prod
import os
from pathlib import Path

from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from eval.embeddings import check_embedding_dim
from eval.environment import EnvironmentConfigError, check_training_environment
from eval.harness import EvaluationHarness, previous_result
from eval.tracking import config_snapshot, training_run
from physics_jepa.data import get_dataset
from physics_jepa.utils.model_utils import CosineLRScheduler
from .export_embeddings import encode
from .hjepa import HierarchicalJEPA
from .run_config import TrainingRun
from .trace import TrainingTrace, record_training


def probe_shape(cfg, resolution):
    """Validate the real encoder layout without allocating activations or reading labels."""
    with torch.device("meta"):
        model = HierarchicalJEPA(cfg).eval()
        context = torch.empty(1, cfg.dataset.num_chans, cfg.dataset.num_frames, *resolution)
        shapes = [tuple(grid.shape[1:]) for grid, _ in encode(model, context)]
    for shape in shapes if cfg.train.get("probe_all_levels") else shapes[-1:]:
        check_embedding_dim(prod(shape))
    return shapes[-1]


def _save(path, state):
    # A killed writer must leave the last complete checkpoint available.
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _worker_started(worker_id):
    print(f"Training worker {worker_id} started (pid={os.getpid()})", flush=True)


def training_loader(dataset, settings, *, resume_from=None, start=0):
    """Use the same worker settings for a fresh epoch and a mid-epoch restart."""
    workers = settings.get("num_workers", 0)
    prefetch = settings.get("prefetch_factor")
    if type(workers) is not int or workers < 0:
        raise ValueError("train.num_workers must be a nonnegative integer.")
    if prefetch is not None and (not workers or type(prefetch) is not int or prefetch < 1):
        raise ValueError("train.prefetch_factor needs a positive integer and nonzero workers.")
    options = dict(num_workers=workers, prefetch_factor=prefetch, worker_init_fn=_worker_started)
    if resume_from is not None:
        # Iterate the original permutation, skipping completed batches before any reads.
        return DataLoader(dataset, batch_sampler=islice(resume_from.batch_sampler, start, None),
                          generator=resume_from.generator, **options)
    # Keep shuffling independent of crop draws and model initialization.
    return DataLoader(dataset, batch_size=settings.batch_size, shuffle=True, drop_last=True,
                      generator=torch.Generator().manual_seed(settings.seed), **options)


def train(cfg: TrainingRun | DictConfig, *, check_config=False, trace: TrainingTrace | None = None):
    check_training_environment(cfg)
    if cfg.train.get("trace") and not check_config and trace is None:
        with record_training(cfg) as trace:
            return _train(cfg, check_config=False, trace=trace)
    return _train(cfg, check_config=check_config, trace=trace)


def _train(cfg, *, check_config, trace):
    data, settings = cfg.dataset, cfg.train
    torch.manual_seed(settings.seed)
    dataset = get_dataset(data.name, data.num_frames, resolution=data.resolution, offset=data.offset)
    loader = training_loader(dataset if trace is None else trace.index_dataset(dataset), settings)
    print(f"Training loader: workers={loader.num_workers} prefetch={loader.prefetch_factor} "
          f"windows={len(dataset)}")
    if not len(loader) or settings.accumulation < 1:
        raise ValueError("Need at least one full batch and a positive accumulation count.")

    if check_config or cfg.get("results_path"):
        shape = probe_shape(cfg, dataset.resolution or dataset._spatial_shape)
    model = HierarchicalJEPA(cfg)
    if check_config:
        print(f"{len(dataset)} windows, {sum(p.numel() for p in model.parameters()):,} parameters")
        print(f"Frozen probe grid {shape}, {prod(shape)} features")
        return

    model.to(settings.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay,
                                  betas=(0.9, 0.95))
    updates = ceil(len(loader) / settings.accumulation)
    scheduler = CosineLRScheduler(
        optimizer, base_value=settings.lr, final_value=settings.min_lr,
        steps=updates * settings.num_epochs, warmup_steps=updates * settings.warmup_epochs,
        start_warmup_value=settings.min_lr,
    )
    output = Path(cfg.out_path)
    output.mkdir(parents=True, exist_ok=True)
    interval = settings.get("restart_every")
    if interval is not None and (type(interval) is not int or interval < 1):
        raise ValueError("train.restart_every must be a positive integer or null.")
    restart = output / "restart.pt"
    state = {}
    if interval and restart.is_file():
        # Keep RNG and sampler states on CPU. load_state_dict places parameters and
        # optimizer buffers on the current allocation's device.
        state = torch.load(restart, map_location="cpu", weights_only=True)
        if state["config"] != config_snapshot(cfg) or state["windows"] != dataset.index:
            raise ValueError(f"Configuration or training windows changed since {restart}.")
        evaluation = state["evaluation"]
        previous = previous_result(cfg.get("results_path"), evaluation["run_id"])
        if previous:
            if previous["status"] in ("completed", "collapsed"):
                print(f"Skipping finished run {evaluation['run_id']}")
                return
            for key, value in evaluation["totals"].items():
                evaluation["totals"][key] = max(value, float(previous[key]))
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        scheduler.load_state_dict(state["scheduler"])
        loader.generator.set_state(state["shuffle"])

    with training_run(cfg) as run:
        harness = EvaluationHarness(cfg, "hjepa", model, run=run, resume=state.get("evaluation"))
        with harness.training(optimizer, total_steps=updates * settings.num_epochs,
                              on_update=trace.update if trace is not None else None):
            if state:
                torch.set_rng_state(state["cpu_rng"])
                if state["cuda_rng"] is not None:
                    torch.cuda.set_rng_state(state["cuda_rng"], harness.device)
                print(f"Resuming {restart} after optimizer update {harness.steps}")
            _train_epochs(cfg, model, loader, optimizer, scheduler, output, harness, trace)


def _train_epochs(cfg, model, loader, optimizer, scheduler, output, harness, trace=None):
    settings = cfg.train
    interval = settings.get("restart_every")
    config = config_snapshot(cfg)

    def save_restart(shuffle_state):
        _save(output / "restart.pt", {
            "config": config, "windows": loader.dataset.index,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "evaluation": harness.state_dict(),
            "shuffle": shuffle_state, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(harness.device) if harness.device.type == "cuda" else None,
        })

    updates = ceil(len(loader) / settings.accumulation)
    first_epoch, completed = divmod(harness.steps, updates)
    for epoch in range(first_epoch, settings.num_epochs):
        harness.tracker.begin_epoch(epoch + 1)
        # Replay the epoch permutation, skipping indices before any HDF5 reads.
        shuffle_state = loader.generator.get_state()
        start = completed * settings.accumulation if epoch == first_epoch else 0
        remaining = loader
        if start:
            remaining = training_loader(loader.dataset, settings, resume_from=loader, start=start)
        if trace is not None:
            remaining = trace.batches(remaining, resumed=bool(start), completed_steps=harness.steps)
        batches = tqdm(remaining, initial=start, total=len(loader), desc=f"Epoch {epoch + 1}/{settings.num_epochs}")
        for i, batch in enumerate(batches, start):
            if i % settings.accumulation == 0:
                # The final update can contain fewer batches.
                group_size = min(settings.accumulation, len(loader) - i)
                optimizer.zero_grad(set_to_none=True)
            video = torch.cat((batch["context"], batch["target"]), dim=2).to(settings.device)
            if model.paired_seed is None:
                _, metrics = model(video)
            else:
                _, metrics = model(video, microbatch=epoch * len(loader) + i)
            if trace is not None:
                trace.record_crops(model.last_crop_starts)
            harness.tracker.observe(metrics, len(video))
            (metrics["loss"] / group_size).backward()
            if (i + 1) % settings.accumulation == 0 or i + 1 == len(loader):
                scheduler.step()
                optimizer.step()
                batches.set_postfix(loss=metrics["loss"].item())
                if interval and harness.steps % interval == 0 and i + 1 < len(loader):
                    save_restart(shuffle_state)

        harness.tracker.end_epoch(harness.steps)
        _save(output / "model.pt", {"config": config, "model": model.state_dict()})
        if interval:
            # The exhausted sampler now points to the next epoch, including before final probes.
            save_restart(loader.generator.get_state())


def main():
    # Only the original preset CLI needs Hydra. Standalone runs call train() directly.
    from physics_jepa.utils.hydra import compose

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    try:
        train(compose(args.config, args.overrides), check_config=args.check_config)
    except EnvironmentConfigError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
