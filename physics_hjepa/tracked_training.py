"""Train a JEPA with checkpointed validation and W&B run artifacts."""

from collections import defaultdict
from contextlib import ExitStack
from copy import copy
from itertools import islice
from math import ceil, isfinite
import os
from pathlib import Path
import random
from time import perf_counter
from uuid import uuid4

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from eval.collapse import record_collapse
from .evaluation import DEFAULT_KNN_NEIGHBORS
from .run_artifacts import RunArtifacts
from .run_evaluation import evaluate_run
from physics_jepa.utils.model_utils import CosineLRScheduler


def _rank_zero(trainer, fn):
    """Surface evaluation and logging failures to all training ranks."""
    result = None
    exception = None
    status = [None]
    if trainer.rank == 0:
        try:
            result = fn()
        except Exception as exc:
            exception = exc
            status[0] = f"{type(exc).__name__}: {exc}"
    if trainer.world_size > 1:
        dist.broadcast_object_list(status, src=0)
    if exception is not None:
        raise exception
    if status[0] is not None:
        raise RuntimeError(status[0])
    return result


def _capture_rng(device, loss_fn=None):
    name, keys, position, gaussian, cached = np.random.get_state()
    states = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, gaussian, cached),
    }
    return states


def _restore_rng(rng, device, loss_fn=None):
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    random.setstate(rng["python"])
    name, keys, position, gaussian, cached = rng["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))


def _comparable_config(config):
    config = copy(config)
    for key in ("out_path", "cache_path", "dry_run"):
        config.pop(key, None)
    config["dataset"] = {key: val for key, val in config["dataset"].items() if key != "data_dir"}
    config["tracking"] = {
        key: val for key, val in config["tracking"].items() if key not in ("resume_from", "mode")
    }
    evaluation = config["tracking"]["evaluation"]
    config["tracking"]["evaluation"] = {"n_neighbors": DEFAULT_KNN_NEIGHBORS, **evaluation}
    return config


def _seed_epoch(loader, seed, epoch):
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)
    if loader.generator is not None:
        loader.generator.manual_seed(seed)
    if getattr(loader.sampler, "generator", None) is not None:
        loader.sampler.generator.manual_seed(seed)


def _peak_gpu_memory(trainer):
    """Return the highest allocated and reserved bytes on any training GPU."""
    device = trainer.device
    if device.type != "cuda":
        return 0, 0
    peaks = (torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device))
    if trainer.world_size > 1:
        peaks = torch.tensor(peaks, device=device)
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        return tuple(peaks.tolist())
    return peaks


def _train_epoch(trainer, models, loss_fn, optimizer, scheduler, params, progress, epoch, batches, publish):
    loader = trainer.train_loader
    cfg = trainer.train_cfg
    _seed_epoch(loader, cfg.seed + epoch * trainer.world_size + trainer.rank, epoch)
    for model in models:
        model.train()
    accumulation = trainer.set_up_gradient_accumulation()
    optimizer.zero_grad(set_to_none=True)
    terms = defaultdict(list)
    start = perf_counter()

    for index, batch in enumerate(islice(loader, batches)):
        group_size = min(accumulation, batches - (index // accumulation) * accumulation)
        update = (index + 1) % accumulation == 0 or index + 1 == batches
        with ExitStack() as stack:
            if not update:
                for model in models:
                    if isinstance(model, DistributedDataParallel):
                        stack.enter_context(model.no_sync())
            prediction, losses = trainer.step(batch, models, loss_fn, trainer.device)
            (losses["loss"] / group_size).backward()
        for name, loss in losses.items():
            terms[name].append(loss.detach())
        del prediction, losses
        if not update:
            continue

        limit = cfg.get("max_grad_norm")
        grad_norm = torch.nn.utils.clip_grad_norm_(params, limit if limit is not None else float("inf"), error_if_nonfinite=True)
        if scheduler is not None:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        values = torch.stack([torch.stack(items).mean() for items in terms.values()])
        if trainer.world_size > 1:
            dist.all_reduce(values)
            values.div_(trainer.world_size)
        metrics = {f"train/{name}": value for name, value in zip(terms, values.tolist(), strict=True)}
        prediction_losses = [value for name, value in metrics.items() if name.endswith("/repr_loss")]
        if prediction_losses:
            metrics["train/prediction_loss"] = sum(prediction_losses) / len(prediction_losses)
        examples = cfg.batch_size * group_size * trainer.world_size
        progress["updates"] += 1
        progress["train_examples"] += examples
        duration = perf_counter() - start
        progress["train_seconds"] += duration
        row = {
            **metrics,
            "optimizer_step": progress["updates"],
            "epoch": epoch,
            "train/examples_seen": progress["train_examples"],
            "train/lr": lr,
            "train/grad_norm": grad_norm.item(),
            "train/seconds": progress["train_seconds"],
            "train/windows_per_second": examples / duration,
        }
        if trainer.device.type == "cuda":
            row["system/peak_cuda_bytes_rank0"] = torch.cuda.max_memory_allocated(trainer.device)
        publish(row)
        terms.clear()
        start = perf_counter()


def train_tracked(trainer, *, check_gpu=False):
    """Run the same model entry points with a deterministic epoch recovery boundary."""
    started_at = perf_counter()
    cfg = trainer.cfg
    train_cfg, settings = trainer.train_cfg, cfg.tracking
    if cfg.dataset.name != "active_matter" or cfg.model.objective not in ("jepa", "hjepa"):
        raise ValueError("Tracked probe training supports JEPA and H-JEPA on Active Matter.")
    if trainer.is_iterable_dataset or train_cfg.get("seed") is None:
        raise ValueError("Tracked training needs an indexed dataset and a fixed train.seed.")
    if settings.validation_every < 1 or train_cfg.num_epochs < 1:
        raise ValueError("Set positive validation_every and num_epochs.")

    if settings.evaluation.get("course_at_end", False):
        from .course_evaluation import check_course_data

        _rank_zero(trainer, lambda: check_course_data(cfg, trainer.train_loader.dataset.data_dir.parents[1]))

    models, loss_fn = trainer.get_model_components()
    unwrapped = [model.module if isinstance(model, DistributedDataParallel) else model for model in models]
    params = [p for model in models for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=train_cfg.lr, weight_decay=train_cfg.get("weight_decay", 0.05), betas=(0.9, 0.95))
    batches = min(len(trainer.train_loader), train_cfg.get("steps", len(trainer.train_loader)))
    if batches < 1:
        raise ValueError("Tracked training requires at least one training batch per epoch.")
    accumulation = trainer.set_up_gradient_accumulation()
    updates_per_epoch = ceil(batches / accumulation)
    total_updates = train_cfg.num_epochs * updates_per_epoch
    scheduler = None
    if train_cfg.get("lr_scheduler") == "cosine":
        warmup = max(
            train_cfg.get("lr_scheduler_warmup_epochs", 0) * updates_per_epoch,
            ceil(train_cfg.get("lr_scheduler_warmup_steps", 0) / accumulation),
        )
        minimum = train_cfg.get("min_lr", 1e-6)
        scheduler = CosineLRScheduler(
            optimizer, base_value=train_cfg.lr, final_value=minimum,
            steps=total_updates, warmup_steps=warmup, start_warmup_value=minimum,
        )

    config = OmegaConf.to_container(cfg, resolve=True)
    progress = {"epoch": 0, "updates": 0, "train_examples": 0, "train_seconds": 0.0, "best_step": None, "best_score": None}
    if check_gpu:
        _train_epoch(
            trainer, models, loss_fn, optimizer, scheduler, params, progress, 1, min(accumulation, batches),
            lambda row: print(f"Preflight loss={row['train/loss']:.6g}", flush=True),
        )
        allocated, reserved = _peak_gpu_memory(trainer)
        print(f"One optimizer update took {progress['train_seconds']:.1f}s | "
              f"peak GPU memory {allocated / 2**30:.2f} GiB allocated, {reserved / 2**30:.2f} GiB reserved", flush=True)
        return models

    resume = None
    if settings.resume_from:
        resume = torch.load(Path(settings.resume_from) / "checkpoint.pt", map_location="cpu", weights_only=True)
        if resume["schema_version"] != 1 or resume["world_size"] != trainer.world_size:
            raise ValueError("Resume requires a compatible checkpoint and the original world size.")
        if _comparable_config(resume["config"]) != _comparable_config(config):
            raise ValueError("The resolved training configuration differs from the checkpoint.")
        progress.update({key: resume[key] for key in progress})
        for model, state in zip(unwrapped, resume["models"], strict=True):
            model.load_state_dict(state)
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        ids = [resume["run_id"]]
    else:
        ids = [(os.getenv("WANDB_RUN_ID") or uuid4().hex[:12]) if trainer.rank == 0 else None]
    if trainer.world_size > 1:
        dist.broadcast_object_list(ids, src=0)
    (run_id,) = ids
    if progress["epoch"] == train_cfg.num_epochs:
        print(f"Run {run_id} already completed {progress['updates']} optimizer updates.", flush=True)
        return models

    prior_compute = resume.get("compute", {}) if resume is not None else {}
    first_accounted_epoch = prior_compute.get("first_accounted_epoch", progress["epoch"] + 1)
    gpu_count = trainer.world_size if trainer.device.type == "cuda" else 0
    artifacts = _rank_zero(trainer, lambda: RunArtifacts(trainer, unwrapped, run_id, resume))
    if resume is not None:
        _restore_rng(resume["rng"][trainer.rank], trainer.device, loss_fn)
    else:
        random.seed(train_cfg.seed + trainer.rank)
        np.random.seed((train_cfg.seed + trainer.rank) % 2**32)
    trainer.updates = progress["updates"]
    datasets = [copy(loader.dataset) for loader in (trainer.train_loader, trainer.val_loader)]
    for dataset in datasets:
        dataset.noise_std = 0.0

    run_name = settings.get("name") or run_id
    last_report = float("-inf")

    def publish_update(row):
        nonlocal last_report
        artifacts.log(row)
        now = perf_counter()
        step = row["optimizer_step"]
        if now - last_report >= 15 or step % updates_per_epoch == 0:
            meter = tqdm.format_meter(
                n=step,
                total=total_updates,
                elapsed=progress["train_seconds"],
                prefix=f"{run_name} epoch {row['epoch']}/{train_cfg.num_epochs}",
                ascii=True,
                unit="step",
                postfix=f"loss={row['train/loss']:.4g}",
                bar_format="{l_bar}{bar:16}{r_bar}",
            )
            print(meter, flush=True)
            last_report = now

    exit_code = 1
    try:
        if trainer.rank == 0:
            print(f"{run_name} training from {progress['updates']}/{total_updates} optimizer steps", flush=True)
        for epoch in range(progress["epoch"] + 1, train_cfg.num_epochs + 1):
            _train_epoch(
                trainer, models, loss_fn, optimizer, scheduler, params, progress, epoch, batches,
                lambda row: _rank_zero(trainer, lambda: publish_update(row)),
            )
            trainer.updates = progress["updates"]
            progress["epoch"] = epoch
            final = epoch == train_cfg.num_epochs
            validate = epoch % settings.validation_every == 0 or final

            def validate_epoch():
                print(f"{run_name} validating epoch {epoch}/{train_cfg.num_epochs}", flush=True)
                devices = [torch.cuda.current_device()] if trainer.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.random.default_generator.manual_seed(train_cfg.seed)
                    if devices:
                        torch.cuda.manual_seed(train_cfg.seed)
                    evaluation_datasets = datasets
                    if final and hasattr(trainer, "test_dataset"):
                        evaluation_datasets = [*datasets, trainer.test_dataset]
                    metrics, arrays = evaluate_run(trainer, unwrapped, loss_fn, evaluation_datasets)
                    if cfg.model.objective == "hjepa" or "regular_jepa_source_sha256" in config:
                        forecast = config["model"].get("long_forecast", {})
                        record_collapse(metrics, arrays, flat=forecast.get("history") == "frames")
                    if final and settings.evaluation.get("course_at_end", False):
                        from .course_evaluation import (
                            CourseEncoder, export_archived_frames, export_embeddings, validation_metrics,
                        )

                        data = datasets[0].data_dir.parents[1]
                        submission = artifacts.bundle / "course-embeddings.npz"
                        if not export_archived_frames(config, arrays, data, submission):
                            encoder = CourseEncoder.from_weights(config, unwrapped[0].state_dict(), trainer.device)
                            export_embeddings(encoder, data, submission, batch_size=settings.evaluation.get("batch_size", 1))
                        metrics.update(validation_metrics(submission, data))
                metric = settings.selection_metric
                if metric not in metrics or not isfinite(metrics[metric]):
                    raise ValueError(f"Checkpoint selection needs a finite metric named {metric!r}.")
                score = metrics[metric]
                best = progress["best_score"] is None or score < progress["best_score"]
                if best:
                    progress.update(best_score=score, best_step=trainer.updates)
                artifacts.save_evaluation(trainer.updates, arrays)
                artifacts.log({"optimizer_step": trainer.updates, "epoch": epoch, **metrics})
                message = f"Epoch {epoch} step {trainer.updates} {metric}={score:.6g}"
                for pool in ("mean", "attention"):
                    key = f"val/collapse/level_1/{pool}/"
                    if key + "covariance_rank" in metrics:
                        message += (f" | L1 {pool} rank={metrics[key+'covariance_rank']:.3f}"
                                    f" spread={metrics[key+'rms_std']:.3g}")
                        if key + "pc1_fraction" in metrics:
                            message += f" PC1={metrics[key+'pc1_fraction']:.3%}"
                print(message, flush=True)
                return best

            best = _rank_zero(trainer, validate_epoch) if validate else False
            rng = [_capture_rng(trainer.device, loss_fn)]
            if trainer.world_size > 1:
                gathered = [None] * trainer.world_size
                dist.all_gather_object(gathered, rng[0])
                rng = gathered
            allocated, reserved = _peak_gpu_memory(trainer)

            def save_epoch():
                print(f"{run_name} saving checkpoint for epoch {epoch}/{train_cfg.num_epochs}", flush=True)
                elapsed = perf_counter() - started_at
                compute = {
                    "first_accounted_epoch": first_accounted_epoch,
                    "wall_seconds": prior_compute.get("wall_seconds", 0.0) + elapsed,
                    "gpu_seconds": prior_compute.get("gpu_seconds", 0.0) + elapsed * gpu_count,
                    "peak_gpu_allocated_bytes": max(prior_compute.get("peak_gpu_allocated_bytes", 0), allocated),
                    "peak_gpu_reserved_bytes": max(prior_compute.get("peak_gpu_reserved_bytes", 0), reserved),
                }
                artifacts.log({
                    "optimizer_step": trainer.updates,
                    "epoch": epoch,
                    "compute/first_accounted_epoch": first_accounted_epoch,
                    "compute/wall_hours": compute["wall_seconds"] / 3600,
                    "compute/gpu_hours": compute["gpu_seconds"] / 3600,
                    "compute/peak_gpu_allocated_gib": compute["peak_gpu_allocated_bytes"] / 2**30,
                    "compute/peak_gpu_reserved_gib": compute["peak_gpu_reserved_bytes"] / 2**30,
                })
                state = {
                    **progress,
                    "schema_version": 1,
                    "config": config,
                    "compute": compute,
                    "run_id": run_id,
                    "world_size": trainer.world_size,
                    "models": [model.state_dict() for model in unwrapped],
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "rng": rng,
                }
                artifacts.checkpoint(state, best=best, final=final)

            _rank_zero(trainer, save_epoch)
        exit_code = 0
        return models
    finally:
        if artifacts is not None:
            artifacts.finish(exit_code)
