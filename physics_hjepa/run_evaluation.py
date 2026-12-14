"""Evaluate a trained JEPA and collect the arrays behind its run metrics."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from eval.collapse import record_channels
from .evaluation import (
    DEFAULT_KNN_NEIGHBORS, POOLING_METHODS, RANK_METRICS, _pool_states, embedding_geometry, probe_loader,
    score_probe_features, temporal_embedding_geometry,
)
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.hjepa_multihorizon import MultiHorizonJEPA


PARAMETERS = ("alpha", "zeta")


def _latent_forecasts(trainer, models, loss_fn, batch, probe_frames):
    context = batch["context"].to(trainer.device)
    target = batch["target"].to(trainer.device)
    if isinstance(models[0], HierarchicalJEPA):
        model = models[0]
        video = torch.cat((context, target), dim=2)
        forecasts, losses = model.forecast(video)
        observed = model.state_counts(probe_frames)
        pairs = []
        for level, count, (states, prediction, target) in zip(model.levels, observed, forecasts, strict=True):
            start = 0 if level.prediction_mode == "teacher_forced" else level.context - 1
            persistence = states[:, start:start + target.size(1)]
            pairs.append((states, states[:, :count], prediction, target, persistence))
        return pairs, losses

    if context.size(2) < 4:
        pad = (0, 0, 0, 0, 0, 4 - context.size(2))
        context, target = F.pad(context, pad), F.pad(target, pad)
    states, target, prediction, losses = trainer.forecast_batch(
        models, context, target, loss_fn, batch.get("physics_targets"),
    )
    return [tuple(x.unsqueeze(1) for x in (states, states, prediction, target, states))], losses


def _sample_ids(loader):
    subset = loader.dataset
    if isinstance(subset, torch.utils.data.Subset):
        keys = (subset.dataset.sample_key(i) for i in subset.indices)
    else:
        keys = (subset.sample_key(i) for i in range(len(subset)))
    return np.array([f"{shard}/{trajectory}/{start}" for shard, trajectory, start in keys])


@torch.inference_mode()
def _evaluate_split(trainer, models, loss_fn, dataset, settings):
    if dataset.physical_param_names != PARAMETERS:
        raise ValueError(f"Expected Active Matter targets {PARAMETERS}, got {dataset.physical_param_names}.")
    batch_size = settings.get("batch_size", trainer.train_cfg.batch_size)
    loader = probe_loader(dataset, batch_size, starts=settings.get("starts", [0]))
    poolings = settings.get("pooling", ["mean", "attention"])
    observed_frames = settings.get("probe_frames", dataset.num_frames)
    if isinstance(models[0], HierarchicalJEPA):
        if not 1 <= observed_frames <= 2 * dataset.num_frames:
            raise ValueError("evaluation.probe_frames must be within the observed H-JEPA clip.")
    elif observed_frames != trainer.context_frames:
        raise ValueError("evaluation.probe_frames must match the flat JEPA context length.")

    labels, batch_sizes, grids = [], [], []
    values, arrays = defaultdict(list), defaultdict(list)
    for batch in loader:
        pairs, losses = _latent_forecasts(trainer, models, loss_fn, batch, observed_frames)
        labels.append(batch["physical_params"].numpy())
        batch_sizes.append(len(labels[-1]))
        for name, value in losses.items():
            values[name].append(value.item())
        for level, (states, observed, prediction, target, persistence) in enumerate(pairs, start=1):
            key = f"level_{level}"
            if level == 1 and isinstance(models[0], HierarchicalJEPA) and dataset.split in ("val", "valid"):
                index = min(15, observed.shape[1] - 1)
                grids.append(observed[:, index].detach().to("cpu", torch.float32, copy=True).numpy())
            vectors = states.mean(dim=(-2, -1))
            arrays[f"{key}_state_vectors"].append(vectors.cpu().numpy())
            for name, estimate in (("prediction_mse", prediction), ("persistence_mse", persistence)):
                error = (estimate - target).square().flatten(1).mean(dim=1)
                arrays[f"{key}_{name}"].append(error.cpu().numpy())
            for pooling in poolings:
                arrays[f"{key}_{pooling}_features"].append(_pool_states(observed, pooling).cpu().numpy())
    if not labels:
        raise ValueError(f"No {dataset.split} windows selected. Check evaluation.starts and dataset.offset.")

    arrays = {key: np.concatenate(parts) for key, parts in arrays.items()}
    arrays.update(labels=np.concatenate(labels), sample_ids=_sample_ids(loader), batch_sizes=np.array(batch_sizes))
    metrics = {"windows": len(arrays["labels"])}
    if grids:
        record_channels(metrics, arrays, grids, index)
    for name, parts in values.items():
        arrays[f"batch_loss/{name}"] = np.array(parts)
        metrics[name] = float(np.average(parts, weights=batch_sizes))
    for level in range(1, len(pairs) + 1):
        key = f"level_{level}"
        vectors = arrays[f"{key}_state_vectors"]
        geometry = embedding_geometry(vectors.reshape(-1, vectors.shape[-1]))
        arrays[f"{key}_cumulative_variance"] = geometry.pop("cumulative_variance")
        metrics.update({f"{key}/{name}": value for name, value in geometry.items()})
        for name in ("prediction_mse", "persistence_mse"):
            metrics[f"{key}/{name}"] = float(arrays[f"{key}_{name}"].mean())
        persistence_mse = metrics[f"{key}/persistence_mse"]
        if persistence_mse > 0:
            metrics[f"{key}/persistence_gain"] = 1 - metrics[f"{key}/prediction_mse"] / persistence_mse
        if vectors.shape[1] > 1:
            temporal = temporal_embedding_geometry(vectors)
            metrics.update({f"{key}/temporal_{name}": temporal[name] for name in (*RANK_METRICS, "rms_std")})
        for pooling in poolings:
            features = arrays[f"{key}_{pooling}_features"]
            geometry = embedding_geometry(features)
            for name in (*RANK_METRICS, "participation_ratio", "rms_std"):
                metrics[f"{key}/{pooling}_{name}"] = geometry[name]
    metrics["prediction_mse"] = float(np.mean([
        metrics[f"level_{level}/prediction_mse"] for level in range(1, len(pairs) + 1)
    ]))
    for pooling in poolings:
        for name in (*RANK_METRICS, "rms_std"):
            metrics[f"readout/{pooling}_{name}"] = metrics[f"level_{len(pairs)}/{pooling}_{name}"]
    return metrics, arrays, len(pairs)


@torch.inference_mode()
def evaluate_run(trainer, models, loss_fn, datasets, *, split="val"):
    """Return metrics and numeric arrays from a fixed, clean train/evaluation sample."""
    if isinstance(models[0], MultiHorizonJEPA):
        from physics_hjepa.hjepa_forecast_eval import evaluate_forecast

        return evaluate_forecast(trainer, models[0], datasets)
    settings = trainer.cfg.tracking.evaluation
    n_neighbors = settings.get("n_neighbors", DEFAULT_KNN_NEIGHBORS)
    if not settings.pooling or any(name not in POOLING_METHODS for name in settings.pooling):
        raise ValueError("evaluation.pooling must list mean and/or attention.")
    for model in models:
        model.eval()
    train_metrics, train, levels = _evaluate_split(trainer, models, loss_fn, datasets[0], settings)
    eval_metrics, evaluation, _ = _evaluate_split(trainer, models, loss_fn, datasets[1], settings)
    metrics = {f"train_eval/{key}": value for key, value in train_metrics.items()}
    metrics.update({f"{split}/{key}": value for key, value in eval_metrics.items()})
    metrics[f"{split}/probe/knn/n_neighbors"] = n_neighbors
    arrays = {f"train/{key}": value for key, value in train.items()}
    arrays.update({f"{split}/{key}": value for key, value in evaluation.items()})
    arrays["parameters"] = np.asarray(PARAMETERS)

    for pooling in settings.pooling:
        keys = [f"level_{level}_{pooling}_features" for level in range(1, levels + 1)]
        scores, reference, fitted = score_probe_features(
            [train[key] for key in keys], train["labels"],
            [evaluation[key] for key in keys], evaluation["labels"],
            n_neighbors=n_neighbors,
        )
        prefix = f"{split}/probe/{pooling}"
        for result in scores:
            for method in ("linear", "knn"):
                key = f"{prefix}/level_{result['level']}/{method}"
                metrics[f"{key}/mse_mean"] = float(np.mean(result[method]))
                for parameter, error in zip(PARAMETERS, result[method], strict=True):
                    metrics[f"{key}/{parameter}_mse"] = error
        metrics.update({f"{split}/probe/train_mean/{name}_mse": mse for name, mse in zip(PARAMETERS, reference)})
        arrays.update({f"{split}/probe/{pooling}/{key}": value for key, value in fitted.items()})
    return metrics, arrays
