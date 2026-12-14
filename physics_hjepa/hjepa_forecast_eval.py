"""Score direct latent forecasts against held-out physical state measurements."""

from collections import defaultdict
from functools import lru_cache
from time import perf_counter

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn.functional import interpolate
from torch.utils.data import Subset

from eval.collapse import record_channels
from .evaluation import (
    DEFAULT_KNN_NEIGHBORS, RANK_METRICS, embedding_geometry, probe_loader, score_probe_features,
    temporal_embedding_geometry,
)
from .pca_physics import measure_trajectory


OBSERVABLES = ("nematic_order", "enstrophy")


@lru_cache(maxsize=512)
def _physical_frames(shard, trajectory, start, num_frames, horizons, grid):
    end = start + num_frames - 1
    frames = np.array([end - 1, end, end + 1, *(end + h for h in horizons)])
    physical = measure_trajectory(shard, trajectory, frames, include_vorticity=True)
    scalar = np.column_stack((physical.nematic_order, physical.enstrophy))
    vorticity = interpolate(torch.from_numpy(physical.vorticity[1:3, None]), size=grid, mode="area")[:, 0].numpy()
    return scalar[:2], scalar[3:], vorticity[0], vorticity[1]


def _collect_split(model, dataset, device, settings, *, min_windows=1):
    loader = probe_loader(dataset, settings.batch_size, starts=settings.starts)
    if len(loader.dataset) < min_windows:
        raise ValueError(f"The {dataset.split} split has {len(loader.dataset)} probe windows. "
                         f"At least {min_windows} are required. Check evaluation.starts and dataset.offset.")
    sample_indices = loader.dataset.indices if isinstance(loader.dataset, Subset) else range(len(dataset))
    samples = iter(dataset.sample_key(index) for index in sample_indices)
    arrays = defaultdict(list)
    losses = defaultdict(float)
    count = 0
    inference_seconds = 0.0
    grids = []
    frame = min(15, model.num_frames - 1)

    for batch in loader:
        observed = batch["context"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        prediction = model.predict(observed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += perf_counter() - started

        if dataset.split in ("valid", "val"):
            grids.append(prediction.fine_states[:, frame].detach().to("cpu", torch.float32, copy=True).numpy())
        fine_targets, long_targets = model.encode_targets(batch["target"].to(device))
        size = observed.size(0)
        for name, loss in model.loss(prediction, fine_targets, long_targets).items():
            losses[name] += size * loss.item()
        count += size
        arrays["labels"].append(batch["physical_params"].numpy())
        future_fine = fine_targets.mean(dim=(-2, -1))
        for name, values in (
            ("fine_states", prediction.fine_states.mean(dim=(-2, -1))),
            ("block_states", prediction.block_states),
            ("pca/future_fine_states", future_fine),
            ("pca/future_block_states", model.encode_contiguous_blocks(future_fine)),
            ("fine_prediction", prediction.fine[:, -1]),
            ("fine_target", fine_targets[:, 0]),
            ("long_prediction", prediction.long),
            ("long_target", long_targets),
        ):
            arrays[name].append(values.float().cpu().numpy())

        keys = [next(samples) for _ in range(size)]
        frames = np.array([start for _, _, start in keys])[:, None] + np.arange(2 * model.num_frames)
        arrays["pca/frame_indices"].append(frames)
        arrays["pca/block_end_indices"].append(frames[:, model.window - 1::model.window])
        physical = [
            _physical_frames(dataset.data_dir / shard, trajectory, start, model.num_frames,
                             model.horizons, prediction.fine.shape[-2:])
            for shard, trajectory, start in keys
        ]
        for name, values in zip(("history", "future", "vorticity_last", "vorticity_target"), zip(*physical), strict=True):
            arrays[name].append(np.stack(values))
        arrays["sample_ids"].append(np.array([f"{shard}/{trajectory}/{start}" for shard, trajectory, start in keys]))

    # Validation makes a single pass, so release its HDF5 decode buffers between splits.
    dataset._close_all()
    metrics = {name: value / count for name, value in losses.items()}
    metrics.update(windows=count, inference_seconds_per_window=inference_seconds / count)
    arrays = {name: np.concatenate(parts) for name, parts in arrays.items()}
    arrays["level_1_mean_features"] = arrays["fine_states"].mean(axis=1)
    if grids:
        record_channels(metrics, arrays, grids, frame)
    for level, name in (("level_1", "fine_states"), ("long", "block_states")):
        states = arrays[name]
        geometry = embedding_geometry(states.mean(axis=1))
        metrics.update({f"{level}/mean_{key}": geometry[key] for key in (*RANK_METRICS, "rms_std")})
        if states.shape[1] > 1:
            temporal = temporal_embedding_geometry(states)
            metrics.update({f"{level}/temporal_{key}": temporal[key] for key in (*RANK_METRICS, "rms_std")})
    return metrics, arrays


def _decode(train_features, train_target, forecast_features, alpha):
    scale = StandardScaler().fit(train_features)
    readout = Ridge(alpha=alpha).fit(scale.transform(train_features), train_target)
    return readout.predict(scale.transform(forecast_features))


def _spatial_tokens(features):
    return np.moveaxis(features, 1, -1).reshape(-1, features.shape[1])


def _score_physics(train, evaluation, horizons, settings):
    history = train["history"].reshape(len(train["history"]), -1)
    eval_history = evaluation["history"].reshape(len(evaluation["history"]), -1)
    prediction = np.empty_like(evaluation["future"])
    autoregressive = np.empty_like(prediction)
    for index, _ in enumerate(horizons):
        train_future = train["future"][:, index]
        prediction[:, index] = _decode(train["long_target"][:, index], train_future,
                                       evaluation["long_prediction"][:, index], settings.readout_alpha)
        autoregressive[:, index] = LinearRegression().fit(history, train_future).predict(eval_history)

    truth = evaluation["future"]
    persistence = np.broadcast_to(evaluation["history"][:, -1:], truth.shape).copy()
    scale = StandardScaler().fit(train["future"].reshape(-1, len(OBSERVABLES))).scale_
    primary = [horizons.index(h) for h in settings.primary_horizons]
    metrics = {}
    for name, estimates in (("mse", prediction), ("persistence_mse", persistence), ("ar2_mse", autoregressive)):
        error = np.mean(((estimates - truth) / scale)**2, axis=0)
        metrics[f"physics/primary_{name}"] = float(error[primary].mean())
        for horizon, values in zip(horizons, error, strict=True):
            metrics.update({f"physics/h{horizon}/{observable}/{name}": float(value)
                            for observable, value in zip(OBSERVABLES, values, strict=True)})

    vorticity = _decode(_spatial_tokens(train["fine_target"]), train["vorticity_target"].ravel(),
                        _spatial_tokens(evaluation["fine_prediction"]), settings.readout_alpha)
    vorticity = vorticity.reshape(evaluation["vorticity_target"].shape)
    metrics["physics/h1/vorticity/mse"] = float(np.mean((vorticity - evaluation["vorticity_target"])**2))
    metrics["physics/h1/vorticity/persistence_mse"] = float(np.mean(
        (evaluation["vorticity_last"] - evaluation["vorticity_target"])**2))
    return metrics, {
        "physics/predicted": prediction, "physics/persistence": persistence, "physics/ar2": autoregressive,
        "physics/vorticity_prediction": vorticity, "physics/target_scale": scale,
    }


def _saved_arrays(values):
    return {name: value for name, value in values.items() if name not in ("fine_prediction", "fine_target")}


@torch.inference_mode()
def evaluate_forecast(trainer, model, datasets):
    """Fit readouts to train target encodings and score predictions on each held-out split."""
    model.eval()
    settings = trainer.cfg.tracking.evaluation
    n_neighbors = settings.get("n_neighbors", DEFAULT_KNN_NEIGHBORS)
    train_dataset = datasets[0]
    if train_dataset.split != "train" or any(
        dataset.split == "train" or dataset.data_dir.resolve() == train_dataset.data_dir.resolve()
        for dataset in datasets[1:]
    ):
        raise ValueError("Fit the probes on the training split and score them on separate held-out splits.")
    train_metrics, train = _collect_split(model, train_dataset, trainer.device, settings, min_windows=n_neighbors)
    metrics = {f"train_eval/{key}": value for key, value in train_metrics.items()}
    arrays = {f"train/{key}": value for key, value in _saved_arrays(train).items()}
    arrays.update(horizons=np.asarray(model.horizons), observables=np.asarray(OBSERVABLES),
                  parameters=np.asarray(datasets[0].physical_param_names))
    arrays["pca/block_encoding"] = np.asarray("learned" if model.history == "learned" else "mean")
    arrays["pca/observed_frames"] = np.asarray(model.num_frames)
    for dataset in datasets[1:]:
        split = "val" if dataset.split == "valid" else dataset.split
        split_metrics, evaluation = _collect_split(model, dataset, trainer.device, settings)
        physics, decoded = _score_physics(train, evaluation, model.horizons, settings)
        split_metrics.update(physics)
        scores, reference, fitted = score_probe_features(
            [train["level_1_mean_features"]], train["labels"],
            [evaluation["level_1_mean_features"]], evaluation["labels"], n_neighbors=n_neighbors,
            record_neighbors=True,
        )
        split_metrics["probe/knn/n_neighbors"] = n_neighbors
        split_metrics["probe/knn/n_train"] = len(train["labels"])
        for method in ("linear", "knn"):
            values = scores[0][method]
            key = f"probe/mean/level_1/{method}"
            split_metrics[f"{key}/mse_mean"] = float(np.mean(values))
            for parameter, error in zip(dataset.physical_param_names, values, strict=True):
                split_metrics[f"{key}/{parameter}_mse"] = float(error)
        for parameter, error in zip(dataset.physical_param_names, reference, strict=True):
            split_metrics[f"probe/train_mean/{parameter}_mse"] = float(error)
        metrics.update({f"{split}/{key}": value for key, value in split_metrics.items()})
        arrays.update({f"{split}/{key}": value for key, value in {**_saved_arrays(evaluation), **decoded}.items()})
        arrays.update({f"{split}/probe/mean/{key}": value for key, value in fitted.items()})
    return metrics, arrays
