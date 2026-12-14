"""Frozen encoder diagnostics. All spectra use unscaled, column-centered observations."""

from collections import defaultdict
from math import isclose
import re

import numpy as np


def is_collapsed(stats):
    """Reject constant embeddings and variation confined to one direction."""
    return bool(stats["zero_spread"] or isclose(stats["covariance_rank"], 1.0))


def spectrum(features, *, fit=False):
    """Compute both entropy ranks. A constant matrix has zero rank and no PCA shares."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty matrix of frozen features.")
    # Subtract a reference first so identical features center to exact zero.
    centered = x - x[:1]
    offset = centered.mean(axis=0)
    centered -= offset
    if fit:
        _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    else:
        singular = np.linalg.svd(centered, compute_uv=False)
    power = singular**2
    total = power.sum()
    fractions = power / total if total else np.zeros_like(power)

    def entropy_rank(values):
        if not total:
            return 0.
        p = values[values > 0] / values.sum()
        return float(np.exp(-p @ np.log(p)))

    metrics = dict(singular_rank=entropy_rank(singular), covariance_rank=entropy_rank(power),
                   rms_std=float(np.sqrt(total / x.size)), zero_spread=int(not total))
    if total:
        metrics.update(pc1_fraction=float(fractions[0]), pc3_cumulative=float(fractions[:3].sum()),
                       components_90=int(np.searchsorted(fractions.cumsum(), .90) + 1))
    arrays = dict(singular_values=singular, explained_variance_ratio=fractions)
    if fit:
        arrays.update(center=x[0] + offset, axes=axes[:3].copy())
    return metrics, arrays


def embedding_statistics(train, val):
    """Validation distribution and spectrum, with PCA fitted exclusively on training rows."""
    x = np.asarray(val, dtype=np.float64)
    metrics, arrays = spectrum(x)
    n, d = x.shape
    norms = np.linalg.norm(x, axis=1)
    nonzero = norms > 0
    unit = x[nonzero] / norms[nonzero, None]
    cosines = (unit @ unit.T)[np.triu_indices(len(unit), 1)]

    centered = x - x[:1]
    centered -= centered.mean(axis=0)
    covariance = centered.T @ centered / n
    std = np.sqrt(covariance.diagonal())
    scale = np.outer(std, std)
    correlation = np.divide(covariance, scale, out=np.full_like(scale, np.nan), where=scale > 0)
    pairs = correlation[np.triu_indices(d, 1)]
    pairs = pairs[np.isfinite(pairs)]
    metrics.update(num_windows=n, embedding_dim=d, embedding_norm_mean=float(norms.mean()),
                   embedding_norm_std=float(norms.std()), dead_dim_fraction=float((std == 0).mean()))
    if cosines.size:
        metrics["mean_pairwise_cosine"] = float(cosines.mean())
    if pairs.size:
        metrics["mean_abs_offdiag_corr"] = float(np.abs(pairs).mean())
    if n > 1:
        metrics["relative_covariance_rank"] = metrics["covariance_rank"] / min(n - 1, d)

    _, basis = spectrum(train, fit=True)
    center, axes = basis["center"], basis["axes"]
    arrays.update(embedding_norm=norms, pairwise_cosine=cosines, std_per_dimension=std,
                  covariance_matrix=covariance, correlation_matrix=correlation,
                  center=center, axes=axes, scores=(x - center) @ axes.T)
    return metrics, arrays


def _covariance_rank(gram):
    """Entropy rank from the nonzero eigenvalues of a centered scatter or Gram matrix."""
    power = np.linalg.eigvalsh(gram)
    power = power[power > 0]
    if not power.size:
        return 0.0
    p = power / power.sum()
    return float(np.exp(-p @ np.log(p)))


def temporal_statistics(trajectories, stride):
    """Each trajectory maps original frame numbers to unique C,H,W states."""
    counts = defaultdict(int)
    cosine_sums = defaultdict(float)
    deltas = []
    means, weights = [], []
    squared_deviations = 0.0
    for trajectory in trajectories.values():
        times = np.array(sorted(trajectory))
        states = np.stack([trajectory[t] for t in times]).reshape(len(times), -1).astype(np.float64)
        means.append(states.mean(axis=0))
        weights.append(len(times))
        squared_deviations += np.square(states - means[-1]).sum()

        # Overlapping windows can interleave several stride phases. Match by time, not row.
        next_rows = np.searchsorted(times, times + stride)
        rows = np.flatnonzero(next_rows < len(times))
        rows = rows[times[next_rows[rows]] == times[rows] + stride]
        if rows.size:
            deltas.append(states[next_rows[rows]] - states[rows])

        norms = np.linalg.norm(states, axis=1)
        keep = norms > 0
        unit = states[keep] / norms[keep, None]
        left, right = np.triu_indices(len(unit), 1)
        lags = times[keep][right] - times[keep][left]
        cosines = (unit @ unit.T)[left, right]
        for lag in np.unique(lags):
            pairs = cosines[lags == lag]
            counts[lag] += pairs.size
            cosine_sums[lag] += pairs.sum()

    means = np.stack(means)
    center = np.average(means, axis=0, weights=weights)
    within = float(squared_deviations / (sum(weights) * means.shape[1]))
    between = float(np.average(np.square(means - center).mean(axis=1), weights=weights))
    metrics = dict(within_trajectory_variance=within, between_trajectory_variance=between)
    if within + between:
        metrics["temporal_variance_ratio"] = within / (within + between)
    if deltas:
        diff = np.concatenate(deltas)
        metrics["temporal_delta_rms"] = float(np.sqrt(np.square(diff).mean()))
        diff -= diff.mean(axis=0)
        # Use the smaller Gram matrix instead of a full covariance over flattened grids.
        gram = diff @ diff.T if len(diff) <= diff.shape[1] else diff.T @ diff
        metrics["temporal_effective_rank"] = _covariance_rank(gram)
    similarity = np.asarray([(lag, cosine_sums[lag] / counts[lag]) for lag in sorted(counts)])
    return metrics, similarity.reshape(-1, 2)


class GridStatistics:
    """Accumulate grid moments by batch and keep only one state per trajectory timestamp."""

    def __init__(self, offset, stride, *, sample_stride=None):
        self.offset, self.stride = offset, stride
        self.sample_stride = stride if sample_stride is None else sample_stride
        self.trajectories = defaultdict(dict)
        self.count = 0
        self.spatial_sum = 0.0
        self.prediction_sum = self.persistence_sum = self.elements = 0

    @staticmethod
    def _channels(x):
        return np.moveaxis(x, -3, -1).reshape(-1, x.shape[-3])

    def update(self, index, grids, forecast):
        for (filename, obj, start), window in zip(index, grids, strict=True):
            trajectory = self.trajectories[f"{filename}:{obj}"]
            for i, state in enumerate(window):
                timestamp = start + self.offset + i * self.sample_stride
                if timestamp not in trajectory:
                    trajectory[timestamp] = state.copy()

        # Center at a fixed reference before summing moments to preserve exact zero spread.
        x = np.asarray(grids, dtype=np.float64)
        if not self.count:
            self.origin = x[0].copy()
            self.total = np.zeros_like(self.origin)
            self.squares = np.zeros_like(self.origin)
            self.scatter = np.zeros((x.shape[2], x.shape[2]))
        self.count += len(x)
        self.spatial_sum += x.var(axis=(-2, -1)).sum()
        shifted = x - self.origin
        self.total += shifted.sum(axis=0)
        self.squares += np.square(shifted).sum(axis=0)
        rows = self._channels(shifted)
        self.scatter += rows.T @ rows
        if forecast is not None:
            prediction, target, last = forecast
            self.prediction_sum += (prediction - target).square().sum()
            self.persistence_sum += (last - target).square().sum()
            self.elements += target.numel()

    def finish(self):
        metrics, similarity = temporal_statistics(self.trajectories, self.stride)
        mean = self.total / self.count
        variance = np.maximum(self.squares / self.count - mean**2, 0)
        variance_map = variance.mean(axis=(0, 1))
        rows = self._channels(mean)
        centered = self.scatter - self.count * (rows.T @ rows)
        metrics.update(spatial_variance=float(self.spatial_sum / (self.count * np.prod(mean.shape[:2]))),
                       sample_variance_per_position=float(variance_map.mean()),
                       channel_effective_rank=_covariance_rank(centered))
        if self.elements:
            metrics["prediction_mse"] = float(self.prediction_sum) / self.elements
            metrics["persistence_mse"] = float(self.persistence_sum) / self.elements
            if metrics["persistence_mse"]:
                metrics["prediction_skill"] = 1 - metrics["prediction_mse"] / metrics["persistence_mse"]

        # Bound the saved grid sample. All unique states contribute to the metrics above.
        keys = sorted((name, t) for name, states in self.trajectories.items() for t in states)
        sample = [keys[i] for i in np.linspace(0, len(keys) - 1, min(len(keys), 64), dtype=int)]
        arrays = dict(temporal_similarity_by_lag=similarity, sample_variance_map=variance_map,
                      trajectory_ids=np.asarray([name for name, _ in sample]),
                      timestamps=np.asarray([t for _, t in sample]),
                      latent_states=np.stack([self.trajectories[name][t] for name, t in sample]))
        return metrics, arrays


class CollapseCheck:
    """Collect one aligned validation artifact across all levels of a frozen encoder."""

    def __init__(self, cfg, step):
        self.arrays = {"train/step": step}
        self.metrics = {}
        self.train = {}
        self.levels = {}
        offset, stride = 0, 1
        for number, level in enumerate(cfg.model.get("levels", []), 1):
            offset += (level.window - 1) * stride
            # Dense readouts include all offsets. Deltas still span one prediction step.
            sample_stride = stride if level.get("dense_readout") else None
            stride *= level.stride
            self.levels[number] = GridStatistics(offset, stride, sample_stride=sample_stride)
        if not self.levels:
            # JEPA emits one grid per context, with successive windows one frame apart.
            self.levels[1] = GridStatistics(cfg.dataset.num_frames - 1, 1)

    def windows(self, index, labels):
        self.index = index
        self.arrays["ids_val"] = np.asarray([f"{name}:{obj}:{t}" for name, obj, t in index])
        self.arrays["y_val"] = labels

    def observe(self, number, grids, forecast):
        level = self.levels[number]
        index = self.index[level.count:level.count + len(grids)]
        level.update(index, grids, forecast)

    def embeddings(self, number, split, matrix):
        if split == "train":
            self.train[number] = matrix
        else:
            stats, arrays = embedding_statistics(self.train.pop(number), matrix)
            self._record(number, stats, arrays)
            return stats

    def _record(self, number, metrics, arrays):
        self.metrics.update({f"collapse/level_{number}_{key}": value for key, value in metrics.items()})
        self.arrays.update({f"level_{number}/{key}": value for key, value in arrays.items()})

    def finish(self):
        for number, level in self.levels.items():
            if level.count != len(self.index):
                raise ValueError(f"Missing validation windows at level {number}")
            self._record(number, *level.finish())
        return self.metrics, self.arrays


def channel_rows(grids):
    """Remove the shared map at each pixel before comparing channel directions."""
    x = np.asarray(grids, dtype=np.float64)
    if x.ndim != 4 or min(x.shape) == 0:
        raise ValueError("Expected validation grids with shape [sample, channel, height, width].")
    centered = x - x[:1]
    centered -= centered.mean(axis=0)
    return np.moveaxis(centered, 1, -1).reshape(-1, x.shape[1])


def record_channels(metrics, arrays, grids, index):
    """Store a validation spectrum without retaining full spatial grids in the bundle."""
    stats, values = spectrum(channel_rows(np.concatenate(grids)))
    metrics.update({f"collapse/level_1_channels_{name}": value for name, value in stats.items()})
    prefix = "collapse/level_1/channels"
    arrays.update({f"{prefix}/{name}": value for name, value in values.items()})
    arrays[f"{prefix}/state_index"] = np.asarray(index)


def readouts(arrays, split, *, flat=False):
    """Yield observed vectors only. The flat model never feeds blocks into a second level."""
    for key in tuple(arrays.keys()):
        match = re.fullmatch(fr"{split}/level_(\d+)_(mean|attention)_features", key)
        if match:
            yield int(match[1]), match[2], arrays[key]
    if not flat and f"{split}/block_states" in arrays:
        states = arrays[f"{split}/block_states"]
        yield 2, "grid", states.reshape(len(states), -1)
    if f"{split}/level_3_states" in arrays:
        states = arrays[f"{split}/level_3_states"]
        yield 3, "grid", states.reshape(len(states), -1)


def record_collapse(metrics, arrays, *, flat=False):
    """Publish scalar histories and archive spectra plus train-fitted PCA for every readout."""
    bases = {}
    for split in ("train", "val", "test"):
        split_tag = "" if split == "val" else f"{split}_"
        for level, pooling, x in readouts(arrays, split, flat=flat):
            key = f"collapse/level_{level}/{pooling}"
            stats, values = spectrum(x, fit=split == "train")
            if split == "train":
                bases[key] = values["center"], values["axes"]
            center, axes = bases[key]
            values["scores"] = (x - center) @ axes.T
            pooling_tag = "" if pooling == "mean" else f"{pooling}_"
            prefix = f"collapse/level_{level}_{split_tag}{pooling_tag}"
            metrics.update({f"{prefix}{name}": value for name, value in stats.items()})
            arrays.update({f"{split}/{key}/{name}": value for name, value in values.items()})
