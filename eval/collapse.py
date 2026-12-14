"""Frozen encoder diagnostics. All spectra use unscaled, column-centered observations."""

import re

import numpy as np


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
    prefix = "collapse/level_1/channels"
    metrics.update({f"{prefix}/{name}": value for name, value in stats.items()})
    arrays.update({f"{prefix}/{name}": value for name, value in values.items()})
    arrays[f"{prefix}/state_index"] = np.asarray(index)


def readouts(arrays, split, *, flat=False):
    """Yield observed vectors only. The flat model never feeds blocks into a second level."""
    for key in tuple(arrays.keys()):
        match = re.fullmatch(fr"{split}/level_(\d+)_(mean|attention)_features", key)
        if match:
            yield int(match[1]), match[2], arrays[key]
    if not flat and f"{split}/block_states" in arrays:
        yield 2, "mean", arrays[f"{split}/block_states"].mean(axis=1)
    if f"{split}/level_3_states" in arrays:
        yield 3, "mean", arrays[f"{split}/level_3_states"].mean(axis=1)


def record_collapse(metrics, arrays, *, flat=False):
    """Publish scalar histories and archive spectra plus train-fitted PCA for every readout."""
    bases = {}
    for split in ("train", "val", "test"):
        log_split = "train_eval" if split == "train" else split
        for level, pooling, x in readouts(arrays, split, flat=flat):
            key = f"collapse/level_{level}/{pooling}"
            stats, values = spectrum(x, fit=split == "train")
            if split == "train":
                bases[key] = values["center"], values["axes"]
            center, axes = bases[key]
            values["scores"] = (x - center) @ axes.T
            metrics.update({f"{log_split}/{key}/{name}": value for name, value in stats.items()})
            arrays.update({f"{split}/{key}/{name}": value for name, value in values.items()})
