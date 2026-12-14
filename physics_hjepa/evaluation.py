"""Frozen JEPA regression probes and embedding diagnostics."""

from math import sqrt

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from physics_hjepa.hjepa import HierarchicalJEPA


POOLING_METHODS = ("mean", "attention")
DEFAULT_KNN_NEIGHBORS = 15
RANK_METRICS = ("effective_rank", "variance_effective_rank")


def probe_loader(dataset, batch_size, *, starts=None, first_per_shard=False):
    """Select fixed trajectory windows or use the entire split by default."""
    if starts is not None or first_per_shard:
        indices = [
            index
            for index, (_, trajectory, start) in enumerate(dataset.sample_key(i) for i in range(len(dataset)))
            if (starts is None or start in starts) and (trajectory == 0 or not first_per_shard)
        ]
        dataset = Subset(dataset, indices)
    return DataLoader(dataset, batch_size=batch_size)


def _pool_states(states, pooling):
    """Reduce time and spatial tokens to one vector per window."""
    if pooling == "mean":
        return states.mean(dim=(1, 3, 4))

    # Use the mean token as a query, with the frozen tokens as keys and values.
    tokens = states.permute(0, 1, 3, 4, 2).flatten(1, 3)
    query = tokens.mean(dim=1, keepdim=True)
    logits = (tokens * query).sum(dim=-1) / sqrt(tokens.size(-1))
    weights = logits.softmax(dim=1)
    return (tokens * weights.unsqueeze(-1)).sum(dim=1)


@torch.inference_mode()
def encode_probe_split(trainer, encoder, loader, *, pooling="mean"):
    """Pool each encoder level separately and collect the physical parameters."""
    if pooling not in POOLING_METHODS:
        raise ValueError(f"Expected pooling in {POOLING_METHODS}, got {pooling!r}.")
    encoder.eval()
    model = encoder.module if isinstance(encoder, DistributedDataParallel) else encoder
    features, labels = [], []
    for batch in loader:
        frames = batch["context"].to(trainer.device)
        if isinstance(model, HierarchicalJEPA):
            levels = model.encode(frames)
        else:
            levels = [trainer.encode_context(encoder, frames).unsqueeze(1)]
        features.append([_pool_states(level, pooling).cpu().numpy() for level in levels])
        labels.append(batch["physical_params"].cpu().numpy())
    if not features:
        raise ValueError("The probe loader contains no windows.")
    return [np.concatenate(level) for level in zip(*features, strict=True)], np.concatenate(labels)


def evaluate_probes(
    trainer, encoder, train_loader=None, val_loader=None, *,
    n_neighbors=DEFAULT_KNN_NEIGHBORS, geometry=False, pooling="mean",
):
    """Report per-parameter MSE at each level using training-only standardization."""
    batch_size = trainer.train_cfg.batch_size
    if train_loader is None:
        train_loader = probe_loader(trainer.train_loader.dataset, batch_size)
    if val_loader is None:
        val_loader = probe_loader(trainer.val_loader.dataset, batch_size)
    train_features, train_labels = encode_probe_split(trainer, encoder, train_loader, pooling=pooling)
    val_features, val_labels = encode_probe_split(trainer, encoder, val_loader, pooling=pooling)

    scores, reference, _ = score_probe_features(
        train_features, train_labels, val_features, val_labels, n_neighbors=n_neighbors, geometry=geometry,
    )
    return scores, reference


def score_probe_features(
    train_features, train_labels, val_features, val_labels, *, n_neighbors=DEFAULT_KNN_NEIGHBORS,
    geometry=False, record_neighbors=False,
):
    """Fit train-only probes and return their validation predictions and fitted statistics."""
    if not isinstance(n_neighbors, (int, np.integer)) or not 1 <= n_neighbors <= len(train_labels):
        raise ValueError(f"kNN needs an integer k between 1 and {len(train_labels)} training rows, got {n_neighbors}.")
    labels = StandardScaler().fit(train_labels)
    if (labels.var_ == 0).any():
        raise ValueError("Each physical parameter needs variation in the probe training split.")
    train_labels = labels.transform(train_labels)
    val_labels = labels.transform(val_labels)

    scores = []
    arrays = {
        "target_mean": labels.mean_,
        "target_scale": labels.scale_,
        "train_labels_zscore": train_labels,
        "eval_labels_zscore": val_labels,
    }
    for level, (train, val) in enumerate(zip(train_features, val_features, strict=True), start=1):
        scale = StandardScaler().fit(train)
        train_scaled, val_scaled = scale.transform(train), scale.transform(val)
        linear = LinearRegression().fit(train_scaled, train_labels)
        neighbors = KNeighborsRegressor(n_neighbors=n_neighbors).fit(train_scaled, train_labels)
        linear_prediction = linear.predict(val_scaled)
        if record_neighbors:
            indices = neighbors.kneighbors(val_scaled, return_distance=False)
            arrays[f"level_{level}_knn_indices"] = indices
            knn_prediction = train_labels[indices].mean(axis=1)
        else:
            knn_prediction = neighbors.predict(val_scaled)
        arrays.update({
            f"level_{level}_feature_mean": scale.mean_,
            f"level_{level}_feature_scale": scale.scale_,
            f"level_{level}_linear_coef": linear.coef_,
            f"level_{level}_linear_intercept": linear.intercept_,
            f"level_{level}_linear_prediction": linear_prediction,
            f"level_{level}_knn_prediction": knn_prediction,
        })
        result = {
            "level": level,
            "linear": mean_squared_error(val_labels, linear_prediction, multioutput="raw_values").tolist(),
            "knn": mean_squared_error(val_labels, knn_prediction, multioutput="raw_values").tolist(),
        }
        if geometry:
            stats = embedding_geometry(val)
            result.update({name: stats[name] for name in (*RANK_METRICS, "rms_std")})
        scores.append(result)
    return scores, np.square(val_labels).mean(axis=0).tolist(), arrays


@torch.inference_mode()
def embedding_geometry(features):
    """Measure effective rank from singular values and from covariance eigenvalues."""
    features = torch.as_tensor(features, dtype=torch.float64, device="cpu")
    if features.ndim != 2 or features.numel() == 0:
        raise ValueError("Expected a nonempty sample-by-feature embedding matrix.")

    # Shift before averaging so identical rows center to exact zeros.
    centered = features - features[:1]
    centered -= centered.mean(dim=0)
    spread = centered.square().mean().sqrt().item()
    if spread == 0:
        return {
            "effective_rank": 0.0,
            "variance_effective_rank": 0.0,
            "participation_ratio": 0.0,
            "rms_std": 0.0,
            "cumulative_variance": np.full(min(features.shape), np.nan),
        }

    singular_values = torch.linalg.svdvals(centered)
    weights = singular_values / singular_values.sum()
    variances = singular_values.square()
    variance_fractions = variances / variances.sum()
    return {
        "effective_rank": torch.special.entr(weights).sum().exp().item(),
        "variance_effective_rank": torch.special.entr(variance_fractions).sum().exp().item(),
        "participation_ratio": variance_fractions.square().sum().reciprocal().item(),
        "rms_std": spread,
        "cumulative_variance": variance_fractions.cumsum(0).numpy(),
    }


@torch.inference_mode()
def temporal_embedding_geometry(states):
    """Measure geometry of time-varying states after removing each window's mean."""
    states = torch.as_tensor(states, dtype=torch.float64, device="cpu")
    centered = states - states[:, :1]
    centered -= centered.mean(dim=1, keepdims=True)
    return embedding_geometry(centered.flatten(0, 1))


@torch.inference_mode()
def collapse_metrics(trainer, encoder, predictor, loader=None):
    """Measure JEPA context geometry and prediction error on fixed trajectory windows."""
    if loader is None:
        loader = trainer.val_loader
    encoder.eval()
    predictor.eval()
    features = []
    squared_error = 0.0
    elements = 0
    # DataLoader iterator construction can advance the CPU RNG.
    with torch.random.fork_rng(devices=[]):
        for batch in loader:
            context = trainer.encode_context(encoder, batch["context"].to(trainer.device))
            target = encoder(batch["target"].to(trainer.device))
            residual = predictor(context) - target
            features.append(context.mean(dim=(-2, -1)).cpu())
            squared_error += residual.square().sum().item()
            elements += residual.numel()

    if not features:
        raise ValueError("The collapse loader contains no windows.")
    features = torch.cat(features)
    return {
        "windows": len(features),
        "channels": features.shape[1],
        "prediction_mse": squared_error / elements,
        **embedding_geometry(features),
    }
