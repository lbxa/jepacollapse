"""Export frozen Active Matter features in the format required by eval.score."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from physics_jepa.data import get_dataset
from . import collapse, score


def _data_dir():
    root = os.environ.get("THE_WELL_DATA_DIR")
    if not root:
        raise ValueError("Set THE_WELL_DATA_DIR to the directory containing active_matter.")
    return Path(root) / "active_matter"


def _validation_labels(dataset):
    """Read labels by name without opening the test split for a collapse check."""
    labels = {}
    for filename, _, _ in dataset.index:
        if filename not in labels:
            with h5py.File(dataset.data_dir / filename) as shard:
                labels[filename] = (float(shard["scalars/alpha"][()]), float(shard["scalars/zeta"][()]))
    return np.asarray([labels[name] for name, _, _ in dataset.index])


def window_batches(dataset, device, batch_size, forecasts):
    """Load complete windows for encoders whose features depend on the whole context."""
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        yield batch["context"].to(device), batch["target"].to(device) if forecasts else None


def check_embedding_dim(dim):
    if not 1 <= dim <= score.MAX_DIM:
        raise ValueError(f"Frozen embedding has {dim} features. The scorer accepts 1 to {score.MAX_DIM}. "
                         "Adjust the encoder's final grid before training.")


def write_embeddings(model, cfg, encode_batches, device, output, *, check=None, predictor=None,
                     report_collapse=False, validation_stats=None, lower_scores=None):
    """Share train/validation encoding when probes and diagnostics coincide."""
    if output is not None:
        output = Path(output)
        if output.suffix != ".npz":
            raise ValueError("The embeddings output must end in .npz")
    arrays = encode_embeddings(model, cfg, encode_batches, device, check=check, predictor=predictor,
                               report_collapse=report_collapse, validation_stats=validation_stats,
                               include_test=output is not None, lower_scores=lower_scores)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output, **arrays)
    return output


@torch.inference_mode()
def encode_embeddings(model, cfg, encode_batches, device, *, check=None, predictor=None,
                      report_collapse=False, validation_stats=None, include_test=False, lower_scores=None):
    """Keep train and validation arrays in memory. Only submission archives need test rows."""
    data = cfg.dataset
    if data.name != "active_matter":
        raise ValueError("The supplied probes require an active_matter checkpoint.")
    model.requires_grad_(False).eval().to(device)
    hierarchy = cfg.model.get("levels")
    probe_level = len(hierarchy) if hierarchy else 1
    labels = score.reference(_data_dir(), data.num_frames, cache={}) if include_test else None
    arrays = {"num_frames": data.num_frames}
    lower_train = {}
    splits = score.SPLITS if include_test else ("train", "val")
    for split in splits:
        # Cover every window in index order, without training noise or subsampling.
        dataset = get_dataset(data.name, data.num_frames, split=split, resolution=data.resolution, offset=1)
        ids = [f"{file}:{obj}:{start}" for file, obj, start in dataset.index]
        arrays[f"ids_{split}"] = np.asarray(ids)
        if labels is None:
            arrays[f"y_{split}"] = _validation_labels(dataset)
        else:
            score.check_ids(split, ids, labels[split])
            arrays[f"y_{split}"] = np.asarray([labels[split][key] for key in ids])
        diagnostics = check is not None and split in ("train", "val")
        probe_lower = lower_scores is not None and split != "test"
        measure_spread = split == "val" and (report_collapse or validation_stats is not None)
        if diagnostics and split == "val":
            check.windows(dataset.index, arrays["y_val"])

        features = defaultdict(list)
        forecasts = diagnostics and split == "val"
        batches = encode_batches(model, dataset, device, cfg.train.batch_size, forecasts, predictor)
        with tqdm(total=len(dataset), desc=split, unit="window") as progress:
            for batch in batches:
                for level, (states, forecast) in enumerate(batch, 1):
                    if level == probe_level or probe_lower or diagnostics or measure_spread:
                        # H-JEPA already learns a compact T,C,H,W grid. Keep every coordinate.
                        vector = states.flatten(1) if hierarchy else states.mean(dim=(1, 3, 4))
                        if level == probe_level or probe_lower:
                            check_embedding_dim(vector.size(1))
                        features[level].append(vector.cpu().numpy())
                    if forecasts:
                        check.observe(level, states.cpu().numpy(), forecast)
                progress.update(len(states))

        for level, rows in features.items():
            matrix = np.concatenate(rows)
            if level == probe_level or probe_lower:
                if matrix.ndim != 2 or len(matrix) != len(ids):
                    raise ValueError(f"Expected one feature vector per {split} window, got {matrix.shape}")
                if not np.isfinite(matrix).all():
                    raise ValueError(f"X_{split} contains NaN or inf")
            if level == probe_level:
                arrays[f"X_{split}"] = matrix
            elif probe_lower:
                if split == "train":
                    lower_train[level] = matrix
                else:
                    lower_scores[level] = frozen_scores(lower_train.pop(level), matrix,
                                                        arrays["y_train"], arrays["y_val"])
            if diagnostics:
                stats = check.embeddings(level, split, matrix)
            if measure_spread:
                if not diagnostics:
                    stats, _ = collapse.spectrum(matrix)
                if validation_stats is not None:
                    validation_stats[level] = stats
                if report_collapse:
                    print(f"Validation level {level}", stats)

    return arrays


def untrained_scores(arrays, *, full_grid=False):
    """Fit the probes at initialization without reading test data."""
    return frozen_scores(arrays["X_train"], arrays["X_val"], arrays["y_train"], arrays["y_val"],
                         full_grid=full_grid)


def frozen_scores(x_train, x_val, y_train, y_val, *, full_grid=True):
    """Tune each frozen readout independently and retain matched-k errors for both targets."""
    def standardize(train, val):
        train = np.asarray(train, dtype=np.float64)
        val = np.asarray(val, dtype=np.float64)
        scaler = StandardScaler().fit(train)
        return {"train": scaler.transform(train), "val": scaler.transform(val)}

    x, y = standardize(x_train, x_val), standardize(y_train, y_val)
    penalty, linear = score.probe(lambda p: Ridge(alpha=p), score.PENALTIES, x, y, "val")
    errors = {k: score.mse(KNeighborsRegressor(n_neighbors=k).fit(x["train"], y["train"]), x["val"], y["val"])
              for k in score.NEIGHBOURS}
    k = min(errors, key=lambda n: errors[n].mean())
    knn = errors[k]
    scores = {
        "linear_mse": float(linear.mean()), "linear_lambda": penalty,
        "linear_mse_alpha": float(linear[0]), "linear_mse_zeta": float(linear[1]),
        "knn_mse": float(knn.mean()), "knn_k": k,
        "knn_mse_alpha": float(knn[0]), "knn_mse_zeta": float(knn[1]),
        "mean_mse": float((linear.mean() + knn.mean()) / 2),
        **{f"knn_mse_k{n}": float(e.mean()) for n, e in errors.items()},
    }
    if not full_grid:
        return scores
    constant = np.square(y["val"]).mean(axis=0)
    return {
        **scores,
        "constant_mse": float(constant.mean()),
        "constant_mse_alpha": float(constant[0]), "constant_mse_zeta": float(constant[1]),
        **{f"knn_mse_k{n}_{target}": float(e[i]) for n, e in errors.items()
           for i, target in enumerate(("alpha", "zeta"))},
    }


def probe_scores(path, split):
    """Use the supplied scorer for both validation and explicit final evaluation."""
    shape, (penalty, linear), (k, knn) = score.score(path, _data_dir(), split=split)
    print(f"{split} linear MSE {linear.mean():.4f} (α {linear[0]:.4f}, ζ {linear[1]:.4f}, λ {penalty:g})")
    print(f"{split} kNN MSE {knn.mean():.4f} (α {knn[0]:.4f}, ζ {knn[1]:.4f}, k {k})")
    return shape, {
        "linear_mse_alpha": float(linear[0]), "linear_mse_zeta": float(linear[1]),
        "linear_mse": float(linear.mean()), "linear_lambda": float(penalty),
        "knn_mse_alpha": float(knn[0]), "knn_mse_zeta": float(knn[1]),
        "knn_mse": float(knn.mean()), "knn_k": int(k),
    }


def validation_scores(path, *, full_grid=False):
    if full_grid:
        # Verify the selected readout's archive with the official loader before scoring it.
        x, y, _ = score.load(path, _data_dir())
        return frozen_scores(x["train"], x["val"], y["train"], y["val"])
    return probe_scores(path, "val")[1]


def main(export, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, help="Default: embeddings.npz next to the checkpoint")
    parser.add_argument("--score", action="store_true", help="Run both validation probes on the saved file")
    args = parser.parse_args()
    path = export(args.checkpoint, args.device, output=args.output)
    print(f"Saved {path}")
    if args.score:
        validation_scores(path)
