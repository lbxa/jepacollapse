"""Export frozen Active Matter features in the format required by eval.score."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import h5py
import numpy as np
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


@torch.inference_mode()
def write_embeddings(model, cfg, encode_batches, device, output, *, check=None, predictor=None,
                     report_collapse=False, validation_stats=None):
    """Share train/validation encoding when probes and diagnostics coincide."""
    data = cfg.dataset
    if data.name != "active_matter":
        raise ValueError("The supplied probes require an active_matter checkpoint.")
    if output is not None:
        output = Path(output)
        if output.suffix != ".npz":
            raise ValueError("The embeddings output must end in .npz")
    model.requires_grad_(False).eval().to(device)
    hierarchy = cfg.model.get("levels")
    probe_level = len(hierarchy) if hierarchy else 1
    labels = score.reference(_data_dir(), data.num_frames, cache={}) if output is not None else None
    arrays = {"num_frames": data.num_frames}
    splits = score.SPLITS if output is not None else ("train", "val")
    for split in splits:
        # Cover every window in index order, without training noise or subsampling.
        dataset = get_dataset(data.name, data.num_frames, split=split, resolution=data.resolution, offset=1)
        ids = [f"{file}:{obj}:{start}" for file, obj, start in dataset.index]
        if labels is not None:
            score.check_ids(split, ids, labels[split])
            arrays[f"ids_{split}"] = np.asarray(ids)
            arrays[f"y_{split}"] = np.asarray([labels[split][key] for key in ids])
        diagnostics = check is not None and split in ("train", "val")
        measure_spread = split == "val" and (report_collapse or validation_stats is not None)
        if diagnostics and split == "val":
            check.windows(dataset.index, arrays["y_val"] if labels is not None else _validation_labels(dataset))

        features = defaultdict(list)
        forecasts = diagnostics and split == "val"
        batches = encode_batches(model, dataset, device, cfg.train.batch_size, forecasts, predictor)
        with tqdm(total=len(dataset), desc=split, unit="window") as progress:
            for batch in batches:
                for level, (states, forecast) in enumerate(batch, 1):
                    if level == probe_level or diagnostics or measure_spread:
                        # H-JEPA already learns a compact T,C,H,W grid. Keep every coordinate.
                        vector = states.flatten(1) if hierarchy else states.mean(dim=(1, 3, 4))
                        if level == probe_level:
                            check_embedding_dim(vector.size(1))
                        features[level].append(vector.cpu().numpy())
                    if forecasts:
                        check.observe(level, states.cpu().numpy(), forecast)
                progress.update(len(states))

        for level, rows in features.items():
            matrix = np.concatenate(rows)
            if level == probe_level:
                if matrix.ndim != 2 or len(matrix) != len(ids):
                    raise ValueError(f"Expected one feature vector per {split} window, got {matrix.shape}")
                if not np.isfinite(matrix).all():
                    raise ValueError(f"X_{split} contains NaN or inf")
                arrays[f"X_{split}"] = matrix
            if diagnostics:
                stats = check.embeddings(level, split, matrix)
            if measure_spread:
                if not diagnostics:
                    stats, _ = collapse.spectrum(matrix)
                if validation_stats is not None:
                    validation_stats[level] = stats
                if report_collapse:
                    print(f"Validation level {level}", stats)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output, **arrays)
    return output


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


def validation_scores(path):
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
