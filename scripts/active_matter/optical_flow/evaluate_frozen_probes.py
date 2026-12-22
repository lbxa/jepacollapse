"""Score a frozen active_matter JEPA encoder on the provided validation split."""

import argparse
import json
from pathlib import Path

import numpy as np


TARGETS = ("alpha", "zeta")
K_VALUES = (1, 5, 10, 20, 50)


def extract_embeddings(encoder, cfg, split, device, batch_size, workers):
    import h5py
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from physics_jepa.data import get_dataset

    dataset = get_dataset(
        dataset_name=cfg.dataset.name,
        num_frames=cfg.dataset.num_frames,
        split=split,
        resolution=cfg.dataset.get("resolution"),
        offset=cfg.dataset.get("offset"),
        noise_std=0.0,
    )

    # Read targets by HDF5 key so their order never depends on the loader.
    labels_by_file = {}
    for filename in dict.fromkeys(item[0] for item in dataset.index):
        with h5py.File(dataset.data_dir / filename, "r") as shard:
            labels_by_file[filename] = [
                np.asarray(shard["scalars"][target][()]).item() for target in TARGETS
            ]
    labels = np.asarray([labels_by_file[item[0]] for item in dataset.index], dtype=np.float64)

    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    features = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"Embed {split}"):
            encoded = encoder(batch["context"].to(device, non_blocking=True))
            # Average over spatial and any temporal axes. Keep the channels.
            pooled = encoded.float().reshape(encoded.shape[0], encoded.shape[1], -1).mean(-1)
            features.append(pooled.cpu().numpy())
    features = np.concatenate(features)
    if len(features) != len(labels) or not np.isfinite(features).all():
        raise ValueError(f"Invalid embeddings for {split}")
    return features, labels


def mse_by_target(expected, predicted):
    mse = np.mean(np.square(expected - predicted), axis=0)
    return {"alpha": float(mse[0]), "zeta": float(mse[1]), "mean": float(mse.mean())}


def score_probes(train_x, train_y, val_x, val_y):
    from sklearn.neighbors import NearestNeighbors

    means = train_y.mean(axis=0)
    scales = train_y.std(axis=0)
    if not np.isfinite(means).all() or not np.isfinite(scales).all() or np.any(scales == 0):
        raise ValueError("Expected finite, nonconstant training targets for alpha and zeta")
    train_y = (train_y - means) / scales
    val_y = (val_y - means) / scales

    # The intercept column makes least squares equivalent to fitting one affine layer by MSE.
    train_design = np.column_stack((train_x, np.ones(len(train_x))))
    val_design = np.column_stack((val_x, np.ones(len(val_x))))
    coefficients = np.linalg.lstsq(train_design, train_y, rcond=None)[0]

    candidates = [k for k in K_VALUES if k <= len(train_x)]
    neighbors = NearestNeighbors(n_neighbors=max(candidates), metric="euclidean").fit(train_x)
    indices = neighbors.kneighbors(val_x, return_distance=False)
    knn_scores = {
        k: mse_by_target(val_y, train_y[indices[:, :k]].mean(axis=1)) for k in candidates
    }
    best_k = min(candidates, key=lambda k: knn_scores[k]["mean"])

    return {
        "train_label_mean": dict(zip(TARGETS, means.tolist())),
        "train_label_std": dict(zip(TARGETS, scales.tolist())),
        "linear_validation_mse": mse_by_target(val_y, val_design @ coefficients),
        "knn_k": best_k,
        "knn_validation_mse": knn_scores[best_k],
        "knn_validation_mse_by_k": knn_scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    import torch
    from omegaconf import OmegaConf

    from physics_jepa.utils.model_utils import ConvEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(args.checkpoint.with_name("config.yaml"))
    encoder = ConvEncoder(
        dims=list(cfg.model.dims),
        num_res_blocks=list(cfg.model.num_res_blocks),
        num_frames=cfg.dataset.num_frames,
        in_chans=cfg.dataset.num_chans,
    )
    encoder.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    encoder.to(device).eval().requires_grad_(False)
    print(f"Evaluating {args.checkpoint} on {device}", flush=True)

    train_x, train_y = extract_embeddings(encoder, cfg, "train", device, args.batch_size, args.workers)
    val_x, val_y = extract_embeddings(encoder, cfg, "valid", device, args.batch_size, args.workers)
    results = {
        "checkpoint": str(args.checkpoint.resolve()),
        "embedding_readout": "mean over spatial and temporal axes of the context encoding",
        "train_windows": len(train_x),
        "validation_windows": len(val_x),
        **score_probes(train_x, train_y, val_x, val_y),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(results, indent=2, allow_nan=False)
    args.output.write_text(report + "\n")
    print(report, flush=True)
    print(f"Saved validation metrics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
