"""Measure the raw pooled embeddings of one or more JEPA checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np


def spread_metrics(embeddings):
    centered = embeddings.astype(np.float64) - embeddings.mean(axis=0, dtype=np.float64)
    channel_std = np.sqrt(np.mean(centered**2, axis=0))
    singular_values = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = singular_values**2
    covariance_spectrum = eigenvalues / len(embeddings)
    total = eigenvalues.sum()
    if total > 0:
        fractions = eigenvalues[eigenvalues > 0] / total
        rank = float(np.exp(-np.sum(fractions * np.log(fractions))))
        weights = singular_values[singular_values > 0] / singular_values.sum()
        rankme = float(np.exp(-np.sum(weights * np.log(weights))))
        pc1 = float(fractions.max())
    else:
        rank, rankme, pc1 = 0.0, 0.0, 0.0
    return {
        "validation_clips": len(embeddings),
        "channels": embeddings.shape[1],
        "raw_pooled_rms_spread": float(np.sqrt(np.mean(centered**2))),
        "channel_std_median": float(np.median(channel_std)),
        "channels_std_below_1e-3": int(np.count_nonzero(channel_std < 1e-3)),
        "channel_std": channel_std.tolist(),
        "effective_rank_covariance": rank,
        "effective_rank_singular_values": rankme,
        "pc1_variance_fraction": pc1,
        "centered_embedding_singular_values": singular_values.tolist(),
        "covariance_singular_values": covariance_spectrum.tolist(),
    }


def plot_spectra(results, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for result in results:
        covariance = np.asarray(result["covariance_singular_values"])
        rank = np.arange(1, len(covariance) + 1)
        positive = covariance > 0
        label = result["label"]
        if positive.any():
            axes[0].semilogy(rank[positive], covariance[positive], label=label)
            axes[1].semilogy(
                rank[positive], covariance[positive] / covariance.sum(), label=label,
            )
        else:
            axes[0].plot([], [], label=f"{label} (all zero)")
    for ax, title, ylabel in zip(
        axes, ("Absolute scale", "Share of total variance"),
        ("Covariance singular value", "Variance fraction"),
    ):
        ax.set(title=title, xlabel="Component index", ylabel=ylabel)
        ax.grid(True, alpha=0.25)
    axes[0].legend()
    fig.suptitle("Singular-value spectrum of pooled embeddings")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def shared_window_indices(keys, clip_frames, shared_frames):
    if clip_frames < 1 or shared_frames < clip_frames or shared_frames % clip_frames:
        raise ValueError("Shared frames must be a positive multiple of the native clip length.")
    by_trajectory = {}
    for index, (shard, trajectory, start) in enumerate(keys):
        by_trajectory.setdefault((shard, trajectory), {})[start] = index
    starts = range(0, shared_frames, clip_frames)
    return {
        key: [windows[start] for start in starts]
        for key, windows in by_trajectory.items()
        if all(start in windows for start in starts)
    }


def extract_shared_embeddings(encoder, cfg, device, shared_frames, batch_size, split, expected):
    import torch
    from physics_jepa.data import get_dataset

    clip_frames = cfg.dataset.num_frames
    dataset = get_dataset(
        dataset_name=cfg.dataset.name, num_frames=clip_frames, split=split,
        resolution=cfg.dataset.get("resolution"), offset=clip_frames, noise_std=0.0,
    )
    keys = (dataset.sample_key(i) for i in range(len(dataset))) if hasattr(dataset, "sample_key") else dataset.index
    windows = shared_window_indices(keys, clip_frames, shared_frames)
    if not windows:
        raise ValueError(f"No {split} trajectories cover the requested observation window.")
    identities = sorted(windows)
    if expected is not None and len(identities) != expected:
        raise ValueError(f"Expected {expected} {split} trajectories, found {len(identities)}.")
    features = []
    with torch.inference_mode():
        for key in identities:
            clips = windows[key]
            pooled = []
            for offset in range(0, len(clips), batch_size):
                inputs = torch.stack([dataset[index]["context"]
                                      for index in clips[offset:offset + batch_size]])
                encoded = encoder(inputs.to(device))
                pooled.append(encoded.float().flatten(2).mean(dim=-1).cpu().numpy())
            features.append(np.concatenate(pooled).mean(axis=0))
    return np.stack(features), identities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("latent_spread.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--label", action="append", help="Plot label, once per checkpoint")
    parser.add_argument("--plot", type=Path, help="Optional spectrum figure (requires matplotlib)")
    parser.add_argument("--shared-frames", type=int,
                        help="Use one vector per trajectory from its first N frames, with native clip lengths.")
    parser.add_argument("--split", choices=("train", "valid"), default="valid")
    parser.add_argument("--expect-trajectories", type=int, help="Require this many shared-window trajectories")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.shared_frames is not None and args.shared_frames < 1):
        parser.error("Batch size and shared frame count must be positive.")
    if args.label is not None and len(args.label) != len(args.checkpoint):
        parser.error("Supply one --label per checkpoint.")
    if args.expect_trajectories is not None and (args.expect_trajectories < 1 or args.shared_frames is None):
        parser.error("--expect-trajectories requires a positive count and --shared-frames.")

    import torch
    from omegaconf import OmegaConf
    from physics_jepa.utils.model_utils import ConvEncoder
    from evaluate_frozen_probes import extract_embeddings

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    reference = None
    reference_trajectories = None
    labels = args.label or [path.parent.name for path in args.checkpoint]
    for label, checkpoint in zip(labels, args.checkpoint):
        cfg = OmegaConf.load(checkpoint.with_name("config.yaml"))
        inputs = (cfg.dataset.name, cfg.dataset.num_frames, str(cfg.dataset.get("resolution")),
                  cfg.dataset.get("offset"), cfg.dataset.num_chans)
        if args.shared_frames is not None:
            inputs = (cfg.dataset.name, str(cfg.dataset.get("resolution")), cfg.dataset.num_chans)
        if reference is not None and inputs != reference:
            raise ValueError(f"Clip configuration differs for {checkpoint}.")
        reference = inputs

        encoder = ConvEncoder(
            dims=list(cfg.model.dims), num_res_blocks=list(cfg.model.num_res_blocks),
            num_frames=cfg.dataset.num_frames, in_chans=cfg.dataset.num_chans,
        )
        encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        encoder.to(device).eval().requires_grad_(False)
        if args.shared_frames is None:
            features, _ = extract_embeddings(encoder, cfg, args.split, device, args.batch_size, args.workers)
        else:
            features, trajectories = extract_shared_embeddings(
                encoder, cfg, device, args.shared_frames, args.batch_size, args.split, args.expect_trajectories,
            )
            if reference_trajectories is not None and trajectories != reference_trajectories:
                raise ValueError(f"The {args.split} trajectory identities differ for {checkpoint}.")
            reference_trajectories = trajectories
        if results and len(features) != results[0]["sample_count"]:
            raise ValueError(f"Clip count differs for {checkpoint}.")
        result = spread_metrics(features)
        result["sample_count"] = result["validation_clips"]
        if args.split != "valid":
            del result["validation_clips"]
        result.update(label=label, checkpoint=str(checkpoint.resolve()), split=args.split)
        results.append(result)
        if args.shared_frames is not None:
            results[-1].update(
                observation_frames=args.shared_frames, native_clip_frames=cfg.dataset.num_frames,
                **{f"{'validation' if args.split == 'valid' else 'train'}_trajectories": trajectories},
            )
        del encoder

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))
    print(f"Saved {args.output}")
    if args.plot is not None:
        plot_spectra(results, args.plot)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
