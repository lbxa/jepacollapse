"""Extract held-out Active Matter latent trajectories and render a 3D PCA video."""

import argparse
import json
from pathlib import Path

import numpy as np


def extract(args):
    import h5py
    import torch
    from omegaconf import OmegaConf
    from physics_jepa.data import get_dataset
    from physics_jepa.utils.model_utils import ConvEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = None
    latents = []
    for label, filename in args.checkpoint:
        path = Path(filename)
        cfg = OmegaConf.load(path.with_name("config.yaml"))
        if cfg.dataset.name != "active_matter" or cfg.dataset.num_frames != 4:
            raise ValueError(f"{label} must be a four-frame Active Matter checkpoint.")
        signature = (str(cfg.dataset.get("resolution")), cfg.dataset.get("offset"), cfg.dataset.num_chans)
        if reference is None:
            reference = signature
            dataset = get_dataset(
                dataset_name=cfg.dataset.name, num_frames=4, split="valid",
                resolution=cfg.dataset.get("resolution"), offset=cfg.dataset.get("offset"),
                noise_std=0.0,
            )
            # Select one trajectory from each of several distinct validation shards.
            groups = {}
            for index, (shard, trajectory, start) in enumerate(dataset.index):
                groups.setdefault(shard, {}).setdefault(trajectory, []).append((start, index))
            eligible = sorted(shard for shard, tracks in groups.items()
                              if any(len(track) >= 3 for track in tracks.values()))
            if not eligible:
                raise ValueError("No validation trajectories with at least three context clips.")
            rng = np.random.default_rng(1)
            selected = sorted(rng.choice(eligible, min(args.trajectories, len(eligible)), replace=False))
            tracks, names, concentrations = [], [], []
            for shard in selected:
                trajectories = groups[shard]
                trajectory = min(key for key, track in trajectories.items() if len(track) >= 3)
                track = sorted(trajectories[trajectory])
                with h5py.File(dataset.data_dir / shard, "r") as f:
                    alpha, zeta = (float(np.asarray(f["scalars"][k][()]).item())
                                   for k in ("alpha", "zeta"))
                    frames = [start + 3 for start, _ in track]
                    concentration = f["t0_fields"]["concentration"][trajectory, frames]
                tracks.append(track)
                names.append(f"α = {alpha:g}   ζ = {zeta:g}")
                concentrations.append(concentration)
        elif signature != reference:
            raise ValueError(f"{label} uses a different validation window configuration.")

        encoder = ConvEncoder(
            dims=list(cfg.model.dims), num_res_blocks=list(cfg.model.num_res_blocks),
            num_frames=4, in_chans=cfg.dataset.num_chans,
        )
        encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        encoder.to(device).eval()
        embeddings = []
        with torch.inference_mode():
            for track in tracks:
                blocks = []
                for i in range(0, len(track), args.batch_size):
                    items = [dataset[index]["context"] for _, index in track[i:i + args.batch_size]]
                    feature_map = encoder(torch.stack(items).to(device))
                    blocks.append(feature_map.float().flatten(2).mean(-1).cpu().numpy())
                embeddings.append(np.concatenate(blocks))
        latents.append(np.concatenate(embeddings))
        print(f"Extracted {label} on {len(tracks)} held-out trajectories", flush=True)

    lengths = [len(track) for track in tracks]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, labels=[label for label, _ in args.checkpoint],
        checkpoints=[path for _, path in args.checkpoint], names=names,
        shards=selected, lengths=lengths, frames=np.concatenate(concentrations),
        frame_indices=np.array([start + 3 for track in tracks for start, _ in track]),
        **{f"latent_{i}": latent for i, latent in enumerate(latents)},
    )
    print(f"Saved {args.output}", flush=True)


def project(embeddings, boundaries):
    centered = embeddings.astype(np.float64) - embeddings.mean(axis=0, dtype=np.float64)
    _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    total = variance.sum()
    fractions = variance / total if total else np.zeros_like(variance)
    coords = centered @ basis[:3].T
    coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))
    metrics = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        track = centered[start:end]
        velocities = np.diff(track, axis=0)
        lengths = np.linalg.norm(velocities, axis=1)
        weights = lengths[:-1] * lengths[1:]
        usable = weights > 0
        dots = np.sum(velocities[:-1] * velocities[1:], axis=1)
        metrics.append({
            "mean_step_l2": float(lengths.mean()),
            "mean_turning_cosine": float(np.clip(dots[usable] / weights[usable], -1, 1).mean())
            if usable.any() else None,
            "within_track_rms_spread": float(np.sqrt(np.mean((track - track.mean(axis=0))**2))),
        })
    return coords, np.pad(fractions[:3], (0, max(0, 3 - len(fractions)))), metrics


def render(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    with np.load(args.input, allow_pickle=False) as data:
        labels, names, shards = data["labels"], data["names"], data["shards"]
        checkpoints = data["checkpoints"]
        frames, frame_indices = data["frames"], data["frame_indices"]
        bounds = np.r_[0, np.cumsum(data["lengths"])]
        projections = [project(data[f"latent_{i}"], bounds) for i in range(len(labels))]

    # Fit each basis once over the same held-out clips. Use one axis scale per model.
    limits = [max(np.abs(coords).max(), 1e-8) * 1.08 for coords, _, _ in projections]
    lo, hi = np.percentile(frames, [1, 99])
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(16, 9), dpi=args.height // 9)
    grid = fig.add_gridspec(1, len(labels) + 1, left=.04, right=.98, bottom=.15, top=.81, wspace=.12)
    fig.text(.05, .90, "Active Matter | 3D latent trajectories", fontsize=23, weight="bold")
    status = fig.text(.05, .85, "", fontsize=13)
    fig.text(.05, .08, "PCA fit separately per checkpoint on the same validation clips. Axes show raw PCA scores.", fontsize=11)
    fig.text(.05, .053, "Color marks elapsed time within each trajectory. Turning cosine is measured in the full embedding.", fontsize=11)
    source = fig.add_subplot(grid[0, 0])
    source.set_title("Concentration")
    source.set_axis_off()
    picture = source.imshow(frames[0], cmap="viridis", vmin=lo, vmax=hi)
    axes = [fig.add_subplot(grid[0, i + 1], projection="3d") for i in range(len(labels))]
    cmap = plt.get_cmap("plasma")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-crf", "17", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(args.output), dpi=args.height // 9):
        for track, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            for i in range(start, end):
                relative = (i - start) / max(end - start - 1, 1)
                status.set_text(f"Validation trajectory {track + 1}/{len(names)}   ·   {names[track]}   ·   frame {frame_indices[i]}")
                picture.set_data(frames[i])
                for j, (ax, (coords, fractions, metrics)) in enumerate(zip(axes, projections)):
                    ax.clear()
                    xyz = coords[start:end]
                    ax.plot(*xyz.T, color="#b9c1cd", linewidth=1.1, alpha=.7)
                    ax.plot(*coords[start:i + 1].T, color="#5b2c83", linewidth=2)
                    ax.scatter(*coords[i], color=[cmap(relative)], edgecolor="black", s=46)
                    ax.set(xlim=(-limits[j], limits[j]), ylim=(-limits[j], limits[j]),
                           zlim=(-limits[j], limits[j]), xlabel=f"PC1 {fractions[0]:.0%}",
                           ylabel=f"PC2 {fractions[1]:.0%}", zlabel=f"PC3 {fractions[2]:.0%}")
                    ax.tick_params(labelsize=7, pad=0)
                    ax.view_init(elev=25, azim=-59)
                    ax.set_box_aspect((1, 1, 1))
                    turn = metrics[track]["mean_turning_cosine"]
                    angle = f"{turn:.2f}" if turn is not None else "n/a"
                    ax.set_title(f"{labels[j]}\nMean turning cosine: {angle}", fontsize=11)
                writer.grab_frame()
    plt.close(fig)
    summary = {
        "models": [
            {"label": str(label), "checkpoint": str(checkpoint),
             "top3_explained_variance": fractions.tolist(), "trajectories": metrics}
            for label, checkpoint, (_, fractions, metrics) in zip(labels, checkpoints, projections)
        ],
        "trajectories": [{"shard": str(shard), "parameters": str(name)}
                         for shard, name in zip(shards, names)],
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Saved {args.output} and {args.output.with_suffix('.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("extract")
    collect.add_argument("--checkpoint", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    collect.add_argument("--trajectories", type=int, default=3)
    collect.add_argument("--batch-size", type=int, default=8)
    collect.add_argument("--output", type=Path, default=Path("motion_pca_inputs.npz"))
    video = commands.add_parser("render")
    video.add_argument("input", type=Path)
    video.add_argument("--output", type=Path, default=Path("motion_pca.mp4"))
    video.add_argument("--height", type=int, choices=(1080, 2160), default=1080)
    video.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()
    if args.command == "extract":
        if min(args.trajectories, args.batch_size) < 1 or len(args.checkpoint) > 3:
            parser.error("Use positive sample counts and at most three checkpoints.")
        extract(args)
    else:
        if args.fps < 1:
            parser.error("--fps must be positive.")
        render(args)


if __name__ == "__main__":
    main()
