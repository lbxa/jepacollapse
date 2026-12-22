"""Screen optical-flow features for alpha and zeta on held-out Active Matter files."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np


FEATURES = ("median_speed", "p90_speed", "speed_iqr", "rms_speed")
TARGETS = ("alpha", "zeta")


def choose_field(path, requested):
    with h5py.File(path, "r") as shard:
        fields = [
            name for name, value in shard["t0_fields"].items()
            if isinstance(value, h5py.Dataset) and value.ndim == 4
        ]
    if requested in fields:
        return requested
    if requested is None:
        for name in ("concentration", "density"):
            if name in fields:
                return name
        if len(fields) == 1:
            return fields[0]
    raise ValueError(f"Choose --field from the scalar fields in {path.name}: {fields}")


def flow_features(pair, size):
    frames = np.stack([
        cv2.resize(frame.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        for frame in pair
    ])
    # Use the same intensity mapping for both frames to retain temporal changes.
    low, high = np.percentile(frames, [1, 99])
    if high <= low:
        return np.zeros(len(FEATURES))
    frames = np.clip((frames - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(
        frames[0], frames[1], None, 0.5, 3, 15, 3, 5, 1.2, 0,
    )
    # Exclude the edges, where displacement estimation is sensitive to padding.
    speed = np.linalg.norm(flow[8:-8, 8:-8], axis=-1)
    q25, median, q75, p90 = np.percentile(speed, [25, 50, 75, 90])
    return np.array([median, p90, q75 - q25, np.sqrt(np.mean(speed ** 2))])


def shard_paths(root, split):
    paths = sorted(path for path in (root / "data" / split).rglob("*")
                   if path.suffix.lower() in {".h5", ".hdf5"})
    if not paths:
        raise ValueError(f"No HDF5 files in {root / 'data' / split}")
    return paths


def clip_features(clip, size):
    return np.mean([flow_features(clip[i:i + 2], size) for i in range(3)], axis=0)


def extract(paths, field, args, rng, split):
    chosen = rng.choice(len(paths), min(len(paths), args.max_files), replace=False)
    features, labels = [], []
    for position, index in enumerate(sorted(chosen), start=1):
        with h5py.File(paths[index], "r") as shard:
            data = shard["t0_fields"][field]
            trajectory = rng.integers(data.shape[0])
            label = [np.asarray(shard["scalars"][target][()]).item() for target in TARGETS]
            if args.clips_per_trajectory is not None:
                # Match four-frame JEPA contexts with room for a four-frame target.
                starts = np.arange(0, data.shape[1] - 7, 4)
                if not len(starts):
                    raise ValueError(f"No four-frame context and target windows in {paths[index]}")
                positions = np.linspace(
                    0, len(starts) - 1, min(args.clips_per_trajectory, len(starts)), dtype=int,
                )
                for start in starts[positions]:
                    clip = data[trajectory, start:start + 4]
                    features.append(clip_features(clip, args.size))
                    labels.append(label)
            else:
                last_start = data.shape[1] - 1 - args.lag
                if last_start < 0:
                    raise ValueError(f"Requested frame lag exceeds the trajectory in {paths[index]}")
                starts = np.linspace(0, last_start, min(args.pairs, last_start + 1), dtype=int)
                pairs = [
                    flow_features(data[trajectory, [start, start + args.lag]], args.size)
                    for start in starts
                ]
                features.append(np.mean(pairs, axis=0))
                labels.append(label)
        if position % 10 == 0 or position == len(chosen):
            print(f"{split}: {position}/{len(chosen)} files", flush=True)
    return np.asarray(features), np.asarray(labels), len(chosen)


def predict(train_x, train_y, valid_x):
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1
    design = (train_x - mean) / scale
    # Standardized ridge with a fixed penalty and an unpenalized intercept.
    penalty = np.eye(design.shape[1])
    intercept = train_y.mean(axis=0)
    weights = np.linalg.solve(design.T @ design + penalty, design.T @ (train_y - intercept))
    return intercept + ((valid_x - mean) / scale) @ weights


def summarize(train_x, train_y, valid_x, valid_y):
    scale = train_y.std(axis=0)
    if np.any(scale == 0):
        raise ValueError("Both alpha and zeta must vary in the sampled training files.")
    mean = train_y.mean(axis=0)
    train_y = (train_y - mean) / scale
    valid_y = (valid_y - mean) / scale

    def mse(prediction):
        return dict(zip(TARGETS, np.mean((valid_y - prediction) ** 2, axis=0).tolist()))

    # Split at a threshold learned on train to test the proposed motion groups directly.
    cutoff = float(np.median(train_x[:, 0]))
    train_group = (train_x[:, :1] > cutoff).astype(float)
    valid_group = (valid_x[:, :1] > cutoff).astype(float)

    # Allow a nonlinear zeta baseline without fitting anything on validation.
    train_zeta = train_y[:, 1]
    valid_zeta = valid_y[:, 1]
    train_control = np.column_stack((train_zeta, train_zeta ** 2))
    valid_control = np.column_stack((valid_zeta, valid_zeta ** 2))
    baseline = predict(train_control, train_y[:, 0], valid_control)

    def conditional_error(train_feature, valid_feature):
        predicted = predict(
            np.column_stack((train_control, train_feature)), train_y[:, 0],
            np.column_stack((valid_control, valid_feature)),
        )
        return float(np.mean((valid_y[:, 0] - predicted) ** 2))

    return {
        "train_mean_baseline_mse": mse(train_y.mean(axis=0)),
        "motion_group_only_mse": mse(predict(train_group, train_y, valid_group)),
        "flow_features_only_mse": mse(predict(train_x, train_y, valid_x)),
        "alpha_conditional_mse": {
            "zeta_only": float(np.mean((valid_y[:, 0] - baseline) ** 2)),
            "zeta_plus_motion_group": conditional_error(train_group, valid_group),
            "zeta_plus_flow_features": conditional_error(train_x, valid_x),
        },
        "training_median_speed_cutoff": cutoff,
        "high_motion_examples": {"train": int(train_group.sum()), "valid": int(valid_group.sum())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="Active Matter directory containing data/train and data/valid")
    parser.add_argument("--output", type=Path, default=Path("flow_check_seed1.json"))
    parser.add_argument("--field", help="Scalar dataset under t0_fields")
    parser.add_argument("--max-files", type=int, default=64, help="Maximum sampled files per split")
    parser.add_argument("--pairs", type=int, default=4, help="Frame pairs per sampled trajectory")
    parser.add_argument("--clips-per-trajectory", type=int,
                        help="Enable four-frame clip mode and set its maximum clips per file")
    parser.add_argument("--lag", type=int, default=1, help="Simulation frame steps between each pair")
    parser.add_argument("--size", type=int, default=96, help="Square resolution for CPU optical flow")
    args = parser.parse_args()
    if min(args.max_files, args.pairs, args.lag) < 1 or args.size < 32:
        parser.error("Use positive file, pair, and lag counts and a size of at least 32.")
    if args.clips_per_trajectory is not None and args.clips_per_trajectory < 1:
        parser.error("--clips-per-trajectory must be positive.")

    cv2.setNumThreads(1)
    train_paths = shard_paths(args.dataset_dir, "train")
    valid_paths = shard_paths(args.dataset_dir, "valid")
    field = choose_field(train_paths[0], args.field)
    rng = np.random.default_rng(1)
    train_x, train_y, train_files = extract(train_paths, field, args, rng, "train")
    valid_x, valid_y, valid_files = extract(valid_paths, field, args, rng, "valid")
    clip_mode = args.clips_per_trajectory is not None
    result = {
        "seed": 1,
        "field": field,
        "resolution": args.size,
        "example_unit": "four_frame_context_clip" if clip_mode else "trajectory",
        "lag_frames": 1 if clip_mode else args.lag,
        "max_pairs_per_example": 3 if clip_mode else args.pairs,
        "max_clips_per_trajectory": args.clips_per_trajectory,
        "features": FEATURES,
        "files": {"train": train_files, "valid": valid_files},
        "examples": {"train": len(train_y), "valid": len(valid_y)},
        **summarize(train_x, train_y, valid_x, valid_y),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
