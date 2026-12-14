"""Decode frozen one-step H-JEPA forecasts on the Active Matter model grid."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from .hjepa_multihorizon import MultiHorizonJEPA
from .pca_checkpoints import load_checkpoint
from .pca_latents import _read_frames
from .pca_physics import measure_trajectory


class PeriodicPatches:
    """Extract and blend overlapping square patches centered on latent cells."""

    def __init__(self, resolution, cells):
        if cells < 2 or resolution % cells or (resolution // cells) % 2:
            raise ValueError("The field must have at least two latent cells per axis and an even stride.")
        self.resolution = resolution
        self.cells = cells
        stride = resolution // cells
        self.patch_size = 2 * stride
        offsets = np.arange(self.patch_size)
        indices = (np.arange(cells)[:, None] * stride + offsets - stride // 2) % resolution
        self.x = indices[:, None, :, None]
        self.y = indices[None, :, None, :]
        self.destinations = (self.x * resolution + self.y).ravel()
        taper = np.sin(np.pi * (offsets + 0.5) / self.patch_size) ** 2
        self.weights = taper[:, None] * taper[None, :]

    def extract(self, fields):
        return fields[..., self.x, self.y].reshape(-1, self.patch_size**2)

    def blend(self, patches):
        patches = patches.reshape(-1, self.cells, self.cells, self.patch_size, self.patch_size)
        fields = [np.bincount(
            self.destinations, weights=(frame * self.weights).ravel(), minlength=self.resolution**2,
        ) for frame in patches]
        return np.asarray(fields, dtype=np.float32).reshape(-1, self.resolution, self.resolution)


def _tokens(states):
    return np.moveaxis(states, 1, -1).reshape(-1, states.shape[1])


def decode_fields(train_states, train_fields, forecast, encoded_truth, alpha=1.0):
    """Fit one linear patch readout, then apply it to forecast and target latents."""
    cells = train_states.shape[-1]
    if train_states.shape[-2] != cells or train_fields.shape[-2] != train_fields.shape[-1]:
        raise ValueError("The readout expects square latent and simulation grids.")
    patches = PeriodicPatches(train_fields.shape[-1], cells)
    train_tokens = _tokens(train_states)
    scaler = StandardScaler().fit(train_tokens)
    readout = Ridge(alpha=alpha, solver="cholesky").fit(
        scaler.transform(train_tokens), patches.extract(train_fields),
    )
    return tuple(patches.blend(readout.predict(scaler.transform(_tokens(states))))
                 for states in (forecast, encoded_truth))


@dataclass(frozen=True)
class Sample:
    shard: Path
    trajectory: int
    frame: int
    length: float
    alpha: float
    zeta: float

    @property
    def identifier(self):
        return f"{self.shard.name}/{self.trajectory}/{self.frame}"


def _samples(root, split, observed_frames):
    directory = root / "data" / split
    samples = []
    for path in sorted((*directory.rglob("*.h5"), *directory.rglob("*.hdf5"))):
        with h5py.File(path, "r") as source:
            trajectories, frames = source["t0_fields/concentration"].shape[:2]
            if frames < 2 * observed_frames:
                continue
            length, alpha, zeta = (float(source[f"scalars/{key}"][()]) for key in ("L", "alpha", "zeta"))
            for trajectory in range(trajectories):
                samples.append(Sample(path, trajectory, observed_frames, length, alpha, zeta))
    if not samples:
        raise ValueError(f"No eligible trajectories in {directory}.")
    return samples


def _read_sample(sample, dataset_cfg, context):
    frames = np.arange(sample.frame - context, sample.frame + 1)
    with h5py.File(sample.shard, "r") as source:
        model_frames = _read_frames(source, sample.trajectory, frames, dataset_cfg)
    physical = measure_trajectory(sample.shard, sample.trajectory, frames[-2:], include_vorticity=True)
    vorticity = F.interpolate(
        torch.from_numpy(physical.vorticity[:, None]), size=model_frames.shape[-2:],
        mode="bilinear", align_corners=False,
    )[:, 0].numpy()
    return model_frames, vorticity


def last_step(model, frames):
    """The final spatial prediction depends only on the last fine context."""
    with model._autocast(frames):
        encoded = model.fine.encode(frames)
        forecast = model.fine.predict(encoded[:, :-1])
    return forecast[:, 0], encoded[:, -1]


@torch.inference_mode()
def _collect(model, samples, dataset_cfg, device, *, forecast, run_id):
    fields, persistence, targets, predictions = [], [], [], []
    for index, sample in enumerate(samples, start=1):
        frames, vorticity = _read_sample(sample, dataset_cfg, model.fine.context if forecast else 0)
        frames = frames.to(device, memory_format=torch.channels_last).unsqueeze(0)
        if forecast:
            estimate, encoded = last_step(model, frames)
            predictions.append(estimate[0].float().cpu().numpy())
            persistence.append(vorticity[0])
        else:
            with model._autocast(frames):
                encoded = model.fine.encode(frames)[:, 0]
        targets.append(encoded[0].float().cpu().numpy())
        fields.append(vorticity[-1])
        if index % 25 == 0 or index == len(samples):
            phase = "forecast" if forecast else "readout training"
            print(f"{run_id} {phase} {index}/{len(samples)}", flush=True)
    return tuple(np.asarray(values) for values in (targets, fields, persistence, predictions))


def evaluate(checkpoint_path, data_root, split, device, output_dir):
    checkpoint = load_checkpoint(checkpoint_path)
    cfg = OmegaConf.create(checkpoint["config"])
    if cfg.dataset.name != "active_matter" or cfg.dataset.resolution != 224 or cfg.dataset.get("target_gap", 0):
        raise ValueError("Expected an Active Matter checkpoint trained on the 224 × 224 model grid with zero target gap.")
    if device.type != "cuda":
        cfg.train.precision = "fp32"
    model = MultiHorizonJEPA(cfg).to(device).eval()
    (state,) = checkpoint["models"]
    model.load_state_dict(state)
    model.fine.encoder.to(memory_format=torch.channels_last)
    model.requires_grad_(False)

    train = _samples(data_root, "train", model.num_frames)
    held_out = _samples(data_root, split, model.num_frames)
    if {sample.shard.resolve() for sample in train} & {sample.shard.resolve() for sample in held_out}:
        raise ValueError("Readout training and scoring must use separate shards.")
    run_id = checkpoint["run_id"]
    train_states, train_truth, _, _ = _collect(model, train, cfg.dataset, device, forecast=False, run_id=run_id)
    test_states, truth, persistence, predicted = _collect(
        model, held_out, cfg.dataset, device, forecast=True, run_id=run_id,
    )
    ridge_alpha = float(cfg.tracking.evaluation.readout_alpha)
    field, reconstruction = decode_fields(train_states, train_truth, predicted, test_states, alpha=ridge_alpha)
    if field.shape != truth.shape or not np.isfinite(field).all() or not np.isfinite(reconstruction).all():
        raise ValueError("Dense forecasts must be finite and aligned to the physical target grid.")
    with checkpoint_path.open("rb") as source:
        checkpoint_hash = hashlib.file_digest(source, "sha256").hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{run_id}-{split}-step-{checkpoint['updates']}.npz"
    with output_path.with_suffix(".tmp").open("wb") as target:
        np.savez_compressed(
            target, truth=truth, persistence=persistence, forecast=field, reconstruction=reconstruction,
            sample_ids=np.asarray([sample.identifier for sample in held_out]),
            train_sample_ids=np.asarray([sample.identifier for sample in train]), split=split,
            parameters=np.asarray([(sample.alpha, sample.zeta) for sample in held_out]),
            domain_lengths=np.asarray([sample.length for sample in held_out]),
            run_id=run_id, mode=cfg.hierarchy_mode, seed=cfg.train.seed, step=checkpoint["updates"],
            checkpoint_sha256=checkpoint_hash, ridge_alpha=ridge_alpha, precision=cfg.train.precision,
            latent_grid=np.asarray(test_states.shape[-2:]),
        )
    output_path.with_suffix(".tmp").replace(output_path)
    print(output_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--data", required=True, type=Path, help="Active Matter root containing data/train and data/test.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for checkpoint_path in args.checkpoints:
        evaluate(checkpoint_path, args.data, args.split, torch.device(args.device), args.output)


if __name__ == "__main__":
    main()
