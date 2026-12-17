"""Read a frozen reference-JEPA encoder four ways and write course-scorer files (E008).

Readouts of the encoder map (B, 128, 14, 14):
    mean   each channel's spatial mean (128 numbers), the reference readout
    stats  each channel's spatial mean and standard deviation (256 numbers)
Window lengths (the scorer's num_frames):
    16     one 16-frame clip per window
    32     the window's two consecutive 16-frame clips, read separately and averaged

WellDatasetForJEPA with 16 frames yields a context clip and the next 16 frames for every start frame t0, which is
exactly one 32-frame window, so both lengths come from the same items. ids and labels come from eval.score's
reference, so every file passes its checks.

    python -m eval.readouts <checkpoint> --out-dir <folder> [--name NAME]
    python -m eval.score <folder>/*.npz                 # validation; choose one file
    python -m eval.score --test <folder>/<chosen>.npz   # test once, for the chosen file only

<checkpoint> is one of:
    a folder holding ConvEncoder.pth and config.yaml (a harness snapshot);
    a ConvEncoder_<n>.pth saved by the trainer every save_every epochs, with config.yaml beside it
    (n counts from zero, so ConvEncoder_1.pth holds the weights after epoch 2);
    a restart.pt from the earlier repository's trainer.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from eval.embeddings import check_embedding_dim
from eval.score import check_ids, reference
from physics_jepa.data import WellDatasetForJEPA
from physics_jepa.model import get_model_and_loss_cnn
from regularizers.run_level import spatial_stats

CLIP = 16
WINDOWS = (16, 32)
READOUTS = ("mean", "stats")
SPLITS = {"train": "train", "val": "valid", "test": "test"}  # scorer split -> dataset folder


def load_encoder(checkpoint: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    if checkpoint.is_dir() or checkpoint.name.startswith("ConvEncoder_"):
        weights_file = checkpoint / "ConvEncoder.pth" if checkpoint.is_dir() else checkpoint
        weights = torch.load(weights_file, map_location="cpu", weights_only=True)
        config = OmegaConf.to_container(OmegaConf.load(weights_file.parent / "config.yaml"), resolve=True)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights, config = state["models"][0], state["config"]
    weights = {key.replace("module.", ""): value for key, value in weights.items()}
    if config["dataset"]["num_frames"] != CLIP:
        raise ValueError(f"Expected a {CLIP}-frame encoder, got {config['dataset']['num_frames']} frames.")
    encoder, _, _ = get_model_and_loss_cnn(config["model"]["dims"], config["model"]["num_res_blocks"], CLIP,
                                           in_chans=config["dataset"]["num_chans"])
    encoder.load_state_dict(weights)
    return encoder.requires_grad_(False).to(device).eval(), config


def readouts(feature_map: torch.Tensor) -> dict[str, torch.Tensor]:
    stats = spatial_stats(feature_map)
    return {"mean": stats[:, :feature_map.shape[1]], "stats": stats}


def check_output(split: str, ids: list[str], features: np.ndarray, expected: dict) -> None:
    """The checks eval.score and eval.embeddings apply: every expected window exactly once, one finite vector per
    window, and a dimension the scorer accepts."""
    check_ids(split, ids, expected)
    if features.ndim != 2 or len(features) != len(ids):
        raise ValueError(f"Expected one feature vector per {split} window, got {features.shape}")
    check_embedding_dim(features.shape[1])
    if not np.isfinite(features).all():
        raise ValueError(f"X_{split} contains NaN or inf")


@torch.no_grad()
def encode_split(encoder, dataset, windows_32: set[str], device, batch_size: int, workers: int) -> dict:
    """16-frame readouts of every item's context clip; 32-frame readouts (both clips averaged) for items whose
    32-frame window exists in the scorer's reference."""
    ids = [f"{file}:{obj}:{t0}" for file, obj, t0 in dataset.index]
    out = {(frames, name): [] for frames in WINDOWS for name in READOUTS}
    ids_32, start = [], 0
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers):
        batch_ids = ids[start:start + len(batch["context"])]
        start += len(batch_ids)
        first = readouts(encoder(batch["context"].to(device, non_blocking=True)))
        for name in READOUTS:
            out[(16, name)].append(first[name].cpu().numpy())
        keep = [i for i, sample in enumerate(batch_ids) if sample in windows_32]
        if keep:
            second = readouts(encoder(batch["target"][keep].to(device, non_blocking=True)))
            for name in READOUTS:
                out[(32, name)].append(((first[name][keep] + second[name]) / 2).cpu().numpy())
            ids_32 += [batch_ids[i] for i in keep]
    return {"ids_16": ids, "ids_32": ids_32, **{key: np.concatenate(parts) for key, parts in out.items()}}


def build_dataset(config: dict, data_dir: Path, folder: str) -> WellDatasetForJEPA:
    resolution = config["dataset"].get("resolution")
    return WellDatasetForJEPA(data_dir=data_dir, num_frames=CLIP, split=folder, stride=1, noise_std=0.0,
                              resolution=(resolution, resolution) if isinstance(resolution, int) else resolution)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", default="readout")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("THE_WELL_DATA_DIR", ".")) / "active_matter")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    expected = {frames: reference(args.data, frames) for frames in WINDOWS}
    encoder, config = load_encoder(args.checkpoint, device)

    files = {(frames, name): {"num_frames": np.int64(frames)} for frames in WINDOWS for name in READOUTS}
    for split, folder in SPLITS.items():
        dataset = build_dataset(config, args.data, folder)
        encoded = encode_split(encoder, dataset, set(expected[32][split]), device, args.batch_size, args.workers)
        for (frames, name), arrays in files.items():
            ids = encoded[f"ids_{frames}"]
            check_output(split, ids, encoded[(frames, name)], expected[frames][split])
            arrays.update({f"X_{split}": encoded[(frames, name)], f"ids_{split}": np.asarray(ids),
                           f"y_{split}": np.asarray([expected[frames][split][sample] for sample in ids])})
        print(f"{split}: {len(encoded['ids_16'])} windows of 16 frames, {len(encoded['ids_32'])} of 32", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for (frames, name), arrays in files.items():
        path = args.out_dir / f"{args.name}-f{frames}-{name}.npz"
        np.savez_compressed(path, **arrays)
        print(f"wrote {path} ({arrays['X_train'].shape[1]} features)")


if __name__ == "__main__":
    main()
