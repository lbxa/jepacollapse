"""Export observed-window embeddings and evaluate them with the course's score.py."""

from dataclasses import dataclass
from hashlib import file_digest
import importlib.util
from itertools import batched, groupby
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import h5py
import numpy as np
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from physics_jepa.utils.model_utils import ConvEncoder
from physics_hjepa.hjepa import _JepaLevel
from .pca_checkpoints import load_checkpoint
from .pca_latents import _bounded_cpu_convolutions, _read_frames


ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / "eval/score.py"
READOUTS = ("mean", "max", "extrema")
DEFAULT_DATA = Path(os.environ.get("THE_WELL_DATA_DIR") or ROOT) / "active_matter"


def course_scorer():
    # The distributed scorer caches its HDF5 manifest by frame count alone.
    # A fresh module keeps evaluations of different data roots independent.
    spec = importlib.util.spec_from_file_location("course_score", SCORER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def spatial_vectors(states, readout):
    """Reduce each observed grid independently, keeping channels separate."""
    if readout == "mean":
        return states.mean(dim=(-2, -1))
    if readout == "max":
        return states.amax(dim=(-2, -1))
    if readout == "extrema":
        return torch.cat((states.amin(dim=(-2, -1)), states.amax(dim=(-2, -1))), dim=-1)
    raise ValueError(f"Unknown encoder readout {readout!r}.")


def window_features(vectors, readout):
    """Turn [window, time, feature] vectors into one row per observed window."""
    if readout == "mean":
        return vectors.mean(axis=1)
    if readout == "max":
        return vectors.max(axis=1)
    if readout != "extrema":
        raise ValueError(f"Unknown encoder readout {readout!r}.")
    # Each half is one clip for the matched JEPA and 16 frames for H-JEPA.
    parts = []
    for block in np.array_split(vectors, min(2, vectors.shape[1]), axis=1):
        low, high = np.split(block, 2, axis=-1)
        parts.extend((low.min(axis=1), high.max(axis=1)))
    return np.concatenate(parts, axis=-1)


@dataclass
class CourseEncoder:
    model: torch.nn.Module
    dataset: DictConfig
    device: torch.device
    frames: int              # Actual number of observed frames per submission row
    unit: int                # Frames consumed per encoder call within that window
    offsets: np.ndarray      # Start of every encoder unit in the observed window
    padded_frames: int       # Temporal input size of a flat 3D encoder
    hierarchical: bool

    @classmethod
    def from_weights(cls, config, weights, device):
        cfg = OmegaConf.create(config)
        data, model = cfg.dataset, cfg.model
        if data.name != "active_matter":
            raise ValueError("Course scoring requires an Active Matter checkpoint.")
        context = data.get("context_frames", data.num_frames)
        frames = cfg.tracking.evaluation.get("probe_frames", context)
        dims, blocks = list(model.dims), list(model.num_res_blocks)
        hierarchical = model.objective == "hjepa"
        padded = 0
        if hierarchical:
            encoder = _JepaLevel(model.levels[0], data.num_chans, dims, blocks, cfg)
            # Both generations of H-JEPA probe the first level directly.
            prefix = "fine.encoder." if "long_forecast" in model else "levels.0.encoder."
            encoder.encoder.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
            unit = encoder.window
            offsets = np.arange(0, frames - unit + 1, encoder.stride)
        elif model.objective == "jepa":
            unit = context
            if frames != unit and not (cfg.get("regular_jepa_source_sha256") and frames == 2 * unit):
                raise ValueError(f"No frozen readout is defined for {frames} observed frames and {unit}-frame clips.")
            padded = max(4, data.num_frames)
            encoder = ConvEncoder(in_chans=data.num_chans, dims=dims, num_res_blocks=blocks, num_frames=padded)
            encoder.load_state_dict(weights)
            offsets = np.arange(0, frames, unit)
        else:
            raise ValueError(f"Unsupported course encoder objective {model.objective!r}.")
        if not len(offsets) or frames < 1:
            raise ValueError("The observed window must contain at least one encoder unit.")
        device = torch.device(device)
        encoder.to(device).eval().requires_grad_(False)
        if device.type == "cpu":
            _bounded_cpu_convolutions(encoder)
        return cls(encoder, data, device, frames, unit, offsets, padded, hierarchical)

    @torch.inference_mode()
    def unit_maps(self, file, obj, unique, batch_size):
        """Yield frozen grids for sorted, distinct observed clip starts."""
        previous_first = previous_end = 0
        raw = None
        for batch in batched(unique, batch_size):
            first, end = batch[0], batch[-1] + self.unit
            tail = _read_frames(file, obj, np.arange(max(first, previous_end), end), self.dataset)
            if raw is not None and first < previous_end:
                raw = torch.cat((raw[first - previous_first:], tail))
            else:
                raw = tail
            previous_first, previous_end = first, end
            positions = np.asarray(batch) - first
            if self.hierarchical and self.model.encoder_frames is None:
                frames = raw[positions].to(self.device, memory_format=torch.channels_last)
                states = self.model.encoder(frames)
            else:
                clips = torch.stack([raw[i:i + self.unit] for i in positions]).to(self.device)
                if self.hierarchical:
                    states = self.model.encode(clips)[:, 0]
                else:
                    clips = clips.transpose(1, 2).contiguous()
                    if self.padded_frames > self.unit:
                        clips = F.pad(clips, (0, 0, 0, 0, self.padded_frames - self.unit, 0))
                    states = self.model(clips)
            yield states.float()

    @torch.inference_mode()
    def trajectory(self, file, obj, starts, batch_size, *, readout="mean"):
        # Overlapping windows share the same frozen grids. Reduce each batch
        # before moving to the next one to bound memory on long trajectories.
        indices = np.asarray(starts)[:, None] + self.offsets
        unique, inverse = np.unique(indices, return_inverse=True)
        vectors = []
        for states in self.unit_maps(file, obj, unique, batch_size):
            vectors.append(spatial_vectors(states, readout).cpu().numpy())
        ordered = np.concatenate(vectors)[inverse.reshape(indices.shape)]
        return window_features(ordered, readout)


def _manifest(grader, data, frames):
    reference = grader.reference(data, frames)
    if len(reference["train"]) < max(grader.NEIGHBOURS):
        raise ValueError(f"Found {len(reference['train'])} training windows. "
                         f"The course kNN grid requires at least {max(grader.NEIGHBOURS)}.")
    return reference


def check_course_data(cfg, data):
    """Check the scorer and all required splits before allocating training time."""
    grader = course_scorer()
    frames = cfg.tracking.evaluation.get("probe_frames", cfg.dataset.get("context_frames", cfg.dataset.num_frames))
    if cfg.model.dims[-1] > grader.MAX_DIM:
        raise ValueError(f"The course accepts at most {grader.MAX_DIM} embedding dimensions.")
    splits = _manifest(grader, data, frames)
    counts = ", ".join(f"{len(ids):,} {split}" for split, ids in splits.items())
    print(f"Course evaluation expects {counts} windows at {frames} observed frames.", flush=True)


def _save_checked(grader, arrays, data, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / "embeddings.npz"
        np.savez(path, **arrays)
        grader.load(path, data)
        path.replace(output)


def export_embeddings(encoder, data, output, *, batch_size=1, readout="mean", shard_cache=None):
    """Write a complete checked NPZ. An optional cache must be unique to the encoder and readout."""
    if batch_size < 1:
        raise ValueError("Embedding batch size must be positive.")
    data = Path(data)
    grader = course_scorer()
    reference = _manifest(grader, data, encoder.frames)
    arrays = {"num_frames": np.int64(encoder.frames)}
    total = sum(map(len, reference.values()))
    completed = computed = 0
    start = monotonic()
    for split in grader.SPLITS:
        folder = data / "data" / grader.FOLDERS[split]
        paths = [*folder.rglob("*.h5"), *folder.rglob("*.hdf5")]
        shards = {p.name: p for p in paths}
        if len(shards) != len(paths):
            raise ValueError(f"Duplicate HDF5 basenames in {folder} make course IDs ambiguous.")
        ids = list(reference[split])
        features = []
        print(f"Encoding {len(ids):,} {split} windows ({encoder.frames} observed frames)", flush=True)
        for index, (shard, rows) in enumerate(groupby(ids, lambda i: i.rsplit(":", 2)[0]), 1):
            shard_ids = list(rows)
            saved = shard_cache / split / f"{shard}.npz" if shard_cache is not None else None
            cached = saved is not None and saved.exists()
            if cached:
                with np.load(saved, allow_pickle=False) as cache:
                    np.testing.assert_array_equal(cache["ids"], shard_ids)
                    vectors = cache["features"]
            else:
                chunks = []
                with h5py.File(shards[shard], "r") as file:
                    for obj, group in groupby(shard_ids, lambda i: int(i.rsplit(":", 2)[1])):
                        starts = [int(i.rsplit(":", 1)[1]) for i in group]
                        chunks.append(encoder.trajectory(file, obj, starts, batch_size, readout=readout))
                vectors = np.concatenate(chunks)
                computed += len(shard_ids)
            if vectors.ndim != 2 or len(vectors) != len(shard_ids) or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid frozen features for {shard}")
            if saved is not None and not cached:
                saved.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=saved.parent) as temporary:
                    pending = Path(temporary) / "shard.npz"
                    np.savez(pending, ids=shard_ids, features=vectors)
                    pending.replace(saved)
            features.append(vectors)
            completed += len(shard_ids)
            if index == 1 or index % 5 == 0 or index == len(shards):
                rate = computed / max(monotonic() - start, 1e-6)
                timing = (f"{rate:.2f} windows/s, {(total-completed)/rate/60:.1f} min remaining"
                          if rate else "using saved features")
                print(f"  {split} shard {index}/{len(shards)} · {completed:,}/{total:,} · {timing}", flush=True)
        arrays[f"X_{split}"] = np.concatenate(features)
        arrays[f"ids_{split}"] = np.asarray(ids)
        arrays[f"y_{split}"] = np.asarray([reference[split][i] for i in ids])
    _save_checked(grader, arrays, data, output)


def export_archived_frames(config, snapshot, data, output):
    """Reuse per-frame encoder outputs only when they cover every observed window."""
    cfg = OmegaConf.create(config)
    frames = cfg.dataset.num_frames
    if (cfg.model.objective != "hjepa" or "long_forecast" not in cfg.model
            or cfg.dataset.get("target_gap", 0) != 0 or cfg.tracking.evaluation.get("probe_frames", frames) != frames):
        return False
    fine = cfg.model.levels[0]
    if (fine.get("encoder"), fine.window, fine.stride) != ("frame_cnn", 1, 1):
        return False
    grader = course_scorer()
    required = ("sample_ids", "labels", "fine_states", "pca/future_fine_states", "pca/frame_indices")
    if any(f"{s}/{key}" not in snapshot for s in grader.SPLITS for key in required):
        return False
    reference = _manifest(grader, data, frames)
    arrays = {"num_frames": np.int64(frames)}
    for split, expected in reference.items():
        ids = list(expected)
        samples = snapshot[f"{split}/sample_ids"].tolist()
        rows = {sample: row for row, sample in enumerate(samples)}
        if len(rows) != len(samples):
            raise ValueError(f"Duplicate sampled windows in the {split} frame archive.")
        timing = snapshot[f"{split}/pca/frame_indices"]
        starts = np.array([int(i.rsplit("/", 1)[1]) for i in samples])
        if not np.array_equal(timing, starts[:, None] + np.arange(2 * frames)):
            raise ValueError(f"Inconsistent frame timestamps in the {split} archive.")
        # These are timestamped, independently encoded frames from the same L1
        # encoder on both halves of the saved clip. Forecasts are never inputs.
        observed = snapshot[f"{split}/fine_states"]
        subsequent = snapshot[f"{split}/pca/future_fine_states"]
        if observed.ndim != 3 or observed.shape[:2] != (len(rows), frames) or subsequent.shape != observed.shape:
            raise ValueError(f"Inconsistent frozen frame features in the {split} archive.")
        vectors = np.concatenate((observed, subsequent), axis=1)
        labels = snapshot[f"{split}/labels"]
        features, targets = [], []
        for sample in ids:
            shard, obj, offset = sample.rsplit(":", 2)
            start = int(offset)
            row = rows.get(f"{shard}/{obj}/0")
            if row is None or start + frames > vectors.shape[1]:
                return False
            features.append(vectors[row, start:start + frames].mean(axis=0))
            targets.append(labels[row])
        arrays.update({f"X_{split}": np.stack(features), f"ids_{split}": np.asarray(ids),
                       f"y_{split}": np.stack(targets)})
        print(f"Reconstructed {len(ids):,} {split} windows from frozen frame embeddings", flush=True)
    _save_checked(grader, arrays, data, output)
    return True


def export_checkpoint(checkpoint, data, output, *, device="cpu", batch_size=1, snapshot=None, readout="mean"):
    if readout not in READOUTS:
        raise ValueError(f"Unknown encoder readout {readout!r}.")
    if readout != "mean" and snapshot is not None:
        raise ValueError("Frame archives already contain spatial means. Omit --snapshot to re-encode the grids.")
    checkpoint = Path(checkpoint)
    state = load_checkpoint(checkpoint)
    print(f"Frozen encoder {state['run_id']} at update {state['updates']} ({readout} readout)", flush=True)
    name = f"step-{state['updates']:08d}.npz"
    candidate = Path(snapshot) if snapshot is not None else checkpoint.parent / "evaluations" / name
    digest = state.get("evaluations", {}).get(name)
    if readout == "mean" and digest and candidate.is_file():
        with candidate.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("The frame archive does not match the digest in this checkpoint.")
        with np.load(candidate, allow_pickle=False) as archive:
            if export_archived_frames(state["config"], archive, data, output):
                return
    if snapshot is not None:
        raise ValueError("The supplied snapshot lacks verified frame coverage. Omit --snapshot for frozen inference.")
    encoder = CourseEncoder.from_weights(state["config"], state["models"][0], device)
    export_embeddings(encoder, data, output, batch_size=batch_size, readout=readout)


def validation_metrics(path, data):
    """W&B names for the two probes returned by the unmodified evaluator."""
    with threadpool_limits(limits=1):
        (frames, dim), (penalty, linear), (k, knn) = course_scorer().score(path, data)
    metrics = {"course/val/num_frames": frames, "course/val/embedding_dim": dim,
               "course/val/linear/penalty": penalty, "course/val/knn/k": k}
    for name, errors in (("linear", linear), ("knn", knn)):
        metrics[f"course/val/{name}/alpha_mse"] = float(errors[0])
        metrics[f"course/val/{name}/zeta_mse"] = float(errors[1])
        metrics[f"course/val/{name}/mean_mse"] = float(errors.mean())
    return metrics


def score_file(path, data, *, test=False):
    """Print the official table and, for an explicit test evaluation, its genuine receipt."""
    args = [sys.executable, str(SCORER), "--data", str(data)]
    if test:
        args.append("--test")
    result = subprocess.run([*args, "--", str(path)], check=True, text=True, stdout=subprocess.PIPE)
    print(result.stdout, end="", flush=True)
    # The supplied CLI exits zero even when it rejects every file.
    if any(" invalid: " in line for line in result.stdout.splitlines()):
        raise ValueError("The course scorer rejected the embedding file.")
    if test and not any(line.startswith("receipt ") for line in result.stdout.splitlines()):
        raise ValueError("The course scorer did not issue a test receipt.")
