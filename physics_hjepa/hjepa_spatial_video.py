"""Prepare the paired one-step forecasts used in the Active Matter spatial error movie."""

import argparse
import base64
import csv
from hashlib import file_digest
from pathlib import Path
import sys
import warnings

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from scipy.linalg import LinAlgWarning

from .course_evaluation import DEFAULT_DATA as DATA
from .hjepa_multihorizon import MultiHorizonJEPA
from .pca_checkpoints import load_checkpoint
from .pca_latents import _bounded_cpu_convolutions, _read_frames
from .pca_physics import measure_trajectory
from .spatial_forecast_eval import decode_fields
from .temporal_blocks import TemporalBlockJEPA
from .history_window import HistoryWindowJEPA
from physics_jepa.model import get_model_and_loss_cnn


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/hjepa_spatial_video"
SCORES = ROOT / "video/results/temporal_block_scores.csv"
MOVIE = ROOT / "video/hjepa-spatial-error-4k.mp4"
SHARD = "active_matter_L_10.0_zeta_1.0_alpha_-1.0.hdf5"
TRAJECTORY = 0
FRAMES = np.arange(32, 81)
STEP = 1965
RIDGE = 1.0
DATASET = OmegaConf.create({"name": "active_matter", "resolution": 224, "num_chans": 11, "min_resolution": 224})
REFERENCE = ROOT / "dataset_cache/hjepa_report/149903210ed7/evaluations/step-00001965.npz"
MODELS = {
    "regular": "Regular JEPA", "flat": "Flat multi-horizon", "history8": "8-frame H-JEPA",
    "ordered-2": "Ordered · 2 levels", "spectral-2": "Spectral · 2 levels",
    "ordered-3": "Ordered · 3 levels", "spectral-3": "Spectral · 3 levels",
}


def cohort():
    with SCORES.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_key = {(r["model"], int(r["seed"])): r for r in rows}
    assert len(by_key) == len(rows) == 14
    for key, label in MODELS.items():
        for seed in (0, 1):
            row = by_key[label, seed]
            assert int(row["optimizer_step"]) == STEP
            yield key, seed, row["run_id"]


def checkpoint_path(key, rid):
    if key == "flat":
        existing = ROOT / "dataset_cache/hjepa_report" / rid / "checkpoint.pt"
        if existing.is_file():
            return existing
    return CACHE / "weights" / rid / "checkpoint.pt"


def reference_path():
    if REFERENCE.is_file():
        return REFERENCE
    return CACHE / "weights/149903210ed7/evaluations" / REFERENCE.name


def fetch():
    import wandb

    api = wandb.Api(timeout=90)
    for key, seed, rid in cohort():
        artifact = api.artifact(f"noga-nyu/JEPA-anti-collapse/active-matter-{rid}:v4")
        assert artifact.logged_by().id == rid
        entries = [("checkpoint.pt", checkpoint_path(key, rid))]
        if (key, seed) == ("flat", 0):
            entries.append((f"evaluations/{REFERENCE.name}", reference_path()))
        for name, path in entries:
            entry = artifact.get_entry(name)
            if not path.is_file():
                path = Path(entry.download(root=str(CACHE / "weights" / rid), skip_cache=True))
            with path.open("rb") as stream:
                digest = base64.b64encode(file_digest(stream, "md5").digest()).decode()
            if digest != entry.digest:
                raise ValueError(f"W&B file checksum mismatch for {rid}/{name}")
        print(f"Verified {key} seed {seed}: {rid}", flush=True)


def model_grid(vorticity):
    return F.interpolate(torch.from_numpy(vorticity[:, None]), size=(224, 224),
                         mode="bilinear", align_corners=False)[:, 0].numpy()


def prepare_inputs():
    """Cache single-frame inputs once. Load 16-frame training clips only as needed."""
    CACHE.mkdir(parents=True, exist_ok=True)
    with np.load(reference_path(), allow_pickle=False) as a:
        train_ids = a["train/sample_ids"]
        test_ids = a["test/sample_ids"].tolist()
        case = test_ids.index(f"{SHARD}/{TRAJECTORY}/0")
        archived_field = a["test/vorticity_target"][case]
    assert len(set(train_ids)) == 175 and len(set(test_ids)) == 26
    # Parameter combinations can share a basename across splits. Include the split in each shard identity.
    train_paths = {(DATA / "data/train" / v.split("/")[0]).resolve() for v in train_ids}
    test_paths = {(DATA / "data/test" / v.split("/")[0]).resolve() for v in test_ids}
    assert train_paths.isdisjoint(test_paths)
    arrays = {
        "training_frames": (len(train_ids), 11, 224, 224),
        "training_fields": (len(train_ids), 224, 224),
        "test_frames": (len(FRAMES) + 16, 11, 224, 224),
    }
    meta = CACHE / "simulation.npz"
    if meta.exists() and all((CACHE / f"{k}.npy").exists() for k in arrays):
        with np.load(meta) as d:
            np.testing.assert_array_equal(d["train_ids"], train_ids)
            np.testing.assert_array_equal(d["frame"], FRAMES)
            assert d["shard"].item() == SHARD and d["trajectory"].item() == TRAJECTORY
        try:
            if all(np.load(CACHE / f"{k}.npy", mmap_mode="r").shape == shape for k, shape in arrays.items()):
                return
        except (ValueError, OSError):
            pass  # Rebuild incomplete or unreadable temporary input data from the simulation.
    inputs = {k: np.lib.format.open_memmap(CACHE / f"{k}.tmp.npy", mode="w+", dtype=np.float32, shape=shape)
              for k, shape in arrays.items()}
    for i, sample in enumerate(train_ids):
        shard, trajectory, start = sample.split("/")
        assert int(start) == 0
        path = DATA / "data/train" / shard
        with h5py.File(path, "r", rdcc_nbytes=1024**2) as h:
            inputs["training_frames"][i] = _read_frames(h, int(trajectory), FRAMES[:1], DATASET)[0].numpy()
        field = measure_trajectory(path, int(trajectory), FRAMES[:1], include_vorticity=True)
        inputs["training_fields"][i] = model_grid(field.vorticity)[0]
    path = DATA / "data/test" / SHARD
    with h5py.File(path, "r", rdcc_nbytes=1024**2) as h:
        length, alpha, zeta = (float(h[f"scalars/{k}"][()]) for k in ("L", "alpha", "zeta"))
        first = FRAMES[0] - 16
        for i in range(first, FRAMES[-1] + 1, 4):
            ix = np.arange(i, min(i + 4, FRAMES[-1] + 1))
            inputs["test_frames"][ix - first] = _read_frames(h, TRAJECTORY, ix, DATASET).numpy()
    assert not any(np.array_equal(row, inputs["test_frames"][16]) for row in inputs["training_frames"])
    measured = measure_trajectory(path, TRAJECTORY, np.arange(FRAMES[0] - 1, FRAMES[-1] + 1), include_vorticity=True)
    diagnostic = F.interpolate(torch.from_numpy(measured.vorticity[1:2, None]), size=(14, 14), mode="area")
    np.testing.assert_allclose(diagnostic[0, 0].numpy(), archived_field, rtol=1e-5, atol=1e-7)
    fields = model_grid(measured.vorticity)
    for key, value in inputs.items():
        value.flush()
        (CACHE / f"{key}.tmp.npy").replace(CACHE / f"{key}.npy")
    np.savez_compressed(meta.with_suffix(".tmp.npz"), truth=fields[1:], persistence=fields[:-1], time=measured.time[1:],
                        frame=FRAMES, train_ids=train_ids, shard=SHARD, trajectory=TRAJECTORY,
                        length=length, alpha=alpha, zeta=zeta)
    meta.with_suffix(".tmp.npz").replace(meta)


def restore(key, seed, rid):
    path = checkpoint_path(key, rid)
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    saved = load_checkpoint(path, expected_run_id=rid)
    cfg = OmegaConf.create(saved["config"])
    assert (cfg.train.seed, saved["epoch"], saved["updates"], cfg.model.loss) == (seed, 5, STEP, "sigreg")
    assert all(cfg.dataset[k] == v for k, v in DATASET.items()) and cfg.dataset.get("target_gap", 0) == 0
    if key == "regular":
        assert cfg.dataset.num_frames == 16 and cfg.model.objective == "jepa"
        enc, pred, _ = get_model_and_loss_cnn(cfg.model.dims, cfg.model.num_res_blocks, 16, cfg.dataset.num_chans)
        for module, weights in zip((enc, pred), saved["models"], strict=True):
            module.load_state_dict(weights, strict=True)
            module.eval().requires_grad_(False)
        _bounded_cpu_convolutions(enc)
        return (enc, pred), digest
    cfg.train.precision = "fp32"
    cls = {"flat": MultiHorizonJEPA, "history8": HistoryWindowJEPA}.get(key, TemporalBlockJEPA)
    model = cls(cfg).eval().requires_grad_(False)
    weights, = saved["models"]
    model.load_state_dict(weights, strict=True)
    assert model.fine.context == 3 and model.num_frames == 32
    return model.fine, digest


def frame_tensor(rows, memory_format=torch.contiguous_format):
    return torch.from_numpy(np.array(rows, copy=True)).contiguous(memory_format=memory_format)


def checked_readout(train_z, targets, forecast, first_encoded_target):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LinAlgWarning)
        fields, reconstruction = decode_fields(train_z, targets, forecast, first_encoded_target, alpha=RIDGE)
    unstable = any(issubclass(w.category, LinAlgWarning) for w in caught)
    for w in caught:
        if not issubclass(w.category, LinAlgWarning):
            warnings.warn(w.message, stacklevel=2)
    # Apply the same double-precision ridge solve to every checkpoint, including unflagged fits.
    with warnings.catch_warnings():
        warnings.simplefilter("error", LinAlgWarning)
        stable, reconstruction = decode_fields(train_z.astype(np.float64), targets, forecast.astype(np.float64),
                                               first_encoded_target.astype(np.float64), alpha=RIDGE)
    delta = np.linalg.norm(stable.astype(np.float64) - fields) / np.linalg.norm(stable.astype(np.float64))
    return stable, reconstruction, fields[0].copy(), float(delta), unstable


@torch.inference_mode()
def compute_run(key, seed, rid, refresh=False):
    destination = CACHE / f"{rid}-fields.npz"
    model, digest = restore(key, seed, rid)
    with np.load(CACHE / "simulation.npz") as sim:
        ids = sim["train_ids"]
        truth0 = sim["truth"][0]
    if destination.is_file() and not refresh:
        with np.load(destination) as d:
            assert d["checkpoint_sha256"].item() == digest and d["run_id"].item() == rid
            np.testing.assert_array_equal(d["frame"], FRAMES)
            np.testing.assert_array_equal(d["train_ids"], ids)
            if "readout_fit" in d and d["readout_fit"].item() == "float64" and "single_precision_warning" in d:
                assert (d["shard"].item(), int(d["trajectory"])) == (SHARD, TRAJECTORY)
                return
    training = np.load(CACHE / "training_frames.npy", mmap_mode="r")
    targets = np.load(CACHE / "training_fields.npy", mmap_mode="r")
    test = np.load(CACHE / "test_frames.npy", mmap_mode="r")
    train_z = np.empty((len(ids), 128, 14, 14), np.float32)
    if key == "regular":
        enc, pred = model
        # These 16-frame encodings are expensive. Cache them separately from any fitted readout.
        latents = CACHE / f"{rid}-regular-latents.npz"
        if latents.is_file():
            with np.load(latents, allow_pickle=False) as z:
                assert z["checkpoint_sha256"].item() == digest and z["shard"].item() == SHARD
                assert z["trajectory"].item() == TRAJECTORY
                np.testing.assert_array_equal(z["train_ids"], ids)
                np.testing.assert_array_equal(z["frames"], FRAMES)
                train_z, forecast, first_encoded_target = z["train_z"], z["forecast"], z["first_target"]
        else:
            for i, sample in enumerate(ids):
                shard, trajectory, start = sample.split("/")
                ix = int(start) + np.arange(32, 48)
                with h5py.File(DATA / "data/train" / shard, "r", rdcc_nbytes=1024**2) as h:
                    clip = _read_frames(h, int(trajectory), ix, DATASET)
                train_z[i] = enc(clip.transpose(0, 1)[None])[0].numpy()
                if (i+1) % 35 == 0:
                    print(f"{key} seed {seed}: {i+1}/{len(ids)} training targets encoded", flush=True)
            # Each 16-frame context ends at t-1. Decode the FIRST frame of the predicted next clip.
            forecast = np.stack([pred(enc(frame_tensor(test[i:i+16], torch.channels_last).transpose(0, 1)[None]))[0].numpy()
                                 for i in range(len(FRAMES))])
            first_encoded_target = enc(frame_tensor(test[16:32], torch.channels_last).transpose(0, 1)[None]).numpy()
            temporary = latents.with_suffix(".tmp.npz")
            np.savez(temporary, train_z=train_z, forecast=forecast, first_target=first_encoded_target,
                     frames=FRAMES, train_ids=ids, shard=SHARD, trajectory=TRAJECTORY, checkpoint_sha256=digest)
            temporary.replace(latents)
    else:
        for i in range(len(ids)):
            train_z[i] = model.encoder(frame_tensor(training[i:i+1]))[0].numpy()
        # A three-state rolling receptive field. The very last encoded frame is never an input to its forecast.
        states = torch.cat([model.encoder(frame_tensor(test[i:i+1])) for i in range(16 - model.context, len(test))])
        forecast = model.predict(states[:-1][None])[0].numpy()
        separately = model.predict(states[:model.context][None])[0, 0].numpy()
        np.testing.assert_allclose(forecast[0], separately, rtol=1e-4, atol=1e-5)
        first_encoded_target = states[model.context:model.context+1].numpy()
    assert forecast.shape == (len(FRAMES), 128, 14, 14)
    # The test target goes only to the independent reconstruction control, after the forecasts are complete.
    fields, reconstruction, first_fp32, sensitivity, warned = checked_readout(train_z, targets, forecast, first_encoded_target)
    print(f"{key} seed {seed} fit in float64; relative RMS change from float32 {sensitivity:.4%}", flush=True)
    if fields.shape != (len(FRAMES), 224, 224) or not np.isfinite(fields).all():
        raise ValueError(f"Invalid forecasts in {rid}")
    comparison = {}
    if key == "flat":
        # Independently saved dense forecasts from the earlier spatial study use this same training decoder.
        archive = ROOT / f"dataset_cache/hjepa_spatial_eval/{rid}-test-step-{STEP}.npz"
        if archive.is_file():
            with np.load(archive) as a:
                ix = a["sample_ids"].tolist().index(f"{SHARD}/{TRAJECTORY}/{FRAMES[0]}")
                np.testing.assert_array_equal(a["train_sample_ids"], [s.rsplit("/",1)[0]+"/32" for s in ids])
                assert a["checkpoint_sha256"].item() == digest
                np.testing.assert_allclose(truth0, a["truth"][ix], rtol=1e-6, atol=1e-7)
                old = a["forecast"][ix].astype(np.float64)
                new = first_fp32.astype(np.float64)  # The independently archived readout also fitted in float32.
                # Near-zero signed pixels have unstable relative error. Check the entire field and its score.
                relative_rms = np.linalg.norm(old - new) / np.linalg.norm(old)
                old_mse = np.square(old - truth0).mean()
                relative_mse_change = abs(np.square(new - truth0).mean() / old_mse - 1)
                comparison = dict(archive_frame32_relative_rms=relative_rms,
                                  archive_frame32_relative_mse_change=relative_mse_change,
                                  archive_frame32_max_abs=float(np.abs(new-old).max()),
                                  archive_frame32_fp64_rms=np.linalg.norm(fields[0]-old) / np.linalg.norm(old))
                print(f"Independent flat frame 32 check, seed {seed}: {comparison}", flush=True)
                if max(relative_rms, relative_mse_change) > .01:
                    raise ValueError(f"Flat frame 32 differs by over 1% in field RMS or spatial MSE for {rid}")
    tmp = destination.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, forecast=fields, first_reconstruction=reconstruction[0], frame=FRAMES, train_ids=ids,
                        run_id=rid, seed=seed, model=key, checkpoint_sha256=digest, updates=STEP, ridge=RIDGE,
                        readout_fit="float64", sensitivity=sensitivity, single_precision_warning=warned,
                        shard=SHARD, trajectory=TRAJECTORY, **comparison)
    tmp.replace(destination)
    print(f"Saved {key} seed {seed}: {len(fields)} consecutive forecasts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fetch", "compute", "render"))
    parser.add_argument("--refit", nargs="+", choices=MODELS, default=[], help="Recompute these cached model pairs.")
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch()
    elif args.stage == "compute":
        import resource
        torch.set_num_threads(1)
        with threadpool_limits(1):
            prepare_inputs()
            for key, seed, rid in cohort():
                compute_run(key, seed, rid, refresh=key in args.refit)
        size = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"Peak analysis process RSS: {size / (2**30 if sys.platform == 'darwin' else 2**20):.2f} GiB")
    else:
        from .render_hjepa_spatial_video import render
        render()


if __name__ == "__main__":
    main()
