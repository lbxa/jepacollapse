"""Download and reconstruct JEPA results from versioned run bundles."""

import argparse
import ast
import base64
import csv
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from omegaconf import OmegaConf
from sklearn.neighbors import KNeighborsRegressor
import torch
import wandb

from .evaluation import DEFAULT_KNN_NEIGHBORS, score_probe_features
from .run_artifacts import _sha256, _write_json, dataset_manifest


def read_history(bundle):
    """Return the raw history committed with the latest recoverable checkpoint."""
    checkpoint = torch.load(bundle / "checkpoint.pt", map_location="cpu", weights_only=True)
    data = (bundle / "history.jsonl").read_bytes()[:checkpoint["history_bytes"]]
    if hashlib.sha256(data).hexdigest() != checkpoint["history_sha256"]:
        raise ValueError("The history does not match checkpoint.pt.")
    return checkpoint, [json.loads(row) for row in data.splitlines()]


def export_history(bundle, output):
    _, rows = read_history(bundle)
    keys = sorted(set().union(*(row.keys() for row in rows)) - {"optimizer_step", "epoch"})
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["optimizer_step", "epoch", *keys])
        writer.writeheader()
        writer.writerows(rows)


def refit_knn_mse(arrays, *, pooling, level, split="val", n_neighbors=DEFAULT_KNN_NEIGHBORS):
    """Replay the archived neighbors or refit at a different k using training-only scaling."""
    prefix = f"{split}/probe/{pooling}"
    feature = f"level_{level}_{pooling}_features"
    scale_prefix = f"{prefix}/level_{level}"
    labels = arrays[f"{prefix}/train_labels_zscore"]
    index_key = f"{scale_prefix}_knn_indices"
    if index_key in arrays and arrays[index_key].shape[1] == n_neighbors:
        prediction = labels[arrays[index_key]].mean(axis=1)
    else:
        train, held_out = (arrays[f"{name}/{feature}"].copy() for name in ("train", split))
        for features in (train, held_out):
            features -= arrays[f"{scale_prefix}_feature_mean"]
            features /= arrays[f"{scale_prefix}_feature_scale"]
        probe = KNeighborsRegressor(n_neighbors=n_neighbors).fit(train, labels)
        prediction = probe.predict(held_out)
    error = prediction - arrays[f"{prefix}/eval_labels_zscore"]
    return np.square(error).mean(axis=0)


def _archived_knn_default(archive):
    # Bundles retain the source layout used on the day the run was trained.
    for name in ("physics_hjepa/evaluation.py", "baselines/experiments/evaluation.py", "experiments/evaluation.py", "physics_jepa/evaluation.py"):
        if name in archive.getnames():
            break
    else:
        raise ValueError("Missing evaluation.py in the archived sources.")
    with archive.extractfile(name) as file:
        module = ast.parse(file.read())
    scorer = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "score_probe_features")
    defaults = dict(zip((arg.arg for arg in scorer.args.kwonlyargs), scorer.args.kw_defaults, strict=True))
    default = defaults["n_neighbors"]
    if isinstance(default, ast.Name):
        default = next(
            node.value for node in module.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == default.id for target in node.targets)
        )
    count = ast.literal_eval(default)
    if type(count) is not int or count < 1:
        raise ValueError("The archived kNN default must be a positive integer.")
    return count


def _verify_neighbor_indices(indices, train, held_out, count):
    if (indices.shape != (len(held_out), count) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= len(train))
            or np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0)):
        raise ValueError("Each kNN prediction must use k distinct training rows.")
    train = train.astype(np.float64)
    for query, selected in zip(held_out, indices, strict=True):
        squared = np.square(train - query).sum(axis=1)
        # Equidistant training rows are interchangeable at the kth distance.
        np.testing.assert_allclose(squared[selected].max(), np.partition(squared, count - 1)[count - 1],
                                   rtol=1e-5, atol=1e-7)


def _verify_split_probes(data, row, split, pooling, n_levels, n_neighbors):
    count = row.get(f"{split}/probe/knn/n_neighbors", n_neighbors)
    if n_neighbors is not None and count != n_neighbors:
        raise ValueError(f"The recorded {split} kNN neighbor count differs from the config.")
    prefix = f"{split}/probe/{pooling}"
    features = [f"level_{i}_{pooling}_features" for i in range(1, n_levels + 1)]
    train_labels = data["train/labels"]
    if row.get(f"{split}/probe/knn/n_train", len(train_labels)) != len(train_labels):
        raise ValueError(f"The recorded {split} kNN training-row count differs from the archive.")
    _, _, fitted = score_probe_features(
        [data[f"train/{key}"] for key in features], train_labels,
        [data[f"{split}/{key}"] for key in features], data[f"{split}/labels"], n_neighbors=count,
    )
    for index, feature in enumerate(features, start=1):
        level = f"level_{index}"
        scale_key = f"{level}_feature_scale"
        mean_key = f"{level}_feature_mean"
        scale = data[f"{prefix}/{scale_key}"]
        mean = data[f"{prefix}/{mean_key}"]
        scaled = data[f"{split}/{feature}"]
        scaled -= mean
        scaled /= scale
        weights = data[f"{prefix}/{level}_linear_coef"].T
        intercept = data[f"{prefix}/{level}_linear_intercept"]
        # BLAS kernels can sum the original dot product in different orders.
        precise = scaled.astype(np.float64)
        linear = precise @ weights + intercept
        epsilon = np.finfo(np.result_type(scaled.dtype, weights.dtype)).eps
        magnitude = np.abs(precise) @ np.abs(weights) + np.abs(intercept)
        rounding_bound = (scaled.shape[1] + 1) * epsilon * magnitude
        saved_linear = data[f"{prefix}/{level}_linear_prediction"]
        np.testing.assert_array_less(
            np.abs(saved_linear - linear), rounding_bound + 1e-5,
            err_msg=f"{prefix}/{level} linear predictions differ from the saved fit.",
        )

        knn_key = f"{level}_knn_prediction"
        saved_knn = data[f"{prefix}/{knn_key}"]
        index_key = f"{prefix}/{level}_knn_indices"
        expected_knn = fitted[knn_key]
        if index_key in data:
            np.testing.assert_allclose(scale, fitted[scale_key])
            np.testing.assert_allclose(mean, fitted[mean_key])
            standardized_labels = data[f"{prefix}/train_labels_zscore"]
            np.testing.assert_allclose(standardized_labels, fitted["train_labels_zscore"])
            np.testing.assert_allclose(data[f"{prefix}/eval_labels_zscore"], fitted["eval_labels_zscore"])
            train_scaled = data[f"train/{feature}"]
            train_scaled -= mean
            train_scaled /= scale
            indices = data[index_key]
            _verify_neighbor_indices(indices, train_scaled, scaled, count)
            expected_knn = standardized_labels[indices].mean(axis=1)
        np.testing.assert_allclose(saved_knn, expected_knn, rtol=1e-4, atol=1e-5)

        for method, saved in (("linear", saved_linear), ("knn", saved_knn)):
            errors = np.square(saved - fitted["eval_labels_zscore"]).mean(axis=0)
            for parameter, mse in zip(data["parameters"], errors, strict=True):
                recorded = row[f"{prefix}/{level}/{method}/{parameter}_mse"]
                np.testing.assert_allclose(recorded, mse, rtol=1e-4, atol=1e-5)
            mean_key = f"{prefix}/{level}/{method}/mse_mean"
            if mean_key in row:
                np.testing.assert_allclose(row[mean_key], errors.mean(), rtol=1e-4, atol=1e-5)


def verify(bundle):
    """Verify the archive and reproduce the saved held-out probe predictions and MSEs."""
    checkpoint, rows = read_history(bundle)
    metadata = json.loads((bundle / "run.json").read_text())
    if checkpoint["run_id"] != metadata["run_id"]:
        raise ValueError("The checkpoint and run.json have different run IDs.")
    if "course_embeddings_sha256" in checkpoint:
        from .course_evaluation import SCORER

        if _sha256(bundle / "course-embeddings.npz") != checkpoint["course_embeddings_sha256"]:
            raise ValueError("The course embedding file differs from the one scored during training.")
        if _sha256(SCORER) != checkpoint["course_scorer_sha256"]:
            raise ValueError("The local course scorer differs from the version recorded during training.")
    config = OmegaConf.to_container(OmegaConf.load(bundle / "config.yaml"))
    if config != checkpoint["config"]:
        from .tracked_training import _comparable_config

        if _comparable_config(config) != _comparable_config(checkpoint["config"]):
            raise ValueError("The resolved configuration does not match the checkpoint.")
    evaluation = checkpoint["config"]["tracking"]["evaluation"]
    n_neighbors = evaluation.get("n_neighbors")
    validations = {row["optimizer_step"]: row for row in rows if "val/loss" in row}
    neighbor_metric = "val/probe/knn/n_neighbors"
    with tarfile.open(bundle / "source.tar.gz", "r:gz") as archive:
        for name, expected in metadata["sources"].items():
            with archive.extractfile(name) as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError(f"Source snapshot checksum changed for {name}.")
        if n_neighbors is None and any(neighbor_metric not in row for row in validations.values()):
            n_neighbors = _archived_knn_default(archive)
    for name, expected in checkpoint["evaluations"].items():
        path = bundle / "evaluations" / name
        if _sha256(path) != expected:
            raise ValueError(f"Evaluation checksum changed for {name}.")
        step = int(path.stem.removeprefix("step-"))
        row = validations[step]
        with np.load(path, allow_pickle=False) as data:
            splits = ("val", "test") if "test/labels" in data else ("val",)
            for split in splits:
                for pooling in evaluation["pooling"]:
                    _verify_split_probes(data, row, split, pooling, len(metadata["level_parameters"]), n_neighbors)
            for key in data.files:
                for source, history_key in (("train", "train_eval"), ("val", "val")):
                    if key.startswith(f"{source}/batch_loss/"):
                        name = key.removeprefix(f"{source}/batch_loss/")
                        average = np.average(data[key], weights=data[f"{source}/batch_sizes"])
                        np.testing.assert_allclose(row[f"{history_key}/{name}"], average)
    if len(validations) != len(checkpoint["evaluations"]):
        raise ValueError("The number of validation rows and archives differs.")
    print(f"Verified {checkpoint['updates']} optimizer updates and {len(validations)} validation checkpoints.")


def evaluate_test(bundle, output, *, data_dir=None, device="cpu", best=False, artifact=None, n_neighbors=None):
    """Reproduce the archived fixed-k held-out diagnostic and optionally publish it."""
    from .data import get_dataset
    from .run_evaluation import evaluate_run
    from physics_hjepa.train_hjepa import HJepaTrainer
    from physics_jepa.train_jepa import JepaTrainer

    path = bundle.parent / "best.pt" if best else bundle / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(checkpoint["config"])
    cfg.train.device = device
    if n_neighbors is not None:
        cfg.tracking.evaluation.n_neighbors = n_neighbors
    if data_dir:
        cfg.dataset.data_dir = str(data_dir)
    if artifact is not None and best:
        raise ValueError("Download the best artifact version and evaluate its checkpoint directly when publishing.")
    trainer = (HJepaTrainer if cfg.model.objective == "hjepa" else JepaTrainer)(cfg)
    train = trainer.train_loader.dataset
    train.noise_std = 0.0
    recorded = json.loads((bundle / "data.json").read_text())
    hash_shards = cfg.tracking.get("hash_shards", False)
    if recorded["train"] != dataset_manifest(train, hash_shards=hash_shards):
        raise ValueError("The probe training data differs from the recorded experiment.")
    test = get_dataset(
        cfg.dataset.name, cfg.dataset.num_frames, split="test", data_dir=cfg.dataset.get("data_dir"),
        resolution=cfg.dataset.resolution, offset=cfg.dataset.get("offset"),
        target_gap=cfg.dataset.get("target_gap", 0), min_resolution=cfg.dataset.get("min_resolution"),
    )
    models, objective = trainer.get_model_components()
    for model, state in zip(models, checkpoint["models"], strict=True):
        model.load_state_dict(state)
    torch.manual_seed(cfg.train.seed)
    metrics, arrays = evaluate_run(trainer, models, objective, (train, test), split="test")
    output.mkdir(parents=True)
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "data.json", {"train": recorded["train"], "test": dataset_manifest(test, hash_shards=hash_shards)})
    _write_json(output / "checkpoint.json", {
        "run_id": checkpoint["run_id"], "optimizer_step": checkpoint["updates"],
        "sha256": _sha256(path), "source_artifact": artifact,
    })
    np.savez_compressed(output / "test.npz", **arrays)
    if artifact:
        metadata = json.loads((bundle / "run.json").read_text())
        reference = wandb.Api().artifact(artifact)
        with path.open("rb") as file:
            digest = base64.b64encode(hashlib.file_digest(file, "md5").digest()).decode()
        if reference.get_entry("checkpoint.pt").digest != digest:
            raise ValueError("The uploaded training artifact does not contain the evaluated checkpoint.")
        with wandb.init(
            entity=metadata["wandb_entity"], project=metadata["wandb_project"], job_type="test", mode="online",
        ) as run:
            run.use_artifact(reference)
            run.log(metrics)
            result = wandb.Artifact(f"{metadata['artifact_name']}-test-{run.id}", type="evaluation")
            result.add_dir(str(output))
            run.log_artifact(result).wait()
    print(f"Test results saved to {output}")


def main():
    from .course_evaluation import DEFAULT_DATA, export_checkpoint, score_file

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download a versioned W&B run bundle")
    download.add_argument("artifact", help="entity/project/active-matter-RUN_ID:VERSION_OR_ALIAS")
    download.add_argument("output", type=Path)
    export = commands.add_parser("export", help="export the committed metric history as CSV")
    export.add_argument("bundle", type=Path)
    export.add_argument("output", type=Path)
    check = commands.add_parser("verify", help="check the files and reproduce all frozen-probe validation scores")
    check.add_argument("bundle", type=Path)
    for name, help_text in (("validate", "course validation scores"), ("test", "final course scores and receipt")):
        course = commands.add_parser(name, help=help_text)
        course.add_argument("source", type=Path, help="submission .npz or training bundle")
        course.add_argument("output", type=Path, nargs="?", help="new .npz or output folder for a checkpoint export")
        course.add_argument("--data", "--data-dir", type=Path, default=DEFAULT_DATA, help="Active Matter dataset root")
        course.add_argument("--device", default="cpu", help="frozen inference device")
        course.add_argument("--best", action="store_true", help="export best.pt beside a local bundle")
    test = commands.add_parser("archived-test", help="reproduce a historical fixed-k diagnostic")
    test.add_argument("bundle", type=Path)
    test.add_argument("output", type=Path)
    test.add_argument("--data-dir", type=Path)
    test.add_argument("--device", default="cpu")
    test.add_argument("--n-neighbors", type=int, help="override the checkpoint's kNN neighbor count")
    test.add_argument("--best", action="store_true", help="use the best.pt beside a local training bundle")
    test.add_argument("--publish-from", help="log a new W&B test run linked to this source artifact version")
    args = parser.parse_args()
    if args.command == "download":
        print(wandb.Api().artifact(args.artifact).download(root=str(args.output)))
    elif args.command == "export":
        export_history(args.bundle, args.output)
    elif args.command == "verify":
        verify(args.bundle)
    elif args.command == "archived-test":
        evaluate_test(
            args.bundle, args.output, data_dir=args.data_dir, device=args.device,
            best=args.best, artifact=args.publish_from, n_neighbors=args.n_neighbors,
        )
    else:
        source = args.source
        if source.is_dir() and args.output:
            checkpoint = source.parent / "best.pt" if args.best else source / "checkpoint.pt"
            source = args.output if args.output.suffix == ".npz" else args.output / "course-embeddings.npz"
            if source.exists():
                parser.error("pass the existing .npz as the source to score it or choose a new output path")
            torch.set_num_threads(2)
            export_checkpoint(checkpoint, args.data, source, device=args.device)
        elif args.output or args.best:
            parser.error("exporting a checkpoint requires a bundle and a new output path")
        elif source.is_dir():
            source = source / "course-embeddings.npz"
            if not source.is_file():
                parser.error("provide an output path to export course embeddings for this bundle")
        try:
            score_file(source, args.data, test=args.command == "test")
        except ValueError as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
