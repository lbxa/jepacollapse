"""Version the metrics and files needed to reproduce a tracked training run."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile

import numpy as np
from omegaconf import OmegaConf
import torch
import wandb


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dataset_manifest(dataset, *, hash_shards=False):
    windows = hashlib.sha256()
    shard_counts = {}
    for i in range(len(dataset)):
        shard, trajectory, start = dataset.sample_key(i)
        windows.update((_json([shard, trajectory, start]) + "\n").encode())
        shard_counts[shard] = shard_counts.get(shard, 0) + 1
    shards = []
    for shard, count in sorted(shard_counts.items()):
        path = dataset.data_dir / shard
        row = {"path": shard, "bytes": path.stat().st_size, "windows": count}
        if hash_shards:
            row["sha256"] = _sha256(path)
        shards.append(row)
    return {
        "split": dataset.split,
        "windows": len(dataset),
        "window_index_sha256": windows.hexdigest(),
        "num_frames_per_half": dataset.num_frames,
        "target_gap": dataset.target_gap,
        "offset": dataset.stride,
        "native_resolution": list(dataset._spatial_shape),
        "model_resolution": list(dataset.resolution) if dataset.resolution else None,
        "fields": list(dataset._field_paths),
        "physical_parameters": list(dataset.physical_param_names),
        "shards": shards,
    }


def _project_sources():
    root = Path(__file__).resolve().parents[1]
    paths = sorted(
        [
            *root.glob("eval/*.py"),
            *root.glob("physics_jepa/**/*.py"),
            *root.glob("physics_hjepa/**/*.py"),
            *root.glob("physics_hjepa/**/*.yaml"),
            *root.glob("configs/**/*.yaml"),
            *root.glob("scripts/**/*.sh"),
            *root.glob("scripts/**/*.slurm"),
            *root.glob("tests/**/*.py"),
            root / "pyproject.toml",
            root / "uv.lock",
            root / "requirements.txt",
        ],
    )
    return root, {path.relative_to(root).as_posix(): _sha256(path) for path in paths}


def _git(root, *args):
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _recover_history(path, checkpoint):
    size = checkpoint["history_bytes"]
    with path.open("rb+") as file:
        data = file.read()
        if len(data) < size or hashlib.sha256(data[:size]).hexdigest() != checkpoint["history_sha256"]:
            raise ValueError("The history does not match the checkpoint. Restore its complete run bundle.")
        if len(data) > size:
            # Preserve metrics from updates since the last recoverable checkpoint.
            suffix = data[size:]
            name = f"interrupted-{hashlib.sha256(suffix).hexdigest()[:12]}.jsonl"
            (path.parent.parent / name).write_bytes(suffix)
            file.truncate(size)


class RunArtifacts:
    """Keep local run bundles and publish them as versioned W&B artifacts."""

    def __init__(self, trainer, model_components, run_id, resume):
        cfg = trainer.cfg
        settings = cfg.tracking
        self.run_id = run_id
        self.output = (Path(cfg.out_path) / run_id).resolve()
        self.bundle = self.output / "bundle"
        self.history = self.bundle / "history.jsonl"
        self.run = None
        self.mode = "disabled" if cfg.get("dry_run", False) else settings.get("mode") or os.getenv("WANDB_MODE", "online")
        config = OmegaConf.to_container(cfg, resolve=True)
        root, sources = _project_sources()
        self.sources = sources
        self.data = {
            name: dataset_manifest(loader.dataset, hash_shards=settings.get("hash_shards", False))
            for name, loader in (("train", trainer.train_loader), ("val", trainer.val_loader))
        }
        if hasattr(trainer, "test_dataset"):
            self.data["test"] = dataset_manifest(trainer.test_dataset, hash_shards=settings.get("hash_shards", False))

        if resume is None:
            self.bundle.mkdir(parents=True)
            (self.bundle / "evaluations").mkdir()
            self.history.touch()
            (self.bundle / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
            _write_json(self.bundle / "data.json", self.data)
            with tarfile.open(self.bundle / "source.tar.gz", "w:gz") as archive:
                for name in sources:
                    archive.add(root / name, arcname=name, recursive=False)
            self.metadata = {
                "schema_version": 1,
                "run_id": run_id,
                "git_commit": _git(root, "rev-parse", "HEAD"),
                "git_dirty": bool(_git(root, "status", "--porcelain")),
                "sources": sources,
                "dataset_root": str(trainer.train_loader.dataset.data_dir.parent.parent.resolve()),
                "world_size": trainer.world_size,
                "microbatch_per_device": trainer.train_cfg.batch_size,
                "gradient_accumulation_steps": trainer.set_up_gradient_accumulation(),
                "batches_per_epoch_per_device": len(trainer.train_loader),
                "parameters": sum(p.numel() for model in model_components for p in model.parameters()),
                "level_parameters": (
                    [sum(p.numel() for p in level.parameters()) for level in model_components[0].levels]
                    if hasattr(model_components[0], "levels") else
                    [sum(p.numel() for model in model_components for p in model.parameters())]
                ),
                "level_state_counts": (
                    model_components[0].state_counts(2 * cfg.dataset.num_frames, require_context=True)
                    if hasattr(model_components[0], "state_counts") else [1]
                ),
                "platform": platform.platform(),
                "python": platform.python_version(),
                "packages": {name: version(name) for name in ("torch", "numpy", "scikit-learn", "h5py", "wandb")},
                "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "wandb_entity": settings.get("entity") or os.getenv("WANDB_ENTITY"),
                "wandb_project": settings.project,
                "artifact_name": f"active-matter-{run_id}",
            }
        else:
            source = Path(settings.resume_from).resolve()
            metadata = json.loads((source / "run.json").read_text())
            if metadata["sources"] != sources:
                raise ValueError("Run source files changed. Restore source.tar.gz to resume this experiment.")
            if json.loads((source / "data.json").read_text()) != self.data:
                raise ValueError("The train/validation shards or window index changed since the checkpoint.")
            if source != self.bundle:
                shutil.copytree(source, self.bundle)
            _recover_history(self.history, resume)
            self.metadata = metadata
            config = OmegaConf.to_container(OmegaConf.load(self.bundle / "config.yaml"))
            future = (self.bundle / "evaluations").glob("step-*.npz")
            for path in future:
                if int(path.stem.removeprefix("step-")) > resume["updates"]:
                    os.replace(path, self.output / f"interrupted-{path.name}")

        device = trainer.device
        uses_cuda = device.type == "cuda"
        autocast_dtype = getattr(model_components[0], "autocast_dtype", None)
        if autocast_dtype is None and torch.is_autocast_enabled(device.type):
            autocast_dtype = torch.get_autocast_dtype(device.type)
        self.metadata.update({
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if uses_cuda else None,
            "gpu_count": trainer.world_size if uses_cuda else 0,
            "cuda_version": torch.version.cuda,
            "parameter_dtypes": sorted({str(p.dtype) for model in model_components for p in model.parameters()}),
            "autocast_enabled": autocast_dtype is not None,
            "autocast_dtype": str(autocast_dtype) if autocast_dtype is not None else None,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if uses_cuda else None,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if uses_cuda else None,
        })

        if self.mode != "disabled":
            # Offline artifact staging has to live on the same persistent storage as the SDK spool.
            os.environ.setdefault("WANDB_DATA_DIR", str(self.output / "wandb-data"))
            self.run = wandb.init(
                id=run_id,
                project=self.metadata["wandb_project"],
                entity=self.metadata["wandb_entity"],
                name=settings.get("name") or f"{cfg.model.objective}-{cfg.model.get('loss', 'vicreg')}-seed{cfg.train.seed}",
                group=settings.get("group"),
                tags=settings.get("tags"),
                config={**config, "provenance": {
                    key: value for key, value in self.metadata.items() if key != "wandb_entity"
                }},
                dir=self.output,
                mode=self.mode,
                resume=("allow" if resume else "never") if self.mode == "online" else None,
                save_code=False,
            )
            self.metadata["wandb_entity"] = self.run.entity or self.metadata["wandb_entity"]
            self.run.define_metric("optimizer_step")
            self.run.define_metric("*", step_metric="optimizer_step")
        _write_json(self.bundle / "run.json", self.metadata)
        print(f"Run bundle {self.bundle}", flush=True)

    def log(self, row):
        with self.history.open("a") as file:
            file.write(_json(row) + "\n")
        if self.run is not None:
            self.run.log(row)

    def save_evaluation(self, step, arrays):
        path = self.bundle / "evaluations" / f"step-{step:08d}.npz"
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as file:
            np.savez_compressed(file, **arrays)
        os.replace(temporary, path)

    def checkpoint(self, state, *, best=False, final=False):
        state["history_bytes"] = self.history.stat().st_size
        state["history_sha256"] = _sha256(self.history)
        state["evaluations"] = {
            path.name: _sha256(path) for path in sorted((self.bundle / "evaluations").glob("step-*.npz"))
        }
        if final and state["config"]["tracking"]["evaluation"].get("course_at_end", False):
            from .course_evaluation import SCORER

            state["course_embeddings_sha256"] = _sha256(self.bundle / "course-embeddings.npz")
            state["course_scorer_sha256"] = _sha256(SCORER)
        target = self.bundle / "checkpoint.pt"
        temporary = target.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, target)
        if best:
            best_path = self.output / "best.pt"
            best_tmp = best_path.with_suffix(".tmp")
            best_tmp.unlink(missing_ok=True)
            # Modal Volumes can reject hard links.
            shutil.copyfile(target, best_tmp)
            os.replace(best_tmp, best_path)
        if self.run is not None:
            aliases = ["latest"]
            if best:
                aliases.append("best")
            if final:
                aliases.append("final")
            artifact = wandb.Artifact(
                self.metadata["artifact_name"],
                type="experiment",
                metadata={key: state[key] for key in ("epoch", "updates", "best_score", "best_step")},
            )
            artifact.add_dir(str(self.bundle))
            logged = self.run.log_artifact(artifact, aliases=aliases)
            if self.mode == "online":
                logged.wait()
            if state["best_score"] is not None:
                self.run.summary["best_score"] = state["best_score"]
                self.run.summary["best_optimizer_step"] = state["best_step"]

    def finish(self, exit_code):
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
