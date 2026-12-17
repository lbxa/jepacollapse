"""Persistence for Active Matter evaluations and their checkpoints."""

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import warnings

from huggingface_hub import batch_bucket_files
import numpy as np
from omegaconf import OmegaConf
import torch
import wandb

from .environment import upload_bucket
from .tracking import config_snapshot


COLUMNS = (
    "run_id", "author", "model", "regularizer", "seed", "status", "linear_mse", "knn_mse",
    "covariance_rank", "rms_std", "steps", "wall_minutes", "gpu_hours", "peak_vram_gb",
)


def _append_result(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="") as file:
        # Different training jobs can finish at the same time.
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        header = next(csv.reader(file, delimiter="\t"), None)
        writer = csv.DictWriter(file, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
        if header is None:
            writer.writeheader()
        elif header != list(COLUMNS):
            raise ValueError(f"Unexpected results header in {path}")
        writer.writerow(row)


def previous_result(path, run_id):
    """Read the last recorded attempt, including work after the last checkpoint."""
    if not path or not Path(path).is_file():
        return None
    with Path(path).open(newline="") as file:
        fcntl.flock(file, fcntl.LOCK_SH)
        previous = None
        for row in csv.DictReader(file, delimiter="\t"):
            if row["run_id"] == run_id:
                previous = row
        return previous


@dataclass(frozen=True)
class CheckpointFormat:
    """The same file layout governs local selection and bucket publication."""

    weights: str
    config: str | None = None
    predictor: str | None = None

    @property
    def files(self):
        files = {"val/checkpoint_uri": self.weights}
        if self.config:
            files["val/config_uri"] = self.config
        if self.predictor:
            files["val/predictor_uri"] = self.predictor
        return files

    def save(self, directory, model, cfg, predictor):
        if self.config:
            OmegaConf.save(cfg, directory / self.config)
            torch.save(model.state_dict(), directory / self.weights)
            if self.predictor:
                torch.save(predictor.state_dict(), directory / self.predictor)
        else:
            state = {"config": config_snapshot(cfg), "model": model.state_dict()}
            torch.save(state, directory / self.weights)


class RunArtifacts:
    """Write local results first and mirror them to the configured services."""

    def __init__(self, cfg, run_id, run, checkpoint_format, *, pending_steps=()):
        self.cfg = cfg
        self.run_id = run_id
        self.run = run
        self.output = Path(cfg.out_path) / "probes" / run_id
        self.checkpoint = checkpoint_format
        self.selected_files = {"val/embeddings_uri": "embeddings.npz", **self.checkpoint.files}
        self.pending_steps = set(pending_steps)

    @contextmanager
    def stage(self):
        """Keep candidates on the output filesystem and discard unselected files."""
        self.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.output) as directory:
            yield Path(directory)

    def save_step(self, step, directory, model, predictor):
        """Retain the frozen weights even if validation rejects this step."""
        self.checkpoint.save(directory, model, self.cfg, predictor)
        snapshot = self.output / "checkpoints" / str(step)
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in self.checkpoint.files.values():
            (directory / name).replace(snapshot / name)
        # Save the weights remotely before scoring can reject or interrupt the pass.
        self._publish_step(step)
        return snapshot

    def save_best(self, step, snapshot, directory):
        for name in self.checkpoint.files.values():
            try:
                (directory / name).hardlink_to(snapshot / name)
            except OSError:
                # Some mounted filesystems don't support hard links.
                copyfile(snapshot / name, directory / name)
        for name in self.selected_files.values():
            (directory / name).replace(self.output / name)
        if self.run is not None:
            self.run.summary["val/best_step"] = step
        print(f"Best validation at step {step} saved to {self.output}")

    def save_collapse(self, step, arrays):
        path = self.output / f"collapse_{step}.npz"
        np.savez(path, **arrays)
        if self.run is not None:
            artifact = wandb.Artifact(f"collapse-{self.run_id}", type="collapse", metadata={"train/step": step})
            artifact.add_file(str(path))
            self.run.log_artifact(artifact)

    def log_evaluation(self, metrics, *, final_only):
        path = self.output / "evaluations.jsonl"
        line = json.dumps(metrics, allow_nan=False) + "\n"
        if final_only and self.cfg.train.get("restart_every") and path.exists() and metrics["train/step"]:
            # A retry can replay the final pass. Preserve the original baseline once.
            with path.open() as history:
                first = history.readline()
            temp = path.with_suffix(".tmp")
            with temp.open("w") as history:
                if first and json.loads(first)["train/step"] == 0:
                    history.write(first)
                history.write(line)
            temp.replace(path)
        else:
            with path.open("a" if metrics["train/step"] else "w") as history:
                history.write(line)
        if self.run is not None:
            self.run.log(metrics)

    def finish(self, result, totals):
        row = {**result, **totals}
        path = Path(self.cfg.results_path)
        _append_result(path, row)
        if self.run is not None:
            self.run.summary.update({f"compute/{key}": value for key, value in totals.items()})
            self.run.summary["results"] = row
        print(f"Results for {self.run_id} written to {path}")
        for step in sorted(self.pending_steps):
            self._publish_step(step)
        if row["status"] == "completed" and (bucket := upload_bucket(self.cfg)):
            uri = self._upload(bucket, self.output, self.selected_files.values())
            if uri and self.run is not None:
                self.run.summary.update({key: f"{uri}/{name}" for key, name in self.selected_files.items()})

    def _publish_step(self, step):
        bucket = upload_bucket(self.cfg)
        if not bucket:
            return
        directory = self.output / "checkpoints" / str(step)
        if self._upload(bucket, directory, self.checkpoint.files.values()):
            self.pending_steps.discard(step)
        else:
            self.pending_steps.add(step)

    def _upload(self, bucket, directory, names):
        prefix = (Path(self.run_id) / directory.relative_to(self.output)).as_posix()
        uploads = [(directory / name, f"{prefix}/{name}") for name in names]
        try:
            batch_bucket_files(bucket, add=uploads, token=os.environ["HF_TOKEN"])
        except Exception as exc:
            # Keep the evaluation usable and avoid printing credentials from SDK errors.
            warnings.warn(f"Upload to {bucket}/{prefix} failed ({type(exc).__name__}). "
                          f"Local files retained at {directory}.")
            return
        uri = f"hf://buckets/{bucket}/{prefix}"
        print(f"Uploaded {', '.join(names)} to {uri}/")
        return uri
