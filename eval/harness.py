"""Schedule independent frozen probes and collapse checks for both Active Matter trainers."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
import fcntl
import getpass
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4
import warnings

from dotenv import dotenv_values
from huggingface_hub import batch_bucket_files
from huggingface_hub.constants import HF_HUB_OFFLINE
import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
import wandb

from physics_hjepa.export_embeddings import encode_batches as encode_hjepa
from physics_jepa.export_embeddings import encode_batches as encode_jepa
from . import collapse, score
from .embeddings import probe_scores, validation_scores, write_embeddings
from .tracking import TrainingMetrics, project


EMBEDDINGS_BUCKET = "lbxa/jepacollapse"
COLUMNS = (
    "run_id", "author", "model", "regularizer", "seed", "status", "linear_mse", "knn_mse",
    "covariance_rank", "rms_std", "steps", "wall_minutes", "gpu_hours", "peak_vram_gb",
)


def _upload_selected(output, bucket, architecture):
    """Keep the selected weights, export config and frozen embeddings together."""
    if not bucket or HF_HUB_OFFLINE:
        return
    token = os.environ.get("HF_TOKEN")
    if token is None:
        token = dotenv_values(Path(__file__).resolve().parents[1] / ".env").get("HF_TOKEN")
    if not token:
        return
    files = {"val/embeddings_uri": "embeddings.npz"}
    if architecture == "jepa":
        files["val/checkpoint_uri"] = "ConvEncoder.pth"
        files["val/config_uri"] = "config.yaml"
    else:
        files["val/checkpoint_uri"] = "model.pt"  # Includes the H-JEPA config.
    # Never upload the rest of the probe directory or the trainer's restart state.
    prefix = output.name
    batch_bucket_files(bucket, add=[(output / name, f"{prefix}/{name}") for name in files.values()], token=token)
    uri = f"hf://buckets/{bucket}/{prefix}"
    print(f"Uploaded {', '.join(files.values())} to {uri}/")
    return {field: f"{uri}/{name}" for field, name in files.items()}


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


class EvaluationHarness:
    def __init__(self, cfg, architecture, model, *, predictor=None, run=None, resume=None):
        resume = resume or {}
        self.cfg = cfg
        self.architecture = architecture
        self.model = model
        self.predictor = predictor
        self.device = next(model.parameters()).device
        self.run = run
        self.run_id = run.id if run is not None else (cfg.get("run_id") or resume.get("run_id") or uuid4().hex[:12])
        if resume and self.run_id != resume["run_id"]:
            raise ValueError("The checkpoint belongs to a different run.")
        self.output = Path(cfg.out_path) / "probes" / self.run_id
        self.probe_every = cfg.train.get("probe_every")
        collapse_every = cfg.train.get("collapse_every")
        self.collapse_with_probes = collapse_every == "probes"
        self.collapse_every = None if self.collapse_with_probes else collapse_every
        for key, interval in (("probe_every", self.probe_every), ("collapse_every", self.collapse_every)):
            if interval is not None and (type(interval) is not int or interval < 1):
                extra = "'probes', " if key == "collapse_every" else ""
                raise ValueError(f"train.{key} must be {extra}a positive integer or null.")
        self.steps = resume.get("steps", 0)
        self.last_probe_step = resume.get("last_probe_step")
        self.total_eval_seconds = resume.get("total_eval_seconds", 0.)
        self.best = resume.get("best", {})
        self.best_mean_mse = resume.get("best_mean_mse", float("inf"))
        self.previous_totals = resume.get("totals", {})
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.primary = self.world_size == 1 or dist.get_rank() == 0

    def state_dict(self):
        """Save evaluation progress alongside a trainer checkpoint."""
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        return {
            "run_id": self.run_id, "steps": self.steps, "last_probe_step": self.last_probe_step,
            "total_eval_seconds": self.total_eval_seconds, "best": self.best,
            "best_mean_mse": self.best_mean_mse, "totals": self.tracker.totals(peak),
        }

    @contextmanager
    def training(self, optimizer, *, total_steps=None):
        """Count actual optimizer updates, including across epoch boundaries."""
        self.total_steps = total_steps
        self.tracker = TrainingMetrics(self.cfg, self.architecture, optimizer, self.run)
        # W&B and the local checkpoint can each be ahead of the other.
        for key, value in self.previous_totals.items():
            self.tracker.previous[key] = max(self.tracker.previous.get(key, 0), value)
        self.evaluate = self.cfg.dataset.name == "active_matter" and bool(self.cfg.get("results_path"))
        status = "failed"
        hook = optimizer.register_step_post_hook(self._after_step)
        try:
            if self.evaluate and self.collapse_every and not self.steps:
                self._evaluate(probes=False, diagnostics=True)
            yield self
            if not self.evaluate:
                return
            if not self.steps:
                raise RuntimeError("No optimizer updates to evaluate.")
            if self.last_probe_step != self.steps:
                self._evaluate(probes=True, diagnostics=False)
            status = "completed"
        except KeyboardInterrupt:
            status = "stopped"
            raise
        finally:
            hook.remove()
            if self.evaluate:
                self._record(status)

    def _after_step(self, optimizer, args, kwargs):
        self.steps += 1
        self.tracker.update(optimizer, self.steps)
        diagnostics = self.collapse_every is not None and self.steps % self.collapse_every == 0
        probes = self.probe_every is not None and self.steps % self.probe_every == 0
        # Fold a final probe into an otherwise collapse-only pass on the last update.
        if diagnostics and self.steps == self.total_steps:
            probes = True
        if self.evaluate and (probes or diagnostics):
            start = monotonic()
            self._evaluate(probes=probes, diagnostics=diagnostics)
            if probes:
                self.last_probe_step = self.steps
            self.tracker.evaluation_seconds += monotonic() - start

    def _evaluate(self, *, probes, diagnostics):
        diagnostics = diagnostics or (probes and self.collapse_with_probes)
        # Other ranks wait for the same decision before resuming training.
        success = torch.zeros((), device=self.device)
        try:
            if self.primary:
                devices = [self.device.index] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    self._evaluate_checkpoint(probes, diagnostics)
                success.fill_(1)
        finally:
            if self.world_size > 1:
                dist.broadcast(success, src=0)
        if not self.primary and not success.item():
            raise RuntimeError("Validation failed on rank 0.")

    @torch.inference_mode()
    def _evaluate_checkpoint(self, probes, diagnostics):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = monotonic()
        self.output.mkdir(parents=True, exist_ok=True)
        # Never change training flags, weights, or gradient settings on the live modules.
        model = _snapshot(self.model)
        predictor = _snapshot(self.predictor) if diagnostics and self.predictor is not None else None
        encode = encode_jepa if self.architecture == "jepa" else encode_hjepa
        check = collapse.CollapseCheck(self.cfg, self.steps) if diagnostics else None
        metrics = {"train/step": self.steps}
        with TemporaryDirectory(dir=self.output) as temp:
            path = Path(temp) / "embeddings.npz" if probes else None
            validation_stats = {} if probes else None
            write_embeddings(model, self.cfg, encode, self.device, path, check=check, predictor=predictor,
                             validation_stats=validation_stats)
            if check is not None:
                scalars, arrays = check.finish()
                metrics.update(scalars)
                self._save_collapse(arrays)
            if probes:
                self._consider_checkpoint(model, path, validation_stats, metrics)
        now = monotonic()
        self.total_eval_seconds += now - start
        metrics["compute/eval_seconds"] = now - start
        elapsed = now - self.tracker.started + 60 * self.tracker.previous.get("wall_minutes", 0)
        metrics["compute/eval_fraction"] = self.total_eval_seconds / elapsed
        print(f"Step {self.steps} evaluation took {now - start:.1f}s "
              f"({metrics['compute/eval_fraction']:.1%} of run time so far)")
        # A restart can replay a final evaluation before its results row was committed.
        final_only = not self.probe_every and not self.collapse_every
        mode = "w" if final_only and self.cfg.train.get("restart_every") else "a"
        with (self.output / "evaluations.jsonl").open(mode) as history:
            history.write(json.dumps(metrics, allow_nan=False) + "\n")
        if self.run is not None:
            self.run.log(metrics)

    def _save_collapse(self, arrays):
        path = self.output / f"collapse_{self.steps}.npz"
        np.savez(path, **arrays)
        if self.run is not None:
            artifact = wandb.Artifact(f"collapse-{self.run_id}", type="collapse",
                                      metadata={"train/step": self.steps})
            artifact.add_file(str(path))
            self.run.log_artifact(artifact)

    def _consider_checkpoint(self, model, path, validation_stats, metrics):
        """Keep both probe results for analysis, even when a level has collapsed."""
        scores = validation_scores(path)
        metrics.update({f"val/{key}": value for key, value in scores.items()})
        collapsed = []
        for level, stats in validation_stats.items():
            rejected = collapse.is_collapsed(stats)
            metrics[f"selection/level_{level}_collapsed"] = rejected
            if rejected:
                collapsed.append(level)
        metrics["selection/eligible"] = not collapsed
        if collapsed:
            print(f"Step {self.steps} rejected for collapse at levels {collapsed}")
            return

        mean_mse = (scores["linear_mse"] + scores["knn_mse"]) / 2
        metrics["selection/mean_mse"] = mean_mse
        if mean_mse < self.best_mean_mse:
            self._save_best(model, path, scores, validation_stats[max(validation_stats)])
            self.best_mean_mse = mean_mse

    def _save_best(self, model, path, scores, stats):
        if self.architecture == "jepa":
            OmegaConf.save(self.cfg, path.parent / "config.yaml")
            torch.save(model.state_dict(), path.parent / "ConvEncoder.pth")
        else:
            torch.save({"config": OmegaConf.to_container(self.cfg, resolve=True),
                        "model": model.state_dict()}, path.parent / "model.pt")
        for file in path.parent.iterdir():
            file.replace(self.output / file.name)
        self.best = {key: scores[key] for key in ("linear_mse", "knn_mse")}
        self.best.update(covariance_rank=stats["covariance_rank"], rms_std=stats["rms_std"])
        if self.run is not None:
            self.run.summary["val/best_step"] = self.steps
        print(f"Best validation at step {self.steps} saved to {self.output}")

    def _record(self, status):
        cuda = self.device.type == "cuda"
        peak = torch.cuda.max_memory_allocated(self.device) if cuda else 0
        if cuda and self.world_size > 1 and status == "completed":
            memory = torch.tensor(peak, device=self.device)
            dist.reduce(memory, dst=0, op=dist.ReduceOp.MAX)
            peak = memory.item()
        if not self.primary:
            return
        if status == "completed" and not self.best:
            status = "collapsed"
        loss = self.cfg.model.get("loss", "vicreg")
        if loss == "gaussian_matching":
            loss = "sigreg" if self.cfg.train.bcs_coeff else "none"
        elif loss == "vicreg" and not (self.cfg.train.std_coeff or self.cfg.train.cov_coeff):
            loss = "none"
        path = Path(self.cfg.results_path)
        totals = self.tracker.totals(peak)
        row = {
            "run_id": self.run_id,
            "author": self.cfg.get("author") or os.getenv("SLURM_JOB_USER") or getpass.getuser(),
            "model": self.architecture, "regularizer": loss, "seed": torch.initial_seed(),
            "status": status, **self.best, "steps": self.steps, **totals,
        }
        _append_result(path, row)
        if self.run is not None:
            self.run.summary.update({f"compute/{k}": v for k, v in totals.items()})
            self.run.summary["results"] = row
        print(f"Results for {self.run_id} written to {path}")
        if status == "completed" and not self.cfg.get("dry_run"):
            # Only the primary worker reaches this point, after the local row is durable.
            bucket = self.cfg.get("embeddings_bucket", EMBEDDINGS_BUCKET)
            try:
                uris = _upload_selected(self.output, bucket, self.architecture)
            except Exception as exc:
                warnings.warn(f"Checkpoint and embedding upload to {bucket} failed ({type(exc).__name__}). "
                              f"Local files retained at {self.output}.")
            else:
                if uris and self.run is not None:
                    self.run.summary.update(uris)


def _snapshot(module):
    if isinstance(module, torch.nn.parallel.DistributedDataParallel):
        module = module.module
    return deepcopy(module).requires_grad_(False).eval()


def log_test(path):
    """Score the selected archive once, leaving the training history and scorer intact."""
    path = Path(path)
    if wandb.run is not None:
        raise RuntimeError("Finish training before starting a final test run.")
    config = {"embeddings_sha256_prefix": score.fingerprint(path)}
    if path.parent.parent.name == "probes":
        config["training_run_id"] = path.parent.name
    with wandb.init(project=project(), job_type="test", config=config) as run:
        (frames, dim), fields = probe_scores(path, "test")
        receipt = (f"receipt {path.name}  file {config['embeddings_sha256_prefix']}  score.py {score.fingerprint(score.__file__)}"
                   f"  F {frames}  d {dim}  linear {fields['linear_mse']:.4f}  kNN {fields['knn_mse']:.4f}")
        run.log({f"test/{key}": value for key, value in fields.items()})
        run.summary["test/receipt"] = receipt
        print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log final Active Matter scores to W&B.")
    parser.add_argument("--test", required=True, type=Path, metavar="embeddings.npz")
    log_test(parser.parse_args().test)
