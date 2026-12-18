"""Coordinate frozen evaluation across both Active Matter training loops."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
import getpass
import os
from pathlib import Path
from time import monotonic
from typing import Literal
from uuid import uuid4

import torch
import torch.distributed as dist
import wandb

from physics_hjepa.export_embeddings import encode_batches as encode_hjepa
from physics_jepa.export_embeddings import encode_batches as encode_jepa
from . import collapse, score
from .artifacts import COLUMNS, CheckpointFormat, RunArtifacts, previous_result
from .artifacts import _append_result as _append_result  # Used by the Slurm launcher tests.
from .embeddings import encode_embeddings, probe_scores, untrained_scores, validation_scores, write_embeddings
from .environment import EnvironmentConfigError, require_environment
from .tracking import TrainingMetrics, project


__all__ = ["COLUMNS", "EvaluationHarness", "EvaluationSchedule", "ProbeResult", "log_test", "previous_result"]


MODEL_FORMATS = {
    "jepa": (encode_jepa, CheckpointFormat("ConvEncoder.pth", "config.yaml", "ConvPredictor.pth")),
    "hjepa": (encode_hjepa, CheckpointFormat("model.pt")),
}


@dataclass(frozen=True)
class EvaluationPass:
    probes: bool
    diagnostics: bool


@dataclass(frozen=True)
class EvaluationSchedule:
    """Combine work due at the same optimizer step into one encoder pass."""

    probe_every: int | None
    collapse_every: int | Literal["probes"] | None

    def __post_init__(self):
        for name, interval in (("probe_every", self.probe_every), ("collapse_every", self.collapse_every)):
            if interval is None or (name == "collapse_every" and interval == "probes"):
                continue
            if type(interval) is not int or interval < 1:
                extra = "'probes', " if name == "collapse_every" else ""
                raise ValueError(f"train.{name} must be {extra}a positive integer or null.")

    @property
    def final_only(self) -> bool:
        return self.probe_every is None and self.collapse_every in (None, "probes")

    def at_step(self, step: int, total_steps: int | None) -> EvaluationPass | None:
        probes = step == 0 or (self.probe_every is not None and step % self.probe_every == 0)
        if self.collapse_every == "probes":
            diagnostics = probes
        else:
            diagnostics = self.collapse_every is not None and step % self.collapse_every == 0
        if not probes and not diagnostics:
            return None
        # If a pass is already due on the final update, include the final probes.
        if step > 0 and step == total_steps:
            probes = True
        return EvaluationPass(probes, diagnostics)

    def final_pass(self) -> EvaluationPass:
        return EvaluationPass(probes=True, diagnostics=self.collapse_every == "probes")


class ProbeResult:
    """Rank eligible checkpoints by both probe errors, checking every level."""

    def __init__(self, scores, levels):
        self.scores = scores
        self.top_level = levels[max(levels)]
        self.collapsed = {level: collapse.is_collapsed(stats) for level, stats in levels.items()}
        self.rejected_levels = [level for level, rejected in self.collapsed.items() if rejected]
        self.mean_mse = (scores["linear_mse"] + scores["knn_mse"]) / 2

    @property
    def eligible(self) -> bool:
        return not self.rejected_levels

    def improves(self, best_mean_mse: float) -> bool:
        return self.eligible and self.mean_mse < best_mean_mse

    def metrics(self):
        metrics = {f"val/{key}": value for key, value in self.scores.items()}
        for level, rejected in self.collapsed.items():
            metrics[f"selection/level_{level}_collapsed"] = rejected
        metrics["selection/eligible"] = self.eligible
        if self.eligible:
            metrics["selection/mean_mse"] = self.mean_mse
        return metrics

    def summary(self):
        return {
            "linear_mse": self.scores["linear_mse"], "knn_mse": self.scores["knn_mse"],
            "covariance_rank": self.top_level["covariance_rank"], "rms_std": self.top_level["rms_std"],
        }


def _level_metrics(lower, top, depth):
    """Give every probed level the same keys, including single-level controls."""
    scores = {**lower, depth: top}
    return {f"level_{level}_{key}": value for level in range(1, depth + 1)
            for key, value in scores[level].items()}


class EvaluationHarness:
    """Own the optimizer hook, distributed coordination and resumable run state."""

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

        self.encode, checkpoint = MODEL_FORMATS[architecture]
        if predictor is None and checkpoint.predictor:
            checkpoint = replace(checkpoint, predictor=None)
        self.artifacts = RunArtifacts(cfg, self.run_id, run, checkpoint,
                                      pending_steps=resume.get("pending_uploads", ()))
        self.output = self.artifacts.output
        self.schedule = EvaluationSchedule(cfg.train.get("probe_every"), cfg.train.get("collapse_every"))
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.primary = self.world_size == 1 or dist.get_rank() == 0

        self.steps = resume.get("steps", 0)
        self.last_probe_step = resume.get("last_probe_step")
        self.total_eval_seconds = resume.get("total_eval_seconds", 0.)
        # Older restarts have no reference. Their weights have already been updated.
        self.untrained = resume.get("untrained", {})
        self.best = resume.get("best", {})
        self.best_mean_mse = resume.get("best_mean_mse", float("inf"))
        self.previous_totals = resume.get("totals", {})

    def state_dict(self):
        """Keep the restart format shared with the H-JEPA trainer."""
        return {
            "run_id": self.run_id, "steps": self.steps, "last_probe_step": self.last_probe_step,
            "total_eval_seconds": self.total_eval_seconds, "best": self.best, "untrained": self.untrained,
            "pending_uploads": sorted(self.artifacts.pending_steps),
            "best_mean_mse": self.best_mean_mse, "totals": self.tracker.totals(self._peak_memory()),
        }

    @contextmanager
    def training(self, optimizer, *, total_steps=None, on_update=None):
        """Count optimizer updates across epochs, including gradient accumulation."""
        self.total_steps = total_steps
        self.tracker = TrainingMetrics(self.cfg, self.architecture, optimizer, self.run, on_update=on_update)
        # W&B and the local checkpoint can each be ahead of the other.
        for key, value in self.previous_totals.items():
            self.tracker.previous[key] = max(self.tracker.previous.get(key, 0), value)
        self.evaluate = self.cfg.dataset.name == "active_matter" and bool(self.cfg.get("results_path"))
        status = "failed"
        hook = optimizer.register_step_post_hook(self._after_step)
        try:
            if self.evaluate and not self.steps:
                initial = self.schedule.at_step(0, total_steps)
                if initial:
                    self._evaluate(initial)
            yield self
            if self.evaluate:
                self._final_evaluation()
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
        if not self.evaluate:
            return
        event = self.schedule.at_step(self.steps, self.total_steps)
        if event:
            start = monotonic()
            self._evaluate(event)
            if event.probes:
                self.last_probe_step = self.steps
            self.tracker.evaluation_seconds += monotonic() - start

    def _final_evaluation(self):
        if not self.steps:
            raise RuntimeError("No optimizer updates to evaluate.")
        if self.last_probe_step != self.steps:
            self._evaluate(self.schedule.final_pass())

    def _evaluate(self, event: EvaluationPass):
        # Workers must receive a failure signal even when rank zero raises.
        success = torch.zeros((), device=self.device)
        try:
            if self.primary:
                devices = [self.device.index] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    self._evaluate_checkpoint(event)
                success.fill_(1)
        finally:
            if self.world_size > 1:
                dist.broadcast(success, src=0)
        if not self.primary and not success.item():
            raise RuntimeError("Validation failed on rank 0.")

    @torch.inference_mode()
    def _evaluate_checkpoint(self, event: EvaluationPass):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = monotonic()
        with self.artifacts.stage() as directory:
            metrics = self._measure(directory, event)
        metrics.update(self._evaluation_cost(start))
        self.artifacts.log_evaluation(metrics, final_only=self.schedule.final_only)

    def _measure(self, directory: Path, event: EvaluationPass):
        """Share a single frozen model and encoding pass across both measurements."""
        model = _snapshot(self.model)
        predictor = _snapshot(self.predictor) if self.predictor is not None else None
        snapshot = self.artifacts.save_step(self.steps, directory, model, predictor)
        check = collapse.CollapseCheck(self.cfg, self.steps) if event.diagnostics else None
        metrics = {"train/step": self.steps}
        all_levels = event.probes and self.cfg.train.get("probe_all_levels", False)
        lower = {} if all_levels else None
        if self.steps == 0:
            # The initial model is a reference only. Never export test rows or rank it.
            arrays = encode_embeddings(model, self.cfg, self.encode, self.device, check=check,
                                       predictor=predictor, lower_scores=lower)
            self.untrained = untrained_scores(arrays, full_grid=all_levels)
            if all_levels:
                self.untrained.update(_level_metrics(lower, self.untrained, len(self.cfg.model.levels)))
            print(f"Untrained baseline  linear MSE {self.untrained['linear_mse']:.4f}  "
                  f"kNN MSE {self.untrained['knn_mse']:.4f}")
        else:
            path = directory / "embeddings.npz" if event.probes else None
            levels = {} if event.probes else None
            write_embeddings(model, self.cfg, self.encode, self.device, path, check=check,
                             predictor=predictor, validation_stats=levels, lower_scores=lower)
        if check is not None:
            scalars, arrays = check.finish()
            self.artifacts.save_collapse(self.steps, arrays)
            metrics.update(scalars)
        if event.probes:
            metrics.update({f"untrained/{key}": value for key, value in self.untrained.items()})
        if event.probes and self.steps > 0:
            if all_levels:
                top = validation_scores(path, full_grid=True)
                fields = _level_metrics(lower, top, len(self.cfg.model.levels))
                metrics.update({f"val/{key}": value for key, value in fields.items()})
                # Keep the selection and final-test interface limited to the original eight scores.
                scores = {key: top[key] for key in (
                    "linear_mse", "linear_mse_alpha", "linear_mse_zeta", "linear_lambda",
                    "knn_mse", "knn_mse_alpha", "knn_mse_zeta", "knn_k",
                )}
            else:
                scores = validation_scores(path)
            result = ProbeResult(scores, levels)
            self._consider_checkpoint(snapshot, directory, result)
            metrics.update(result.metrics())
        return metrics

    def _consider_checkpoint(self, snapshot, directory, result: ProbeResult):
        if result.rejected_levels:
            print(f"Step {self.steps} rejected for collapse at levels {result.rejected_levels}")
        if result.improves(self.best_mean_mse):
            self.artifacts.save_best(self.steps, snapshot, directory)
            self.best = result.summary()
            self.best_mean_mse = result.mean_mse

    def _evaluation_cost(self, start):
        now = monotonic()
        duration = now - start
        self.total_eval_seconds += duration
        elapsed = now - self.tracker.started + 60 * self.tracker.previous.get("wall_minutes", 0)
        fraction = self.total_eval_seconds / elapsed
        print(f"Step {self.steps} evaluation took {duration:.1f}s ({fraction:.1%} of run time so far)")
        return {"compute/eval_seconds": duration, "compute/eval_fraction": fraction}

    def _peak_memory(self, *, across_workers=False):
        if self.device.type != "cuda":
            return 0
        peak = torch.cuda.max_memory_allocated(self.device)
        if across_workers and self.world_size > 1:
            memory = torch.tensor(peak, device=self.device)
            dist.reduce(memory, dst=0, op=dist.ReduceOp.MAX)
            peak = memory.item()
        return peak

    def _record(self, status):
        peak = self._peak_memory(across_workers=status == "completed")
        if not self.primary:
            return
        if status == "completed" and not self.best:
            status = "collapsed"
        result = {
            "run_id": self.run_id,
            "author": self.cfg.get("author") or os.getenv("SLURM_JOB_USER") or getpass.getuser(),
            "model": self.architecture, "regularizer": _regularizer(self.cfg), "seed": torch.initial_seed(),
            "status": status, **self.best, "steps": self.steps,
        }
        self.artifacts.finish(result, self.tracker.totals(peak))


def _regularizer(cfg):
    loss = cfg.model.get("loss", "vicreg")
    if loss == "gaussian_matching":
        return "sigreg" if cfg.train.bcs_coeff else "none"
    if loss == "vicreg" and not (cfg.train.std_coeff or cfg.train.cov_coeff):
        return "none"
    return loss


def _snapshot(module):
    if isinstance(module, torch.nn.parallel.DistributedDataParallel):
        module = module.module
    return deepcopy(module).requires_grad_(False).eval()


def log_test(path):
    """Score the selected archive once, leaving the training history and scorer intact."""
    path = Path(path)
    if wandb.run is not None:
        raise RuntimeError("Finish training before starting a final test run.")
    require_environment()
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
    try:
        log_test(parser.parse_args().test)
    except EnvironmentConfigError as exc:
        parser.error(str(exc))
