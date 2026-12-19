"""W&B reporting shared by the Active Matter training loops."""

from contextlib import contextmanager
import os
import subprocess
from time import monotonic

from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel
import torch
import torch.distributed as dist
import wandb


def project():
    return os.environ.get("WANDB_PROJECT") or "JEPA-anti-collapse"


def config_snapshot(cfg: BaseModel | DictConfig) -> dict:
    """Serialize the settings for checkpoints, traces and W&B, including older presets."""
    if isinstance(cfg, BaseModel):
        # Keep older restart snapshots identical when a new optional setting is absent.
        return cfg.model_dump(mode="json", exclude_unset=True)
    return OmegaConf.to_container(cfg, resolve=True)


def _enabled(cfg):
    return (not cfg.get("dry_run") and cfg.train.get("wandb", True)
            and os.environ.get("WANDB_MODE") != "disabled")


@contextmanager
def training_run(cfg, *, name=None):
    """Only the primary process owns a run. Leave caller-owned runs open."""
    if not _enabled(cfg) or (dist.is_initialized() and dist.get_rank() != 0):
        yield None
    elif wandb.run is not None:
        wandb.run.config.update(config_snapshot(cfg))
        yield wandb.run
    else:
        with wandb.init(project=project(), name=name, job_type="train", config=config_snapshot(cfg)) as run:
            yield run


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__),
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _utilization(device):
    """Read the driver's last utilization sample, including on hosts without pynvml."""
    try:
        return torch.cuda.utilization(device)
    except Exception:
        # Different optional driver bindings raise their own errors for unsupported devices.
        try:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            gpu = visible.split(",")[device.index] if visible else str(device.index)
            return float(subprocess.check_output(
                ["nvidia-smi", "-i", gpu, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=5,
            ))
        except (OSError, IndexError, ValueError, subprocess.SubprocessError):
            return None


def _loss_names(cfg):
    names = {"loss": "loss"}
    levels = cfg.model.get("levels")
    for index, settings in enumerate(levels or [cfg.train], 1):
        prefix = f"level_{index}/" if levels else ""
        for term in ("loss", "repr_loss", "std_loss", "cov_loss"):
            if term == "std_loss" and not settings.get("std_coeff", cfg.train.get("std_coeff")):
                continue
            if term == "cov_loss" and not settings.get("cov_coeff", cfg.train.get("cov_coeff")):
                continue
            names[prefix + term] = (prefix + term).replace("/", "_")
    # The reference JEPA adapter preserves the historical SIGReg names.
    names["sim_loss"] = "repr_loss"
    if cfg.train.get("bcs_coeff", 1):
        names.update(bcs_loss="sigreg_loss", sigreg_loss="sigreg_loss")
    if cfg.model.get("loss") == "svreg":
        names.update(svreg_loss="svreg_loss", projected_std_mean="projected_std_mean")
    return names


class TrainingMetrics:
    """Reduce detached microbatch losses exactly once per optimizer update."""

    def __init__(self, cfg, architecture, optimizer, run, *, on_update=None):
        self.run = run
        self.on_update = on_update
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.enabled = run is not None or on_update is not None or (self.world_size > 1 and _enabled(cfg))
        self.names = _loss_names(cfg)
        self.params = [p for group in optimizer.param_groups for p in group["params"]]
        self.device = self.params[0].device
        self.cuda = self.device.type == "cuda"
        self.hierarchical = architecture == "hjepa"
        self.sums = {}
        self.count = 0
        self.started = monotonic()
        self.evaluation_seconds = 0.
        self.previous = {}
        if run is not None:
            if run.resumed:
                self.previous = {name: run.summary.get(f"compute/{name}", 0)
                                 for name in ("wall_minutes", "gpu_hours", "peak_vram_gb")}
            run.config.update({
                "git_commit": git_commit(), "architecture": architecture,
                "parameter_count": sum(p.numel() for p in self.params),
                "precision": str(self.params[0].dtype).removeprefix("torch."),
                "gpu_model": torch.cuda.get_device_name(self.device) if self.cuda else None,
                "gpu_count": self.world_size if self.cuda else 0,
                "seed": torch.initial_seed(), "metrics_version": 2,
                "loss_reduction": "sum" if self.hierarchical else "single",
            })
            run.define_metric("train/step")
            for group in ("train", "compute", "untrained", "val", "collapse", "selection"):
                run.define_metric(f"{group}/*", step_metric="train/step")

    def begin_epoch(self, epoch):
        self.epoch = epoch
        self.windows = 0
        self.epoch_start = monotonic()
        self.evaluation_seconds = 0.

    def observe(self, terms, batch_size):
        if not self.enabled:
            return
        for key, value in terms.items():
            if key not in self.names:
                continue
            name = self.names[key]
            self.sums[name] = self.sums.get(name, 0) + value.detach() * batch_size
        self.count += batch_size
        self.windows += batch_size

    def update(self, optimizer, step):
        if not self.count:
            return
        totals = torch.stack([*self.sums.values(), self.params[0].new_tensor(self.count)])
        if self.world_size > 1:
            dist.all_reduce(totals)
        if self.run is not None or self.on_update is not None:
            gradients = [p.grad.detach().norm() for p in self.params if p.grad is not None]
            norm = torch.stack(gradients).norm().item() if gradients else 0.
            losses = dict(zip(self.sums, (totals[:-1] / totals[-1]).tolist(), strict=True))
            if self.hierarchical:
                for term in ("repr_loss", "std_loss", "cov_loss"):
                    components = [v for k, v in losses.items() if k.endswith(f"_{term}")]
                    if components:
                        losses[term] = sum(components)
            fields = {
                "train/step": step, "train/epoch": self.epoch,
                "train/lr": optimizer.param_groups[0]["lr"], "train/grad_norm": norm,
                **{f"train/{name}": value for name, value in losses.items()},
            }
            if self.run is not None:
                self.run.log(fields)
            if self.on_update is not None:
                self.on_update(fields)
        self.sums.clear()
        self.count = 0

    def totals(self, peak_bytes):
        """Include earlier attempts of the same W&B run, even if the GPU count changed."""
        elapsed = monotonic() - self.started
        hours = elapsed * self.world_size / 3600 if self.cuda else 0
        return {
            "wall_minutes": self.previous.get("wall_minutes", 0) + elapsed / 60,
            "gpu_hours": self.previous.get("gpu_hours", 0) + hours,
            "peak_vram_gb": max(self.previous.get("peak_vram_gb", 0), peak_bytes / 1e9),
        }

    def end_epoch(self, step):
        if not self.enabled:
            return
        if self.cuda:
            torch.cuda.synchronize(self.device)
        training_seconds = monotonic() - self.epoch_start - self.evaluation_seconds
        peak = torch.cuda.max_memory_allocated(self.device) if self.cuda else 0
        utilization = _utilization(self.device) if self.cuda else None
        sums = torch.tensor([self.windows, utilization or 0, int(utilization is not None)],
                            device=self.device, dtype=torch.float64)
        maxima = torch.tensor([peak, training_seconds], device=self.device, dtype=torch.float64)
        if self.world_size > 1:
            dist.reduce(sums, dst=0)
            dist.reduce(maxima, dst=0, op=dist.ReduceOp.MAX)
        if self.run is not None:
            windows, usage, devices = sums.tolist()
            peak, seconds = maxima.tolist()
            fields = {"train/step": step}
            fields.update({f"compute/{k}": v for k, v in self.totals(peak).items()})
            if seconds > 0:
                fields["compute/samples_per_second"] = windows / seconds
            if devices:
                fields["compute/gpu_utilization"] = usage / devices
            self.run.log(fields)
