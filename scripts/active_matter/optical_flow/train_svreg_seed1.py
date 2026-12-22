"""Train the Active Matter JEPA with plain or Slow SVReg and seed 1."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import wandb
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

from evaluate_frozen_probes import extract_embeddings, score_probes
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose


SEED = 1
MAX_EPOCHS = 30
PROBE_EVERY = 2
PATIENCE = 3
MIN_RELATIVE_IMPROVEMENT = 0.01


def svreg_loss(context, target, prediction, cfg):
    # Pool encoder activations over batch and spatial/temporal positions.
    samples = torch.cat(
        [embedding.movedim(1, -1).flatten(0, -2) for embedding in (context, target)],
        dim=0,
    ).float()
    centered = samples - samples.mean(dim=0)
    channels = samples.shape[-1]
    directions = F.normalize(
        torch.randn(channels, cfg.num_slices, device=samples.device), dim=0,
    )
    # Compute projected variances without materializing all projected samples.
    covariance = centered.T @ centered / samples.shape[0]
    variances = (directions * (covariance @ directions)).sum(dim=0)
    projected_std = (variances.clamp_min(0) + 1e-8).sqrt()
    regularizer = F.relu(cfg.svreg_floor - projected_std).square().mean()
    prediction_loss = F.mse_loss(prediction.float(), target.float())
    return {
        "loss": cfg.sim_coeff * prediction_loss + cfg.svreg_coeff * regularizer,
        "repr_loss": prediction_loss,
        "svreg_loss": regularizer,
        "projected_std_mean": projected_std.mean(),
    }


class ProbePlateau(Exception):
    """Stop training when the validation probe plateaus."""


class GatedResidualPredictor(nn.Module):
    def __init__(self, predictor, channels, gate_init):
        super().__init__()
        self.predictor = predictor
        self.gate = nn.Parameter(torch.full((channels,), gate_init))

    def forward(self, context):
        correction = self.predictor(context)
        gate = self.gate.reshape(1, -1, *([1] * (context.ndim - 2)))
        return context + gate * correction


def clip_slowness(context, target, channels):
    # The encoder yields a feature map per clip. Compare its pooled slow channels
    # across the consecutive context and target clips from the same trajectory.
    current = context[:, -channels:].float().flatten(2).mean(dim=-1)
    future = target[:, -channels:].float().flatten(2).mean(dim=-1)
    temporal_change = (future - current).square().mean()
    variance = torch.cat((current, future), dim=0).var(dim=0, unbiased=False).mean()
    return temporal_change / (2 * variance + 1e-8)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class SVRegTrainer(JepaTrainer):
    stop_on_probe_plateau = True

    def __init__(self, cfg, run_dir):
        super().__init__(cfg)
        self.run_dir = run_dir
        self.history_path = run_dir / "probe_history.json"
        self.history = json.loads(self.history_path.read_text()) if self.history_path.exists() else []

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        context = encoder(batch["context"])
        target = encoder(batch["target"])
        prediction = predictor(context)
        return prediction, self.loss_for_embeddings(context, target, prediction)

    def loss_for_embeddings(self, context, target, prediction):
        return svreg_loss(context, target, prediction, self.train_cfg)

    def val(self, model_components, loss_fn, epoch):
        losses = super().val(model_components, loss_fn, epoch)
        completed = epoch + 1
        if completed % PROBE_EVERY != 0:
            return losses
        self.probe(model_components, completed)
        return losses

    def probe(self, model_components, completed):
        encoder = model_components[0]
        device = next(encoder.parameters()).device
        # Probe DataLoader setup consumes RNG state. Preserve the training stream.
        with torch.random.fork_rng(devices=[device.index]):
            train_x, train_y = extract_embeddings(encoder, self.cfg, "train", device, 8, 2)
            val_x, val_y = extract_embeddings(encoder, self.cfg, "valid", device, 8, 2)
            scores = score_probes(train_x, train_y, val_x, val_y)

        # A requeued job can revisit an epoch if preempted before its restart save.
        self.history = [entry for entry in self.history if entry["epoch"] < completed]
        score = scores["linear_validation_mse"]["mean"]
        best_score = min(
            (entry["linear_validation_mse"]["mean"] for entry in self.history),
            default=float("inf"),
        )
        if score < best_score:
            checkpoint = self.run_dir / f"best-probe-epoch-{completed}.pth"
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(encoder.state_dict(), temporary)
            temporary.replace(checkpoint)
        else:
            checkpoint = Path(self.history[-1]["best_checkpoint"])

        significant = score < best_score and score <= best_score * (1 - MIN_RELATIVE_IMPROVEMENT)
        stale = 0 if significant else self.history[-1]["stale_checks"] + 1
        self.history.append({
            "epoch": completed,
            **scores,
            "best_checkpoint": str(checkpoint),
            "stale_checks": stale,
        })
        write_json(self.history_path, self.history)
        metrics = {"probe/epoch": completed, "probe/knn_k": scores["knn_k"]}
        for probe in ("linear", "knn"):
            for target, mse in scores[f"{probe}_validation_mse"].items():
                metrics[f"probe/{probe}_mse_{target}"] = mse
        if 20 in scores["knn_validation_mse_by_k"]:
            for target, mse in scores["knn_validation_mse_by_k"][20].items():
                metrics[f"probe/knn20_mse_{target}"] = mse
        wandb.log(metrics)
        plateau = f"plateau checks {stale}/{PATIENCE}; " if self.stop_on_probe_plateau else ""
        print(f"Epoch {completed}: mean validation linear-probe MSE {score:.6g}; "
              f"{plateau}best encoder {checkpoint}", flush=True)
        if self.stop_on_probe_plateau and stale >= PATIENCE:
            raise ProbePlateau(f"Validation probe plateau at epoch {completed}")


class SlowSVRegTrainer(SVRegTrainer):
    def get_model_components(self):
        (encoder, predictor), loss_fn = super().get_model_components()
        predictor = GatedResidualPredictor(
            predictor, self.cfg.model.dims[-1], self.train_cfg.slow_gate_init,
        ).to(next(predictor.parameters()).device)
        return [encoder, predictor], loss_fn

    def loss_for_embeddings(self, context, target, prediction):
        losses = super().loss_for_embeddings(context, target, prediction)
        slow = clip_slowness(context, target, self.train_cfg.slow_channels)
        losses["loss"] = losses["loss"] + self.train_cfg.slow_coeff * slow
        losses["slow_loss"] = slow
        return losses


def configure_svreg(cfg, slow=False):
    cfg.train.svreg_coeff = 40
    cfg.train.svreg_floor = 1.0
    cfg.train.num_slices = 1024
    if slow:
        cfg.train.slow_channels = cfg.model.dims[-1] // 8
        cfg.train.slow_gate_init = 0.1
        # Appendix C uses beta = 1/lambda in an objective with unit prediction weight.
        relative_svreg_weight = cfg.train.svreg_coeff / cfg.train.sim_coeff
        cfg.train.slow_coeff = cfg.train.sim_coeff / relative_svreg_weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--slow", action="store_true", help="Enable Slow SVReg")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "result.json").exists():
        print((run_dir / "result.json").read_text())
        return

    cfg = compose(args.config)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = False
    cfg.model.objective = "jepa"
    cfg.model.loss = "slow_svreg" if args.slow else "svreg"
    cfg.out_path = str(run_dir)
    cfg.train.num_epochs = MAX_EPOCHS
    cfg.train.run_name = "slow-svreg-seed1" if args.slow else "svreg-seed1"
    cfg.train.seed = SEED
    configure_svreg(cfg, slow=args.slow)
    cfg.train.restart_path = str(run_dir / "restart.pth")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # The starter trainer calls wandb.init again and reuses the active run
    # in this non-interactive process.
    run_id = hashlib.sha256(str(run_dir).encode()).hexdigest()[:16]
    with wandb.init(
        entity="noga-nyu",
        project="JEPA-anti-collapse",
        name=f"active-matter-{cfg.train.run_name}-{run_dir.name.rsplit('-', 1)[-1]}",
        config=OmegaConf.to_container(cfg, resolve=True),
        id=run_id,
        resume="allow",
    ) as run:
        run.define_metric("probe/epoch")
        run.define_metric("probe/*", step_metric="probe/epoch")
        trainer_type = SlowSVRegTrainer if args.slow else SVRegTrainer
        trainer = trainer_type(cfg, run_dir)
        try:
            trainer.train()
            reason = "epoch_cap"
        except ProbePlateau as stop:
            print(stop, flush=True)
            reason = "validation_probe_plateau"
    last = trainer.history[-1]
    best = min(trainer.history, key=lambda entry: entry["linear_validation_mse"]["mean"])
    write_json(run_dir / "result.json", {
        "seed": SEED,
        "stop_reason": reason,
        "completed_epochs": last["epoch"],
        "best_epoch": best["epoch"],
        "best_checkpoint": best["best_checkpoint"],
        "linear_validation_mse": best["linear_validation_mse"],
        "knn_validation_mse": best["knn_validation_mse"],
        "knn_k": best["knn_k"],
    })


if __name__ == "__main__":
    main()
