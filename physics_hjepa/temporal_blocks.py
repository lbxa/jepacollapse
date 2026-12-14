"""Matched ordered-frame and cosine-basis block forecasts for Active Matter."""

from hashlib import sha256
import math
import os
from pathlib import Path
from shutil import copyfile
from typing import NamedTuple
from uuid import uuid4

import numpy as np
from omegaconf import OmegaConf, open_dict
import torch
from torch import nn
from torch.nn import functional as F

from .history_window import HistoryWindowJEPA, history_config
from . import tracked_training
from .hjepa_forecast_eval import evaluate_forecast
from .train_hjepa import HJepaTrainer


def temporal_block_config(config_dir, arm, seed, runtime_overrides=()):
    """Start from the completed eight-frame recipe, including its probe and schedule."""
    study = OmegaConf.load(Path(__file__).with_suffix(".yaml"))
    if arm not in study.arms:
        raise ValueError(f"Choose a temporal-block arm from {', '.join(study.arms)}.")
    cfg = history_config(config_dir, 8, seed, runtime_overrides)
    with open_dict(cfg):
        settings = cfg.model.long_forecast
        settings.block_basis = study.arms[arm].basis
        settings.depth = study.arms[arm].depth
        if settings.depth == 3:
            settings.level_3 = study.level_3
        cfg.tracking.group = study.group
        cfg.tracking.name = f"hjepa-{arm}-s{seed}"
        cfg.temporal_block_source_sha256 = sha256(Path(__file__).read_bytes()).hexdigest()
    return cfg


def temporal_basis(window, basis):
    if basis == "ordered":
        return torch.eye(window)
    if basis != "dct":
        raise ValueError("Choose the ordered or dct temporal basis.")
    indices = torch.arange(window, dtype=torch.float64)
    matrix = torch.cos(math.pi / window * indices[:, None] * (indices + 0.5))
    matrix *= math.sqrt(2 / window)
    matrix[0] /= math.sqrt(2)
    return matrix.float()


class LevelThree(nn.Module):
    """Encode ordered pairs of Level 2 tokens and predict the next two 16-frame blocks."""

    def __init__(self, channels, hidden_dim, window):
        super().__init__()
        self.window = window
        self.encoder = nn.Sequential(
            nn.Linear(window * channels, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, channels)
        )
        self.predictor = nn.GRU(channels, hidden_dim, batch_first=True)
        self.heads = nn.Linear(hidden_dim, 2 * channels)

    def encode(self, blocks):
        return self.encoder(blocks.unflatten(1, (-1, self.window)).flatten(-2))

    def forward(self, observed_blocks):
        states = self.encode(observed_blocks)
        with torch.autocast(states.device.type, enabled=False):
            _, hidden = self.predictor(states.float())
        return states, self.heads(hidden[0]).unflatten(-1, (2, -1))


class ThreeLevelPrediction(NamedTuple):
    fine_states: torch.Tensor
    block_states: torch.Tensor
    fine: torch.Tensor
    long: torch.Tensor
    level3_states: torch.Tensor
    level3: torch.Tensor


class TemporalBlockJEPA(HistoryWindowJEPA):
    def __init__(self, cfg):
        super().__init__(cfg)
        settings = cfg.model.long_forecast
        if self.history_input_frames != 8 or settings.depth not in (2, 3):
            raise ValueError("The temporal-block comparison uses eight history frames and two or three levels.")
        self.block_basis = settings.block_basis
        channels = cfg.model.dims[-1]
        if channels % self.window:
            raise ValueError("The latent width must divide evenly across temporal slots.")
        self.register_buffer("basis_matrix", temporal_basis(self.window, self.block_basis))
        self.level3 = None
        if settings.depth == 3:
            upper = settings.level_3
            if (upper.window, upper.stride, upper.context, tuple(upper.horizons)) != (2, 2, 2, (16, 32)):
                raise ValueError("Level 3 uses two disjoint pairs of Level 2 tokens and forecasts +16 and +32.")
            self.level3 = LevelThree(channels, settings.hidden_dim, upper.window)

    def _encode_blocks(self, blocks):
        with torch.autocast(blocks.device.type, enabled=False):
            slots = self.basis_matrix @ blocks.float()
        # Partition the two existing weight matrices. This uses every original parameter
        # and keeps eight separate paths through the nonlinearity, one per frame or frequency.
        first, activation, last = self.block_encoder
        channels = blocks.size(-1)
        slot_width = channels // self.window
        encoded = []
        for slot, weight_in, weight_out, bias_out in zip(
            slots.unbind(-2), first.weight.split(channels, dim=1),
            last.weight.split(slot_width), last.bias.split(slot_width), strict=True,
        ):
            hidden = activation(F.linear(slot, weight_in, first.bias))
            encoded.append(F.linear(hidden, weight_out, bias_out))
        return torch.cat(encoded, dim=-1)

    def predict(self, observed):
        prediction = super().predict(observed)
        if self.level3 is None:
            return prediction
        with self._autocast(observed):
            states, forecast = self.level3(prediction.block_states)
        return ThreeLevelPrediction(*prediction, states, forecast)

    def loss(self, prediction, future_fine, future_blocks):
        if self.level3 is None:
            return super().loss(prediction, future_fine, future_blocks)

        # The second upper target needs the +24 block as well as the +32 block.
        with self._autocast(future_fine):
            all_future_blocks = self.encode_contiguous_blocks(future_fine.mean(dim=(-2, -1)))
            future_upper = self.level3.encode(all_future_blocks)
        with torch.autocast(future_fine.device.type, enabled=False):
            fine_states = torch.cat((prediction.fine_states, future_fine), dim=1)
            fine_targets = fine_states[:, self.fine.context:self.num_frames + 1]
            fine = self.fine.objective(fine_states, prediction.fine.float(), fine_targets.float())
            mse2 = (prediction.long.float() - future_blocks.float()).square().mean(dim=(0, 2))
            mse3 = (prediction.level3.float() - future_upper.float()).square().mean(dim=(0, 2))
            # Each horizon gets 1/3 of the coarse objective. At +16/+32 the two levels split it.
            coarse_mse = torch.cat((mse2, mse2[:1], mse3)).mean()
            targets = torch.cat((future_blocks, future_blocks[:, :1], future_upper), dim=1)
            coarse_sigreg = self.fine.sigreg(targets.transpose(0, 1))
            total = fine["loss"] + self.fine.sim_coeff * coarse_mse + self.fine.sigreg_coeff * coarse_sigreg
        return {
            "loss": total, **{f"level_1/{name}": value for name, value in fine.items()},
            "long/repr_loss": mse2.mean(), "level_3/repr_loss": mse3.mean(),
            "coarse/weighted_mse": coarse_mse, "coarse/sigreg_loss": coarse_sigreg,
            **{f"long/h{h}/prediction_mse": mse for h, mse in zip(self.horizons, mse2, strict=True)},
            **{f"level_3/h{h}/prediction_mse": mse for h, mse in zip(self.horizons[1:], mse3, strict=True)},
        }


@torch.inference_mode()
def evaluate_temporal_blocks(trainer, models, loss_fn, datasets, *, split="val"):
    """Keep the frozen L1 probes and append diagnostics from the same saved examples."""
    model, = models
    metrics, arrays = evaluate_forecast(trainer, model, datasets)
    arrays["pca/block_basis"] = np.asarray(model.block_basis)
    if model.level3 is not None:
        arrays["level_3_horizons"] = np.asarray(model.horizons[1:])
    slot_name = "dct" if model.block_basis == "dct" else "frame"
    for dataset in datasets:
        split_name = "val" if dataset.split == "valid" else dataset.split
        if split_name != "train":
            error = arrays[f"{split_name}/long_prediction"] - arrays[f"{split_name}/long_target"]
            mse = np.square(error.reshape(*error.shape[:2], model.window, -1)).mean(axis=(0, 3))
            for h, slots in zip(model.horizons, mse, strict=True):
                for i, value in enumerate(slots):
                    metrics[f"{split_name}/long/h{h}/{slot_name}_{i}_mse"] = float(value)
        if model.level3 is not None:
            # Reuse the small saved L2 arrays. This does not re-encode the videos.
            observed = torch.from_numpy(arrays[f"{split_name}/block_states"]).to(trainer.device)
            future = torch.from_numpy(arrays[f"{split_name}/pca/future_block_states"]).to(trainer.device)
            with model._autocast(observed):
                states, predicted = model.level3(observed)
                targets = model.level3.encode(future)
            arrays[f"{split_name}/level_3_states"] = states.float().cpu().numpy()
            arrays[f"{split_name}/level_3_prediction"] = predicted.float().cpu().numpy()
            arrays[f"{split_name}/pca/future_level_3_states"] = targets.float().cpu().numpy()
            arrays[f"{split_name}/pca/level_3_end_indices"] = arrays[f"{split_name}/pca/block_end_indices"][:, 1::2]
    if "test/windows" in metrics:
        probe = "test/probe/mean/level_1"
        scores = [f"{label} {parameter}={metrics[f'{probe}/{method}/{parameter}_mse']:.4f}"
                  for parameter in ("zeta", "alpha") for method, label in (("knn", "15-NN"), ("linear", "linear"))]
        print(f"{trainer.cfg.tracking.name} frozen Level 1 test MSE | {' | '.join(scores)}", flush=True)
    return metrics, arrays


class TemporalBlockTrainer(HJepaTrainer):
    def get_model_components(self):
        if self.world_size != 1:
            raise ValueError("Use one device per seed.")
        if (self.device.type == "cuda" and self.train_cfg.precision == "bf16"
                and not torch.cuda.is_bf16_supported(including_emulation=False)):
            raise ValueError("The matched BF16 recipe requires native BF16 support.")
        return [TemporalBlockJEPA(self.cfg).to(self.device)], None

    def train(self, *, check_gpu=False):
        # Each worker owns one run. Scope the evaluator override to the shared training loop.
        previous = tracked_training.evaluate_run
        tracked_training.evaluate_run = evaluate_temporal_blocks
        try:
            return tracked_training.train_tracked(self, check_gpu=check_gpu)
        finally:
            tracked_training.evaluate_run = previous


def train_block_trial(trainer, trial_id, volume):
    """Resume a retried Modal input from its own last committed epoch."""
    checkpoints = Path(trainer.cfg.out_path)
    checkpoint = max(checkpoints.glob(f"{trial_id}-*/bundle/checkpoint.pt"),
                     key=lambda path: path.stat().st_mtime_ns, default=None)
    if checkpoint is None:
        # A preemption before epoch one may have left an incomplete bundle.
        os.environ["WANDB_RUN_ID"] = f"{trial_id}-{uuid4().hex[:8]}"
    else:
        trainer.cfg.tracking.resume_from = str(checkpoint.parent)
        print(f"Resuming from {checkpoint}", flush=True)

    original = tracked_training.RunArtifacts

    class VolumeArtifacts(original):
        def __init__(self, trainer, model_components, run_id, resume):
            super().__init__(trainer, model_components, run_id, resume)
            if resume is None:
                directory = self.bundle / "study_source/physics_hjepa"
                directory.mkdir(parents=True)
                for name in ("temporal_blocks.py", "temporal_blocks.yaml", "history_window.py"):
                    copyfile(Path(__file__).with_name(name), directory / name)

        def checkpoint(self, state, *, best=False, final=False):
            try:
                super().checkpoint(state, best=best, final=final)
            finally:
                volume.commit()

    tracked_training.RunArtifacts = VolumeArtifacts
    try:
        return trainer.train()
    finally:
        tracked_training.RunArtifacts = original
