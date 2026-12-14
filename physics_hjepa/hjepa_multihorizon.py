"""Forecast the same physical horizons with dense or block-based JEPA histories."""

from typing import NamedTuple

import torch
from torch import nn

from .hjepa import _JepaLevel


class HorizonPrediction(NamedTuple):
    fine_states: torch.Tensor
    block_states: torch.Tensor
    fine: torch.Tensor
    long: torch.Tensor


class MultiHorizonJEPA(nn.Module):
    """Train one-step spatial predictions and direct future block predictions jointly."""

    def __init__(self, cfg):
        super().__init__()
        settings = cfg.model.long_forecast
        self.history = settings.history
        self.window = settings.window
        self.horizons = tuple(settings.horizons)
        self.num_frames = cfg.dataset.num_frames
        if self.history not in ("frames", "mean", "learned"):
            raise ValueError("Set model.long_forecast.history to frames, mean, or learned.")
        if self.window < 1 or self.num_frames % self.window:
            raise ValueError("The observed frame count must be divisible by the block width.")
        if not self.horizons or self.horizons != tuple(sorted(set(self.horizons))) or any(
            h < self.window or h > self.num_frames for h in self.horizons
        ):
            raise ValueError("Use sorted, unique horizons with complete target blocks inside the future clip.")
        (fine,) = cfg.model.levels
        if (fine.get("encoder"), fine.window, fine.stride) != ("frame_cnn", 1, 1) or fine.context > self.num_frames:
            raise ValueError("Multi-horizon training requires a per-frame encoder with a context inside the observed clip.")
        if (cfg.model.loss, cfg.model.sigreg_grouping) != ("sigreg", "per_timestep"):
            raise ValueError("Multi-horizon training uses per-timestep SIGReg at both scales.")

        precision = cfg.train.get("precision", "fp32")
        if precision not in ("bf16", "fp32"):
            raise ValueError("Set train.precision to bf16 or fp32.")
        self.autocast_dtype = torch.bfloat16 if precision == "bf16" else None
        dims = list(cfg.model.dims)
        channels = dims[-1]
        self.fine = _JepaLevel(fine, cfg.dataset.num_chans, dims, list(cfg.model.num_res_blocks), cfg)
        self.long_predictor = nn.GRU(channels, settings.hidden_dim, batch_first=True)
        self.long_heads = nn.Linear(settings.hidden_dim, channels * len(self.horizons))
        self.block_encoder = None
        if self.history == "learned":
            self.block_encoder = nn.Sequential(
                nn.Linear(self.window * channels, settings.hidden_dim),
                nn.GELU(),
                nn.Linear(settings.hidden_dim, channels),
            )

    def _autocast(self, frames):
        return torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=self.autocast_dtype is not None)

    def _encode_blocks(self, blocks):
        if self.block_encoder is None:
            return blocks.mean(dim=-2)
        return self.block_encoder(blocks.flatten(-2))

    def encode_contiguous_blocks(self, frame_vectors):
        """Project consecutive blocks of frame vectors onto the coarse latent space."""
        with self._autocast(frame_vectors):
            return self._encode_blocks(frame_vectors.unflatten(1, (-1, self.window)))

    def predict(self, observed):
        """Use the observed prefix alone to produce all forecast horizons."""
        if observed.size(2) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} observed frames, got {observed.size(2)}.")
        with self._autocast(observed):
            fine_states = self.fine.encode(observed.transpose(1, 2))
            vectors = fine_states.mean(dim=(-2, -1))
            blocks = self.encode_contiguous_blocks(vectors)
            history = vectors if self.history == "frames" else blocks
            # Keep the small recurrent head's state in FP32 on all accelerators.
            with torch.autocast(observed.device.type, enabled=False):
                _, hidden = self.long_predictor(history.float())
            long = self.long_heads(hidden[0]).unflatten(-1, (len(self.horizons), -1))
            fine = self.fine.predict(fine_states)
        return HorizonPrediction(fine_states, blocks, fine, long)

    def encode_targets(self, future):
        """Encode the future blocks ending at the requested frame offsets."""
        if future.size(2) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} future frames, got {future.size(2)}.")
        with self._autocast(future):
            fine = self.fine.encode(future.transpose(1, 2))
            vectors = fine.mean(dim=(-2, -1))
            blocks = torch.stack([vectors[:, h - self.window:h] for h in self.horizons], dim=1)
            return fine, self._encode_blocks(blocks)

    def loss(self, prediction, future_fine, future_blocks):
        with torch.autocast(prediction.fine.device.type, enabled=False):
            fine_states = torch.cat((prediction.fine_states, future_fine), dim=1)
            fine_target = fine_states[:, self.fine.context:self.num_frames + 1]
            fine_loss = self.fine.objective(fine_states, prediction.fine.float(), fine_target.float())
            horizon_mse = (prediction.long.float() - future_blocks.float()).square().mean(dim=(0, 2))
            long_mse = horizon_mse.mean()
            long_sigreg = self.fine.sigreg(future_blocks.transpose(0, 1))
            long_loss = self.fine.sim_coeff * long_mse + self.fine.sigreg_coeff * long_sigreg
        return {
            "loss": fine_loss["loss"] + long_loss,
            **{f"level_1/{name}": value for name, value in fine_loss.items()},
            "long/repr_loss": long_mse,
            "long/sigreg_loss": long_sigreg,
            **{f"long/h{h}/prediction_mse": mse for h, mse in zip(self.horizons, horizon_mse, strict=True)},
        }

    def forward(self, observed, future):
        prediction = self.predict(observed)
        return prediction.long, self.loss(prediction, *self.encode_targets(future))
