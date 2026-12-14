"""Hierarchical convolutional JEPA model for video sequences."""

from functools import partial

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from physics_jepa.model import vicreg_loss_3d
from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, LayerNorm, ResidualBlock
from .sigreg import SIGReg


class FrameEncoder(nn.Module):
    """Apply the baseline's spatial CNN stages to individual video frames."""

    def __init__(self, in_chans, dims, num_res_blocks):
        super().__init__()
        downsample = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, padding="same"),
            LayerNorm(dims[0], data_format="channels_first"),
        )
        stages = []
        for stage, (channels, blocks) in enumerate(zip(dims, num_res_blocks, strict=True)):
            if stage:
                downsample = nn.Sequential(
                    LayerNorm(dims[stage - 1], data_format="channels_first"),
                    nn.Conv2d(dims[stage - 1], channels, kernel_size=2, stride=2),
                )
            stages.append(nn.Sequential(
                downsample, *[ResidualBlock(channels, num_spatial_dims=2) for _ in range(blocks)]
            ))
        self.stages = nn.Sequential(*stages)

    def forward(self, frames):
        return self.stages(frames)


class _PairEncoder(nn.Module):
    """Fuse two consecutive spatial maps with a learned temporal kernel."""

    def __init__(self, channels):
        super().__init__()
        self.fuse = nn.Conv3d(channels, channels, (2, 3, 3), padding=(0, 1, 1))
        self.blocks = nn.Sequential(*(ResidualBlock(channels, num_spatial_dims=2) for _ in range(3)))

    def forward(self, pair):
        return self.blocks(self.fuse(pair).squeeze(2))


class _JepaLevel(nn.Module):
    def __init__(self, settings, in_channels, dims, blocks, cfg):
        super().__init__()
        for key in ("window", "stride", "context"):
            value = settings[key]
            if type(value) is not int or value < 1:
                raise ValueError(f"Each level's {key} must be a positive integer.")

        self.window = settings.window
        self.stride = settings.stride
        self.context = settings.context
        self.prediction_mode = cfg.model.get("prediction_mode", "sliding")
        self.regularizer = cfg.model.get("loss", "vicreg")
        self.checkpoint_encoder = cfg.model.get("checkpoint_encoder", False)
        self.sim_coeff = settings.get("sim_coeff", cfg.train.sim_coeff)
        self.sigreg_coeff = settings.get("sigreg_coeff", cfg.train.get("sigreg_coeff", 0.1))
        self.sigreg_grouping = cfg.model.get("sigreg_grouping", "batch_time")
        if self.sigreg_grouping not in ("batch_time", "per_timestep"):
            raise ValueError("Set model.sigreg_grouping to batch_time or per_timestep.")
        self.sigreg = (
            SIGReg(cfg.model.get("sigreg_projections", 256), cfg.model.get("sigreg_knots", 17))
            if self.regularizer == "sigreg" else None
        )
        self.encoder_frames = 16 if len(dims) == 5 else 4
        if self.window > self.encoder_frames:
            raise ValueError(f"This ConvEncoder supports windows up to {self.encoder_frames} input states.")
        self.min_side = 2 ** (len(dims) - 1)
        if self.encoder_frames == 4 and len(dims) > 4:
            # In the spatial-only stages, ConvEncoder still squeezes dimension 2.
            self.min_side *= 2
        channels = dims[-1]
        encoder_type = settings.get("encoder", "cnn")
        encoder = None
        if encoder_type == "pair_cnn":
            if self.window != 2 or in_channels != channels:
                raise ValueError("pair_cnn requires two lower-level maps with the same channel width.")
            self.encoder_frames = 2
            self.min_side = 1
            encoder = _PairEncoder(channels)
        elif encoder_type in ("frame_cnn", "latent_mlp"):
            if self.window != 1:
                raise ValueError(f"The {encoder_type} encoder requires window=1.")
            self.encoder_frames = None
            if encoder_type == "frame_cnn":
                encoder = FrameEncoder(in_channels, dims, blocks)
            else:
                encoder = nn.Sequential(
                    nn.Conv2d(in_channels, channels, kernel_size=1),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, kernel_size=1),
                )
        elif encoder_type != "cnn":
            raise ValueError("Set each level's encoder to cnn, pair_cnn, frame_cnn, or latent_mlp.")
        self.encoder_batch_size = settings.get("encoder_batch_size")
        if self.encoder_batch_size is not None:
            if type(self.encoder_batch_size) is not int or self.encoder_batch_size < 1:
                raise ValueError("encoder_batch_size must be a positive integer.")
        self.encoder = encoder if encoder is not None else ConvEncoder(
            dims=dims,
            num_res_blocks=blocks,
            num_frames=self.encoder_frames,
            in_chans=in_channels,
        )
        self.predictor = ConvPredictor(dims=list(reversed(dims))[:2])
        self.loss_fn = partial(
            vicreg_loss_3d,
            sim_coeff=self.sim_coeff,
            std_coeff=settings.get("std_coeff", cfg.train.std_coeff),
            cov_coeff=settings.get("cov_coeff", cfg.train.cov_coeff),
            n_chunks=5,
        )
        self.context_projection = (
            nn.Conv2d(self.context * channels, channels, kernel_size=1)
            if self.context > 1 else nn.Identity()
        )
        heads = settings.get("direct_horizons", 1)
        if type(heads) is not int or heads < 1 or (
            heads > 1 and (self.prediction_mode != "adjacent" or len(cfg.model.levels) != 1)
        ):
            raise ValueError("Multiple direct horizons require a single level in adjacent mode.")
        self.extra_predictors = nn.ModuleList(
            ConvPredictor(dims=list(reversed(dims))[:2]) for _ in range(heads - 1)
        )

    def encode(self, states):
        """Encode strided windows of a (batch, time, channel, height, width) stream."""
        if self.encoder_frames is None:
            sampled = states[:, ::self.stride]
            batch, steps = sampled.shape[:2]
            windows = sampled.flatten(0, 1)
        else:
            windows = states.unfold(1, self.window, self.stride).movedim(-1, 3)
            batch, steps, channels, frames, height, width = windows.shape
            windows = windows.reshape(batch * steps, channels, frames, height, width)

            # Match the original CNN's temporal size and center its smallest latent grids.
            pad_height = max(0, self.min_side - height)
            pad_width = max(0, self.min_side - width)
            pad_frames = self.encoder_frames - frames
            if pad_frames or pad_height or pad_width:
                windows = F.pad(windows, (
                    pad_width // 2, pad_width - pad_width // 2,
                    pad_height // 2, pad_height - pad_height // 2,
                    pad_frames, 0,
                ))
        chunks = windows.split(self.encoder_batch_size or windows.size(0))
        encoded = [
            checkpoint(self.encoder, chunk, use_reentrant=False)
            if self.checkpoint_encoder and self.training else self.encoder(chunk)
            for chunk in chunks
        ]
        states = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
        return states.unflatten(0, (batch, steps))

    def predict(self, states):
        """Predict the state following each complete context in the input."""
        contexts = states.unfold(1, self.context, 1).movedim(-1, 2)
        batch, steps, context, channels, height, width = contexts.shape
        contexts = contexts.reshape(batch * steps, context * channels, height, width)
        return self.predictor(self.context_projection(contexts)).unflatten(0, (batch, steps))

    def forecast(self, states, future=None):
        """Pair predictions with targets selected by the configured temporal alignment."""
        if self.prediction_mode == "adjacent":
            # At each depth, the last observed map ends just before the first target begins.
            heads = (self.predictor, *self.extra_predictors)
            if future is None or future.size(1) < len(heads):
                raise ValueError("Adjacent prediction requires separately encoded future maps.")
            prediction = torch.stack([head(states[:, -1]) for head in heads], dim=1)
            return prediction, future[:, :len(heads)]
        if self.prediction_mode == "teacher_forced":
            # Give the predictor successive prefixes of the initial context.
            context = F.pad(states[:, :self.context], (0, 0, 0, 0, 0, 0, self.context - 1, 0))
            return self.predict(context), states[:, 1:self.context + 1]
        return self.predict(states[:, :-1]), states[:, self.context:]

    def objective(self, states, prediction, target):
        if self.regularizer == "vicreg":
            if self.extra_predictors:
                # Each direct horizon gets its own variance and covariance statistics.
                terms = [self.loss_fn(p.unsqueeze(2), t.unsqueeze(2))
                         for p, t in zip(prediction.unbind(1), target.unbind(1), strict=True)]
                loss = {key: torch.stack([term[key] for term in terms]).mean() for key in terms[0]}
                for i, term in enumerate(terms):
                    loss[f"h{self.window + i * self.stride}/repr_loss"] = term["repr_loss"]
                return loss
            return self.loss_fn(prediction.transpose(1, 2), target.transpose(1, 2))

        prediction_loss = F.mse_loss(prediction, target)
        losses = {"loss": self.sim_coeff * prediction_loss, "repr_loss": prediction_loss}
        if self.sigreg is not None:
            if self.sigreg_grouping == "per_timestep":
                vectors = states.flatten(2).transpose(0, 1)
            else:
                vectors = states.mean(dim=(-2, -1)).flatten(0, 1)
            regularizer = self.sigreg(vectors)
            losses["loss"] = losses["loss"] + self.sigreg_coeff * regularizer
            losses["sigreg_loss"] = regularizer
        return losses


class HierarchicalJEPA(nn.Module):
    """Encode and predict video latents at each temporal scale."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.model.get("loss", "vicreg") not in ("vicreg", "sigreg", "none"):
            raise ValueError("Set model.loss to vicreg, sigreg, or none.")
        self.prediction_mode = cfg.model.get("prediction_mode", "sliding")
        if self.prediction_mode not in ("sliding", "teacher_forced", "adjacent"):
            raise ValueError("Set model.prediction_mode to sliding, teacher_forced, or adjacent.")
        dims = list(cfg.model.dims)
        blocks = list(cfg.model.num_res_blocks)
        if len(dims) < 4 or len(dims) != len(blocks):
            raise ValueError("ConvEncoder needs at least four stages with one block count per stage.")
        if not cfg.model.levels:
            raise ValueError("Configure at least one entry in model.levels.")

        self.video_channels = cfg.dataset.num_chans
        self.levels = nn.ModuleList(
            _JepaLevel(settings, self.video_channels if i == 0 else dims[-1], dims, blocks, cfg)
            for i, settings in enumerate(cfg.model.levels)
        )
        if self.prediction_mode == "adjacent":
            self._configure_adjacent(cfg)
        self.state_counts(2 * cfg.dataset.num_frames, require_context=True)

    def _configure_adjacent(self, cfg):
        """Use symmetric windows around the same cutoff for every hierarchy depth."""
        first = self.levels[0]
        if len(self.levels) > 3 or first.window != 16 or first.stride not in (4, 8, 16):
            raise ValueError("Adjacent forecasts require 1–3 levels and 16-frame L1 windows at stride 4, 8 or 16.")
        if any(level.context != 1 or level.regularizer != "vicreg" for level in self.levels):
            raise ValueError("Adjacent forecasts require context=1 and VICReg at every level.")
        if any(level.stride != 1 or not isinstance(level.encoder, _PairEncoder) for level in self.levels[1:]):
            raise ValueError("Each upper level requires pair_cnn with stride 1.")

        self.cutoff = cfg.dataset.num_frames
        self.history_frames = first.window + (len(self.levels) - 1) * first.stride
        count = len(self.levels) + len(first.extra_predictors)
        self.horizons = tuple(first.window + i * first.stride for i in range(count))
        if self.cutoff < self.horizons[-1]:
            raise ValueError(f"Each half needs at least {self.horizons[-1]} frames for these horizons.")

    def _validate_video(self, video: torch.Tensor):
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError("Expected a video tensor with shape (batch, channel, time, height, width).")
        if video.size(1) != self.video_channels:
            raise ValueError(f"Expected {self.video_channels} video channels, got {video.size(1)}.")

    def state_counts(self, num_frames, *, require_context=False):
        """Return the count at each level before allocating encoder activations."""
        if self.prediction_mode == "adjacent" and require_context:
            if num_frames != 2 * self.cutoff:
                raise ValueError(f"Adjacent forecasts expect {2 * self.cutoff} frames, got {num_frames}.")
            # Counts describe the observed branch only. Targets are encoded independently.
            return self.state_counts(self.history_frames)
        counts = []
        for number, level in enumerate(self.levels, start=1):
            num_frames = max(0, 1 + (num_frames - level.window) // level.stride)
            minimum = level.context + 1 if require_context else 1
            if num_frames < minimum:
                raise ValueError(
                    f"Level {number} has {num_frames} states and needs {minimum}. "
                    "Increase the input frames or reduce the window, stride or context."
                )
            counts.append(num_frames)
        return counts

    def encode(self, video: torch.Tensor):
        """Return one (batch, time, channel, height, width) tensor per level."""
        self._validate_video(video)
        states = video.transpose(1, 2)
        hierarchy = []
        for number, level in enumerate(self.levels, start=1):
            if states.size(1) < level.window:
                raise ValueError(f"Level {number} needs {level.window} input states to encode a window.")
            states = level.encode(states)
            hierarchy.append(states)
        return hierarchy

    def forecast(self, video: torch.Tensor):
        """Return the encoded states, predictions and objective terms per level."""
        self._validate_video(video)
        self.state_counts(video.size(2), require_context=True)
        metrics = {}
        losses = []
        forecasts = []
        adjacent = self.prediction_mode == "adjacent"
        if adjacent:
            # Split first so no convolution can cross the cutoff. Both halves share weights.
            observed = self.encode(video[:, :, self.cutoff - self.history_frames:self.cutoff])
            targets = self.encode(video[:, :, self.cutoff:self.cutoff + self.horizons[-1]])
        else:
            observed = self.encode(video)
            targets = [None] * len(self.levels)
        for number, (level, states, future) in enumerate(zip(self.levels, observed, targets, strict=True), 1):
            prediction, target = level.forecast(states, future)
            loss = level.objective(states, prediction, target)
            losses.append(loss["loss"])
            forecasts.append((states, prediction, target))
            for key, value in loss.items():
                metrics[f"level_{number}/{key}"] = value

        metrics["loss"] = torch.stack(losses).mean() if adjacent else torch.stack(losses).sum()
        return forecasts, metrics

    def forward(self, video: torch.Tensor):
        forecasts, metrics = self.forecast(video)
        return forecasts[-1][1], metrics
