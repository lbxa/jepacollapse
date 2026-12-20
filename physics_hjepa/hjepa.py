"""Hierarchical convolutional JEPA model for video sequences."""

from enum import StrEnum
from hashlib import blake2b
from typing import assert_never

from omegaconf import DictConfig
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, LayerNorm, ResidualBlock
from regularizers import VICReg
from .run_config import RunConfig, state_count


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


class SpatiotemporalEncoder(nn.Module):
    """Combine ordered blocks of states without mixing adjacent prediction targets."""

    def __init__(self, in_channels, channels, window, stride, *, hidden=None):
        super().__init__()
        spatial_stride = 2 if hidden is not None else 1
        layers = [
            nn.Conv3d(in_channels, hidden or channels, kernel_size=(window, 3, 3),
                      stride=(stride, spatial_stride, spatial_stride), padding=(0, 1, 1))
        ]
        if hidden is not None:
            layers.extend([
                nn.GELU(),
                nn.Conv3d(hidden, channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            ])
        self.layers = nn.Sequential(*layers)

    def forward(self, states):
        return self.layers(states.transpose(1, 2)).transpose(1, 2)


class _EncoderType(StrEnum):
    CNN = "cnn"
    FRAME_CNN = "frame_cnn"
    LATENT_CONV = "latent_conv"
    LATENT_MLP = "latent_mlp"
    IDENTITY = "identity"


def _stream_seed(seed: int, stream: str, level: int, microbatch: int) -> int:
    """Key each draw by its position so retries and different depths agree."""
    key = f"{seed}/{stream}/{level}/{microbatch}".encode()
    return int.from_bytes(blake2b(key, digest_size=8).digest(), "little")


class _PredictionMode(StrEnum):
    SLIDING = "sliding"
    TEACHER_FORCED = "teacher_forced"


class _JepaLevel(nn.Module):
    def __init__(self, settings, in_channels, dims, blocks, cfg, prediction_mode: _PredictionMode,
                 *, level_number: int) -> None:
        super().__init__()
        for key in ("window", "stride", "context"):
            value = getattr(settings, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"Each level's {key} must be a positive integer.")

        self.window = settings.window
        self.stride = settings.stride
        self.context = settings.context
        self.prediction_mode = prediction_mode
        self.stop_gradient = settings.get("stop_gradient", False)
        if type(self.stop_gradient) is not bool:
            raise ValueError("stop_gradient must be a boolean.")
        self.checkpoint_encoder = cfg.model.get("checkpoint_encoder", False)
        name = settings.get("encoder", "cnn")
        try:
            self.encoder_type = _EncoderType(name)
        except ValueError:
            raise ValueError(f"Unknown H-JEPA encoder {name!r}.") from None
        self.dense_readout = settings.get("dense_readout", False)
        if self.dense_readout and self.encoder_type not in (_EncoderType.LATENT_MLP, _EncoderType.IDENTITY):
            raise ValueError("A dense readout requires a single-state latent MLP or identity.")
        channels = dims[-1]
        encoder: nn.Module
        self.compression = None
        match self.encoder_type:
            case _EncoderType.CNN:
                self.encoder_frames = 16 if len(dims) == 5 else 4
                self.min_side = 2 ** (len(dims) - 1)
                if self.encoder_frames == 4 and len(dims) > 4:
                    # In the spatial-only stages, ConvEncoder still squeezes dimension 2.
                    self.min_side *= 2
                if self.window > self.encoder_frames:
                    raise ValueError(f"This ConvEncoder supports windows up to {self.encoder_frames} input states.")
                encoder = ConvEncoder(
                    dims=dims,
                    num_res_blocks=blocks,
                    num_frames=self.encoder_frames,
                    in_chans=in_channels,
                )
            case _EncoderType.FRAME_CNN:
                encoder = FrameEncoder(in_channels, dims, blocks)
                if compression := settings.get("compression"):
                    if len(compression) != 2 or any(type(c) is not int or c < 1 for c in compression):
                        raise ValueError("Frame compression needs two positive channel counts.")
                    hidden, channels = compression
                    self.compression = SpatiotemporalEncoder(
                        dims[-1], channels, self.window, self.stride, hidden=hidden,
                    )
                elif self.window != 1:
                    raise ValueError("Multi-frame windows require learned frame compression.")
            case _EncoderType.LATENT_CONV:
                channels = settings.channels
                if type(channels) is not int or channels < 1:
                    raise ValueError("The latent convolution needs a positive channel count.")
                encoder = SpatiotemporalEncoder(in_channels, channels, self.window, self.stride)
            case _EncoderType.IDENTITY:
                if self.window != 1 or settings.get("channels", in_channels) != in_channels:
                    raise ValueError("Identity requires window=1 and unchanged channels.")
                channels = in_channels
                encoder = nn.Identity()
            case _EncoderType.LATENT_MLP:
                if self.window != 1:
                    raise ValueError("The latent_mlp encoder requires window=1.")
                channels = settings.get("channels", channels)
                hidden = settings.get("hidden", channels)
                if any(type(c) is not int or c < 1 for c in (hidden, channels)):
                    raise ValueError("Latent MLP hidden and output widths must be positive integers.")
                # A shared MLP at each grid location keeps spatial coordinates intact.
                layers = []
                if settings.get("input_norm", False):
                    layers.append(LayerNorm(in_channels, data_format="channels_first"))
                # Keep the following predictor's CPU initialization identical to identity.
                paired = cfg.model.get("paired_sampling", False)
                with torch.random.fork_rng(devices=[], enabled=paired):
                    if paired:
                        seed = _stream_seed(cfg.train.seed, "mlp", level_number, 0)
                        torch.random.default_generator.manual_seed(seed)
                    encoder = nn.Sequential(
                        *layers,
                        nn.Conv2d(in_channels, hidden, kernel_size=1),
                        nn.GELU(),
                        nn.Conv2d(hidden, channels, kernel_size=1),
                    )
            case _:
                assert_never(self.encoder_type)

        self.encoder_batch_size = settings.get("encoder_batch_size")
        if self.encoder_batch_size is not None and (
            type(self.encoder_batch_size) is not int or self.encoder_batch_size < 1
        ):
            raise ValueError("encoder_batch_size must be a positive integer.")
        self.encoder = encoder
        self.channels = channels
        self.predictor = ConvPredictor(dims=[channels])
        objective = settings.get("objective", "full")
        if objective not in ("full", "prediction", "regularization"):
            raise ValueError(f"Unknown VICReg objective {objective!r}.")
        self.vicreg = VICReg(
            sim_coeff=0 if objective == "regularization" else settings.get("sim_coeff", cfg.train.sim_coeff),
            std_coeff=0 if objective == "prediction" else settings.get("std_coeff", cfg.train.std_coeff),
            cov_coeff=0 if objective == "prediction" else settings.get("cov_coeff", cfg.train.cov_coeff),
            n_chunks=5,
        )
        self.context_projection = (
            nn.Conv2d(self.context * channels, channels, kernel_size=1)
            if self.context > 1 else nn.Identity()
        )

    def _pad_cnn_windows(self, windows: torch.Tensor) -> torch.Tensor:
        """Match the CNN's temporal size and center small latent grids."""
        frames, height, width = windows.shape[-3:]
        pad_height = max(0, self.min_side - height)
        pad_width = max(0, self.min_side - width)
        pad_frames = self.encoder_frames - frames
        if not (pad_frames or pad_height or pad_width):
            return windows
        return F.pad(windows, (
            pad_width // 2, pad_width - pad_width // 2,
            pad_height // 2, pad_height - pad_height // 2,
            pad_frames, 0,
        ))

    def encode_frames(self, windows, *, keep=None):
        """Encode selected frames or windows and preserve their time coordinates."""
        batch, steps = windows.shape[:2]
        if keep is not None:
            windows = windows[:, keep]
        if self.encoder_type is _EncoderType.CNN:
            windows = self._pad_cnn_windows(windows)
        chunks = windows.flatten(0, 1).split(self.encoder_batch_size or batch * windows.size(1))
        encoded = [
            checkpoint(self.encoder, chunk, use_reentrant=False)
            if self.checkpoint_encoder and self.training else self.encoder(chunk)
            for chunk in chunks
        ]
        states = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
        states = states.unflatten(0, (batch, -1))
        if keep is None:
            return states
        full = states.new_zeros(batch, steps, *states.shape[2:])
        full[:, keep] = states
        return full

    def frame_states(self, frames):
        """Align temporal filters to the start of this observation window."""
        if self.compression is not None:
            return self.compression(frames)
        return frames[:, ::self.stride]

    def encode(self, states: torch.Tensor, *, keep: list[int] | None = None) -> torch.Tensor:
        """Encode strided windows of a (batch, time, channel, height, width) stream."""
        match self.encoder_type:
            case _EncoderType.CNN:
                windows = states.unfold(1, self.window, self.stride).movedim(-1, 3)
                return self.encode_frames(windows, keep=keep)
            case _EncoderType.FRAME_CNN:
                if keep is not None:
                    keep = sorted({t * self.stride + k for t in keep for k in range(self.window)})
                return self.frame_states(self.encode_frames(states, keep=keep))
            case _EncoderType.LATENT_CONV:
                return self.encoder(states)
            case _EncoderType.LATENT_MLP | _EncoderType.IDENTITY:
                return self.encode_frames(states[:, ::self.stride], keep=keep)
            case _:
                assert_never(self.encoder_type)

    def predict(self, states):
        """Predict the state following each complete context in the input."""
        contexts = states.unfold(1, self.context, 1).movedim(-1, 2)
        batch, steps, context, channels, height, width = contexts.shape
        contexts = contexts.reshape(batch * steps, context * channels, height, width)
        return self.predictor(self.context_projection(contexts)).unflatten(0, (batch, steps))

    def forecast(self, states):
        """Return the prediction and target used by the training loss."""
        return self.forecast_with_persistence(states)[:2]

    def forecast_with_persistence(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Align each prediction with its target and the state immediately before it."""
        match self.prediction_mode:
            case _PredictionMode.TEACHER_FORCED:
                # Give the predictor successive prefixes of the initial context.
                previous = states[:, :self.context]
                context = F.pad(previous, (0, 0, 0, 0, 0, 0, self.context - 1, 0))
                return self.predict(context), states[:, 1:self.context + 1], previous
            case _PredictionMode.SLIDING:
                return self.predict(states[:, :-1]), states[:, self.context:], states[:, self.context - 1:-1]
            case _:
                assert_never(self.prediction_mode)


class HierarchicalJEPA(nn.Module):
    """Encode and predict video latents at each temporal scale."""

    def __init__(self, cfg: RunConfig | DictConfig):
        super().__init__()
        if cfg.model.get("loss", "vicreg") != "vicreg":
            raise ValueError("H-JEPA requires model.loss=vicreg.")
        try:
            self.prediction_mode = _PredictionMode(cfg.model.get("prediction_mode", "sliding"))
        except ValueError:
            raise ValueError("Set model.prediction_mode to sliding or teacher_forced.") from None
        dims = list(cfg.model.dims)
        blocks = list(cfg.model.num_res_blocks)
        if len(dims) < 4 or len(dims) != len(blocks):
            raise ValueError("ConvEncoder needs at least four stages with one block count per stage.")
        if not cfg.model.levels:
            raise ValueError("Configure at least one entry in model.levels.")

        self.video_channels = cfg.dataset.num_chans
        self.paired_seed = cfg.train.seed if cfg.model.get("paired_sampling", False) else None
        self.levels = nn.ModuleList()
        channels = self.video_channels
        for number, settings in enumerate(cfg.model.levels, 1):
            level = _JepaLevel(settings, channels, dims, blocks, cfg, self.prediction_mode, level_number=number)
            self.levels.append(level)
            channels = level.channels
        if self.levels[0].dense_readout:
            raise ValueError("A dense readout needs a lower level to encode.")
        self.state_counts(cfg.dataset.num_frames)
        self.state_counts(2 * cfg.dataset.num_frames, require_context=True)

    def state_counts(self, num_frames, *, require_context=False):
        """Return the count at each level before allocating encoder activations."""
        counts = []
        for number, level in enumerate(self.levels, start=1):
            num_frames = state_count(
                number, num_frames, level.window, level.stride,
                minimum=level.context + 1 if require_context else 1,
                cover_all=level.compression is not None or level.encoder_type is _EncoderType.LATENT_CONV,
            )
            counts.append(num_frames)
        return counts

    def _generator(self, stream, level, microbatch, device="cpu"):
        if self.paired_seed is None or microbatch is None:
            return None
        seed = _stream_seed(self.paired_seed, stream, level, microbatch)
        return torch.Generator(device=device).manual_seed(seed)

    def _training_crops(self, counts, microbatch=None):
        """One uniformly sampled history + successor per level, shared by the batch."""
        crops = []
        for index, (level, count) in enumerate(zip(self.levels, counts, strict=True), 1):
            length = level.context + 1
            rng = self._generator("crop", index, microbatch)
            start = 0
            if count > length:
                start = torch.randint(count - length + 1, (), generator=rng).item()
            crops.append(slice(start, start + length))

        # Keep the frame batches identical even when one arm has no upper crop.
        if self.paired_seed is not None:
            return crops, None

        # Trace all retained states back to Level 1 before running the frame CNN.
        needed = set()
        for i in reversed(range(len(self.levels))):
            crop = crops[i]
            needed.update(range(crop.start, crop.stop))
            if i:
                level = self.levels[i]
                needed = {t * level.stride + k for t in needed for k in range(level.window)}
        return crops, sorted(needed)

    def encode(self, video: torch.Tensor, *, require_context=False, sample_crops=False, microbatch=None):
        """Return one (batch, time, channel, height, width) tensor per level."""
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError("Expected a video tensor with shape (batch, channel, time, height, width).")
        if video.size(1) != self.video_channels:
            raise ValueError(f"Expected {self.video_channels} video channels, got {video.size(1)}.")
        counts = self.state_counts(video.size(2), require_context=require_context or sample_crops)
        crops, keep = self._training_crops(counts, microbatch) if sample_crops else (None, None)
        self.last_crop_starts = tuple(crop.start for crop in crops) if crops else ()
        states = video.transpose(1, 2)
        hierarchy = []
        for i, level in enumerate(self.levels):
            if level.stop_gradient:
                states = states.detach()
            states = level.encode(states, keep=keep if i == 0 else None)
            hierarchy.append(states[:, crops[i]] if crops else states)
        return hierarchy

    def forward(self, video: torch.Tensor, *, microbatch: int | None = None):
        if self.training and self.paired_seed is not None and microbatch is None:
            raise ValueError("Paired training requires the absolute microbatch index.")
        sample = self.training and self.prediction_mode is _PredictionMode.TEACHER_FORCED
        hierarchy = self.encode(video, require_context=True, sample_crops=sample, microbatch=microbatch)
        metrics = {}
        losses = []
        for index, (level, states) in enumerate(zip(self.levels, hierarchy, strict=True), 1):
            prediction, target = level.forecast(states)
            # The reference loss expects (batch, channel, time, height, width).
            rng = self._generator("vicreg", index, microbatch, states.device)
            terms = level.vicreg(prediction.transpose(1, 2), target.transpose(1, 2), generator=rng)
            losses.append(terms["loss"])
            metrics.update({f"level_{index}/{key}": value for key, value in terms.items()})
        metrics["loss"] = torch.stack(losses).sum()
        return prediction, metrics
