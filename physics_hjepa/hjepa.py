"""Hierarchical convolutional JEPA model for video sequences."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, LayerNorm, ResidualBlock
from regularizers import VICReg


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
        self.checkpoint_encoder = cfg.model.get("checkpoint_encoder", False)
        self.encoder_frames = 16 if len(dims) == 5 else 4
        encoder_type = settings.get("encoder", "cnn")
        self.dense_readout = settings.get("dense_readout", False)
        if self.dense_readout and encoder_type != "latent_mlp":
            raise ValueError("A dense readout requires a single-state latent MLP.")
        if encoder_type == "cnn" and self.window > self.encoder_frames:
            raise ValueError(f"This ConvEncoder supports windows up to {self.encoder_frames} input states.")
        self.min_side = 2 ** (len(dims) - 1)
        if self.encoder_frames == 4 and len(dims) > 4:
            # In the spatial-only stages, ConvEncoder still squeezes dimension 2.
            self.min_side *= 2
        channels = dims[-1]
        encoder = None
        self.compression = None
        if encoder_type == "frame_cnn":
            encoder = FrameEncoder(in_channels, dims, blocks)
            if settings.get("compression"):
                if len(settings.compression) != 2 or any(type(c) is not int or c < 1 for c in settings.compression):
                    raise ValueError("Frame compression needs two positive channel counts.")
                hidden, channels = settings.compression
                self.compression = SpatiotemporalEncoder(
                    dims[-1], channels, self.window, self.stride, hidden=hidden,
                )
            elif self.window != 1:
                raise ValueError("Multi-frame windows require learned frame compression.")
        elif encoder_type == "latent_conv":
            channels = settings.channels
            if type(channels) is not int or channels < 1:
                raise ValueError("The latent convolution needs a positive channel count.")
            encoder = SpatiotemporalEncoder(in_channels, channels, self.window, self.stride)
        elif encoder_type == "latent_mlp":
            if self.window != 1:
                raise ValueError(f"The {encoder_type} encoder requires window=1.")
            self.encoder_frames = None
            channels = settings.get("channels", channels)
            hidden = settings.get("hidden", channels)
            if any(type(c) is not int or c < 1 for c in (hidden, channels)):
                raise ValueError("Latent MLP hidden and output widths must be positive integers.")
            # A shared MLP at each grid location keeps spatial coordinates intact.
            layers = []
            if settings.get("input_norm", False):
                layers.append(LayerNorm(in_channels, data_format="channels_first"))
            encoder = nn.Sequential(
                *layers,
                nn.Conv2d(in_channels, hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(hidden, channels, kernel_size=1),
            )
        elif encoder_type != "cnn":
            raise ValueError(f"Unknown H-JEPA encoder {encoder_type!r}.")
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
        self.channels = channels
        self.predictor = ConvPredictor(dims=[channels])
        self.vicreg = VICReg(
            sim_coeff=settings.get("sim_coeff", cfg.train.sim_coeff),
            std_coeff=settings.get("std_coeff", cfg.train.std_coeff),
            cov_coeff=settings.get("cov_coeff", cfg.train.cov_coeff),
            n_chunks=5,
        )
        self.context_projection = (
            nn.Conv2d(self.context * channels, channels, kernel_size=1)
            if self.context > 1 else nn.Identity()
        )

    def encode_frames(self, windows):
        """Run the independent encoder on a batch of frames or temporal windows."""
        batch = windows.size(0)
        chunks = windows.flatten(0, 1).split(self.encoder_batch_size or batch * windows.size(1))
        encoded = [
            checkpoint(self.encoder, chunk, use_reentrant=False)
            if self.checkpoint_encoder and self.training else self.encoder(chunk)
            for chunk in chunks
        ]
        states = encoded[0] if len(encoded) == 1 else torch.cat(encoded)
        return states.unflatten(0, (batch, -1))

    def frame_states(self, frames):
        """Align temporal filters to the start of this observation window."""
        if self.compression is not None:
            return self.compression(frames)
        return frames[:, ::self.stride]

    def encode(self, states, *, keep=None):
        """Encode strided windows of a (batch, time, channel, height, width) stream."""
        if isinstance(self.encoder, SpatiotemporalEncoder):
            return self.encoder(states)
        framewise = isinstance(self.encoder, FrameEncoder)
        if framewise:
            windows = states
            if keep is not None:
                keep = sorted({t * self.stride + k for t in keep for k in range(self.window)})
        elif self.encoder_frames is None:
            windows = states[:, ::self.stride]
        else:
            windows = states.unfold(1, self.window, self.stride).movedim(-1, 3)
        batch, steps = windows.shape[:2]
        if keep is not None:
            windows = windows[:, keep]
        if windows.ndim == 6:
            frames, height, width = windows.shape[-3:]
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
        states = self.encode_frames(windows)
        if keep is not None:
            # Preserve time coordinates for the temporal filters and upper-level windows.
            full = states.new_zeros(batch, steps, *states.shape[2:])
            full[:, keep] = states
            states = full
        return self.frame_states(states) if framewise else states

    def predict(self, states):
        """Predict the state following each complete context in the input."""
        contexts = states.unfold(1, self.context, 1).movedim(-1, 2)
        batch, steps, context, channels, height, width = contexts.shape
        contexts = contexts.reshape(batch * steps, context * channels, height, width)
        return self.predictor(self.context_projection(contexts)).unflatten(0, (batch, steps))

    def forecast(self, states):
        """Pair predictions with targets selected by the configured temporal alignment."""
        if self.prediction_mode == "teacher_forced":
            # Give the predictor successive prefixes of the initial context.
            context = F.pad(states[:, :self.context], (0, 0, 0, 0, 0, 0, self.context - 1, 0))
            return self.predict(context), states[:, 1:self.context + 1]
        return self.predict(states[:, :-1]), states[:, self.context:]


class HierarchicalJEPA(nn.Module):
    """Encode and predict video latents at each temporal scale."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.model.get("loss", "vicreg") != "vicreg":
            raise ValueError("H-JEPA requires model.loss=vicreg.")
        self.prediction_mode = cfg.model.get("prediction_mode", "sliding")
        if self.prediction_mode not in ("sliding", "teacher_forced"):
            raise ValueError("Set model.prediction_mode to sliding or teacher_forced.")
        dims = list(cfg.model.dims)
        blocks = list(cfg.model.num_res_blocks)
        if len(dims) < 4 or len(dims) != len(blocks):
            raise ValueError("ConvEncoder needs at least four stages with one block count per stage.")
        if not cfg.model.levels:
            raise ValueError("Configure at least one entry in model.levels.")

        self.video_channels = cfg.dataset.num_chans
        self.levels = nn.ModuleList()
        channels = self.video_channels
        for settings in cfg.model.levels:
            level = _JepaLevel(settings, channels, dims, blocks, cfg)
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
            if level.compression is not None or isinstance(level.encoder, SpatiotemporalEncoder):
                if level.stride > level.window or (num_frames - level.window) % level.stride:
                    raise ValueError(
                        f"Level {number} would skip input states. Its {num_frames} states must be covered "
                        f"by complete windows of size {level.window} with stride {level.stride}."
                    )
            num_frames = max(0, 1 + (num_frames - level.window) // level.stride)
            minimum = level.context + 1 if require_context else 1
            if num_frames < minimum:
                raise ValueError(
                    f"Level {number} has {num_frames} states and needs {minimum}. "
                    "Increase the input frames or reduce the window, stride or context."
                )
            counts.append(num_frames)
        return counts

    def _training_crops(self, counts):
        """One uniformly sampled history + successor per level, shared by the batch."""
        crops = []
        for level, count in zip(self.levels, counts, strict=True):
            length = level.context + 1
            start = torch.randint(count - length + 1, ()).item() if count > length else 0
            crops.append(slice(start, start + length))

        # Trace all retained states back to Level 1 before running the frame CNN.
        needed = set()
        for i in reversed(range(len(self.levels))):
            crop = crops[i]
            needed.update(range(crop.start, crop.stop))
            if i:
                level = self.levels[i]
                needed = {t * level.stride + k for t in needed for k in range(level.window)}
        return crops, sorted(needed)

    def encode(self, video: torch.Tensor, *, require_context=False, sample_crops=False):
        """Return one (batch, time, channel, height, width) tensor per level."""
        if not isinstance(video, torch.Tensor) or video.ndim != 5:
            raise ValueError("Expected a video tensor with shape (batch, channel, time, height, width).")
        if video.size(1) != self.video_channels:
            raise ValueError(f"Expected {self.video_channels} video channels, got {video.size(1)}.")
        counts = self.state_counts(video.size(2), require_context=require_context or sample_crops)
        crops, keep = self._training_crops(counts) if sample_crops else (None, None)
        self.last_crop_starts = tuple(crop.start for crop in crops) if crops else ()
        states = video.transpose(1, 2)
        hierarchy = []
        for i, level in enumerate(self.levels):
            states = level.encode(states, keep=keep if i == 0 else None)
            hierarchy.append(states[:, crops[i]] if crops else states)
        return hierarchy

    def forward(self, video: torch.Tensor):
        sample = self.training and self.prediction_mode == "teacher_forced"
        hierarchy = self.encode(video, require_context=True, sample_crops=sample)
        metrics = {}
        losses = []
        for index, (level, states) in enumerate(zip(self.levels, hierarchy, strict=True), 1):
            prediction, target = level.forecast(states)
            # The reference loss expects (batch, channel, time, height, width).
            terms = level.vicreg(prediction.transpose(1, 2), target.transpose(1, 2))
            losses.append(terms["loss"])
            metrics.update({f"level_{index}/{key}": value for key, value in terms.items()})
        metrics["loss"] = torch.stack(losses).sum()
        return prediction, metrics
