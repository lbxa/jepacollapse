"""History-only ablation of the shared multi-horizon JEPA recipe."""

from hashlib import sha256
from pathlib import Path

from omegaconf import OmegaConf
import torch

from .hjepa_multihorizon import HorizonPrediction, MultiHorizonJEPA
from .train_hjepa import HJepaTrainer
from physics_jepa.utils.hydra import compose


HISTORY_FRAMES = (1, 8)
SEEDS = (0, 1)
TRAIN_WINDOWS = 3150
BASE_CONFIG = "train_activematter_hjepa_multihorizon.yaml"
MATCHED_OVERRIDES = (
    "model.loss=sigreg",
    "model.sigreg_grouping=per_timestep",
    "model.sigreg_projections=256",
    "model.sigreg_knots=17",
    "train.sigreg_coeff=0.09",
    "tracking.group=active-matter-hjepa-history-width",
    "tracking.selection_metric=val/probe/mean/level_1/linear/mse_mean",
)


def history_config(config_dir, history_frames, seed, runtime_overrides=()):
    """Use the existing learned-block recipe with a history-only frame count."""
    if history_frames not in HISTORY_FRAMES or seed not in SEEDS:
        raise ValueError("Use one or eight history frames and seed 0 or 1.")
    cfg = compose(str(Path(config_dir) / BASE_CONFIG), [
        *runtime_overrides,
        *MATCHED_OVERRIDES,
        "hierarchy_mode=hjepa8",
        f"train.seed={seed}",
        f"+model.long_forecast.history_input_frames={history_frames}",
        f"tracking.name=history{history_frames}-s{seed}",
    ])
    OmegaConf.update(cfg, "history_window_source_sha256", sha256(Path(__file__).read_bytes()).hexdigest(), force_add=True)
    return cfg


def flat_config(config_dir, seed, runtime_overrides=()):
    """Reproduce the same-SIGReg flat multi-horizon control."""
    if seed not in SEEDS:
        raise ValueError("Use seed 0 or 1 for the flat control.")
    return compose(str(Path(config_dir) / BASE_CONFIG), [
        *runtime_overrides,
        *MATCHED_OVERRIDES,
        "hierarchy_mode=flat",
        f"train.seed={seed}",
        f"tracking.name=history-flat-s{seed}",
    ])


class HistoryWindowJEPA(MultiHorizonJEPA):
    """Keep the future encoder and loss shared with the learned-block model."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.history_input_frames = cfg.model.long_forecast.history_input_frames
        if (self.history, self.window, self.num_frames, self.horizons) != ("learned", 8, 32, (8, 16, 32)):
            raise ValueError("The history ablation uses four learned history blocks and horizons 8, 16, and 32.")
        if self.history_input_frames not in HISTORY_FRAMES:
            raise ValueError("Use one or eight input frames for each history token.")

    def predict(self, observed):
        if self.history_input_frames == self.window:
            return super().predict(observed)
        if observed.size(2) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} observed frames, got {observed.size(2)}.")

        with self._autocast(observed):
            fine_states = self.fine.encode(observed.transpose(1, 2))
            vectors = fine_states.mean(dim=(-2, -1))
            windows = vectors.unflatten(1, (-1, self.window))
            # Repeat each right endpoint while retaining the full eight-slot MLP.
            blocks = self._encode_blocks(windows[:, :, -1:, :].expand_as(windows))
            with torch.autocast(observed.device.type, enabled=False):
                _, hidden = self.long_predictor(blocks.float())
            long = self.long_heads(hidden[0]).unflatten(-1, (len(self.horizons), -1))
            fine = self.fine.predict(fine_states)
        return HorizonPrediction(fine_states, blocks, fine, long)


class HistoryWindowTrainer(HJepaTrainer):
    """Use the existing tracked training and evaluation for the ablation."""

    def get_model_components(self):
        if self.world_size != 1:
            raise ValueError("The history-window recipe uses one device per run.")
        if (
            self.device.type == "cuda"
            and self.train_cfg.precision == "bf16"
            and not torch.cuda.is_bf16_supported(including_emulation=False)
        ):
            raise ValueError("The paired BF16 runs need a GPU with native BF16 support.")
        return [HistoryWindowJEPA(self.cfg).to(self.device)], None
