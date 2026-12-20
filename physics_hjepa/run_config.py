"""Parse one complete Active Matter H-JEPA run before allocating resources."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


Count = Annotated[StrictInt, Field(gt=0)]
Nonnegative = Annotated[StrictInt, Field(ge=0)]
Coefficient = Annotated[StrictInt | StrictFloat, Field(ge=0)]
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]+$")]
Study = Annotated[str, Field(pattern=r"^E[0-9]{3,}$")]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    def get(self, key: str, default=None):
        """Support optional fields read by the shared JEPA trainer and evaluators."""
        return getattr(self, key, default)


class Dataset(Settings):
    name: Literal["active_matter"]
    num_frames: Count
    num_frames_per_patch: Count
    num_chans: Count
    resolution: Count
    offset: Count


class FrameLevel(Settings):
    encoder: Literal["frame_cnn"]
    window: Count
    stride: Count
    context: Count
    encoder_batch_size: Count
    compression: tuple[Count, Count]


class UpperLevel(Settings):
    window: StrictInt = Field(ge=1, le=1)
    stride: Count
    context: Count
    dense_readout: StrictBool
    stop_gradient: StrictBool = False
    objective: Literal["full", "prediction", "regularization"] = "full"


class LatentLevel(UpperLevel):
    encoder: Literal["latent_mlp"]
    channels: Count
    hidden: Count
    input_norm: StrictBool


class IdentityLevel(UpperLevel):
    encoder: Literal["identity"]


class Model(Settings):
    dims: tuple[Count, ...] = Field(min_length=4)
    num_res_blocks: tuple[Nonnegative, ...]
    prediction_mode: Literal["teacher_forced", "sliding"]
    checkpoint_encoder: StrictBool
    loss: Literal["vicreg"]
    levels: tuple[FrameLevel] | tuple[FrameLevel, LatentLevel | IdentityLevel]
    paired_sampling: StrictBool = False

    @model_validator(mode="after")
    def stages(self) -> Self:
        if len(self.dims) != len(self.num_res_blocks):
            raise ValueError("Each encoder stage needs a residual block count")
        return self


class Training(Settings):
    seed: Nonnegative
    device: Literal["cuda", "cpu"]
    required_gpu: Identifier | None
    num_epochs: Count
    warmup_epochs: Nonnegative
    batch_size: Count
    accumulation: Count
    num_workers: Nonnegative
    prefetch_factor: Count | None
    expected_windows: Count
    lr: StrictFloat = Field(gt=0)
    min_lr: StrictFloat = Field(ge=0)
    weight_decay: Coefficient
    sim_coeff: Coefficient
    std_coeff: Coefficient
    cov_coeff: Coefficient
    probe_every: Count | None
    probe_all_levels: StrictBool = False
    collapse_every: Count | Literal["probes"] | None
    restart_every: Count | None
    trace: StrictBool
    wandb: StrictBool

    @model_validator(mode="after")
    def schedule(self) -> Self:
        if self.warmup_epochs > self.num_epochs or self.min_lr > self.lr:
            raise ValueError("Warmup and minimum learning rate must fit the training schedule")
        if bool(self.num_workers) != (self.prefetch_factor is not None):
            raise ValueError("Set prefetch_factor for parallel loading and null for serial loading")
        if self.required_gpu and self.device != "cuda":
            raise ValueError("required_gpu needs a CUDA run")
        return self


class RunConfig(Settings):
    experiment: Identifier
    experiment_ids: tuple[Study, ...] = Field(min_length=1)
    dataset: Dataset
    model: Model
    train: Training

    @model_validator(mode="after")
    def timeline(self) -> Self:
        # Frozen embeddings use the observation alone. Training also uses the target clip.
        frames = self.dataset.num_frames
        for length, forecasting in ((frames, False), (2 * frames, True)):
            for i, level in enumerate(self.model.levels, 1):
                length = state_count(i, length, level.window, level.stride,
                                     minimum=level.context + 1 if forecasting else 1,
                                     cover_all=isinstance(level, FrameLevel))
        return self

    def trainer_config(self, output: Path, run_id: str) -> "TrainingRun":
        return TrainingRun(**dict(self), run_id=run_id, out_path=output, results_path=output / "results.tsv")


class TrainingRun(RunConfig):
    """The same immutable settings with the job's identity and destinations attached."""
    run_id: Identifier
    out_path: Path
    results_path: Path


def state_count(number: int, inputs: int, window: int, stride: int, *, minimum: int, cover_all: bool) -> int:
    """Apply the same window geometry to a run file and to the model's actual input."""
    if cover_all and (stride > window or (inputs - window) % stride):
        raise ValueError(
            f"Level {number} would skip input states. Its {inputs} states must be covered "
            f"by complete windows of size {window} with stride {stride}."
        )
    count = max(0, 1 + (inputs - window) // stride)
    if count < minimum:
        raise ValueError(
            f"Level {number} has {count} states and needs {minimum}. "
            "Increase the input frames or reduce the window, stride or context."
        )
    return count


def load_run(path: Path) -> RunConfig:
    try:
        return RunConfig.model_validate(YAML(typ="safe").load(path.read_text()))
    except (YAMLError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
