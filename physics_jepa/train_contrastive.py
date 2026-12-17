"""Reference JEPA with clip-level and run-level anti-collapse terms (E008).

The encoder, predictor and VICReg loss are the reference ones, unchanged. This trainer adds, on top of the reference
loss:

* the pooled terms: VICReg's variance and covariance on the spatial mean of each predicted and target map;
* a run-level InfoNCE term and a persistence term on a projection of each clip's spatial mean and spread. A training
  item's context clip and the next 16 frames come from one trajectory and form the positive pair.

Settings come from the run's YAML file and are parsed once into frozen dataclasses before training starts.

    python -m physics_jepa.train_contrastive configs/e008/contrastive-b64-seed1.yaml [key=value ...]
"""

import argparse
import math
import random
from dataclasses import dataclass, fields
from itertools import islice
from math import ceil

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from eval.environment import EnvironmentConfigError
from eval.harness import EvaluationHarness
from eval.tracking import training_run
from regularizers.run_level import PooledQueueTerms, RunLevelTerms, spatial_stats
from .train import Trainer
from .train_jepa import JepaTrainer
from .utils.hydra import compose

# Extra loss terms reported to the evaluation harness's training tracker.
LOGGED_TERMS = ("pooled_std_loss", "pooled_cov_loss", "infonce_loss", "persistence_loss", "persistence_mismatch")


@dataclass(frozen=True)
class PooledSettings:
    std_weight: float
    cov_weight: float
    queue: int


@dataclass(frozen=True)
class RunLevelSettings:
    weight: float
    temperature: float
    queue: int
    persistence_weight: float
    projector_hidden: int
    projector_dim: int


@dataclass(frozen=True)
class SmokeSettings:
    train_batches: int
    val_batches: int


@dataclass(frozen=True)
class ContrastiveSettings:
    seed: int
    pooled: PooledSettings
    run_level: RunLevelSettings
    smoke: SmokeSettings | None = None


def _parse_block(node, kind: type, name: str):
    """A config mapping with exactly the dataclass's fields, numbers of the right type and no negative values."""
    if not isinstance(node, DictConfig):
        raise ValueError(f"Add a `{name}` block to the run's YAML file.")
    expected = {field.name: field.type for field in fields(kind)}
    given = set(node.keys())
    if given != set(expected):
        raise ValueError(f"`{name}` needs exactly {sorted(expected)}; got {sorted(given)}.")
    values = {}
    for key, kind_of_value in expected.items():
        value = node[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"`{name}.{key}` must be a non-negative number, got {value!r}.")
        if kind_of_value is int and not isinstance(value, int):
            raise ValueError(f"`{name}.{key}` must be an integer, got {value!r}.")
        values[key] = kind_of_value(value)
    return kind(**values)


def parse_settings(cfg: DictConfig) -> ContrastiveSettings:
    seed = cfg.train.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Set train.seed to an integer.")
    if cfg.dataset.name != "active_matter":
        raise ValueError("E008 trains on active_matter only.")
    run_level = _parse_block(cfg.get("run_level"), RunLevelSettings, "run_level")
    if run_level.temperature == 0 or run_level.projector_hidden == 0 or run_level.projector_dim == 0:
        raise ValueError("run_level.temperature, projector_hidden and projector_dim must be positive.")
    smoke = None
    if cfg.get("smoke") is not None:
        smoke = _parse_block(cfg.smoke, SmokeSettings, "smoke")
        if smoke.train_batches == 0 or smoke.val_batches == 0:
            raise ValueError("smoke.train_batches and smoke.val_batches must be positive.")
    return ContrastiveSettings(seed, _parse_block(cfg.get("pooled"), PooledSettings, "pooled"), run_level, smoke)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FirstBatches:
    """The first ``count`` batches of a data loader, with the len() and .dataset the reference trainer reads.

    A smoke run bounds the loaders here rather than through train.steps and train.val_steps: the reference loop
    stops after batch steps + 1 and validation stops after its first batch, so those keys run 42 and 1 batches when
    40 and 5 are requested."""

    def __init__(self, loader, count: int):
        self.loader, self.count = loader, min(count, len(loader))

    @property
    def dataset(self):
        return self.loader.dataset

    def __len__(self) -> int:
        return self.count

    def __iter__(self):
        return islice(iter(self.loader), self.count)


class RunLevelProjector(nn.Module):
    """Clip statistics -> the space where InfoNCE and persistence act. Used only in training; the probe reads the
    encoder. LayerNorm rather than BatchNorm because a micro-batch holds only a few clips."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, statistics: torch.Tensor) -> torch.Tensor:
        return self.net(statistics)


class ContrastiveJepaTrainer(JepaTrainer):
    def __init__(self, cfg: DictConfig, settings: ContrastiveSettings):
        seed_everything(settings.seed)
        super().__init__(cfg)
        if self.world_size != 1:
            raise ValueError("The clip queues live in one process. Train E008 on a single GPU.")
        self.settings = settings
        if settings.smoke is not None:
            self.train_loader = FirstBatches(self.train_loader, settings.smoke.train_batches)
            self.val_loader = FirstBatches(self.val_loader, settings.smoke.val_batches)
        accum_steps = self.set_up_gradient_accumulation()
        pooled, run_level = settings.pooled, settings.run_level
        self.pooled_terms = PooledQueueTerms(pooled.std_weight, pooled.cov_weight, pooled.queue, accum_steps)
        self.run_level_terms = RunLevelTerms(run_level.weight, run_level.temperature, run_level.queue,
                                             run_level.persistence_weight, accum_steps)

    def get_model_components(self):
        (encoder, predictor), loss_fn = super().get_model_components()
        run_level = self.settings.run_level
        projector = RunLevelProjector(2 * self.cfg.model.dims[-1], run_level.projector_hidden, run_level.projector_dim)
        return [encoder, predictor, projector.to(self.rank)], loss_fn

    def training_loop(self, model_components, loss_fn, optimizer, run_name):
        """JepaTrainer.training_loop with a third component: the harness evaluates the encoder and predictor only."""
        encoder, predictor, _ = model_components
        with training_run(self.cfg, name=run_name) as run:
            harness = EvaluationHarness(self.cfg, "jepa", encoder, predictor=predictor, run=run)
            total_steps = None
            if (not self.is_iterable_dataset and self.train_cfg.get("steps") is None
                    and not self.train_cfg.get("start_step")):
                updates = ceil(len(self.train_loader) / self.set_up_gradient_accumulation())
                total_steps = updates * self.train_cfg.num_epochs
            with harness.training(optimizer, total_steps=total_steps):
                # The harness creates its tracker when training starts; register the extra loss terms with it here.
                harness.tracker.names.update({term: term for term in LOGGED_TERMS})
                Trainer.training_loop(self, model_components, loss_fn, optimizer, run_name, harness=harness)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor, projector = model_components
        context_map = encoder(batch["context"])
        target_map = encoder(batch["target"])
        prediction = predictor(context_map)
        if prediction.ndim < 5:
            loss_dict = dict(loss_fn(prediction.unsqueeze(2), target_map.unsqueeze(2)))
        else:
            loss_dict = dict(loss_fn(prediction, target_map))
        pooled = self.pooled_terms(prediction, target_map)
        run_level = self.run_level_terms(projector(spatial_stats(context_map)), projector(spatial_stats(target_map)))
        reference_loss = loss_dict["loss"]
        loss_dict["loss"] = reference_loss + pooled.pop("total") + run_level.pop("total")
        loss_dict.update(pooled)
        loss_dict.update(run_level)
        if torch.is_grad_enabled() and not getattr(self, "reported_first_terms", False):
            self.report_terms(reference_loss, loss_dict, len(batch["context"]))
        return prediction, loss_dict

    def report_terms(self, reference_loss: torch.Tensor, loss_dict: dict, batch_size: int) -> None:
        """Print each term's share of the first training loss, to check the InfoNCE weight before a full run.

        On the first batch the queue is empty, so InfoNCE starts near ln(batch size). Once the queue fills, its
        chance level is ln(batch size + queue), so the last line reports the ratio at that level as well."""
        self.reported_first_terms = True
        total = loss_dict["loss"].item()
        weighted = {
            "reference VICReg": reference_loss.item(),
            "InfoNCE (weighted)": self.settings.run_level.weight * loss_dict["infonce_loss"].item(),
            "persistence (weighted)": self.settings.run_level.persistence_weight * loss_dict["persistence_loss"].item(),
        }
        weighted["pooled terms (weighted)"] = total - sum(weighted.values())
        for name, value in weighted.items():
            print(f"first batch: {name} {value:.4f} ({value / total:.1%} of {total:.4f})", flush=True)
        run_level = self.settings.run_level
        chance = run_level.weight * math.log(batch_size + run_level.queue) / weighted["reference VICReg"]
        print(f"first batch: weighted InfoNCE / reference VICReg = "
              f"{weighted['InfoNCE (weighted)'] / weighted['reference VICReg']:.2f} now, "
              f"{chance:.2f} at chance level with a full queue (E008 aims for about 0.6)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    cfg.model.objective = "jepa"
    try:
        settings = parse_settings(cfg)
        trainer = ContrastiveJepaTrainer(cfg, settings)
    except (EnvironmentConfigError, ValueError) as exc:
        parser.error(str(exc))
    trainer.train()


if __name__ == "__main__":
    main()
