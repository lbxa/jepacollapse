"""Run the reference JEPA on the E004/E005 sampler and optimizer clock."""

import argparse
from dataclasses import dataclass
from math import ceil
import os
from pathlib import Path

from omegaconf import OmegaConf
import torch

from eval.environment import check_training_environment
from eval.harness import EvaluationHarness, EvaluationPass, previous_result
from eval.tracking import config_snapshot, training_run
from physics_hjepa.trace import record_training
from physics_hjepa.train_hjepa import _train_epochs, training_loader
from physics_jepa.data import get_dataset
from physics_jepa.model import get_model_and_loss_cnn
from physics_jepa.utils.model_utils import CosineLRScheduler


class ReferenceJEPA(torch.nn.Module):
    """Adapt the full-clip reference objective to the shared epoch loop."""

    last_crop_starts = ()  # No temporal cropping in the baseline.

    def __init__(self, cfg):
        super().__init__()
        self.encoder, self.predictor, self.loss = get_model_and_loss_cnn(
            cfg.model.dims, cfg.model.num_res_blocks, cfg.dataset.num_frames,
            in_chans=cfg.dataset.num_chans, sim_coeff=cfg.train.sim_coeff,
            std_coeff=cfg.train.std_coeff, cov_coeff=cfg.train.cov_coeff,
        )

    def forward(self, video):
        context, target = video.chunk(2, dim=2)
        observed = self.encoder(context.contiguous())
        future = self.encoder(target.contiguous())
        prediction = self.predictor(observed)
        return prediction, self.loss(prediction.unsqueeze(2), future.unsqueeze(2))


@dataclass(frozen=True)
class Milestones:
    """Fit both probes early, then space out costly full-dataset passes."""

    steps: tuple[int, ...]
    final_only = False

    def at_step(self, step, total_steps):
        if step in self.steps:
            return self.final_pass()

    def final_pass(self):
        return EvaluationPass(probes=True, diagnostics=True)


class BaselineEvaluation(EvaluationHarness):
    def __init__(self, cfg, model, run, resume):
        super().__init__(cfg, "jepa", model.encoder, predictor=model.predictor, run=run, resume=resume)
        self.schedule = Milestones(tuple(cfg.train.evaluation_steps))

    def _consider_checkpoint(self, snapshot, directory, result):
        # Save the untrained control and its scores, but select only trained models.
        if self.steps:
            super()._consider_checkpoint(snapshot, directory, result)

    def _measure(self, directory, event):
        metrics = super()._measure(directory, event)
        if self.steps == 0 and event.probes:
            # The shared harness labels every noncollapsed probe as eligible.
            # Keep the untrained control out of the selection history too.
            for key in tuple(metrics):
                if key.startswith("selection/"):
                    del metrics[key]
                elif key.startswith("val/"):
                    metrics["untrained/" + key.removeprefix("val/")] = metrics.pop(key)
            metrics["untrained/mean_mse"] = (metrics["untrained/linear_mse"] + metrics["untrained/knn_mse"]) / 2
        return metrics


def plan(cfg):
    data, train = cfg.dataset, cfg.train
    if (data.name, cfg.model.objective, cfg.model.loss, train.optimizer, train.lr_scheduler) != (
            "active_matter", "jepa", "vicreg", "adamw", "cosine"):
        raise ValueError("E009 requires Active Matter, JEPA, VICReg and cosine AdamW")
    if (train.device, train.required_gpu) != ("cuda", "A100"):
        raise ValueError("E009 requires one A100")
    batches, dropped = divmod(train.expected_windows, train.batch_size)
    updates = ceil(batches / train.accumulation)
    total = updates * train.num_epochs
    if dropped or (batches, updates, total) != (4375, 1094, 32820):
        raise ValueError("Expected 4,375 full microbatches and 1,094 updates per epoch for 30 epochs")
    steps = list(train.evaluation_steps)
    if (steps != sorted(set(steps)) or steps[:5] != [0, 547, 1094, 1641, 2188]
            or 6564 not in steps or steps[-1] != total):
        raise ValueError("Missing or unordered comparison checkpoints")
    with torch.device("meta"):
        model = ReferenceJEPA(cfg)
        clip = torch.empty(1, data.num_chans, data.num_frames, data.resolution, data.resolution)
        grid = model.encoder(clip)
        if grid.shape != (1, 128, 14, 14) or model.predictor(grid).shape != grid.shape:
            raise ValueError("Expected the reference 128 × 14 × 14 grid")
    print(f"Seed {train.seed}, {batches} microbatches, {updates} updates/epoch, {total} updates")
    print(f"VICReg {model.loss.keywords}, {grid.shape[1]} pooled features, evaluations {steps}")


def train(cfg):
    data, settings = cfg.dataset, cfg.train
    output = Path(cfg.out_path)
    previous = previous_result(cfg.results_path, cfg.run_id)
    if previous and previous["status"] in ("completed", "collapsed"):
        print(f"Already finished {cfg.run_id}")
        return
    check_training_environment(cfg)
    with record_training(cfg) as trace:
        torch.manual_seed(settings.seed)
        dataset = get_dataset(data.name, data.num_frames, resolution=data.resolution,
                              offset=data.offset, noise_std=settings.noise_std)
        loader = training_loader(trace.index_dataset(dataset), settings)
        updates = ceil(len(loader) / settings.accumulation)
        total = settings.num_epochs * updates
        model = ReferenceJEPA(cfg).to(settings.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, betas=tuple(settings.betas),
                                      weight_decay=settings.weight_decay)
        scheduler = CosineLRScheduler(
            optimizer, steps=total, warmup_steps=settings.warmup_epochs * updates,
            base_value=settings.lr, final_value=settings.min_lr, start_warmup_value=settings.min_lr,
        )

        # _train_epochs saves sampler and RNG state at optimizer boundaries.
        restart = output / "restart.pt"
        state = {}
        if restart.is_file():
            state = torch.load(restart, map_location="cpu", weights_only=True)
            if state["config"] != config_snapshot(cfg) or state["windows"] != dataset.index:
                raise ValueError("Restart configuration or training windows changed")
            model.load_state_dict(state.pop("model"))
            optimizer.load_state_dict(state.pop("optimizer"))
            scheduler.load_state_dict(state["scheduler"])
            loader.generator.set_state(state["shuffle"])

        with training_run(cfg, name=cfg.run_id) as run:
            harness = BaselineEvaluation(cfg, model, run, state.get("evaluation"))
            with harness.training(optimizer, total_steps=total, on_update=trace.update):
                if state:
                    torch.set_rng_state(state["cpu_rng"])
                    if state["cuda_rng"] is not None:
                        torch.cuda.set_rng_state(state["cuda_rng"], harness.device)
                _train_epochs(cfg, model, loader, optimizer, scheduler, output, harness, trace)
                if harness.steps != total or scheduler.idx != total:
                    raise RuntimeError(f"Expected {total} optimizer and scheduler steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--train", type=Path, metavar="OUTPUT")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    plan(cfg)
    if args.train:
        cfg.run_id = os.environ["WANDB_RUN_ID"]
        cfg.out_path = str(args.train)
        cfg.results_path = str(args.train / "results.tsv")
        train(cfg)
