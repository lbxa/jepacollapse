"""Train H-JEPA on contiguous Active Matter clips."""

import argparse
from math import ceil, prod
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from eval.embeddings import check_embedding_dim
from eval.harness import EvaluationHarness
from eval.tracking import training_run
from physics_jepa.data import get_dataset
from physics_jepa.utils.hydra import compose
from physics_jepa.utils.model_utils import CosineLRScheduler
from .export_embeddings import encode
from .hjepa import HierarchicalJEPA


def probe_shape(cfg, resolution):
    """Validate the real encoder layout without allocating activations or reading labels."""
    with torch.device("meta"):
        model = HierarchicalJEPA(cfg).eval()
        context = torch.empty(1, cfg.dataset.num_chans, cfg.dataset.num_frames, *resolution)
        readout, _ = list(encode(model, context))[-1]
        shape = readout.shape[1:]
    check_embedding_dim(prod(shape))
    return tuple(shape)


def train(cfg, *, check_config=False):
    data, settings = cfg.dataset, cfg.train
    torch.manual_seed(settings.seed)
    dataset = get_dataset(data.name, data.num_frames, resolution=data.resolution, offset=data.offset)
    # Crop draws and model initialization must not change the shuffle across variants.
    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(settings.seed))
    if not len(loader) or settings.accumulation < 1:
        raise ValueError("Need at least one full batch and a positive accumulation count.")

    if check_config or cfg.get("results_path"):
        shape = probe_shape(cfg, dataset.resolution or dataset._spatial_shape)
    model = HierarchicalJEPA(cfg)
    if check_config:
        print(f"{len(dataset)} windows, {sum(p.numel() for p in model.parameters()):,} parameters")
        print(f"Frozen probe grid {shape}, {prod(shape)} features")
        return

    model.to(settings.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay,
                                  betas=(0.9, 0.95))
    updates = ceil(len(loader) / settings.accumulation)
    scheduler = CosineLRScheduler(
        optimizer, base_value=settings.lr, final_value=settings.min_lr,
        steps=updates * settings.num_epochs, warmup_steps=updates * settings.warmup_epochs,
        start_warmup_value=settings.min_lr,
    )
    output = Path(cfg.out_path)
    output.mkdir(parents=True, exist_ok=True)
    with training_run(cfg) as run:
        harness = EvaluationHarness(cfg, "hjepa", model, run=run)
        with harness.training(optimizer, total_steps=updates * settings.num_epochs):
            _train_epochs(cfg, model, loader, optimizer, scheduler, output, harness)


def _train_epochs(cfg, model, loader, optimizer, scheduler, output, harness):
    settings = cfg.train
    for epoch in range(settings.num_epochs):
        harness.tracker.begin_epoch(epoch + 1)
        batches = tqdm(loader, desc=f"Epoch {epoch + 1}/{settings.num_epochs}")
        for i, batch in enumerate(batches):
            if i % settings.accumulation == 0:
                # The final update can contain fewer batches.
                group_size = min(settings.accumulation, len(loader) - i)
                optimizer.zero_grad(set_to_none=True)
            video = torch.cat((batch["context"], batch["target"]), dim=2).to(settings.device)
            _, metrics = model(video)
            harness.tracker.observe(metrics, len(video))
            (metrics["loss"] / group_size).backward()
            if (i + 1) % settings.accumulation == 0 or i + 1 == len(loader):
                scheduler.step()
                optimizer.step()
                batches.set_postfix(loss=metrics["loss"].item())

        harness.tracker.end_epoch(harness.steps)
        torch.save({"config": OmegaConf.to_container(cfg, resolve=True), "model": model.state_dict()},
                   output / "model.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()
    train(compose(args.config, args.overrides), check_config=args.check_config)


if __name__ == "__main__":
    main()
