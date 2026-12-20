"""Compare E011 A and C on identical training windows without publishing a run."""

from math import ceil
from pathlib import Path

import torch

from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.run_config import load_run
from physics_hjepa.train_hjepa import training_loader
from physics_jepa.data import get_dataset
from physics_jepa.utils.model_utils import CosineLRScheduler


CONFIGS = Path(__file__).resolve().parents[2] / "configs/e011"
UPDATES = 3


def build(cfg, epoch_steps):
    train = cfg.train
    torch.manual_seed(train.seed)
    model = HierarchicalJEPA(cfg).to(train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.lr, weight_decay=train.weight_decay,
                                  betas=(0.9, 0.95))
    scheduler = CosineLRScheduler(
        optimizer, base_value=train.lr, final_value=train.min_lr, start_warmup_value=train.min_lr,
        steps=epoch_steps * train.num_epochs, warmup_steps=epoch_steps * train.warmup_epochs,
    )
    return model, optimizer, scheduler


def compare(left, right, label):
    if not torch.isfinite(left).all() or not torch.equal(left, right):
        raise AssertionError(f"{label}: max absolute difference {(left - right).abs().max().item()}")


def check_pair(single, stop, loader):
    settings = single.train
    accumulation = settings.accumulation
    pair = [build(cfg, ceil(len(loader) / accumulation)) for cfg in (single, stop)]
    first, second = (model.levels[0] for model, _, _ in pair)
    upper = pair[1][0].levels[1]
    compare(torch.nn.utils.parameters_to_vector(first.parameters()),
            torch.nn.utils.parameters_to_vector(second.parameters()), "initial L1")
    batches = iter(loader)
    for step in range(UPDATES):
        for _, optimizer, _ in pair:
            optimizer.zero_grad(set_to_none=True)
        for offset in range(accumulation):
            index = step * accumulation + offset
            batch = next(batches)
            video = torch.cat((batch["context"], batch["target"]), dim=2).to(settings.device)
            losses = []
            for model, _, _ in pair:
                _, metrics = model(video, microbatch=index)
                if not torch.isfinite(metrics["loss"]):
                    raise AssertionError(f"Nonfinite loss at microbatch {index}")
                losses.append(metrics["level_1/loss"].detach())
                (metrics["loss"] / accumulation).backward()
            if pair[0][0].last_crop_starts[0] != pair[1][0].last_crop_starts[0]:
                raise AssertionError(f"L1 crop mismatch at microbatch {index}")
            compare(*losses, f"L1 loss at microbatch {index}")
        for module in (first, upper.encoder, upper.predictor):
            norm = torch.nn.utils.parameters_to_vector(p.grad for p in module.parameters()).norm()
            if not torch.isfinite(norm) or norm == 0:
                raise AssertionError(f"Missing or nonfinite gradient in {type(module).__name__}")
        compare(*(torch.nn.utils.parameters_to_vector(p.grad for p in level.parameters())
                  for level in (first, second)), f"L1 gradients at update {step + 1}")
        for _, optimizer, scheduler in pair:
            scheduler.step()
            optimizer.step()
        compare(torch.nn.utils.parameters_to_vector(first.parameters()),
                torch.nn.utils.parameters_to_vector(second.parameters()), f"L1 weights at update {step + 1}")
        print(f"seed={settings.seed} update={step+1} L1 loss={losses[0].item():.8g} exact match")


def main():
    gpu = torch.cuda.get_device_name()
    if "A100" not in gpu:
        raise RuntimeError(f"Expected A100, got {gpu}")
    print(gpu, torch.__version__)
    for task, seed in enumerate((6, 7, 8)):
        single = load_run(CONFIGS / f"{6*task}-single-seed{seed}.yaml")
        stop = load_run(CONFIGS / f"{6*task+2}-stop-seed{seed}.yaml")
        if (single.train != stop.train or single.dataset != stop.dataset
                or single.model.levels[0] != stop.model.levels[0] or not stop.model.levels[1].stop_gradient):
            raise ValueError(f"Unmatched controls for seed {seed}")
        data = single.dataset
        dataset = get_dataset(data.name, data.num_frames, resolution=data.resolution, offset=data.offset)
        if len(dataset) != single.train.expected_windows:
            raise ValueError(f"Unexpected number of training windows: {len(dataset)}")
        torch.cuda.reset_peak_memory_stats()
        check_pair(single, stop, training_loader(dataset, single.train))
        print(f"seed={seed} paired peak allocated={torch.cuda.max_memory_allocated() / 2**30:.3f} GiB")
    print("PASS: identical L1 initialization, crops, losses, gradients and updated weights for all seeds")


if __name__ == "__main__":
    main()
