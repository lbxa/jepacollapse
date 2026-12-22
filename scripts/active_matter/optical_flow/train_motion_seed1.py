"""Prepare optical-flow labels and run motion-balanced JEPA pilots."""

import argparse
import json
from pathlib import Path


SEED = 1
DEFAULT_EPOCHS = 5
CLIPS_PER_FILE = 64
MOTION_CUTOFF = 0.9883584529161453
MOTION_MARGIN = 0.5
MOTION_WEIGHT = 2.0
MOTION_CHANNELS = 16
MIN_PERCENTILE_GAP = 0.25
MODEL_LOSSES = {
    "vicreg-binary16": "vicreg_binary_motion_16",
    "vicreg-continuous16": "vicreg_continuous_motion_16",
    "motion-only": "motion_margin",
    "vicreg-motion": "vicreg_motion_margin",
    "vicreg-control": "vicreg",
    "slow-svreg-motion": "slow_svreg_motion_margin",
    "slow-svreg-control": "slow_svreg",
}


def cache_motion(dataset_dir, path, stride):
    import cv2
    import h5py
    import numpy as np

    from check_activematter_flow import clip_features, shard_paths

    cv2.setNumThreads(1)
    paths = shard_paths(dataset_dir, "train")
    clips = []
    for number, shard_path in enumerate(paths, start=1):
        with h5py.File(shard_path, "r") as shard:
            data = shard["t0_fields"]["concentration"]
            starts = range(0, data.shape[1] - 7, stride)
            count = data.shape[0] * len(starts)
            if count:
                positions = np.linspace(0, count - 1, min(CLIPS_PER_FILE, count), dtype=int)
                for position in positions:
                    trajectory, offset = divmod(int(position), len(starts))
                    start = starts[offset]
                    score = float(clip_features(data[trajectory, start:start + 4], 96)[0])
                    clips.append([shard_path.name, trajectory, start, score])
        if number % 10 == 0 or number == len(paths):
            print(f"Optical-flow labels: {number}/{len(paths)} training files", flush=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(clips))
    temporary.replace(path)


def balanced_batches(low, high, half_batch):
    import torch

    count = min(len(low), len(high)) // half_batch * half_batch
    low_order = [low[i] for i in torch.randperm(len(low))[:count].tolist()]
    high_order = [high[i] for i in torch.randperm(len(high))[:count].tolist()]
    for start in range(0, count, half_batch):
        batch = low_order[start:start + half_batch] + high_order[start:start + half_batch]
        yield [batch[i] for i in torch.randperm(len(batch)).tolist()]


def pairwise_motion_loss(normalized, percentiles):
    import torch
    from torch.nn import functional as F

    row, col = torch.triu_indices(len(normalized), len(normalized), offset=1, device=normalized.device)
    gaps = (percentiles[row] - percentiles[col]).abs()
    eligible = gaps >= MIN_PERCENTILE_GAP
    distances = (normalized[row] - normalized[col]).norm(dim=1)
    shortfall = F.relu(MOTION_MARGIN * gaps - distances)
    penalty = (shortfall.square() * eligible).sum() / eligible.sum().clamp_min(1)
    return penalty, (eligible & (shortfall > 0)).float().mean()


def motion_loss(context, groups, margin, percentiles=None):
    from torch.nn import functional as F

    pooled = context.float().flatten(2).mean(dim=-1)
    normalized = F.normalize(pooled, dim=1, eps=1e-6)
    low, high = normalized[~groups], normalized[groups]
    distance = (high.mean(dim=0) - low.mean(dim=0)).norm()
    within = (low.var(dim=0, unbiased=False).mean() + high.var(dim=0, unbiased=False).mean()) / 2
    if percentiles is None:
        return F.relu(margin - distance).square(), distance, within, (distance < margin).float()
    penalty, active = pairwise_motion_loss(normalized, percentiles)
    return penalty, distance, within, active


def train(config, run_dir, variant, epochs):
    import hashlib
    import random

    import numpy as np
    import torch
    import wandb
    from omegaconf import OmegaConf
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    from train_svreg_seed1 import (
        PROBE_EVERY, SVRegTrainer, SlowSVRegTrainer, compose, configure_svreg, write_json,
    )

    use_motion_subspace = variant in {"vicreg-binary16", "vicreg-continuous16"}
    use_slow_svreg = variant.startswith("slow-svreg-")
    trainer_base = SlowSVRegTrainer if use_slow_svreg else SVRegTrainer

    class BalancedSampler:
        def __init__(self, low, high, batch_size):
            if batch_size < 2 or batch_size % 2:
                raise ValueError("Motion balancing requires a positive, even microbatch size.")
            self.low = low
            self.high = high
            self.half_batch = batch_size // 2
            if not len(self):
                raise ValueError("Each motion group needs at least half a microbatch.")

        def __len__(self):
            return min(len(self.low), len(self.high)) // self.half_batch

        def __iter__(self):
            return balanced_batches(self.low, self.high, self.half_batch)

    class LabeledClips:
        def __init__(self, dataset, group_by_index):
            self.dataset = dataset
            self.group_by_index = group_by_index

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, index):
            high, percentile = self.group_by_index[index]
            return {**self.dataset[index], "motion_high": high, "motion_percentile": percentile}

    class MotionTrainer(trainer_base):
        stop_on_probe_plateau = False

        def __init__(self, cfg, run_dir):
            super().__init__(cfg, run_dir)
            original_loader = self.train_loader
            dataset = original_loader.dataset
            rows = json.loads((run_dir / "motion_scores.json").read_text())
            scores = np.asarray([row[-1] for row in rows], dtype=np.float64)
            if not scores.size or not np.isfinite(scores).all():
                raise ValueError("Expected finite cached training flow scores.")
            ordered = np.sort(scores)
            percentiles = (np.searchsorted(ordered, scores, side="left")
                           + np.searchsorted(ordered, scores, side="right")) / (2 * len(scores))
            labels = {
                (name, trajectory, start): (score > MOTION_CUTOFF, float(percentile))
                for (name, trajectory, start, score), percentile in zip(rows, percentiles, strict=True)
            }
            matches = {i: labels[tuple(key)] for i, key in enumerate(dataset.index) if tuple(key) in labels}
            if len(matches) != len(labels):
                raise ValueError(f"Matched {len(matches)}/{len(labels)} cached motion clips to the trainer dataset.")
            low = [i for i, (high, _) in matches.items() if not high]
            high = [i for i, (high, _) in matches.items() if high]
            sampler = BalancedSampler(low, high, cfg.train.batch_size)
            print(f"Motion labels: {len(low)} low, {len(high)} high, {len(sampler)} microbatches per epoch",
                  flush=True)
            self.train_loader = DataLoader(
                LabeledClips(dataset, matches), batch_sampler=sampler,
                num_workers=original_loader.num_workers, pin_memory=original_loader.pin_memory,
                worker_init_fn=original_loader.worker_init_fn,
            )

        def pred_fn(self, batch, model_components, loss_fn):
            encoder, predictor = model_components
            context = encoder(batch["context"])
            target = encoder(batch["target"])
            prediction = predictor(context)
            if use_slow_svreg:
                losses = self.loss_for_embeddings(context, target, prediction)
            elif self.train_cfg.use_vicreg:
                # Match the starter JEPA's loss input convention.
                if prediction.ndim < 5:
                    losses = loss_fn(prediction.unsqueeze(2), target.unsqueeze(2))
                else:
                    losses = loss_fn(prediction, target)
            else:
                repr_loss = F.mse_loss(prediction.float(), target.float())
                losses = {"loss": self.train_cfg.sim_coeff * repr_loss, "repr_loss": repr_loss}
            if "motion_high" in batch:
                groups = batch["motion_high"].to(context.device)
                motion_context = context[:, -MOTION_CHANNELS:] if use_motion_subspace else context
                percentiles = (
                    batch["motion_percentile"].to(device=context.device, dtype=torch.float32)
                    if variant == "vicreg-continuous16" else None
                )
                margin_loss, distance, within, active = motion_loss(
                    motion_context, groups, MOTION_MARGIN, percentiles,
                )
                losses["motion_active_fraction"] = active
                if self.train_cfg.motion_weight:
                    losses["loss"] = losses["loss"] + self.train_cfg.motion_weight * margin_loss
                losses["motion_loss"] = margin_loss
                losses["motion_centroid_distance"] = distance
                losses["motion_within_group_variance"] = within
            return prediction, losses

        def val(self, model_components, loss_fn, epoch):
            losses = super().val(model_components, loss_fn, epoch)
            if epoch + 1 == epochs and epochs % PROBE_EVERY != 0:
                self.probe(model_components, epochs)
            return losses

    run_name = f"{variant}-seed1"
    saved_config = run_dir / "config.yaml"
    if saved_config.exists():
        saved_train = OmegaConf.load(saved_config).train
        if saved_train.run_name != run_name or saved_train.num_epochs != epochs:
            raise ValueError("This run directory belongs to a different variant or epoch budget.")
    if (run_dir / "result.json").exists():
        print((run_dir / "result.json").read_text())
        return
    cfg = compose(config)
    OmegaConf.set_struct(cfg, False)
    if cfg.dataset.num_frames != 4:
        raise ValueError("Cached motion labels require four-frame clips.")
    cfg.dry_run = False
    cfg.model.objective = "jepa"
    cfg.model.loss = MODEL_LOSSES[variant]
    cfg.out_path = str(run_dir)
    cfg.train.num_epochs = epochs
    cfg.train.run_name = run_name
    cfg.train.seed = SEED
    cfg.train.motion_cutoff = MOTION_CUTOFF
    cfg.train.motion_margin = MOTION_MARGIN
    if use_motion_subspace:
        if cfg.model.dims[-1] < MOTION_CHANNELS:
            raise ValueError("Motion subspace requires at least 16 encoder channels.")
        cfg.train.motion_channels = MOTION_CHANNELS
    if variant == "vicreg-continuous16":
        cfg.train.motion_min_percentile_gap = MIN_PERCENTILE_GAP
    cfg.train.use_vicreg = variant.startswith("vicreg-")
    cfg.train.motion_weight = 0.0 if variant.endswith("-control") else MOTION_WEIGHT
    cfg.train.motion_max_clips_per_file = CLIPS_PER_FILE
    cfg.train.restart_path = str(run_dir / "restart.pth")
    if use_slow_svreg:
        configure_svreg(cfg, slow=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    run_id = hashlib.sha256(str(run_dir).encode()).hexdigest()[:16]
    with wandb.init(
        entity="noga-nyu", project="JEPA-anti-collapse", name=run_dir.name,
        config=OmegaConf.to_container(cfg, resolve=True), id=run_id, resume="allow",
    ) as run:
        run.define_metric("probe/epoch")
        run.define_metric("probe/*", step_metric="probe/epoch")
        trainer = MotionTrainer(cfg, run_dir)
        trainer.train()
    write_json(run_dir / "result.json", {"variant": variant, "seed": SEED, "completed_epochs": epochs,
                                        "final_probe": trainer.history[-1]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache")
    cache.add_argument("--dataset-dir", type=Path, required=True)
    cache.add_argument("--run-dir", type=Path, required=True)
    cache.add_argument("--stride", type=int, default=4)
    launch = commands.add_parser("train")
    launch.add_argument("--config", required=True)
    launch.add_argument("--run-dir", type=Path, required=True)
    launch.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    launch.add_argument("--variant", choices=MODEL_LOSSES,
                        default="motion-only")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if args.command == "cache":
        if args.stride < 1:
            parser.error("--stride must be positive")
        path = run_dir / "motion_scores.json"
        if not path.exists():
            cache_motion(args.dataset_dir, path, args.stride)
    else:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        train(args.config, run_dir, args.variant, args.epochs)


if __name__ == "__main__":
    main()
