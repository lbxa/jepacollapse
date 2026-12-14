import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset

import os
from pathlib import Path
from tqdm import tqdm
import wandb
from omegaconf import OmegaConf
from collections import defaultdict
import datetime
import gc

from .data import get_train_dataloader_from_cfg, get_val_dataloader_from_cfg
from physics_jepa.utils.model_utils import CosineLRScheduler
from physics_jepa.utils.misc import distprint
from physics_jepa.utils.train_utils import ddp_setup, gather_losses_and_report

class Trainer:
    """Train model components with optional monitoring before gradients are cleared."""

    def __init__(self, cfg, stage="train", *, monitor=None, validate_each_epoch=True):
        self.cfg = cfg
        self.train_cfg = cfg[stage]
        self.monitor = monitor
        self.validate_each_epoch = validate_each_epoch

        if self.cfg.model.get("vit_equivalency", None) == 'tiny':
            assert self.cfg.model.dims[-1] == 384, "dims must be [48, 96, 192, 384] for tiny vit equivalency"
            assert self.cfg.dataset.get('resolution', None) == 224, "resolution must be 224 for tiny vit equivalency"
            assert self.cfg.dataset.get('num_frames', None) == 4, "num_frames must be 4 for current implementation of tiny vit equivalency"

        device = torch.device(self.train_cfg.get("device", "cuda:0"))
        if os.environ.get("LOCAL_RANK") is not None:
            if device.type == "cuda":
                ddp_setup()
            else:
                dist.init_process_group(backend="gloo")
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if device.type == "cuda" else device
        else:
            self.rank = 0
            self.world_size = 1
            self.device = device
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device.index or 0)
        if self.device.type == "cpu" and self.train_cfg.get("cpu_threads") is not None:
            torch.set_num_threads(self.train_cfg.cpu_threads)

        if self.train_cfg.get("seed") is not None:
            torch.manual_seed(self.train_cfg.seed)

        distprint(OmegaConf.to_yaml(self.cfg, resolve=True), local_rank=self.rank)

        self.train_loader = get_train_dataloader_from_cfg(self.cfg, stage=stage, rank=self.rank, world_size=self.world_size)
        self.val_loader = get_val_dataloader_from_cfg(self.cfg, stage=stage, rank=self.rank, world_size=self.world_size)
        self.is_iterable_dataset = isinstance(self.train_loader.dataset, IterableDataset)
        if not self.is_iterable_dataset and len(self.train_loader) == 0:
            raise ValueError(f"No complete training batches at batch size {self.train_cfg.batch_size}. Reduce the batch size.")

    @classmethod
    def check_config(cls, cfg):
        """Resolve the training data and count parameters without starting a run."""
        if "LOCAL_RANK" in os.environ:
            raise ValueError("Run --check-config in a single Python process.")
        inspection = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        training_device = inspection.train.get("device", "cuda:0")
        inspection.train.device = "cpu"
        trainer = cls(inspection)
        models, _ = trainer.get_model_components()
        parameters = sum(p.numel() for model in models for p in model.parameters() if p.requires_grad)
        print(f"Configured training device {training_device}")
        print(f"Trainable encoder and predictor parameters {parameters:,}")
        for loader in (trainer.train_loader, trainer.val_loader):
            dataset = loader.dataset
            trajectories = {
                dataset.sample_key(index)[:2] for index in range(len(dataset))
            }
            print(
                f"{dataset.split} {dataset.data_dir.resolve()} | "
                f"{len(trajectories)} trajectories, {len(dataset):,} windows | "
                f"native {dataset._spatial_shape}, model {dataset.resolution or dataset._spatial_shape}"
            )

    def train(self):
        if self.cfg.get("tracking", {}).get("enabled", False):
            from .tracked_training import train_tracked

            try:
                return train_tracked(self)
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()

        if self.is_iterable_dataset:
            distprint(f"Running on {self.world_size} devices, batch size {self.train_cfg.batch_size}", local_rank=self.rank)
        else:
            distprint(f"Loaded {len(self.train_loader)} training batches per device on {self.world_size} devices, batch size {self.train_cfg.batch_size}", local_rank=self.rank)

        model_components, loss_fn = self.get_model_components()
        
        # Get weight decay from config, default to 0.05 if not specified
        weight_decay = self.train_cfg.get("weight_decay", 0.05)
        
        optimizer = torch.optim.AdamW(
            [p for component in model_components for p in list(component.parameters())], 
            lr=self.train_cfg.lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.95)
        )

        run_name = f"{self.cfg.dataset.name}-{self.cfg.dataset.num_frames}frames-{self.cfg.model.name}-{self.cfg.model.objective}"
        if self.train_cfg.get("run_name", None) is not None:
            run_name = f"{run_name}-{self.train_cfg.run_name}"
        if self.rank == 0 and not self.cfg.dry_run:
            default_project = "physics-jepa-seeds" if "seed" in self.cfg.out_path else "physics-jepa"
            wandb.init(
                project=os.environ.get("WANDB_PROJECT") or default_project,
                name=run_name,
                config=OmegaConf.to_container(self.cfg),
            )

        self.training_loop(model_components, loss_fn, optimizer, run_name)

        if self.world_size > 1:
            dist.destroy_process_group()
        return model_components
    
    def set_up_gradient_accumulation(self):
        actual_global_batch_size = self.train_cfg.batch_size * self.world_size
        return max(self.train_cfg.get("target_global_batch_size", 256) // actual_global_batch_size, 1)

    def training_loop(self, model_components, loss_fn, optimizer, run_name):
        self.updates = 0
        if self.monitor is not None:
            self.monitor.start(self, model_components, loss_fn)

        # set up gradient accumulation
        grad_accum_steps = self.set_up_gradient_accumulation()
        distprint(f"using gradient accumulation with {grad_accum_steps} steps", local_rank=self.rank)

        steps = self.train_cfg.num_epochs * self.train_cfg.steps if 'steps' in self.train_cfg else self.train_cfg.num_epochs * len(self.train_loader)

        # Setup cosine LR scheduler with warmup
        if self.train_cfg.get("lr_scheduler", None) == "cosine":
            max_lr = self.train_cfg.get("lr", self.train_cfg.lr)
            min_lr = self.train_cfg.get("min_lr", 1e-6)
            warmup_steps_from_epochs = self.train_cfg.get("lr_scheduler_warmup_epochs", 0) * len(self.train_loader) if isinstance(self.train_loader.dataset, IterableDataset) else 0
            warmup_steps = max(self.train_cfg.get("lr_scheduler_warmup_steps", 0), warmup_steps_from_epochs)
            warmup_updates = (warmup_steps + grad_accum_steps - 1) // grad_accum_steps
            total_updates = (steps + grad_accum_steps - 1) // grad_accum_steps
            
            distprint(f"using cosine scheduler with max_lr {max_lr}, min_lr {min_lr}, warmup_steps {warmup_updates}, total_updates {total_updates}", local_rank=self.rank)

            # Use the existing cosine_scheduler function
            lr_scheduler = CosineLRScheduler(
                optimizer,
                step=self.train_cfg.get("start_step", 0) // grad_accum_steps,
                base_value=max_lr,
                final_value=min_lr,
                steps=total_updates,
                warmup_steps=warmup_updates,
                start_warmup_value=min_lr
            )
        else:
            lr_scheduler = None

        if not self.is_iterable_dataset:
            distprint(f"starting to train w/ {len(self.train_loader)} batches per device", local_rank=self.rank)

        date_str = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        out_path = Path(self.cfg.out_path) / f"{run_name}_{date_str}"

        restart_path = self.train_cfg.get("restart_path")
        if restart_path is not None:
            restart_path = Path(restart_path)
        start_epoch = 0
        if restart_path is not None and restart_path.exists():
            checkpoint = torch.load(restart_path, map_location="cpu", weights_only=True)
            if checkpoint["config"] != OmegaConf.to_container(self.cfg, resolve=True):
                raise ValueError(f"Training config does not match restart checkpoint {restart_path}")
            for component, state in zip(model_components, checkpoint["models"], strict=True):
                component.load_state_dict(state)
            optimizer.load_state_dict(checkpoint["optimizer"])
            if lr_scheduler is not None:
                lr_scheduler.load_state_dict(checkpoint["scheduler"])
            # The training loop can carry partially accumulated gradients across epochs.
            for group, gradients in zip(optimizer.param_groups, checkpoint["gradients"], strict=True):
                for parameter, gradient in zip(group["params"], gradients, strict=True):
                    parameter.grad = gradient.to(parameter.device) if gradient is not None else None
            start_epoch = checkpoint["next_epoch"]
            out_path = Path(checkpoint["out_path"])
            del checkpoint
            distprint(f"Resuming at epoch {start_epoch} from {restart_path}", local_rank=self.rank)

        epochs = range(start_epoch, self.train_cfg.num_epochs)
        if self.rank == 0:
            epochs = tqdm(epochs, initial=start_epoch, total=self.train_cfg.num_epochs)

        for epoch in epochs:
            if self.train_cfg.get("not_from_embeddings", False): # compute embeddings at each epoch
                model_components[0].eval()
                model_components[1].train()
            else:
                for component in model_components:
                    component.train()

            epoch_losses_dict = defaultdict(list)
            if self.rank == 0:
                start_time = datetime.datetime.now()

            for i, batch in enumerate(self.train_loader):
                i += self.train_cfg.get("start_step", 0) # add start step to the global step count

                pred, loss_dict = self.step(batch, model_components, loss_fn, self.device, log=(i == 0 and epoch % 10 == 0))
                if i == 0 and self.train_cfg.get("log_predictions", True):
                    distprint(f"train batch {i} pred: {pred[:5]}", local_rank=self.rank)
                    if 'label' in batch:
                        distprint(f"train batch {i} label: {batch['label'][:5]}", local_rank=self.rank)

                del (batch, pred)

                loss = loss_dict['loss'] / grad_accum_steps
                loss.backward()

                if i % grad_accum_steps == 0:
                    optimizer.step()
                    self.updates += 1
                    if self.monitor is not None:
                        self.monitor.record_update(self.updates, optimizer, loss_dict)
                    optimizer.zero_grad(set_to_none=True)

                    # Set learning rate from schedule
                    if lr_scheduler is not None:
                        lr_scheduler.step()

                for loss_name, loss_value in loss_dict.items():
                    epoch_losses_dict[loss_name].append(loss_value.detach())

                if i == 0:
                    distprint(f"batch {i} loss: {loss_dict['loss'].detach().cpu()}", local_rank=self.rank)

                if i % self.train_cfg.report_every == 0:
                    # Get current learning rate from schedule
                    distprint(f"step {i}", local_rank=self.rank)
                    current_lr = lr_scheduler.get_last_lr()[0] if lr_scheduler is not None else self.train_cfg.lr
                    other_metrics = {'train/lr': current_lr, 'train/epoch': epoch}
                    metrics = gather_losses_and_report(epoch_losses_dict, other_metrics, self.rank, self.world_size, split='train', num_steps=self.train_cfg.report_every, dry_run=self.cfg.dry_run)
                    if self.cfg.dry_run and metrics is not None:
                        distprint(metrics, local_rank=self.rank)
                    epoch_losses_dict = defaultdict(list)

                    if self.rank == 0:
                        elapsed_time = (datetime.datetime.now() - start_time).total_seconds() / 60
                        if i > 0 and not self.cfg.dry_run:
                            wandb.log({f'train/mins_per_{self.train_cfg.report_every}_steps': elapsed_time})
                        if i / self.train_cfg.report_every == 1 and epoch == 0:
                            # Calculate expected time to completion at first report
                            self.time_to_completion(start_time, i, steps)
                        start_time = datetime.datetime.now()
                
                if self.train_cfg.get("save_every_steps", None) is not None and i % self.train_cfg.save_every_steps == 0:
                    distprint(f"save_every_steps: {self.train_cfg.save_every_steps}, i: {i}", local_rank=self.rank)
                    if self.rank == 0:
                        if not out_path.exists():
                            out_path.mkdir(parents=True)
                            cfg_path = out_path / f"config.yaml"
                            OmegaConf.save(self.cfg, cfg_path)
                        for component in model_components:
                            torch.save(component.state_dict(), out_path / f"{component.__class__.__name__}_step{i}.pth")
                        print(f"checkpoint at step {i} saved to {out_path}")

                if self.train_cfg.get("steps", None) is not None and i > self.train_cfg.steps:
                    break

            for loss_name, loss_values in epoch_losses_dict.items():
                epoch_losses_dict[loss_name] = torch.stack(loss_values).mean().item()

            val_losses_dict = self.val(model_components, loss_fn, epoch) if self.validate_each_epoch else None
            if val_losses_dict is not None:
                distprint(f"Epoch {epoch} val loss: {val_losses_dict['val/loss']}", local_rank=self.rank)
                if self.cfg.dry_run:
                    distprint(val_losses_dict, local_rank=self.rank)

            if self.rank == 0 and (epoch+1) % self.train_cfg.save_every == 0 and epoch > 0:
                if not out_path.exists():
                    out_path.mkdir(parents=True)
                    cfg_path = out_path / f"config.yaml"
                    OmegaConf.save(self.cfg, cfg_path)
                for i, component in enumerate(model_components):
                    torch.save(component.state_dict(), out_path / f"{component.__class__.__name__}_{epoch}.pth")

            if self.rank == 0 and restart_path is not None:
                restart_path.parent.mkdir(parents=True, exist_ok=True)
                pending_path = restart_path.with_suffix(restart_path.suffix + ".tmp")
                checkpoint = {
                    "next_epoch": epoch + 1,
                    "out_path": str(out_path),
                    "config": OmegaConf.to_container(self.cfg, resolve=True),
                    "models": [component.state_dict() for component in model_components],
                    "optimizer": optimizer.state_dict(),
                    "scheduler": lr_scheduler.state_dict() if lr_scheduler is not None else None,
                    "gradients": [
                        [parameter.grad for parameter in group["params"]]
                        for group in optimizer.param_groups
                    ],
                }
                torch.save(checkpoint, pending_path)
                pending_path.replace(restart_path)
                print(f"Restart checkpoint saved to {restart_path}", flush=True)

        if out_path.exists():
            distprint(f"all checkpoints saved to {out_path}", local_rank=self.rank)

    def val(self, model_components, loss_fn, epoch):
        distprint(f"Loaded {len(self.val_loader)} validation batches, batch size {self.train_cfg.batch_size}", local_rank=self.rank)

        for component in model_components:
            component.eval()

        val_losses_dict = defaultdict(list)
        for i, batch in enumerate(self.val_loader):
            with torch.no_grad():
                pred, loss_dict = self.step(batch, model_components, loss_fn, self.device)
                if i == 0 and self.train_cfg.get("log_predictions", True):
                    distprint(f"val batch {i} pred: {pred[:5]}", local_rank=self.rank)
                    if 'label' in batch:
                        distprint(f"val batch {i} label: {batch['label'][:5]}", local_rank=self.rank)
                for loss_name, loss_value in loss_dict.items():
                    val_losses_dict[loss_name].append(loss_value.detach())
                
                if self.train_cfg.get("val_steps", None) is not None and i % self.train_cfg.val_steps == 0:
                    break
            del batch, pred

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        val_losses_dict = gather_losses_and_report(val_losses_dict, {'val/epoch': epoch}, self.rank, self.world_size, split='val', dry_run=self.cfg.dry_run)

        return val_losses_dict

    def time_to_completion(self, start_time, i, total_steps):
        steps_per_sec = (i + 1) / (datetime.datetime.now() - start_time).total_seconds()
        expected_sec = total_steps / steps_per_sec
        expected_time = datetime.timedelta(seconds=int(expected_sec))
        distprint(f"Expected time to completion: {expected_time}", local_rank=self.rank)
