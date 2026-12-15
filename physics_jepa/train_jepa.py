import argparse
from math import ceil
from pathlib import Path
from omegaconf import OmegaConf

from eval.environment import EnvironmentConfigError, check_training_environment
from eval.harness import EvaluationHarness
from eval.tracking import training_run
from .train import Trainer
from .utils.hydra import compose

class JepaTrainer(Trainer):
    def __init__(self, cfg, stage="train"):
        check_training_environment(cfg)
        super().__init__(cfg, stage=stage)

    def training_loop(self, model_components, loss_fn, optimizer, run_name):
        if self.cfg.dataset.name != "active_matter":
            return super().training_loop(model_components, loss_fn, optimizer, run_name)
        encoder, predictor = model_components
        with training_run(self.cfg, name=run_name) as run:
            harness = EvaluationHarness(self.cfg, "jepa", encoder, predictor=predictor, run=run)
            total_steps = None
            if (not self.is_iterable_dataset and self.train_cfg.get("steps") is None
                    and not self.train_cfg.get("start_step")):
                updates = ceil(len(self.train_loader) / self.set_up_gradient_accumulation())
                total_steps = updates * self.train_cfg.num_epochs
            with harness.training(optimizer, total_steps=total_steps):
                super().training_loop(model_components, loss_fn, optimizer, run_name, harness=harness)

    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        ctx_embed = encoder(batch['context'])
        tgt_embed = encoder(batch['target'])
        pred = predictor(ctx_embed)
        
        # Compute loss on projected embeddings
        if len(pred.shape) < 5:
            loss_dict = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))
        else:
            loss_dict = loss_fn(pred, tgt_embed)

        return pred, loss_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, default=f"{Path(__file__).parent.parent}/configs/train_grayscott.yml")
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--encoder_path", type=str, default=None)
    parser.add_argument("--predictor_path", type=str, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = compose(args.config, args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.dry_run = args.dry_run
    # cfg.train.encoder_path = args.encoder_path
    # cfg.train.predictor_path = args.predictor_path
    
    cfg.model.objective = "jepa"

    try:
        trainer = JepaTrainer(cfg)
    except EnvironmentConfigError as exc:
        parser.error(str(exc))
    trainer.train()
