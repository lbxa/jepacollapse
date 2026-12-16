"""E007 uses the reference JEPA trainer with a context-aware SVReg objective."""
import argparse
import random

import numpy as np
import torch
from omegaconf import OmegaConf

from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose
from regularizers.svreg import svreg_loss


class SVRegTrainer(JepaTrainer):
    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components
        context = encoder(batch["context"])
        target = encoder(batch["target"])
        prediction = predictor(context)
        return prediction, svreg_loss(context, target, prediction, self.train_cfg)


if __name__ == "__main__":
    variants = {
        "no_reg": ("none", JepaTrainer),
        "sigreg": ("gaussian_matching", JepaTrainer),
        "svreg": ("svreg", SVRegTrainer),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=variants)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    loss, trainer = variants[args.variant]
    cfg = compose("configs/train_e007.yaml", args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.model.loss = loss
    cfg.dry_run = False
    if not cfg.train.run_name:
        cfg.train.run_name = f"E007-{args.variant}-s{cfg.seed}"
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    trainer(cfg).train()
