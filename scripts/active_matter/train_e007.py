"""E007 uses the reference JEPA trainer with a context-aware SVReg objective."""
import argparse
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose
from regularizers.svreg import svreg_loss


class BatchedSIGRegTrainer(JepaTrainer):
    def pred_fn(self, batch, model_components, loss_fn):
        encoder, predictor = model_components

        def encode(inputs):
            # Recompute chunks during backward, but estimate SIGReg on the full batch.
            def run(chunk):
                if torch.is_grad_enabled():
                    return checkpoint(encoder, chunk, use_reentrant=False)
                return encoder(chunk)

            return torch.cat([run(x) for x in inputs.split(self.train_cfg.encoder_chunk_size)])

        return super().pred_fn(batch, (encode, predictor), loss_fn)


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
        "sigreg-b8": ("gaussian_matching", BatchedSIGRegTrainer),
        "svreg": ("svreg", SVRegTrainer),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=variants)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    loss, trainer = variants[args.variant]
    overrides = ["train.batch_size=8", "+train.encoder_chunk_size=2"] if args.variant == "sigreg-b8" else []
    cfg = compose("configs/train_e007.yaml", overrides + args.overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.model.loss = loss
    cfg.dry_run = False
    if not cfg.train.run_name:
        cfg.train.run_name = f"E007-{args.variant}-s{cfg.seed}"
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    trainer(cfg).train()
