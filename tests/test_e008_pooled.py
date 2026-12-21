"""Pooled VICReg alone: the E008 run files with the run-level terms switched off (index/E008/pooled-vicreg.md)."""

import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from physics_jepa.train_contrastive import parse_settings
from physics_jepa.utils.hydra import compose
from regularizers.run_level import RunLevelTerms

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "e008"
POOLED = {seed: CONFIGS / f"pooled-b64-seed{seed}.yaml" for seed in (1, 2)}
CONTRASTIVE = CONFIGS / "contrastive-b64-seed1.yaml"


def without_run_level(cfg) -> dict:
    """The run file minus the settings that are allowed to differ from the five-epoch E008 run."""
    data = OmegaConf.to_container(cfg, resolve=True)
    for key in ("run_level", "out_path"):
        data.pop(key)
    data["train"] = {k: v for k, v in data["train"].items() if k not in ("seed", "run_name")}
    return data


class PooledRunFileTest(unittest.TestCase):
    def test_run_level_terms_are_off_and_pooled_terms_match_e008(self):
        e008 = parse_settings(compose(str(CONTRASTIVE)))
        for seed, path in POOLED.items():
            settings = parse_settings(compose(str(path)))
            self.assertEqual(settings.seed, seed)
            self.assertEqual(settings.run_level.weight, 0)
            self.assertEqual(settings.run_level.persistence_weight, 0)
            self.assertEqual(settings.pooled, e008.pooled)

    def test_every_other_setting_matches_the_e008_run(self):
        reference = without_run_level(compose(str(CONTRASTIVE)))
        for path in POOLED.values():
            self.assertEqual(without_run_level(compose(str(path))), reference)


class ZeroRunLevelTermsTest(unittest.TestCase):
    def test_zero_weights_add_nothing_and_leave_the_projection_without_gradient(self):
        terms = RunLevelTerms(0.0, 0.1, queue_size=8, persistence_weight=0.0, accum_steps=16)
        context = torch.randn(4, 6, requires_grad=True)
        target = torch.randn(4, 6, requires_grad=True)
        for _ in range(3):  # also once the queues hold earlier clips
            total = terms(context, target)["total"]
            self.assertEqual(total.item(), 0.0)
            total.backward()
            self.assertEqual(context.grad.abs().max().item(), 0.0)
            self.assertEqual(target.grad.abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
