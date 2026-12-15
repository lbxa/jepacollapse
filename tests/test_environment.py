"""Exercise credential checks without reading a developer's keys or contacting services."""

import os
import unittest
from unittest.mock import patch

from eval.environment import EnvironmentConfigError, check_training_environment, require_environment, upload_bucket
from physics_hjepa.train_hjepa import train
from physics_jepa.train_jepa import JepaTrainer
from physics_jepa.utils.hydra import compose


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        for key in ("WANDB_API_KEY", "HF_TOKEN", "HF_BUCKET", "WANDB_MODE"):
            os.environ.pop(key, None)
        self.enterContext(patch("eval.environment.HF_HUB_OFFLINE", False))
        self.dotenv = self.enterContext(patch("eval.environment.dotenv_values", return_value={}))

    def test_missing_keys_stop_both_trainers_before_initialization(self):
        hjepa = compose("configs/train_hjepa_rapid.yaml")
        jepa = compose("configs/train_activematter_small.yaml")
        with (patch("physics_hjepa.train_hjepa.get_dataset") as dataset,
              patch("physics_jepa.train.Trainer.__init__", return_value=None) as initialize):
            for start, cfg in ((train, hjepa), (JepaTrainer, jepa)):
                with self.subTest(start=start), self.assertRaisesRegex(EnvironmentConfigError,
                                                                       "WANDB_API_KEY, HF_TOKEN, HF_BUCKET"):
                    start(cfg)
            dataset.assert_not_called()
            initialize.assert_not_called()

    def test_shell_overrides_dotenv_without_exposing_keys_in_config(self):
        cfg = compose("configs/train_hjepa_screen.yaml")
        self.dotenv.return_value = {"HF_TOKEN": "file-token", "WANDB_API_KEY": "file-key",
                                    "HF_BUCKET": "team/from-file", "UNRELATED": "other"}
        os.environ["HF_TOKEN"] = "shell-token"
        os.environ["HF_BUCKET"] = "team/from-shell"
        check_training_environment(cfg)
        self.assertEqual(upload_bucket(cfg), "team/from-shell")
        self.assertEqual(os.environ["HF_TOKEN"], "shell-token")
        self.assertEqual(os.environ["WANDB_API_KEY"], "file-key")
        self.assertNotIn("UNRELATED", os.environ)
        self.assertNotIn("file-key", str(cfg))
        self.assertNotIn("shell-token", str(cfg))

    def test_partial_credentials_report_only_the_missing_key(self):
        settings = {"HF_TOKEN": "secret", "WANDB_API_KEY": "secret", "HF_BUCKET": "team/archives"}
        self.dotenv.return_value = settings
        for missing in settings:
            with self.subTest(missing=missing), patch.dict(os.environ, {missing: "  "}):
                with self.assertRaisesRegex(EnvironmentConfigError, missing) as error:
                    require_environment()
                for present in settings.keys() - {missing}:
                    self.assertNotIn(present, str(error.exception))
                    self.assertNotIn(present, os.environ)
                self.assertNotIn("secret", str(error.exception))

    def test_missing_bucket_blocks_config_check_and_local_runs(self):
        self.dotenv.return_value = {"HF_TOKEN": "token", "WANDB_API_KEY": "key"}
        with patch.dict(os.environ, WANDB_MODE="offline"), patch("eval.environment.HF_HUB_OFFLINE", True):
            for overrides in ([], ["train.wandb=false", "+embeddings_bucket=null"],
                              ["+embeddings_bucket=team/override"], ["results_path=null"], ["+dry_run=true"]):
                cfg = compose("configs/train_hjepa_rapid.yaml", overrides)
                with self.subTest(overrides=overrides), self.assertRaisesRegex(EnvironmentConfigError, "HF_BUCKET"):
                    train(cfg, check_config=not overrides)

    def test_invalid_bucket_paths_are_rejected(self):
        for bucket in ("name", "hf://buckets/team/name", "team/name/folder", "team/bad name"):
            with self.subTest(bucket=bucket), patch.dict(os.environ, HF_BUCKET=bucket,
                                                         WANDB_API_KEY="key", HF_TOKEN="token"):
                with self.assertRaisesRegex(EnvironmentConfigError, "HF_BUCKET"):
                    require_environment()
