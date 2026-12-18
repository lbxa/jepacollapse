import hydra
import itertools
from pathlib import Path
import warnings
import os

from omegaconf import DictConfig, OmegaConf
from typing import List, Sequence


def _legacy_hjepa_selection(config_file, overrides):
    """Translate old E001 commands to a single file, keeping historical run IDs usable."""
    path = Path(config_file)
    schedule = {"train_hjepa_screen.yaml": "standard", "train_hjepa_rapid.yaml": "rapid"}.get(path.name)
    if schedule is None or not (path.parent / "e001" / schedule).is_dir():
        return config_file, overrides
    selections = [arg for arg in overrides if arg.startswith("screen=")]
    if not selections:
        return config_file, overrides
    label = selections[0].removeprefix("screen=")
    if len(selections) != 1 or not label or Path(label).name != label:
        raise ValueError("Expected one E001 configuration name")
    selected = path.parent / "e001" / schedule / f"{label}.yaml"
    if not selected.is_file():
        raise ValueError(f"Unknown E001 configuration {label!r}")
    return str(selected), [arg for arg in overrides if arg != selections[0]]


def compose(
    config_file: str,
    overrides: Sequence[str] = (),
) -> DictConfig:
    r"""Composes an Hydra configuration.

    Arguments:
        config_file: A configuration file.
        overrides: The overriden settings, as a sequence of strings :py:`"key=value"`.

    Returns:
        A configuration.
    """

    config_file, overrides = _legacy_hjepa_selection(config_file, overrides)
    assert Path(config_file).is_file(), f"{config_file} does not exists."

    assert os.path.isfile(config_file), f"{config_file} does not exists."

    config_file = os.path.abspath(config_file)
    config_dir, config_name = os.path.split(config_file)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*missing `_self_`.*")

        with hydra.initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = hydra.compose(config_name=config_name, overrides=overrides)

    OmegaConf.resolve(cfg)

    return cfg
