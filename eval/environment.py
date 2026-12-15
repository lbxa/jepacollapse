"""Check the Active Matter environment before loading data or requesting a GPU."""

import os
from pathlib import Path
import re

from dotenv import dotenv_values
from huggingface_hub.constants import HF_HUB_OFFLINE


REQUIRED = ("WANDB_API_KEY", "HF_TOKEN", "HF_BUCKET")
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class EnvironmentConfigError(RuntimeError):
    """The experiment environment is incomplete or invalid."""


def upload_bucket(cfg):
    if cfg.get("dry_run") or not cfg.get("results_path") or HF_HUB_OFFLINE:
        return None
    return cfg.get("embeddings_bucket", os.environ["HF_BUCKET"])


def require_environment():
    """Validate all settings before making any .env values available to the SDKs."""
    defaults = dotenv_values(ENV_FILE) if any(key not in os.environ for key in REQUIRED) else {}
    values = {key: (os.getenv(key, defaults.get(key)) or "").strip() for key in REQUIRED}
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise EnvironmentConfigError(f"Missing required settings: {', '.join(missing)}. "
                                     "Export them or set them in the repository root's .env file before running.")
    if not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", values["HF_BUCKET"]):
        raise EnvironmentConfigError("Set HF_BUCKET to owner/name without a URL prefix or file path.")
    os.environ.update(values)


def check_training_environment(cfg):
    if cfg.dataset.name == "active_matter":
        require_environment()


if __name__ == "__main__":
    try:
        require_environment()
    except EnvironmentConfigError as exc:
        raise SystemExit(str(exc)) from None
