"""Recover pre-update references for the E001, E003 and E004/E005 screens on Burst."""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import torch

from eval.collapse import CollapseCheck
from eval.embeddings import encode_embeddings, untrained_scores
from physics_hjepa.export_embeddings import encode_batches
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.train_hjepa import probe_shape


INDEX = Path(__file__).resolve().parents[1]
with (INDEX / "E001/results.tsv").open() as stream:
    ORIGINAL = sorted(r["run_id"] for r in csv.DictReader(stream, delimiter="\t"))
SHARED = sorted((INDEX.parent / "configs/e004_e005").glob("*.yaml"))
CHUNK = "hjepa-e003-LQpiOzIC-workers4-chunk32"


def source(root, task):
    """Only use older final archives to identify configurations and windows."""
    if task < len(ORIGINAL) + 1:
        chunk = task == len(ORIGINAL)
        run = "hjepa-screen-l1-w2s2c11_l2-w1s2c6-78036" if chunk else ORIGINAL[task]
        name = run.removeprefix("hjepa-screen-").removesuffix("-78036")
        probes = root / "screen/78036" / name / "probes" / run
        if chunk:
            # All E003 variants share this 11/6 initialization. Check chunk 32 separately.
            config = json.loads((INDEX / "E003/LQpiOzIC/workers4-chunk32/launch.json").read_text())["config"]
            run = CHUNK
        else:
            config = torch.load(probes / "model.pt", map_location="cpu", weights_only=True)["config"]
        if config["experiment"] != name or config["train"]["seed"] != 0:
            raise ValueError(f"Unexpected seed or model for {run}")
        return run, probes, config, None

    settings = OmegaConf.load(SHARED[task - len(ORIGINAL) - 1])
    name, seed = settings.experiment, settings.train.seed
    run = f"hjepa-e004-e005-81550-seed{seed}-{name}"
    folder = root / "E004-E005/81550" / f"seed{seed}" / name
    probes = folder / "probes" / run
    state = torch.load(probes / "checkpoints/0/model.pt", map_location="cpu", weights_only=True)
    config = json.loads((folder / "launch.json").read_text())["config"]
    if state["config"] != config or config["run_id"] != run or config["train"]["seed"] != seed:
        raise ValueError(f"Step zero and launch differ for {run}")
    return run, probes, config, state["model"]


def evaluate(root, task):
    run, probes, config, saved = source(root, task)
    cfg = OmegaConf.create(config)
    torch.manual_seed(cfg.train.seed)
    probe_shape(cfg, (cfg.dataset.resolution, cfg.dataset.resolution))
    model = HierarchicalJEPA(cfg)
    if saved is not None:
        # Check the reconstruction procedure directly wherever the original exists.
        torch.testing.assert_close(model.state_dict(), saved, rtol=0, atol=0)
        model.load_state_dict(saved)
    fingerprint = sha256()
    for name, tensor in model.state_dict().items():
        fingerprint.update(name.encode())
        fingerprint.update(tensor.numpy().tobytes())

    check = CollapseCheck(cfg, 0)
    arrays = encode_embeddings(model, cfg, encode_batches, "cuda", check=check)
    metrics, diagnostics = check.finish()
    with np.load(probes / "embeddings.npz") as original:
        for split, count in (("train", 8750), ("val", 1200)):
            if len(arrays[f"ids_{split}"]) != count:
                raise ValueError(f"Incomplete {split} split")
            for field in ("ids", "y"):
                key = f"{field}_{split}"
                np.testing.assert_array_equal(arrays[key], original[key])
    levels = []
    for level in range(1, len(model.levels) + 1):
        prefix = f"collapse/level_{level}_"
        values = {k.removeprefix(prefix): v for k, v in metrics.items() if k.startswith(prefix)}
        scores = diagnostics[f"level_{level}/scores"]
        if saved is not None:
            with np.load(probes / "collapse_0.npz") as archive:
                np.testing.assert_allclose(scores, archive[f"level_{level}/scores"], atol=1e-5, rtol=1e-5)
        levels.append(dict(level=level, projected_fraction=scores.var(axis=0).sum() /
                           (values["embedding_dim"] * values["rms_std"] ** 2), **values))
    return dict(run_id=run, seed=cfg.train.seed, step=0, source="saved" if saved is not None else "reconstructed",
                gpu=torch.cuda.get_device_name(), job=os.environ["SLURM_JOB_ID"], torch=str(torch.__version__),
                state_sha256=fingerprint.hexdigest(), **untrained_scores(arrays), levels=levels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", type=int, choices=range(19))
    args = parser.parse_args()
    if len(ORIGINAL) != 10 or len(SHARED) != 8:
        parser.error("Expected ten E001 and eight E004/E005 runs")
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        parser.error("Use an A100 allocation on Burst")
    print(json.dumps(evaluate(args.root, args.task), allow_nan=False))
