"""Score one archived E005 checkpoint on the original train and validation windows."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import torch

from eval import score
from physics_hjepa.export_embeddings import encode_batches
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_jepa.data import get_dataset


RUNS = [(seed, name) for seed in (1, 2) for name in ("l1-w2s2c3", "l1-w2s2c3_l2-w1s2c3")]
STEPS = (0, 547, 1094, 1641)


def probe_scores(features, labels):
    for values in (features, labels):
        scaler = StandardScaler().fit(values["train"])
        for split in ("train", "val"):
            values[split] = scaler.transform(values[split])
    penalty, linear = score.probe(lambda p: Ridge(alpha=p), score.PENALTIES, features, labels, "val")
    k, knn = score.probe(lambda k: KNeighborsRegressor(n_neighbors=k), score.NEIGHBOURS,
                         features, labels, "val")
    return dict(linear_lambda=penalty, linear_mse=linear.mean(), linear_mse_alpha=linear[0],
                linear_mse_zeta=linear[1], knn_k=k, knn_mse=knn.mean(), knn_mse_alpha=knn[0],
                knn_mse_zeta=knn[1])


@torch.inference_mode()
def evaluate(root, task):
    (seed, name), step = RUNS[task % len(RUNS)], STEPS[task // len(RUNS)]
    run = f"hjepa-e004-e005-81550-seed{seed}-{name}"
    folder = root / f"seed{seed}" / name
    launch = json.loads((folder / "launch.json").read_text())
    probes = folder / "probes" / run
    state = torch.load(probes / "checkpoints" / str(step) / "model.pt", map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(state["config"])
    if cfg.run_id != run or state["config"] != launch["config"]:
        raise ValueError(f"Checkpoint and launch settings differ for {run}")
    model = HierarchicalJEPA(cfg)
    model.load_state_dict(state["model"])
    model.eval().cuda()
    features, labels = {}, {}
    # Only use the original export for window identities and labels.
    with np.load(probes / "embeddings.npz") as reference:
        for split in ("train", "val"):
            data = get_dataset(cfg.dataset.name, cfg.dataset.num_frames, split=split,
                               resolution=cfg.dataset.resolution, offset=1)
            ids = [f"{file}:{obj}:{start}" for file, obj, start in data.index]
            np.testing.assert_array_equal(ids, reference[f"ids_{split}"])
            labels[split] = reference[f"y_{split}"].astype(np.float64)
            batches = encode_batches(model, data, "cuda", cfg.train.batch_size, forecasts=split == "val")
            features[split] = np.concatenate([list(batch)[-1][0].flatten(1).cpu().numpy()
                                              for batch in batches]).astype(np.float64)
            print(split, features[split].shape, flush=True)

    with np.load(probes / f"collapse_{step}.npz") as archive:
        np.testing.assert_array_equal(ids, archive["ids_val"])
        np.testing.assert_array_equal(labels["val"], archive["y_val"])
        prefix = f"level_{len(model.levels)}/"
        projection = (features["val"] - archive[prefix + "center"]) @ archive[prefix + "axes"].T
        delta = np.max(np.abs(projection - archive[prefix + "scores"]))
        print("Maximum validation PC difference", delta, flush=True)
        np.testing.assert_allclose(projection, archive[prefix + "scores"], atol=1e-5, rtol=1e-5)
    return dict(run_id=run, step=step, gpu=torch.cuda.get_device_name(), job=os.environ["SLURM_JOB_ID"],
                max_pc_delta=delta, **probe_scores(features, labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", type=int, choices=range(len(STEPS) * len(RUNS)))
    args = parser.parse_args()
    if not torch.cuda.is_available() or "A100" not in torch.cuda.get_device_name():
        parser.error("Use an A100 allocation on Burst")
    print(json.dumps(evaluate(args.root, args.task), allow_nan=False))
