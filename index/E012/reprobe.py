"""Fit the repository probes on two paired, frozen readouts without loading test rows."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from encode import snapshots
from eval import collapse
from eval.embeddings import frozen_scores


def arm(run, levels):
    if "smoke" in run:
        return "smoke"
    if "rapid" in run:
        return "rapid"
    if len(levels) == 1:
        return "single"
    if levels[1].get("stop_gradient", False):
        return "stop"
    if levels[1].encoder == "identity":
        return run.split("-")[-1]
    if levels[1].encoder != "latent_mlp" or not levels[1].dense_readout:
        raise ValueError(f"Unexpected model in {run}")
    return "learned"


def fit(item, source, windows):
    started = time.monotonic()
    cfg, model = item.load()
    levels = cfg.model.levels
    name = arm(item.run, levels)
    times = model.state_counts(16)[0]
    kind = "archive" if source.name == "embeddings.npz" else (
        "reconstructed" if item.reconstructed else "weights")
    with np.load(source) as data:
        labels = {}
        grids = {}
        for split in ("train", "val"):
            key = f"y_{split}"
            if kind == "archive" and "live-smoke" not in item.run:
                for prefix in ("ids", "y"):
                    field = f"{prefix}_{split}"
                    np.testing.assert_array_equal(data[field], windows[field])
            labels[split] = data[key] if "live-smoke" in item.run else windows[key]
            x = data[f"X_{split}"].astype(np.float64)
            if len(x) != len(labels[split]) or (name != "smoke" and x.shape[1] != times * 128):
                raise ValueError(f"Invalid {split} grid for {item}")
            grids[split] = x.reshape(len(x), times, -1)
        low = collapse.spectrum(data["lower_val"])[0] if "lower_val" in data else None
        elapsed = float(data["seconds"]) if "seconds" in data else 0.
    flat = {k: v.reshape(len(v), -1) for k, v in grids.items()}
    average = {k: v.mean(axis=1) for k, v in grids.items()}
    full = collapse.spectrum(flat["val"])[0]
    if len(levels) == 1:
        low = full
    passes = not collapse.is_collapsed(full) and (low is None or not collapse.is_collapsed(low))
    link = "https://forge.coreweave.com/wandb/noga-nyu/JEPA-anti-collapse/runs/"
    rows = []
    for method, features in (("flatten", flat), ("time_mean", average)):
        metrics = frozen_scores(features["train"], features["val"], labels["train"], labels["val"])
        spectrum = full if method == "flatten" else collapse.spectrum(features["val"])[0]
        rows.append(dict(run_id=item.run, seed=cfg.train.seed, step=item.step, arm=name,
                         contexts="/".join(str(l.context) for l in levels), level=len(levels),
                         states=times, selected_export=item.selected, source=kind,
                         readout=method, dim=features["train"].shape[1],
                         n_train=len(labels["train"]), n_val=len(labels["val"]),
                         eligible=(name == "learned" and item.step > 0 and passes
                                   and not collapse.is_collapsed(spectrum)),
                         **metrics, readout_rank=spectrum["covariance_rank"],
                         lower_rank=low["covariance_rank"] if low else "",
                         encode_seconds=elapsed, wandb=link + item.run if cfg.train.wandb else ""))
    for row in rows:
        row["probe_pair_seconds"] = time.monotonic() - started
    return rows


def collect(root, items, final):
    rows = []
    baseline = {}
    for item in items:
        path = root / "scores" / f"{item.run}_{item.step}.json"
        if not path.exists():
            continue
        pair = json.loads(path.read_text())
        rows.extend(pair)
        if not item.step:
            for r in pair:
                baseline[r["run_id"], r["readout"]] = r
    for r in rows:
        ref = baseline.get((r["run_id"], r["readout"]))
        for metric in ("linear_mse", "knn_mse", "mean_mse"):
            r["delta_" + metric] = r[metric] - ref[metric] if ref else ""
    if not rows:
        return
    dest = Path(__file__).with_name("results.tsv") if final else root / "progress.tsv"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for readout in ("flatten", "time_mean"):
        pool = [r for r in rows if r["eligible"] and r["readout"] == readout]
        if pool:
            best = min(pool, key=lambda r: (r["mean_mse"], r["step"]))
            print(len(rows)//2, len(pool), readout, best["run_id"], best["step"], best["mean_mse"],
                  flush=True)


def run(root, watch):
    (root / "scores").mkdir(exist_ok=True)
    items = list(snapshots(root))
    with np.load(root / "windows.npz") as archive:
        windows = dict(archive)
    pending = items.copy()
    while pending:
        for item in pending.copy():
            result = root / "scores" / f"{item.run}_{item.step}.json"
            orig = root / "hf" / item.run / "embeddings.npz"
            path = orig if item.selected and orig.exists() else item.output(root)
            if not result.exists():
                if not path.exists():
                    continue
                pair = fit(item, path, windows)
                with result.open("w") as f:
                    json.dump(pair, f, allow_nan=False)
                print(item.run, item.step, *[r["mean_mse"] for r in pair], flush=True)
            pending.remove(item)
        collect(root, items, not pending)
        if not pending or not watch:
            break
        time.sleep(10)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--watch" in sys.argv)
