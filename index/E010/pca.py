"""Recover E010 validation projections and check the selected readouts against HF."""

import argparse
import csv
import os
from pathlib import Path

import numpy as np

from index.E010.compare import HERE, STEPS, load


def fetch(root, runs):
    """Keep raw files outside the experiment index. Use the logged step, not the artifact version."""
    import wandb
    from dotenv import load_dotenv
    from huggingface_hub import HfApi

    load_dotenv()
    files = []
    for run in runs:
        path = root / "hf" / run / "embeddings.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        files.append((f"{run}/embeddings.npz", path))
    HfApi(token=os.environ["HF_TOKEN"]).download_bucket_files(
        os.environ["HF_BUCKET"], files, raise_on_missing_files=True
    )
    api = wandb.Api()
    for run in runs:
        steps = set()
        for artifact in api.run(f"noga-nyu/JEPA-anti-collapse/{run}").logged_artifacts():
            if artifact.type != "collapse":
                continue
            step = artifact.metadata["train/step"]
            if step in steps or artifact.name.split(":")[0] != f"collapse-{run}":
                raise ValueError(f"Ambiguous archive for {run} at {step}")
            artifact.download(root=str(root / "archives" / run))
            steps.add(step)
        if steps != set(STEPS):
            raise ValueError(f"Unexpected archive steps for {run}: {steps}")


def geometry(data, row, groups, selected):
    prefix = f"level_{row['level']}/"
    axes = data[prefix + "axes"]
    scores = data[prefix + "scores"]
    fractions = data[prefix + "explained_variance_ratio"]
    norms = data[prefix + "embedding_norm"]
    cosine = data[prefix + "pairwise_cosine"]
    np.testing.assert_equal(axes.shape, (3, 1024))
    np.testing.assert_equal(scores.shape, (1200, 3))
    np.testing.assert_equal(fractions.shape, (1024,))
    np.testing.assert_equal(cosine.shape, (1200 * 1199 // 2,))
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(fractions.sum(), 1)
    if not np.isfinite(scores).all() or not np.isfinite(cosine).all() or np.any(norms <= 0):
        raise ValueError(f"Invalid projection or cosine for {prefix}")
    total = np.sum(data[prefix + "std_per_dimension"] ** 2)
    np.testing.assert_allclose(total, 1024 * float(row["rms_std"])**2)
    np.testing.assert_allclose(scores.var(axis=0), np.diag(
        axes @ data[prefix + "covariance_matrix"] @ axes.T), rtol=1e-7)
    p = fractions[fractions > 0]
    rank = np.exp(-np.sum(p * np.log(p)))
    np.testing.assert_allclose(rank, float(row["covariance_rank"]))
    if selected is not None:
        for key in ("ids_val", "y_val"):
            np.testing.assert_array_equal(selected[key], data[key])
        center = selected["X_train"].mean(axis=0, dtype=np.float64)
        np.testing.assert_allclose(center, data[prefix + "center"], atol=1e-11)
        projected = (selected["X_val"] - center) @ axes.T
        np.testing.assert_allclose(projected, scores, rtol=0, atol=1e-10)

    projected_var = scores.var(axis=0).sum()
    centers = np.stack([scores[groups == group].mean(axis=0) for group in range(24)])
    within = np.mean(np.sum((scores - centers[groups])**2, axis=1))
    return scores, dict(
        covariance_rank=rank, rms_std=row["rms_std"], mean_pairwise_cosine=cosine.mean(),
        relative_spread=np.sqrt(total / np.mean(norms**2)),
        pc1_fraction=fractions[0], pc3_cumulative=fractions[:3].sum(),
        components_90=np.searchsorted(fractions.cumsum(), .9) + 1,
        projected_fraction=projected_var / total, within_projected_fraction=within / projected_var,
        hf_verified=selected is not None,
    )


def extract(root, runs):
    expected = set(load())
    with (HERE / "diagnostics.tsv").open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    arrays, records = {}, []
    for row in rows:
        run, step, level = row["run_id"], int(row["step"]), int(row["level"])
        key = int(row["seed"]), row["contexts"], level, step
        expected.remove(key)
        selected = step == int(runs[run]["selected_step"]) and level == len(row["contexts"].split("/"))
        with np.load(root / "archives" / run / f"collapse_{step}.npz", allow_pickle=False) as data:
            np.testing.assert_equal(int(data["train/step"]), step)
            if not arrays:
                arrays.update(ids_val=data["ids_val"], y_val=data["y_val"])
                ids = arrays["ids_val"]
                _, groups, counts = np.unique([s.rsplit(":", 1)[0] for s in ids],
                                              return_inverse=True, return_counts=True)
                np.testing.assert_equal(len(set(ids)), 1200)
                np.testing.assert_array_equal(counts, np.full(24, 50))
            for name in ("ids_val", "y_val"):
                np.testing.assert_array_equal(data[name], arrays[name])
            if selected:
                with np.load(root / "hf" / run / "embeddings.npz", allow_pickle=False) as hf:
                    scores, stats = geometry(data, row, groups, hf)
            else:
                scores, stats = geometry(data, row, groups, None)
        arrays[f"{run}/{step}/{level}"] = scores
        records.append(dict(run_id=run, seed=key[0], contexts=key[1], level=level, step=step, **stats))
    if expected or {r["run_id"] for r in records if r["hf_verified"]} != runs.keys():
        raise ValueError("Missing evaluations or selected embeddings")
    with (HERE / "geometry.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    np.savez_compressed(HERE / "pca_scores.npz", **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    with (HERE / "runs.tsv").open() as source:
        runs = {r["run_id"]: r for r in csv.DictReader(source, delimiter="\t")}
    if args.fetch:
        fetch(args.root, runs)
    extract(args.root, runs)
