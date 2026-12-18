"""Compare E005 final readouts at fixed k, using only train and validation arrays."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from eval.score import NEIGHBOURS


def standardized(archive, field):
    train = archive[f"{field}_train"].astype(np.float64)
    val = archive[f"{field}_val"].astype(np.float64)
    scaler = StandardScaler().fit(train)
    return scaler.transform(train), scaler.transform(val)


def paired_errors(root):
    with Path(__file__).with_name("results.tsv").open() as stream:
        scores = {r["run_id"]: float(r["knn_mse"]) for r in csv.DictReader(stream, delimiter="\t")}
    reference = None
    for seed in (1, 2):
        errors = []
        for experiment in ("l1-w2s2c3", "l1-w2s2c3_l2-w1s2c3"):
            run = f"hjepa-e004-e005-81550-seed{seed}-{experiment}"
            with np.load(root / run / "embeddings.npz") as archive:
                samples = tuple(archive[key] for key in ("ids_train", "ids_val", "y_train", "y_val"))
                if reference is None:
                    reference = samples
                for observed, expected in zip(samples, reference, strict=True):
                    np.testing.assert_array_equal(observed, expected)
                x, val_x = standardized(archive, "X")
                y, val_y = standardized(archive, "y")
            by_k = {}
            for k in NEIGHBOURS:
                model = KNeighborsRegressor(n_neighbors=k).fit(x, y)
                by_k[k] = np.square(model.predict(val_x) - val_y)
            np.testing.assert_allclose(min(e.mean() for e in by_k.values()), scores[run], rtol=1e-5)
            errors.append(by_k)

        # Each trajectory contributes 50 overlapping validation windows.
        groups = {}
        for i, window in enumerate(samples[1]):
            groups.setdefault(window.rsplit(":", 1)[0], []).append(i)
        if len(groups) != 24 or any(len(group) != 50 for group in groups.values()):
            raise ValueError("Expected 24 validation trajectories with 50 windows each")
        for k in NEIGHBOURS:
            single, double = (e[k] for e in errors)
            deltas = np.array([(double[idx] - single[idx]).mean() for idx in groups.values()])
            yield dict(seed=seed, k=k, train_mean_mse=np.square(val_y).mean(),
                       single_mse=single.mean(), double_mse=double.mean(),
                       delta=deltas.mean(), trajectories_improved=int((deltas < 0).sum()),
                       trajectories_tied=int((deltas == 0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing <run_id>/embeddings.npz")
    rows = list(paired_errors(parser.parse_args().root))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
