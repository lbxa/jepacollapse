"""Check the H-JEPA readout figure and repeat the one-state shift across E012."""
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
QUERY = 600
SWEEP_K = 20


def records(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def analyze(root):
    """Use Table 3's temporal-mean winner and each readout's tuned neighbor count."""
    eligible = [r for r in records("results.tsv") if r["eligible"] == "True"]
    best = min((r for r in eligible if r["readout"] == "time_mean"),
               key=lambda r: (float(r["mean_mse"]), int(r["step"])))
    run, step = best["run_id"], best["step"]
    print("Selected", run, step)
    with np.load(root / "windows.npz") as z:
        labels = z["y_train"].astype(float)
        truth = z["y_val"].astype(float)
        print(z["ids_val"][QUERY], truth[QUERY])
    with np.load(root / "grids" / f"{run}_{step}.npz") as z:
        train = z["X_train"].astype(float).reshape(len(labels), 8, 128)
        val = z["X_val"].astype(float).reshape(len(truth), 8, 128)

    # Display only channel one, centered at each spatial location across
    # training windows and time. The probes use all channels at full precision.
    plane = val[QUERY, :, :16] - train[:, :, :16].mean(axis=(0, 1))
    tiles = np.rint(100 * plane / np.abs(plane).max()).astype(int)
    print("Front planes", tiles.tolist())
    results = []
    for method, read in (("flatten", lambda x: x.reshape(len(x), -1)),
                         ("time_mean", lambda x: x.mean(axis=1))):
        x = read(train)
        scale = StandardScaler().fit(x)
        ref, = [r for r in eligible if (r["run_id"], r["step"], r["readout"]) == (run, step, method)]
        k = int(ref["knn_k"])
        probe = KNeighborsRegressor(n_neighbors=k).fit(scale.transform(x), labels)
        for shift in range(9):
            queries = scale.transform(read(np.roll(val, -shift, axis=1)))
            ids = probe.kneighbors(queries, return_distance=False)
            pred = labels[ids].mean(axis=1)
            if shift == 0:
                original = ids
                original_pred = pred
                mse = np.square((pred - truth) / labels.std(axis=0)).mean(axis=0)
                expected = [float(ref[f"knn_mse_{target}"]) for target in ("alpha", "zeta")]
                np.testing.assert_allclose(mse, expected, atol=1e-10, rtol=0)
                np.testing.assert_allclose(mse.mean(), float(ref["knn_mse"]), atol=1e-10, rtol=0)
                print(method, "k", k, "validation MSE", mse.mean())
            if shift == 8 or method == "time_mean":
                np.testing.assert_array_equal(ids, original)
            kept = (ids[:, :, None] == original[:, None, :]).any(axis=2)
            counts = kept.sum(axis=1)
            zeta = labels[ids[QUERY], 1].astype(int)
            print(method, shift, "retained and new", Counter(zip(zeta.tolist(), kept[QUERY].tolist())))
            results.append(dict(run_id=run, step=step, readout=method, k=k, shift=shift,
                                n_val=len(val), mean_retained=counts.mean(),
                                median_retained=np.median(counts), all_retained=int((counts == k).sum()),
                                changed_zeta=int((pred[:, 1] != original_pred[:, 1]).sum()),
                                window=QUERY, window_retained=counts[QUERY],
                                window_prediction=pred[QUERY, 1], window_truth=truth[QUERY, 1],
                                window_neighbors=",".join(map(str, ids[QUERY])),
                                window_zeta=",".join(map(str, zeta))))
    with (HERE / "shift.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def sweep(root):
    """Use the same validation queries as the readout ablation, at fixed k."""
    with np.load(root / "windows.npz") as z:
        labels = z["y_train"].astype(float)
        truth = z["y_val"].astype(float)
    rows = []
    for row in records("results.tsv"):
        if row["eligible"] != "True":
            continue
        run, step, steps = row["run_id"], row["step"], int(row["states"])
        path = root / "grids" / f"{run}_{step}.npz"
        with np.load(path) as z:
            train = z["X_train"].astype(float).reshape(len(labels), steps, 128)
            val = z["X_val"].astype(float).reshape(len(truth), steps, 128)
        shifted = np.roll(val, -1, axis=1)
        if row["readout"] == "flatten":
            x = train.reshape(len(train), -1)
            q = np.concatenate((val, shifted)).reshape(2 * len(val), -1)
        else:
            x = train.mean(axis=1)
            q = np.concatenate((val.mean(axis=1), shifted.mean(axis=1)))
        scaler = StandardScaler().fit(x)
        model = KNeighborsRegressor(n_neighbors=SWEEP_K).fit(scaler.transform(x), labels)
        before, after = np.split(model.kneighbors(scaler.transform(q), return_distance=False), 2)
        pred = labels[before].mean(axis=1)
        mse = np.square((pred - truth) / labels.std(axis=0)).mean()
        np.testing.assert_allclose(mse, float(row[f"knn_mse_k{SWEEP_K}"]), atol=1e-10, rtol=0)
        if row["readout"] == "time_mean":
            np.testing.assert_array_equal(after, before)
        counts = (after[:, :, None] == before[:, None, :]).any(axis=2).sum(axis=1)
        rows.append(dict(run_id=run, step=step, readout=row["readout"], k=SWEEP_K, shift=1,
                         n_val=len(val), mean_retained=counts.mean(), all_retained=int((counts == SWEEP_K).sum()),
                         changed_zeta=int((pred[:, 1] != labels[after, 1].mean(axis=1)).sum())))
    assert len(rows) == 180
    with (HERE / "shift_sweep.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for method in ("flatten", "time_mean"):
        group = [r for r in rows if r["readout"] == method]
        print(method, np.mean([r["mean_retained"] for r in group]),
              sum(r["changed_zeta"] for r in group), sum(r["n_val"] for r in group))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    analyze(root)
    sweep(root)
