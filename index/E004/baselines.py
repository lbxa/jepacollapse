"""Join the Burst step-zero measurements to the original E001–E005 run IDs."""

import argparse
import csv
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
INDEX = HERE.parent
STANDARD = "hjepa-screen-l1-w2s2c11_l2-w1s2c6-78036"
LARGE_CHUNK = "hjepa-e003-LQpiOzIC-workers4-chunk32"
PROBES = ("linear_mse", "knn_mse", "mean_mse")


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_references(array):
    jobs = {r["JobIDRaw"] for r in read_tsv(HERE / f"{array}.tsv")
            if r["State"] == "COMPLETED" and r["ExitCode"] == "0:0"}
    with (HERE / f"{array}.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    references = {r["run_id"]: r for r in rows}
    if len(rows) != 19 or len(references) != 19 or len(jobs) != 19 or jobs != {r["job"] for r in rows}:
        raise ValueError("Expected one A100 reference per completed task")
    for r in rows:
        source = "saved" if r["seed"] in (1, 2) else "reconstructed"
        if r["step"] != 0 or "A100" not in r["gpu"] or r["source"] != source:
            raise ValueError(f"Invalid reference for {r['run_id']}")
        if not all(math.isfinite(r[key]) and r[key] >= 0 for key in PROBES):
            raise ValueError(f"Invalid baseline scores for {r['run_id']}")
        if not math.isclose(r["mean_mse"], (r["linear_mse"] + r["knn_mse"]) / 2):
            raise ValueError(f"Inconsistent probe mean for {r['run_id']}")
        if not r["levels"] or any(level["num_windows"] != 1200 for level in r["levels"]):
            raise ValueError("Incomplete validation split")
    if references[STANDARD]["state_sha256"] != references[LARGE_CHUNK]["state_sha256"]:
        raise ValueError("The two chunk sizes must start from identical weights")
    with (INDEX / "E005/reprobe.jsonl").open() as stream:
        previous = [r for r in map(json.loads, stream) if r["step"] == 0]
    if len(previous) != 4 or len({r["run_id"] for r in previous}) != 4:
        raise ValueError("Expected four independent E005 step-zero checks")
    for r in previous:
        ref = references[r["run_id"]]
        for key in ("linear_mse", "knn_mse", "linear_lambda", "knn_k"):
            if not math.isclose(r[key], ref[key], rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(f"Disagreement with E005 for {r['run_id']} at {key}")
    return references


def comparison(run, reference):
    row = dict(run_id=run["run_id"])
    for key in ("seed", "source", "job", *PROBES, "linear_lambda", "knn_k",
                "knn_mse_k5", "knn_mse_k10", "knn_mse_k20", "knn_mse_k50"):
        row[key] = reference[key]
    if int(run["seed"]) != row["seed"] or run["status"] != "completed" or run["steps"] != "2188":
        raise ValueError(f"Unmatched endpoint for {row['run_id']}")
    linear, knn = float(run["linear_mse"]), float(run["knn_mse"])
    for key, value in zip(PROBES, (linear, knn, (linear + knn) / 2), strict=True):
        row[f"trained_{key}"] = value
        row[f"delta_{key}"] = value - row[key]
    for level in (1, 2):
        values = reference["levels"][level - 1] if len(reference["levels"]) >= level else {}
        for key in ("covariance_rank", "rms_std", "prediction_mse", "persistence_mse", "projected_fraction"):
            row[f"l{level}_{key}"] = values[key] if values else None
    row["reference"] = reference["run_id"]
    return row


def write_table(folder, rows):
    with (folder / "untrained.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--array", type=int, default=82998, help="Slurm array ID for the saved JSONL and TSV")
    args = parser.parse_args()
    refs = read_references(args.array)
    for experiment, count in (("E001", 10), ("E003", 6), ("E004", 6), ("E005", 6)):
        folder = INDEX / experiment
        runs = read_tsv(folder / "results.tsv")
        if experiment == "E003":
            runs += read_tsv(folder / "LQpiOzIC/results.tsv")
        if len(runs) != count or len({r["run_id"] for r in runs}) != count:
            raise ValueError(f"Expected {count} unique endpoints in {experiment}")
        joined = []
        for run in runs:
            key = run["run_id"]
            if experiment == "E003" and key != LARGE_CHUNK:
                key = STANDARD
            joined.append(comparison(run, refs[key]))
        write_table(folder, joined)

    # E002 measured time only. Its FP32 control used the same seed and 11/6 model.
    controls = []
    for chunk, key in ((8, STANDARD), (32, LARGE_CHUNK)):
        controls.append(dict(chunk=chunk, reference=key, **{field: refs[key][field]
                             for field in ("seed", "source", "job", *PROBES)}))
    write_table(INDEX / "E002", controls)


if __name__ == "__main__":
    main()
