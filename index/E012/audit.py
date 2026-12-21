"""Audit coverage, recover the paper rows, and compare with historical flat probes."""
from collections import Counter
import csv
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
INDEX = HERE.parent
METRICS = ("linear_mse_alpha", "linear_mse_zeta", "knn_mse_alpha", "knn_mse_zeta",
           "linear_mse", "knn_mse", "mean_mse")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def historical():
    reference = {}
    for exp in ("E001", "E003", "E004", "E005", "E010", "E011"):
        root = INDEX / exp
        for file in [root / "results.tsv", *root.glob("LQpiOzIC/*/results.tsv")]:
            for record in rows(file):
                if record["status"] == "completed":
                    reference[record["run_id"], "selected"] = record
        if exp in ("E010", "E011"):
            for record in rows(root / "diagnostics.tsv"):
                reference[record["run_id"], int(record["step"]), int(record["level"])] = record
        if exp in ("E001", "E003"):
            for record in rows(root / "untrained.tsv"):
                reference[record["run_id"], 0] = record
    for record in rows(INDEX / "E005" / "probe_history.tsv"):
        reference[record["run_id"], int(record["step"])] = record
    return reference


def compare(pairs):
    history = historical()
    errors = {"archive": [], "weights": [], "reconstructed": []}
    for (run, step), pair in pairs.items():
        r = pair["flatten"]
        ref = history.get((run, step, int(r["level"])), history.get((run, step)))
        if r["selected_export"] == "True" and (run, "selected") in history:
            ref = history[run, "selected"]
        if ref:
            difference = [abs(float(r[m]) - float(ref[m])) for m in ("linear_mse", "knn_mse")]
            errors[r["source"]].append((max(difference), run, step))
    for key, values in errors.items():
        if values:
            print(key, len(values), "maximum absolute probe difference", max(values))
            if key == "archive":
                assert max(values)[0] < 1e-8


def summarize(label, pairs):
    print(label, len(pairs))
    for method in ("flatten", "time_mean"):
        values = [p[method] for p in pairs]
        print(method, *(f"{mean(float(r[m]) for r in values):.6f}" for m in METRICS))
    print("lower with time mean", *(sum(float(p["time_mean"][m]) < float(p["flatten"][m])
                                       for p in pairs) for m in METRICS[-3:]))


def sensitivity(pairs):
    differences = {name: [] for name in ("flatten", "time_mean")}
    for export in rows(HERE / "exports.tsv"):
        key = export["run_id"], int(export["step"])
        method = export["readout"]
        local = pairs[key][method]
        assert local["source"] == "weights" and local["selected_export"] == "True"
        if local["arm"] == "learned":
            differences[method].append(abs(float(local["mean_mse"]) - float(export["mean_mse"])))
    for name, diff in differences.items():
        assert len(diff) == 33
        print(name, "median, max absolute difference from original exports", median(diff), max(diff))


def main(path):
    pairs = {}
    for r in rows(path):
        key = r["run_id"], int(r["step"])
        pair = pairs.setdefault(key, {})
        assert r["readout"] not in pair
        pair[r["readout"]] = r
        assert abs(mean(float(r[m]) for m in METRICS[:4]) - float(r["mean_mse"])) < 1e-12
        if r["arm"] != "smoke":
            assert (r["n_train"], r["n_val"]) == ("8750", "1200")
            assert abs(float(r["constant_mse"]) - 0.8153820428659936) < 1e-12
    for p in pairs.values():
        assert set(p) == {"flatten", "time_mean"}
        a, b = p["flatten"], p["time_mean"]
        assert int(a["dim"]) == int(b["dim"]) * int(b["states"])
        assert a["eligible"] == b["eligible"]
    print("runs", len({key[0] for key in pairs}), "snapshots", len(pairs))
    print(Counter((pair["flatten"]["arm"], step == 0) for (_, step), pair in pairs.items()))
    compare(pairs)
    eligible = [p for p in pairs.values() if p["time_mean"]["eligible"] == "True"]
    for method in ("flatten", "time_mean"):
        ranked = sorted(eligible, key=lambda p: (float(p[method]["mean_mse"]), int(p[method]["step"])))
        for p in ranked[:3]:
            r = p[method]
            print(method, r["run_id"], r["step"], r["mean_mse"])
        winner = ranked[0][method]
        summarize("best " + method, ranked[:1])
        init = pairs.get((winner["run_id"], 0))
        if init:
            summarize("matching initialization", [init])
    summarize("original selections", [p for p in eligible if p["flatten"]["selected_export"] == "True"])
    summarize("final update", [p for p in eligible if p["flatten"]["step"] == "2188"])
    summarize("all eligible checkpoints", eligible)
    if path.name == "results.tsv":
        assert len(pairs) == 220
        assert len(eligible) == 90
        assert len({p["flatten"]["run_id"] for p in eligible}) == 33
        assert all((run, 0) in pairs for run, _ in pairs if "smoke" not in run)
        sensitivity(pairs)
        for (run, step), pair in pairs.items():
            for method, r in pair.items():
                if "smoke" in run:
                    continue
                assert r["source"] == ("reconstructed" if step == 0 and
                                       run.startswith(("hjepa-screen-", "hjepa-rapid-", "hjepa-e003-"))
                                       else "weights")
                ref = pairs[run, 0][method]
                for m in METRICS[-3:]:
                    assert abs(float(r["delta_" + m]) - (float(r[m]) - float(ref[m]))) < 1e-12
        refs = [p for (run, step), p in pairs.items() if not step and p["flatten"]["arm"] == "learned"]
        summarize("matched initializations", refs)
        for method in ("flatten", "time_mean"):
            print(method, "trained better than initialization",
                  sum(float(p[method]["delta_mean_mse"]) < 0 for p in eligible))
    if path.name == "exports.tsv":
        assert len(pairs) == 51 and len(eligible) == 33


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.tsv")
