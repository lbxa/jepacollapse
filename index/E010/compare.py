"""Pair E010 validation errors by seed. Rebuild contrasts.tsv from diagnostics.tsv."""

import csv
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
SEEDS = (3, 4, 5)
STEPS = (0, 547, 1094, 1641, 2188)
MODELS = ("3", "3/3", "3/6", "11", "11/3", "11/6")
PRIMARY = (("3", 1), ("3/3", 1), ("3/3", 2))
METRICS = ("mean_mse",) + tuple(
    name + suffix
    for name in ("linear_mse", "knn_mse", "knn_mse_k5", "knn_mse_k10", "knn_mse_k20", "knn_mse_k50")
    for suffix in ("", "_alpha", "_zeta")
)


def load():
    with (HERE / "diagnostics.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    scores = {
        (int(row["seed"]), row["contexts"], int(row["level"]), int(row["step"])):
            {k: float(row[k]) for k in (*METRICS, "constant_mse")}
        for row in rows
    }
    expected = {(s, m, level, t) for s in SEEDS for m in MODELS
                for level in range(1, len(m.split("/")) + 1) for t in STEPS}
    if len(rows) != len(scores) or scores.keys() != expected:
        raise ValueError("Expected each of the 150 E010 level evaluations exactly once")
    if len({row["constant_mse"] for row in scores.values()}) != 1:
        raise ValueError("The training mean predictor differs across evaluations")
    for seed in SEEDS:
        if any(scores[seed, m, 1, 0] != scores[seed, "3", 1, 0] for m in MODELS):
            raise ValueError(f"Seed {seed} has different L1 baselines")
    return scores


def contrasts(model, level):
    """Each list of terms is summed within a seed, before any averaging."""
    control = model.split("/")[0]
    if level == 1:
        yield "B-A", [(model, 1, 1), (control, 1, -1)]
    else:
        yield "C-B", [(model, 2, 1), (model, 1, -1)]
        yield "C-A", [(model, 2, 1), (control, 1, -1)]
    if model != "3/3":
        yield "vs 3/3", [(model, level, 1), ("3/3", level, -1)]
    if model == "11/6":
        yield "vs 11/3", [(model, level, 1), ("11/3", level, -1)]
        yield "interaction", [("11/6", level, 1), ("11/3", level, -1),
                              ("3/6", level, -1), ("3/3", level, 1)]


def paired(scores, terms, metric, step):
    return tuple(sum(sign * scores[seed, model, level, step][metric]
                     for model, level, sign in terms) for seed in SEEDS)


def summary(values):
    return dict(zip(("seed3", "seed4", "seed5"), values, strict=True),
                mean=fmean(values), minimum=min(values), maximum=max(values),
                lower=sum(v < 0 for v in values), higher=sum(v > 0 for v in values))


def comparisons(scores):
    for model in ("3/3", "3/6", "11/3", "11/6"):
        for level in (1, 2):
            for comparison, terms in contrasts(model, level):
                for metric in METRICS:
                    baseline = paired(scores, terms, metric, 0)
                    steps = STEPS if model == "3/3" else (0, STEPS[-1])
                    for step in steps:
                        values = paired(scores, terms, metric, step)
                        row = dict(contexts=model, level=level, comparison=comparison, metric=metric, step=step)
                        yield dict(**row, estimate="raw", **summary(values))
                        if step:
                            change = [v - b for v, b in zip(values, baseline, strict=True)]
                            yield dict(**row, estimate="minus_step_0", **summary(change))


if __name__ == "__main__":
    rows = list(comparisons(load()))
    with (HERE / "contrasts.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
