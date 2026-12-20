"""Check the standalone runs and audit them against archived E001 and E003 data."""

import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval.artifacts import _append_result
from index.E004.audit import STEPS, audit, validation_windows
from physics_hjepa.hjepa import HierarchicalJEPA
from physics_hjepa.run import show_plan
from physics_hjepa.run_config import RunConfig, load_run
from physics_hjepa.trace import save_report


INDEX = Path(__file__).resolve().parents[1] / "index"
RUNS = INDEX.parent / "configs/e004_e005"


def records(path):
    with path.open() as stream:
        yield from csv.DictReader(stream, delimiter="\t")


class StandaloneRunTests(unittest.TestCase):
    def test_e004_e005_file_alone_builds_the_model(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "renamed.yaml"
        shutil.copyfile(RUNS / "5-11-6-seed1.yaml", path)
        with patch("physics_jepa.utils.hydra.compose", side_effect=AssertionError):
            spec = load_run(path)
            cfg = spec.trainer_config(folder, "test")
            model = HierarchicalJEPA(cfg)
        self.assertIs(cfg.model, spec.model)
        self.assertIs(cfg.train, spec.train)
        self.assertEqual([level.context for level in model.levels], [11, 6])
        self.assertEqual([level.context_projection.in_channels for level in model.levels], [88, 48])
        with self.assertRaisesRegex(ValueError, "frozen"):
            spec.model.levels[0].context = 3
        with self.assertRaisesRegex(ValueError, "same seed and experiment"):
            show_plan([path, RUNS / "5-11-6-seed1.yaml"])

    def test_e004_e005_all_files_keep_the_comparison_paired(self):
        paths = sorted(RUNS.glob("*.yaml"))
        self.assertEqual(len(paths), 8)
        reference = load_run(paths[1])
        for path in paths:
            with self.subTest(file=path):
                spec = load_run(path)
                self.assertEqual(spec.dataset, reference.dataset)
                self.assertEqual(spec.train.model_dump(exclude={"seed"}), reference.train.model_dump(exclude={"seed"}))
                self.assertEqual(spec.model.model_dump(exclude={"levels"}), reference.model.model_dump(exclude={"levels"}))
                for i, level in enumerate(spec.model.levels):
                    self.assertEqual(level.model_dump(exclude={"context"}),
                                     reference.model.levels[i].model_dump(exclude={"context"}))

    def test_e004_e005_invalid_inputs_fail_at_parse_time(self):
        path = RUNS / "5-11-6-seed1.yaml"
        valid = load_run(path)
        for section, change in (
            ((), {"defaults": ["another_experiment"]}),
            ((), {"experiment": "${model.name}"}),
            ((), {"run_id": "override"}),
            (("dataset",), {"num_frames": 15}),
            (("train",), {"seed": "1"}),
            (("train",), {"num_workers": 0}),
            (("model",), {"levels": []}),
            (("model", "levels", 0), {"contex": 11}),
            (("model", "levels", 0), {"context": 16}),
            (("model", "levels", 1), {"encoder": "frame_cnn"}),
            (("model", "levels", 1), {"window": True}),
        ):
            with self.subTest(section=section, change=change):
                data = valid.model_dump(mode="json")
                target = data
                for key in section:
                    target = target[key]
                target.update(change)
                with self.assertRaises(ValueError):
                    RunConfig.model_validate(data)

        source = path.read_text()
        for invalid, message in ((source.replace("  seed: 1\n", ""), "train.seed"),
                                 (source + "\nexperiment: other\n", "duplicate key")):
            with patch.object(Path, "read_text", return_value=invalid), self.assertRaisesRegex(ValueError, message):
                load_run(path)


class PairedAuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.ids, self.labels, _ = validation_windows()

    def example(self, name, *, collapsed=False, wrong_ids=False, wrong_order=False, baseline=False):
        folder = self.root / name
        probes = folder / "probes" / name
        probes.mkdir(parents=True)
        cfg = dict(experiment=name, train=dict(seed=1), model=dict(levels=[{}]), run_id=name)
        save_report(folder / "launch.json", dict(config=cfg, git_commit="test", job="123"))
        _append_result(folder / "results.tsv", dict(run_id=name, seed=1, steps=2188,
                                                    status="collapsed" if collapsed else "completed"))
        trace = INDEX / "E003/LQpiOzIC/workers4/updates.jsonl"
        if wrong_order:
            with trace.open() as source, (folder / "updates.jsonl").open("w") as stream:
                for row in map(json.loads, source):
                    row["windows"].reverse()
                    print(json.dumps(row), file=stream)
        else:
            (folder / "updates.jsonl").symlink_to(trace)

        # Reuse one archived readout with twice the initial RMS spread.
        first = next(records(INDEX / "E004/e001_pca.tsv"))
        row = next(r for r in records(INDEX / "E001/collapse.tsv") if r["run_id"] == first["run_id"])
        stats = {k: float(v) for k, v in row.items() if k != "run_id"}
        scores = np.array([[r["pc1"], r["pc2"], r["pc3"]] for r in records(INDEX / "E004/e001_scores.tsv")
                           if r["run_id"] == first["run_id"]], dtype=float)
        with (probes / "evaluations.jsonl").open("w") as stream:
            for step in STEPS:
                scale = 2 if step == 0 else (0 if collapsed else 1)
                level = dict(stats, rms_std=stats["rms_std"] * scale, zero_spread=int(not scale))
                event = {f"collapse/level_1_{key}": value for key, value in level.items()}
                event["train/step"] = step
                if baseline and step in (0, 2188):
                    event.update({"untrained/linear_mse": .4, "untrained/linear_mse_alpha": .3,
                                  "untrained/linear_mse_zeta": .5, "untrained/knn_mse": 1.,
                                  "untrained/knn_mse_alpha": .9, "untrained/knn_mse_zeta": 1.1})
                if step == 2188:
                    event.update({"val/linear_mse": 0.6, "val/linear_mse_alpha": 0.4, "val/linear_mse_zeta": 0.8,
                                  "val/knn_mse": 1.2, "val/knn_mse_alpha": 1., "val/knn_mse_zeta": 1.4,
                                  "selection/eligible": not collapsed})
                print(json.dumps(event), file=stream)
                ids = self.ids[::-1] if wrong_ids and step == 547 else self.ids
                np.savez(probes / f"collapse_{step}.npz", ids_val=ids, y_val=self.labels,
                         **{"train/step": step, "level_1/scores": scale * scores})
        return folder

    def test_projection_fractions_retention_and_collapsed_attempt(self):
        rows = audit([self.example("control"), self.example("trial", collapsed=True)])
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["experiment"], "control")
        expected = next(records(INDEX / "E004/e001_pca.tsv"))
        for metric, column in (("relative_spread", "relative_spread_pct"),
                               ("projected_fraction", "projected_pct"),
                               ("within_projected_fraction", "within_trajectory_pct_of_projected")):
            self.assertAlmostEqual(rows[4][metric] * 100, float(expected[column]))
        self.assertEqual(rows[4]["retention"], 0.5)
        self.assertAlmostEqual(rows[4]["mean_mse"], 0.9)
        self.assertIsNone(rows[3]["mean_mse"])
        self.assertTrue(rows[-1]["collapsed"])
        self.assertEqual(rows[-1]["retention"], 0)
        self.assertIsNone(rows[-1]["projected_fraction"])
        self.assertIsNone(rows[-1]["within_projected_fraction"])
        self.assertEqual(rows[-1]["linear_mse"], 0.6)

    def test_unpaired_windows_are_rejected(self):
        control = self.example("control")
        with self.assertRaisesRegex(ValueError, "validation IDs"):
            audit([control, self.example("permuted", wrong_ids=True)])
        with self.assertRaisesRegex(ValueError, "window order"):
            audit([control, self.example("reshuffled", wrong_order=True)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            audit([control, control])

    def test_initial_scores_are_separate_from_final_selection(self):
        rows = audit([self.example("control", baseline=True)])
        self.assertAlmostEqual(rows[0]["mean_mse"], .7)
        self.assertIsNone(rows[1]["mean_mse"])
        self.assertAlmostEqual(rows[-1]["mean_mse"], .9)
