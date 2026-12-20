"""Exercise the Burst launchers without submitting jobs or starting training."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval.harness import EvaluationSchedule, _append_result
from physics_hjepa.run import main as run_file
from physics_hjepa.run_config import load_run
from physics_jepa.utils.hydra import compose


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "scripts/active_matter/run_hjepa.sh"
BATCH = "scripts/active_matter/hjepa_e001.slurm"
E003 = "scripts/active_matter/run_hjepa_e003.sh"
E003_BATCH = "scripts/active_matter/hjepa_e003.slurm"
PAIRED = "scripts/active_matter/run_hjepa_e004_e005.sh"
PAIRED_BATCH = "scripts/active_matter/hjepa_e004_e005.slurm"
E010 = "scripts/active_matter/run_hjepa_e010.sh"
E010_BATCH = "scripts/active_matter/hjepa_e010.slurm"


class BurstLauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for directory in ("configs", "scripts"):
            (self.root / directory).symlink_to(ROOT / directory)
        binaries = self.root / ".venv/bin"
        binaries.mkdir(parents=True)
        # Print the actual sbatch and trainer arguments. macOS lacks Linux flock.
        for name in ("sbatch", "python"):
            (binaries / name).symlink_to("/bin/echo")
        # Dispatch "git rev-parse HEAD" and "git status" without a checkout.
        (binaries / "git").symlink_to("/usr/bin/env")
        (binaries / "rev-parse").symlink_to("/bin/echo")
        (binaries / "status").symlink_to("/usr/bin/true")
        if not shutil.which("flock"):
            (binaries / "flock").symlink_to("/usr/bin/true")
        for split in ("train", "valid", "test"):
            folder = self.root / "active_matter/data" / split
            folder.mkdir(parents=True)
            (folder / "sample.h5").touch()
        self.env = dict(PATH=f"{binaries}:{os.environ['PATH']}", USER="tester",
                        SLURM_SUBMIT_DIR=str(self.root), SLURM_JOB_ID="101",
                        HJEPA_SCRATCH=str(self.root), THE_WELL_DATA_DIR=str(self.root))

    def launch(self, *args, script=LAUNCHER, success=True, **env):
        proc = subprocess.run(["bash", script, *args], cwd=self.root, env=self.env | env,
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode == 0, success, proc.stderr or proc.stdout)
        return proc.stdout if success else proc.stderr

    def test_array_budgets_and_coverage(self):
        rapid = self.launch("--test-only", "rapid").split()
        self.assertLess(rapid.index("eval.environment"), rapid.index(BATCH))
        self.assertIn("--test-only", rapid)
        self.assertIn("--time=75", rapid)
        self.assertIn("--array=0,1,2,3", rapid)
        self.assertEqual(len(rapid[rapid.index(BATCH) + 2:]), 4)
        standard = self.launch("--submit", "standard", "--all").split()
        self.assertLess(standard.index("eval.environment"), standard.index(BATCH))
        self.assertIn("--time=480", standard)
        self.assertIn("--array=0,1,2,3,4,5,6,7,8,9", standard)
        self.assertIn("--output=/scratch/%u/slurm-%x-%A_%a.out", standard)
        self.assertCountEqual(standard[standard.index(BATCH) + 2:],
                              [path.stem for path in (ROOT / "configs/e001/standard").glob("*.yaml")])
        smoke = self.launch("--test-only", "smoke")
        self.assertIn("eval.environment", self.launch("--submit", "smoke"))
        self.assertIn("hjepa_smoke.slurm", smoke)
        self.assertNotIn("--array", smoke)

    def test_e001_standard_worker_and_legacy_batch_path(self):
        label = "l1-w2s2c11_l2-w1s2c6"
        for mode, script in (("standard", BATCH), ("screen", "scripts/active_matter/hjepa_screen.slurm")):
            with self.subTest(mode=mode):
                log = self.launch(mode, label, script=script, SLURM_ARRAY_JOB_ID="100", SLURM_ARRAY_TASK_ID="0")
                self.assertIn(f"configs/e001/standard/{label}.yaml ", log)
                self.assertIn(f"+run_id=hjepa-{mode}-{label}-100", log)
                self.assertNotIn("screen=", log)

    def test_smoke_worker_uses_the_complete_one_epoch_file(self):
        label = "l1-w2s2c11_l2-w1s2c6"
        job = self.root / "jepacollapse/smoke/101"
        out = job / label
        probes = out / "probes/one"
        probes.mkdir(parents=True)
        # The fake trainer only echoes its command. Supply initial and trained diagnostics.
        for path in (out / "model.pt", job / "results.tsv", probes / "embeddings.npz",
                     probes / "collapse_0.npz", probes / "collapse_1.npz"):
            path.symlink_to(ROOT / "configs/hjepa_smoke.yaml")
        log = self.launch(script="scripts/active_matter/hjepa_smoke.slurm")
        self.assertIn("configs/hjepa_smoke.yaml ", log)
        self.assertNotIn("train.", log)
        self.assertNotIn("dataset.", log)
        cfg = compose(str(ROOT / "configs/hjepa_smoke.yaml"))
        self.assertEqual(cfg.experiment, label)
        self.assertEqual((cfg.train.num_epochs, cfg.train.warmup_epochs, cfg.dataset.offset), (1, 0, 32))
        self.assertFalse(cfg.train.wandb)
        self.assertIsNone(cfg.embeddings_bucket)

    def test_out_of_order_tasks_and_sparse_resume(self):
        labels = ["l1-w2s2c3", "l1-w2s2c11", "l1-w2s2c3_l2-w1s2c6"]
        for index in (2, 0, 1):
            log = self.launch("rapid", *labels, script=BATCH, SLURM_ARRAY_JOB_ID="100",
                              SLURM_ARRAY_TASK_ID=str(index), SLURM_JOB_ID=str(110 + index))
            self.assertEqual(log.count("Starting "), 1)
            self.assertIn(f"configs/e001/rapid/{labels[index]}.yaml ", log)
            self.assertNotIn("screen=", log)
            self.assertIn(f"+run_id=hjepa-rapid-{labels[index]}-100", log)
        job = self.root / "jepacollapse/rapid/100"
        self.assertEqual((job / "experiments.txt").read_text().splitlines(), labels)
        for label, status in zip(labels, ("completed", "failed", "collapsed"), strict=True):
            _append_result(job / "results.tsv", {"run_id": f"hjepa-rapid-{label}-100", "status": status})
        retry = ("rapid", "--resume", "100")
        self.assertIn("--array=1", self.launch("--submit", *retry).split())
        log = self.launch(*retry, script=BATCH, SLURM_ARRAY_JOB_ID="200", SLURM_ARRAY_TASK_ID="1")
        self.assertIn(f"out_path={job / labels[1]}", log)
        self.assertIn(f"+run_id=hjepa-rapid-{labels[1]}-100", log)
        self.assertIn("+train.restart_every=50", log)
        _append_result(job / "results.tsv", {"run_id": f"hjepa-rapid-{labels[1]}-100", "status": "completed"})
        self.assertIn("All experiments finished", self.launch("--submit", *retry))
        self.assertIn("Skipping finished", self.launch(*retry, script=BATCH, SLURM_ARRAY_TASK_ID="1"))

    def test_invalid_plans_fail_before_training(self):
        self.launch("--submit", "screen", "unknown", success=False)
        self.launch("--submit", "rapid", "l1-w2s2c3", "l1-w2s2c3", success=False)
        self.launch("screen", "l1-w2s2c3", "l1-w2s2c11", script=BATCH, success=False)
        self.launch("screen", "l1-w2s2c3", script=BATCH, SLURM_ARRAY_TASK_ID="1", success=False)

    def paired_checkout(self, study="e004_e005"):
        # Run the real preflight with private config copies. Keep git and sbatch on the test PATH.
        folder = self.root / "submission"
        runs = folder / "configs" / study
        shutil.copytree(ROOT / "configs" / study, runs)
        (folder / ".venv").symlink_to(ROOT / ".venv")
        return runs

    def preflight(self, *args, script=PAIRED, status=0, **env):
        settings = self.env | dict(PYTHONPATH=str(ROOT), HF_TOKEN="test", HF_BUCKET="tests/offline",
                                   WANDB_API_KEY="test") | env
        self.assertEqual(shutil.which("sbatch", path=settings["PATH"]), str(self.root / ".venv/bin/sbatch"))
        proc = subprocess.run(["bash", str(ROOT / script), *args], cwd=self.root / "submission",
                              env=settings, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, status, proc.stderr or proc.stdout)
        return proc

    def test_e010_independent_array_and_level_probe_schedule(self):
        runs = self.paired_checkout("e010")
        contexts = [(3,), (3, 3), (3, 6), (11,), (11, 3), (11, 6)]
        plan = self.preflight("--plan", script=E010).stdout.splitlines()[1:]
        self.assertEqual(len(plan), 18)
        for task, row in enumerate(plan):
            self.assertTrue(row.startswith(f"configs/e010/{task}-"))
            self.assertEqual(row.split("\t")[-3:], ["probes", "547", "True"])
        indices = ",".join(map(str, range(18)))
        submission = self.preflight("--test-only", script=E010, SBATCH_DEPENDENCY="afterok:123").stdout
        self.assertIn(f"--array={indices} {E010_BATCH} HEAD", submission)
        self.assertNotIn("--dependency", submission)
        self.assertIn("--array=17,1", self.preflight("--submit", "17", "1", script=E010).stdout)
        self.assertEqual(len(list(runs.glob("*.yaml"))), 18)
        for task in range(18):
            with self.subTest(task=task):
                file, = runs.glob(f"{task}-*.yaml")
                cfg = load_run(file)
                self.assertEqual(cfg.experiment_ids, ("E010",))
                self.assertEqual(cfg.train.seed, 3 + task // 6)
                self.assertEqual(tuple(level.context for level in cfg.model.levels), contexts[task % 6])
                reference, = (ROOT / "configs/e004_e005").glob(f"{task % 6}-*.yaml")
                control = load_run(reference)
                self.assertEqual((cfg.experiment, cfg.dataset, cfg.model),
                                 (control.experiment, control.dataset, control.model))
                self.assertEqual(cfg.train, control.train.model_copy(update={
                    "seed": cfg.train.seed, "probe_all_levels": True, "probe_every": 547, "collapse_every": "probes",
                }))
                schedule = EvaluationSchedule(cfg.train.probe_every, cfg.train.collapse_every)
                passes = [s for s in range(2189) if (event := schedule.at_step(s, 2188))
                          and event.probes and event.diagnostics]
                self.assertEqual(passes, [0, 547, 1094, 1641, 2188])
                log = self.launch("HEAD", script=E010_BATCH, SLURM_ARRAY_JOB_ID="42", SLURM_ARRAY_TASK_ID=str(task))
                self.assertIn(f"physics_hjepa.run configs/e010/{file.name} "
                              f"--root {self.root}/jepacollapse/E010/42 --group hjepa-e010-42", log)
        self.launch("--submit", "18", script=E010, success=False)

    def test_e011_submits_independent_tasks_and_preserves_sparse_indices(self):
        self.paired_checkout("e011")
        launcher = "scripts/active_matter/run_hjepa_e011.sh"
        batch = "scripts/active_matter/hjepa_e011.slurm"
        submission = self.preflight("--test-only", script=launcher, SBATCH_DEPENDENCY="afterok:123").stdout
        self.assertIn(f"--array={','.join(map(str, range(18)))} {batch} HEAD", submission)
        self.assertNotIn("--dependency", submission)
        self.assertIn("--array=17,2", self.preflight("--submit", "17", "2", script=launcher).stdout)
        log = self.launch("HEAD", script=batch, SLURM_ARRAY_JOB_ID="42", SLURM_ARRAY_TASK_ID="17")
        self.assertIn("physics_hjepa.run configs/e011/17-regularization-seed8.yaml "
                      f"--root {self.root}/jepacollapse/E011/42 --group hjepa-e011-42", log)

    def test_e004_e005_submission_and_sparse_retry(self):
        runs = self.paired_checkout()
        plan = self.preflight("--plan").stdout
        self.assertEqual([row.split("\t")[0] for row in plan.splitlines()[1:]],
                         [f"configs/e004_e005/{p.name}" for p in sorted(runs.glob("*.yaml"))])
        dry_run = self.preflight("--test-only").stdout
        self.assertEqual(dry_run.count("Ready task"), 8)
        self.assertIn("--test-only", dry_run)
        self.assertIn(f"--array=0,1,2,3,4,5,6,7 {PAIRED_BATCH} HEAD", dry_run)
        self.assertNotIn("--dependency", dry_run)
        retry = self.preflight("--submit", "1", "7").stdout
        self.assertIn("--array=1,7", retry)
        self.assertNotIn("--test-only", retry)
        self.assertFalse((self.root / "jepacollapse").exists())
        for tasks in (["1", "1"], ["8"], ["-1"], ["x"]):
            self.launch("--submit", *tasks, script=PAIRED, success=False)
        changed = self.launch("old-sha", script=PAIRED_BATCH, SLURM_ARRAY_JOB_ID="100",
                              SLURM_ARRAY_TASK_ID="0", success=False)
        self.assertIn("checkout changed", changed)

    def test_e004_e005_each_task_can_launch_alone(self):
        runs = self.paired_checkout()
        catalog = runs.rename(runs.parent / "catalog")
        runs.mkdir()
        for index, path in enumerate(sorted(catalog.glob("*.yaml"))):
            with self.subTest(task=index):
                local = path.rename(runs / path.name)
                output = self.preflight("--test-only", str(index), SBATCH_DEPENDENCY="afterok:123",
                                        SBATCH_WAIT="1").stdout
                self.assertEqual(output.count("Ready task"), 1)
                self.assertIn(f"Ready task {index}: configs/e004_e005/{path.name}", output)
                self.assertIn(f"--array={index} {PAIRED_BATCH} HEAD", output)
                local.rename(path)

    def test_e004_e005_composed_preset_and_overrides_never_reach_training(self):
        runs = self.paired_checkout()
        (runs / "0-single-3-seed1.yaml").rename(runs / "unused")
        (runs / "0-composed.yaml").symlink_to(ROOT / "configs/train_activematter_small.yaml")
        result = self.preflight("--test-only", "0", status=1)
        self.assertIn("0-composed.yaml", result.stderr)
        self.assertIn("defaults", result.stderr)
        self.assertNotIn(PAIRED_BATCH, result.stdout)
        path = ROOT / "configs/e004_e005/0-single-3-seed1.yaml"
        result = subprocess.run([sys.executable, "-m", "physics_hjepa.run", str(path), "train.seed=3"],
                                cwd=ROOT, env=self.env, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly one run file", result.stderr)

    def test_e004_e005_one_bad_task_does_not_block_the_others(self):
        runs = self.paired_checkout()
        broken = runs / "3-single-11-seed1.yaml"
        broken.rename(runs / "unused")
        (runs / "3-invalid.yaml").symlink_to(ROOT / "configs/train_activematter_small.yaml")
        result = self.preflight("--submit", status=3)
        self.assertIn(f"--array=0,1,2,4,5,6,7 {PAIRED_BATCH} HEAD", result.stdout)
        self.assertIn("Skipped tasks: 3", result.stderr)
        self.assertIn("3-invalid.yaml", result.stderr)
        self.assertIn("--array=7", self.preflight("--test-only", "7").stdout)

    def test_e004_e005_missing_ambiguous_and_colliding_tasks_are_isolated(self):
        runs = self.paired_checkout()
        (runs / "0-single-3-seed1.yaml").rename(runs / "unused")
        shutil.copyfile(runs / "1-3-3-seed1.yaml", runs / "1-duplicate.yaml")
        shutil.copyfile(runs / "2-3-6-seed1.yaml", runs / "4-11-3-seed1.yaml")
        result = self.preflight("--test-only", status=3)
        self.assertIn(f"--array=3,5,6,7 {PAIRED_BATCH} HEAD", result.stdout)
        self.assertIn("same seed and experiment", result.stderr)
        self.assertIn("Skipped tasks: 0 1 2 4", result.stderr)
        blocked = self.preflight("--submit", "0", "1", status=1)
        self.assertNotIn(PAIRED_BATCH, blocked.stdout)

    def test_e004_e005_lock_only_blocks_the_same_task(self):
        output = self.root / "jepacollapse/E004-E005/100/seed1/l1-w2s2c3"
        output.mkdir(parents=True)
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(self.paired_worker(6).train.seed, 2)
            self.assertEqual(self.paired_worker(1).train.seed, 1)
            with self.assertRaisesRegex(RuntimeError, "Another attempt"):
                self.paired_worker(0)

    def paired_worker(self, index, array="100"):
        log = self.launch("HEAD", script=PAIRED_BATCH, SLURM_ARRAY_JOB_ID=array,
                          SLURM_ARRAY_TASK_ID=str(index), SLURM_JOB_ID=str(110 + index))
        command = log.splitlines()[-1].split()
        self.assertEqual(command[:3], ["-u", "-m", "physics_hjepa.run"])
        self.assertTrue(command[3].startswith(f"configs/e004_e005/{index}-"))
        self.assertEqual(command[4:], ["--root", str(self.root / "jepacollapse/E004-E005" / array),
                                      "--group", f"hjepa-e004-e005-{array}"])
        with patch.dict(os.environ), patch.object(sys, "argv", command[2:]), \
                patch("physics_hjepa.train_hjepa.train") as trainer:
            run_file()
            if trainer.called:
                trainer.assert_called_once()
                cfg = trainer.call_args.args[0]
                self.assertEqual(os.environ["WANDB_RUN_ID"], cfg.run_id)
                return cfg

    def test_e004_e005_array_uses_the_registered_pairs_and_budget(self):
        short = "l1-w2s2c3"
        long = "l1-w2s2c11"
        pair = [short, short + "_l2-w1s2c3"]
        seed_one = [*pair, short + "_l2-w1s2c6", long, long + "_l2-w1s2c3", long + "_l2-w1s2c6"]
        contexts = [(3,), (3, 3), (3, 6), (11,), (11, 3), (11, 6), (3,), (3, 3)]
        for index, experiment in enumerate(seed_one + pair):
            seed = 1 if index < 6 else 2
            output = self.root / "jepacollapse/E004-E005/100" / f"seed{seed}" / experiment
            with self.subTest(index=index, experiment=experiment):
                cfg = self.paired_worker(index)
                self.assertEqual((cfg.experiment, cfg.train.seed), (experiment, seed))
                self.assertEqual(cfg.experiment_ids, (("E004",) if seed == 1 else ())
                                 + (("E005",) if experiment in pair else ()))
                self.assertEqual(cfg.run_id, f"hjepa-e004-e005-100-seed{seed}-{experiment}")
                self.assertEqual(Path(cfg.out_path), output)
                self.assertEqual(Path(cfg.results_path), output / "results.tsv")
                self.assertEqual(tuple(level.context for level in cfg.model.levels), contexts[index])
                self.assertEqual((cfg.dataset.num_frames, cfg.dataset.resolution), (16, 224))
                self.assertEqual((cfg.train.num_workers, cfg.train.prefetch_factor), (4, 2))
                self.assertFalse(cfg.model.checkpoint_encoder)
                self.assertEqual((cfg.train.batch_size, cfg.train.accumulation), (2, 4))
                self.assertEqual((cfg.train.num_epochs, cfg.train.expected_windows), (2, 8750))
                self.assertIsNone(cfg.train.probe_every)
                self.assertTrue(cfg.train.trace)
                self.assertEqual((cfg.train.required_gpu, cfg.train.restart_every), ("A100", 50))
                schedule = EvaluationSchedule(cfg.train.probe_every, cfg.train.collapse_every)
                passes = [(s, event.probes) for s in range(2189)
                          if (event := schedule.at_step(s, 2188)) and event.diagnostics]
                self.assertEqual(passes, [(0, True), (547, False), (1094, False),
                                          (1641, False), (2188, True)])

    def test_e004_e005_requeue_preserves_run_identity(self):
        output = self.root / "jepacollapse/E004-E005/100/seed2/l1-w2s2c3"
        run_id = "hjepa-e004-e005-100-seed2-l1-w2s2c3"
        _append_result(output / "results.tsv", {"run_id": run_id, "status": "failed"})
        self.assertEqual(self.paired_worker(6).run_id, run_id)
        _append_result(output / "results.tsv", {"run_id": run_id, "status": "collapsed"})
        self.assertIsNone(self.paired_worker(6))
        self.assertEqual(self.paired_worker(6, "200").run_id, "hjepa-e004-e005-200-seed2-l1-w2s2c3")

    def test_e003_independent_submissions_and_retry(self):
        out = self.root / "batch42"
        labels = ["baseline", "workers4", "workers4-chunk32", "workers4-no-checkpoint", "restart"]
        plan = self.launch("--test-only", str(out), script=E003)
        self.assertEqual(plan.count("--test-only"), 5)
        self.assertEqual(plan.count("--time=08:00:00"), 4)
        self.assertEqual(plan.count("--time=00:15:00"), 1)
        for label in labels:
            self.assertIn(f"{E003_BATCH} {out} {label} HEAD", plan)
        for option in ("--wrap", "--dependency", "--array", "perf.py"):
            self.assertNotIn(option, plan)
        self.assertFalse(out.exists())
        for invalid in (["workers4", "unknown"], ["restart", "restart"]):
            self.launch("--submit", str(out), *invalid, script=E003, success=False)
        self.assertFalse(out.exists())

        failing = self.root / "failing"
        failing.mkdir()
        (failing / "sbatch").symlink_to("/usr/bin/false")
        errors = self.launch("--submit", str(out), script=E003, success=False,
                             PATH=f"{failing}:{self.env['PATH']}")
        self.assertEqual(errors.count("Submission failed"), 5)
        jobs = out / "jobs.tsv"
        self.assertEqual(jobs.read_text().splitlines()[1:], [f"{label}\tFAILED\tHEAD" for label in labels])
        _append_result(out / "baseline/results.tsv", {"run_id": "hjepa-e003-batch42-baseline",
                                                      "status": "completed"})
        retry = self.launch("--submit", str(out), "baseline", "workers4", script=E003)
        self.assertIn("Skipping finished E003 job baseline", retry)
        self.assertEqual(retry.count(E003_BATCH), 1)
        self.assertIn("--job-name=e003-workers4", retry)
        self.assertEqual(len(jobs.read_text().splitlines()), 7)

    def test_e003_workers_run_the_production_entry_points(self):
        out = self.root / "batch42"
        out.mkdir()
        for label in ("baseline", "workers4", "workers4-chunk32", "workers4-no-checkpoint"):
            config = f"configs/e003/{label}.yaml"
            command = self.launch(str(out), label, "HEAD", script=E003_BATCH)
            self.assertEqual(command.split(), [
                "-u", "-m", "physics_hjepa.train_hjepa", config, f"out_path={out / label}",
                f"results_path={out / label}/results.tsv", f"+run_id=hjepa-e003-batch42-{label}",
            ])
            cfg = compose(str(ROOT / config), command.split()[4:])
            self.assertEqual(cfg.experiment, "l1-w2s2c11_l2-w1s2c6")
            self.assertEqual((cfg.train.seed, cfg.train.num_epochs, cfg.train.restart_every), (0, 2, 50))
            self.assertEqual((cfg.train.batch_size, cfg.train.accumulation), (2, 4))
            self.assertTrue(cfg.train.trace)
            self.assertEqual(cfg.train.required_gpu, "A100")
            self.assertEqual(cfg.train.num_workers, 0 if label == "baseline" else 4)
            self.assertEqual(cfg.train.prefetch_factor, None if label == "baseline" else 2)
            self.assertEqual(cfg.model.checkpoint_encoder, label != "workers4-no-checkpoint")
            self.assertEqual(cfg.model.levels[0].encoder_batch_size, 32 if label == "workers4-chunk32" else 8)
        restart = self.launch(str(out), "restart", "HEAD", script=E003_BATCH)
        self.assertEqual(restart.split(), ["-u", "-m", "index.E003.check_restart",
                                           "configs/e003/workers4.yaml", str(out)])
        changed = self.launch(str(out), "restart", "old-sha", script=E003_BATCH, success=False)
        self.assertIn("checkout changed", changed)
        _append_result(out / "workers4/results.tsv", {"run_id": "hjepa-e003-batch42-workers4",
                                                      "status": "collapsed"})
        self.assertIn("Skipping finished", self.launch(str(out), "workers4", "HEAD", script=E003_BATCH))

    def test_serial_resume_budgets_only_unfinished_runs(self):
        labels = ("l1-w2s2c3", "l1-w2s2c11")
        first = self.launch("screen", *labels, script=BATCH,
                            SLURM_JOB_START_TIME="1000", SLURM_JOB_END_TIME="58600")
        self.assertEqual(first.count("Starting "), 2)
        results = self.root / "results.tsv"
        self.assertIn(f"results_path={results}", first)
        _append_result(results, {"run_id": f"hjepa-screen-{labels[0]}-101", "status": "completed"})
        retry = self.launch("screen", "--resume", "101", script=BATCH, SLURM_JOB_ID="102")
        self.assertEqual(retry, self.launch("standard", "--resume", "101", script=BATCH, SLURM_JOB_ID="102"))
        self.assertIn(f"Skipping finished experiment {labels[0]}", retry)
        self.assertIn(f"+run_id=hjepa-screen-{labels[1]}-101", retry)

    @unittest.skipUnless(shutil.which("flock"), "Requires the Linux flock utility on Burst")
    def test_lock_blocks_only_a_duplicate_attempt(self):
        labels = ("l1-w2s2c3", "l1-w2s2c11")
        first = self.root / "jepacollapse/screen/100" / labels[0]
        first.mkdir(parents=True)
        with (first / ".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.launch("screen", *labels, script=BATCH, SLURM_ARRAY_JOB_ID="100",
                        SLURM_ARRAY_TASK_ID="1")
            error = self.launch("screen", *labels, script=BATCH, SLURM_ARRAY_JOB_ID="100",
                                SLURM_ARRAY_TASK_ID="0", success=False)
            self.assertIn("Another attempt is running", error)
