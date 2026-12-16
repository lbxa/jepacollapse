"""Exercise the Burst launchers without submitting jobs or starting training."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from eval.harness import _append_result
from physics_jepa.utils.hydra import compose


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "scripts/active_matter/run_hjepa.sh"
BATCH = "scripts/active_matter/hjepa_screen.slurm"
E003 = "scripts/active_matter/run_hjepa_e003.sh"
E003_BATCH = "scripts/active_matter/hjepa_e003.slurm"


class BurstScreenTests(unittest.TestCase):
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
        screen = self.launch("--submit", "screen", "--all").split()
        self.assertLess(screen.index("eval.environment"), screen.index(BATCH))
        self.assertIn("--time=480", screen)
        self.assertIn("--array=0,1,2,3,4,5,6,7,8,9", screen)
        self.assertIn("--output=/scratch/%u/slurm-%x-%A_%a.out", screen)
        self.assertCountEqual(screen[screen.index(BATCH) + 2:],
                              [path.stem for path in (ROOT / "configs/screen").glob("*.yaml")])
        smoke = self.launch("--test-only", "smoke")
        self.assertIn("eval.environment", self.launch("--submit", "smoke"))
        self.assertIn("hjepa_smoke.slurm", smoke)
        self.assertNotIn("--array", smoke)

    def test_out_of_order_tasks_and_sparse_resume(self):
        labels = ["l1-w2s2c3", "l1-w2s2c11", "l1-w2s2c3_l2-w1s2c6"]
        for index in (2, 0, 1):
            log = self.launch("rapid", *labels, script=BATCH, SLURM_ARRAY_JOB_ID="100",
                              SLURM_ARRAY_TASK_ID=str(index), SLURM_JOB_ID=str(110 + index))
            self.assertEqual(log.count("Starting "), 1)
            self.assertIn(f"screen={labels[index]} ", log)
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
        overrides = {
            "baseline": ["train.num_workers=0", "train.prefetch_factor=null"],
            "workers4": [],
            "workers4-chunk32": ["model.levels.0.encoder_batch_size=32"],
            "workers4-no-checkpoint": ["model.checkpoint_encoder=false"],
        }
        config = "configs/train_hjepa_e003.yaml"
        for label, args in overrides.items():
            command = self.launch(str(out), label, "HEAD", script=E003_BATCH)
            self.assertEqual(command.split(), [
                "-u", "-m", "physics_hjepa.train_hjepa", config, f"out_path={out / label}",
                f"results_path={out / label}/results.tsv", f"+run_id=hjepa-e003-batch42-{label}", *args,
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
        self.assertEqual(restart.split(), ["-u", "-m", "physics_hjepa.check_restart", config, str(out)])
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
