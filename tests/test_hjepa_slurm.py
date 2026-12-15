"""Exercise the Burst launchers without submitting jobs or starting training."""

import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from eval.harness import _append_result


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "scripts/active_matter/run_hjepa.sh"
BATCH = "scripts/active_matter/hjepa_screen.slurm"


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
