"""Keep the legacy H-JEPA paths usable in a checkout that Overleaf can sync."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class OverleafTests(unittest.TestCase):
    def test_legacy_files_are_regular_copies(self):
        configs = ROOT / "configs"
        scripts = ROOT / "scripts/active_matter"
        baseline = "l1-w2s2c3_l2-w1s2c3.yaml"
        standard = configs / "e001/standard"
        screen = configs / "screen"
        self.assertFalse(screen.is_symlink())
        self.assertEqual({p.name for p in screen.glob("*.yaml")},
                         {p.name for p in standard.glob("*.yaml")})

        copies = [
            (configs / "train_hjepa_screen.yaml", standard / baseline),
            (configs / "train_hjepa_rapid.yaml", configs / "e001/rapid" / baseline),
            (configs / "train_hjepa_e003.yaml", configs / "e003/workers4.yaml"),
            (scripts / "hjepa_screen.slurm", scripts / "hjepa_e001.slurm"),
        ]
        copies.extend((screen / path.name, path) for path in standard.glob("*.yaml"))
        for copy, original in copies:
            with self.subTest(path=copy):
                self.assertFalse(copy.is_symlink())
                self.assertEqual(copy.read_bytes(), original.read_bytes())
