"""Check backup aliases against the selected weights and pin the input archive."""
import csv
from hashlib import sha256
from pathlib import Path
import sys

import torch

from encode import snapshots


def inventory(root):
    files = root / "hf"
    records = []
    for item in snapshots(root):
        if item.reconstructed:
            continue
        sources = {item.path}
        if item.selected:
            folder = files / item.run
            primary = folder / "model.pt"
            sources.add(primary)
            original = torch.load(primary, map_location="cpu", weights_only=True)
            for backup in sorted(folder.glob("*/model.pt")):
                saved = torch.load(backup, map_location="cpu", weights_only=True)
                if original["model"].keys() != saved["model"].keys() or not all(
                    torch.equal(v, saved["model"][k]) for k, v in original["model"].items()
                ):
                    raise ValueError(f"Additional weights in {backup}")
                sources.add(backup)
            if (folder / "embeddings.npz").exists():
                sources.add(folder / "embeddings.npz")
        for path in sorted(sources):
            records.append((str(path.relative_to(files)), item.step, sha256(path.read_bytes()).hexdigest()))
    if {r[0] for r in records} != {str(p.relative_to(files)) for p in files.glob("hjepa-*/**/*") if p.is_file()}:
        raise ValueError("Inventory has uncovered files")
    return sorted(records)


if __name__ == "__main__":
    records = inventory(Path(sys.argv[1]))
    path = Path(__file__).with_name("sources.tsv")
    if path.exists():
        with path.open() as src:
            expected = [(r["path"], int(r["step"]), r["sha256"]) for r in csv.DictReader(src, delimiter="\t")]
        if records != expected:
            raise ValueError("Weights or exports differ from the E012 snapshot")
    else:
        with path.open("x", newline="") as out:
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(("path", "step", "sha256"))
            writer.writerows(records)
    print(len(records), "files")
