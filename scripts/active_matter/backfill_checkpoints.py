"""Back up saved JEPA weights with the hf CLI and verify each object by downloading it."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from huggingface_hub import download_bucket_files
import torch


@dataclass(frozen=True)
class BackupFile:
    source: Path
    key: Path
    model_key: str | None = None

    def stage(self, root):
        if self.source.is_symlink() or not self.source.is_file():
            raise ValueError(f"Expected a regular file at {self.source}")
        target = root / self.key
        if target.exists():
            raise ValueError(f"Multiple sources for {self.key}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.model_key is None:
            shutil.copyfile(self.source, target)
        else:
            # Older bundles mix weights with optimizer, sampler and RNG state.
            state = torch.load(self.source, map_location="cpu", weights_only=True)
            torch.save({"config": state["config"], self.model_key: state[self.model_key]}, target)
        return sha256(target)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluation_files(root, *, include_training=False):
    for probes in sorted(root.rglob("probes")):
        if probes.is_symlink() or not probes.is_dir():
            continue
        runs = [p for p in sorted(probes.iterdir()) if p.is_dir() and not p.is_symlink()]
        for run in runs:
            if not re.fullmatch(r"[\w.-]+", run.name):
                raise ValueError(f"Unexpected run ID at {run}")
            checkpoints = run / "checkpoints"
            if checkpoints.is_symlink():
                raise ValueError(f"Unexpected link at {checkpoints}")
            for directory in [run, *sorted(checkpoints.glob("*"))]:
                if directory != run and (not directory.name.isdecimal() or directory.is_symlink()):
                    raise ValueError(f"Unexpected checkpoint at {directory}")
                if (directory / "model.pt").is_file():
                    names = ["model.pt"]
                elif (directory / "ConvEncoder.pth").is_file():
                    names = ["ConvEncoder.pth", "config.yaml"]
                    if (directory / "ConvPredictor.pth").exists():
                        names.append("ConvPredictor.pth")
                elif directory == run:
                    continue  # Unfinished and collapsed runs may have no selection.
                else:
                    raise ValueError(f"Missing checkpoint in {directory}")
                for name in names:
                    yield BackupFile(directory / name, directory.relative_to(probes) / name)

        if include_training:
            for name, location, key in (("model.pt", "last-epoch", None), ("restart.pt", "restart-weights", "model")):
                source = probes.parent / name
                if source.exists():
                    if len(runs) != 1:
                        raise ValueError(f"Cannot identify the training run for {source}")
                    yield BackupFile(source, Path(runs[0].name) / location / "model.pt", key)


def legacy_files(root):
    """Preserve the original job paths of pre-harness Active Matter runs."""
    configs = set()
    for family in ("active_matter_hjepa", "active_matter_physics", "active_matter_sigreg"):
        directory = root / family
        if directory.is_symlink():
            raise ValueError(f"Unexpected link at {directory}")
        for source in sorted(directory.rglob("*.pt*")):
            key = Path("legacy") / source.relative_to(root)
            if re.fullmatch(r"(HierarchicalJEPA|ConvEncoder|ConvPredictor)_\d+\.pth", source.name):
                yield BackupFile(source, key)
                configs.add(source.with_name("config.yaml"))
            elif source.name in ("best.pt", "checkpoint.pt", "restart.pt"):
                yield BackupFile(source, key.with_suffix(".weights.pt"), "models")
    for config in sorted(configs):
        yield BackupFile(config, Path("legacy") / config.relative_to(root))


def transfer_batches(root, keys, *, limit=96 * 1024**2):
    """Limit the bytes in flight on small Burst nodes. Keep large files intact."""
    batch, size = [], 0
    for key in keys:
        length = (root / key).stat().st_size
        if batch and size + length > limit:
            yield batch
            batch, size = [], 0
        batch.append(key)
        size += length
    if batch:
        yield batch


def backfill(files, bucket, workspace, *, apply=False):
    upload, restored = workspace / "upload", workspace / "restored"
    upload.mkdir()
    if not files:
        raise ValueError("No checkpoints found")
    digests = {item.key: item.stage(upload) for item in files}
    print(f"Staged {len(files)} files for hf://buckets/{bucket} {dict(Counter(p.name for p in digests))}",
          flush=True)
    command = ["hf", "buckets", "sync", str(upload), f"hf://buckets/{bucket}", "--ignore-existing"]
    if not apply:
        subprocess.run([*command, "--dry-run"], check=True)
        return

    batches = list(transfer_batches(upload, digests))
    for number, batch in enumerate(batches, 1):
        # Each completed sync persists even if the node is lost during a later batch.
        filters = [arg for key in batch for arg in ("--include", key.as_posix())]
        subprocess.run([*command, *filters], check=True)
        print(f"Synced batch {number}/{len(batches)}", flush=True)

    # Include pre-existing objects in the check. Equal sizes do not imply equal weights.
    for number, batch in enumerate(batches, 1):
        targets = [(key.as_posix(), restored / key) for key in batch]
        for _, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
        download_bucket_files(bucket, targets, raise_on_missing_files=True, token=os.environ["HF_TOKEN"])
        for key in batch:
            if sha256(restored / key) != digests[key]:
                raise ValueError(f"SHA-256 mismatch for {key}. The existing object was left untouched.")
        print(f"Verified batch {number}/{len(batches)}", flush=True)
    return [(f"hf://buckets/{bucket}/{item.key}", (restored / item.key).stat().st_size,
             digests[item.key], item.source) for item in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Project tree containing probes/<run_id> directories")
    parser.add_argument("--include-training", action="store_true", help="Also extract last-epoch and restart weights")
    parser.add_argument("--legacy-root", type=Path, help="Older Active Matter checkpoint tree")
    parser.add_argument("--apply", action="store_true", help="Upload and verify. The default previews the sync.")
    parser.add_argument("--receipt", type=Path, help="New TSV file for the verified object names and SHA-256 hashes")
    args = parser.parse_args()
    if args.receipt and (not args.apply or args.receipt.exists()):
        parser.error("--receipt requires --apply and a new file path")
    bucket = os.getenv("HF_BUCKET", "")
    if not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", bucket) or not os.getenv("HF_TOKEN"):
        parser.error("Set HF_BUCKET to owner/name and supply HF_TOKEN")
    if not args.root.is_dir() or (args.legacy_root and not args.legacy_root.is_dir()):
        parser.error("Each supplied checkpoint root must be a directory")
    files = list(evaluation_files(args.root, include_training=args.include_training))
    if args.legacy_root:
        files.extend(legacy_files(args.legacy_root))
    with TemporaryDirectory() as tmp:
        rows = backfill(files, bucket, Path(tmp), apply=args.apply)
    if rows:
        if args.receipt:
            with args.receipt.open("x", newline="") as stream:
                writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
                writer.writerow(("uri", "bytes", "sha256", "source"))
                writer.writerows(rows)
        print(f"Verified {len(rows)} files ({sum(row[1] for row in rows):,} bytes) by SHA-256.")


if __name__ == "__main__":
    main()
