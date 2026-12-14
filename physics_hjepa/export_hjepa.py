"""Export one frozen adjacent H-JEPA checkpoint on Burst and run course validation."""

import argparse
from hashlib import sha256
from pathlib import Path

from omegaconf import OmegaConf
import torch

from .course_evaluation import CourseEncoder, export_embeddings, score_file


def load_epoch(run, epoch=None):
    """The atomic restart contains the last completed epoch, including epoch one."""
    restart = run / "restart.pt"
    if restart.is_file():
        state = torch.load(restart, map_location="cpu", weights_only=True, mmap=True)
        if epoch is None or epoch == state["next_epoch"]:
            return OmegaConf.create(state["config"]), state["next_epoch"], state["models"][0]
        if epoch > state["next_epoch"]:
            raise ValueError(f"Only {state['next_epoch']} epochs have completed in {run}")

    # The trainer writes numbered weights in a timestamped directory, indexed from zero.
    candidates = []
    for path in run.rglob("HierarchicalJEPA_*.pth"):
        suffix = path.stem.removeprefix("HierarchicalJEPA_")
        if suffix.isdigit():
            candidates.append((int(suffix) + 1, path))
    if epoch is None and candidates:
        epoch = max(number for number, _ in candidates)
    files = [path for number, path in candidates if number == epoch]
    if len(files) != 1:
        raise ValueError(f"Expected one saved checkpoint for epoch {epoch} in {run}, found {len(files)}")
    path = files[0]
    cfg = OmegaConf.load(path.with_name("config.yaml"))
    return cfg, epoch, torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def cache_key(weights, data):
    """The same L1 weights can move from restart.pt to a numbered file between jobs."""
    digest = sha256(f"{data.resolve()}:16:224:mean".encode())
    for name, value in sorted(weights.items()):
        if name.startswith("levels.0.encoder."):
            digest.update(name.encode())
            digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=int, help="original Lucas training job ID")
    parser.add_argument("--epoch", type=int, help="one-based epoch, defaults to latest completed")
    parser.add_argument("--batch-size", type=int, default=10, help="GPU inference windows per batch")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.epoch is not None and args.epoch < 1):
        parser.error("Batch size and epoch must be positive.")
    runs = args.scratch / "checkpoints/active_matter_hjepa/lucas"
    matches = list(runs.glob(f"*/job-{args.job}"))
    if len(matches) != 1:
        parser.error(f"Expected one training directory for job {args.job} under {runs}, found {len(matches)}")
    run = matches[0]
    cfg, epoch, weights = load_epoch(run, args.epoch)
    name = f"{cfg.experiment}-seed{cfg.train.seed}"
    if (name != run.parent.name or Path(cfg.train.restart_path).parent.name != run.name
            or cfg.model.prediction_mode != "adjacent" or cfg.dataset.resolution != 224):
        parser.error(f"Unexpected checkpoint configuration for {run}")
    output = args.scratch / "hjepa-embeddings" / f"{name}-job-{args.job}-epoch-{epoch}.npz"
    print(f"Frozen Level 1 · {name} · job {args.job} · epoch {epoch} · {output}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("This export requires a CUDA allocation. No CPU fallback.")

    encoder = CourseEncoder.from_weights(cfg, weights, "cuda")
    if (encoder.frames, encoder.unit, list(encoder.offsets)) != (16, 16, [0]):
        raise ValueError("Expected a single 16-frame L1 encoding for each course window.")
    # The training microbatch limit of one would otherwise serialize inference.
    encoder.model.encoder_batch_size = args.batch_size
    torch.nn.utils.convert_conv3d_weight_memory_format(encoder.model.encoder, torch.channels_last_3d)
    print(f"{torch.cuda.get_device_name()} · FP32 · batch {args.batch_size}", flush=True)
    cache = output.parent / ".shards" / cache_key(weights, args.data)
    export_embeddings(encoder, args.data, output, batch_size=args.batch_size,
                      readout="mean", shard_cache=cache)
    print(f"Verified {output} · peak GPU allocation {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
          flush=True)
    score_file(output, args.data)


if __name__ == "__main__":
    main()
