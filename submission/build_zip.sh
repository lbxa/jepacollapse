#!/bin/bash
# Assemble the BaGoBu submission folder and zip on NYU Burst (see submission/README.md for its layout).
# Run from anywhere on Burst:  bash /scratch/$USER/fall26/jepacollapse/submission/build_zip.sh
# The report PDF, BaGoBu.npz and BaGoBu_receipt.txt are added afterwards (report/ and submission/).
set -euo pipefail

scratch=${SCRATCH_ROOT:-/scratch/$USER}
jc=${JEPACOLLAPSE:-$scratch/fall26/jepacollapse}
ac=${ANTICOLLAPSE:-$scratch/fall26/anticollapse}
runs=$scratch/checkpoints/active_matter_vicreg_bs
out=$scratch/BaGoBu

if [[ -e $out ]]; then
    echo "$out already exists. Move or delete it first." >&2
    exit 1
fi
mkdir -p "$out"/{report,submission,weights,embeddings,logs,code}

# Code: the team repository at origin/main without slides, videos, agent files and the report sources,
# and the earlier repository at the commit that trained the submitted model.
git -C "$jc" fetch -q origin
git -C "$jc" archive --prefix=jepacollapse/ origin/main -- . ':!slides' ':!video' ':!.agents' ':!report' \
    | tar -x -C "$out/code"
git -C "$ac" cat-file -e 7f9238a^{commit} 2>/dev/null || git -C "$ac" fetch -q origin batch-size-bench
git -C "$ac" archive --prefix=anticollapse-7f9238a/ 7f9238a baselines | tar -x -C "$out/code"
echo "jepacollapse $(git -C "$jc" rev-parse origin/main)" > "$out/code/REVISIONS.txt"
echo "anticollapse $(git -C "$ac" rev-parse 7f9238a)" >> "$out/code/REVISIONS.txt"

cp "$out/code/jepacollapse/submission/README.md" "$out/README.md"
cp "$out/code/jepacollapse/ENV.md" "$out/code/jepacollapse/requirements.txt" "$out/"
cp "$out/code/jepacollapse/index/E008/pooled-vicreg-vs-baseline.diff" "$out/"

# Weights, training logs and the re-exported embeddings of both seeds.
for run in "1 69379" "2 71143"; do
    set -- $run
    seed=$1 job=$2
    src=$runs/bs64-pstd40-pcov2-seed$seed-job-$job
    dst=$out/weights/seed$seed-job-$job
    mkdir -p "$dst"
    cp "$src/restart.pt" "$dst/"
    cp "$src"/active_matter-16frames-cnn-jepa-vicreg-bs64-pstd40-pcov2-seed${seed}_*/* "$dst/"
    cp "$ac/slurm-$job.out" "$out/logs/"
    cp "$scratch/readouts/pooled-s$seed-f16-mean.npz" "$out/embeddings/"
done

# Accounting and validation scores (validation only; the test score is the submission receipt).
sacct -j 69379,71143 -X --format=JobID,JobName%30,Partition,AllocTRES%45,Start,Elapsed,State > "$out/logs/sacct.txt"
(cd "$jc" && source scripts/env_setup.sh && python -m eval.score "$out"/embeddings/pooled-s*-f16-mean.npz) \
    > "$out/logs/score-validation.txt" 2>&1 || echo "Scoring failed; see logs/score-validation.txt" >&2

cat "$out/logs/sacct.txt"
tail -n 4 "$out/logs/score-validation.txt"
(cd "$scratch" && python -m zipfile -c BaGoBu.zip BaGoBu)
du -sh "$out" "$scratch/BaGoBu.zip"
echo "Built $scratch/BaGoBu.zip. Add the report PDF to report/ and BaGoBu.npz with its receipt to submission/."
