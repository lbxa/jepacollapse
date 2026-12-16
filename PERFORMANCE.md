# H-JEPA performance on NYU Burst

**Four DataLoader workers saved 3.04 A100-hours over two epochs, but
mean validation MSE rose 13.3%.** [E003](index/E003/E003.mdx) paused
for review. Slurm canceled both follow-ups before they started, so the
only measurements for chunk size 32 and disabled activation checkpointing
come from short trials. Training defaults remain unchanged.

| Two epochs, seed 0, 2,188 updates | Serial | Four workers |
| --- | ---: | ---: |
| Training time | 265.42 min | 83.39 min |
| Total time including validation | 271.96 min | 89.59 min |
| Training time per update | 7.278 s | 2.287 s |
| Time waiting for batches per update | 5.163 s | 0.014 s |
| Peak GPU allocation | 2.63 GB | 2.63 GB |
| Linear validation MSE | 0.542740 | 0.607034 |
| kNN validation MSE | 1.160815 | 1.323849 |
| **Mean validation MSE** | **0.851778** | **0.965441** |

Workers prepared upcoming batches while the A100 trained. The trainer
spent 99.7% less time waiting for data, and throughput rose **3.18×**.
Training took 68.6% less time. Validation still took about six minutes.

The restart passed. Both runs matched on windows, crops and learning rates,
had finite losses and passed both levels’ collapse checks. Both probe
errors rose on the same 1,200 validation windows. One seed on different
A100 nodes cannot establish why the scores differed.

## Short A100 trials without validation

In [E002](index/E002/E002.mdx), four workers cut update time from 7.12 to
2.28 s. Replaying one GPU batch took 2.02 s, so workers closed 95% of
that gap. Sampled GPU utilization rose from 28% to 82% and summed host
RSS from 3.18 to 7.46 GB. On a second A100,
[four and six workers both took 2.27 s](index/E002/throughput.pdf).
Six used 2.17 GB more host memory.

Job 79026 measured each encoder change separately against four workers.

| Change | Seconds per update | Time saved | Peak GPU allocation |
| --- | ---: | ---: | ---: |
| Four-worker control | 2.271 | — | 2.63 GB |
| Disable activation checkpointing | 1.945 | 14.3% | 16.46 GB |
| Increase encoder chunk from 8 to 32 | 2.006 | 11.7% | 9.57 GB |
| BF16 with FP32 VICReg | 2.237 | 1.5%, inconsistent | 1.67 GB |

Chunk 32 cut CNN calls from 28 to 8 per update and [used 6.89 GB less
GPU memory than disabling checkpointing](index/E002/encoder.pdf).

[Full runs](index/E003/results.tsv) · [Validation decision](index/E003/gate.json) · [All 33 short trials](index/E002/results.tsv) · [Benchmark](perf.py)
