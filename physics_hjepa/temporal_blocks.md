# Temporal blocks in H-JEPA

Does representing eight frames by temporal frequency improve recovery of ζ from the frozen Level 1 encoder? ζ is fixed within a simulation. The hypothesis concerns how its signature appears in the dynamics over time.

## Runs

Each arm uses seeds 0 and 1. Compare ordered and spectral within each depth to isolate the input basis. Compare depths within each basis to measure the effect of adding the coarser predictive level, including its additional capacity.

| Arm | Eight Level 2 slots per block | Level 3 | Trainable parameters |
| --- | --- | --- | ---: |
| `ordered-2` | Frame positions 1–8 | None | 3,069,968 |
| `spectral-2` | Cosine modes 0–7 | None | 3,069,968 |
| `ordered-3` | Frame positions 1–8 | Pairs of Level 2 tokens | 3,251,472 |
| `spectral-3` | Cosine modes 0–7 | Pairs of Level 2 tokens | 3,251,472 |

The previous eight-frame H-JEPA learned a joint summary of the eight ordered frames. In the new arms each slot gets a separate nonlinear path and 16 output channels. Concatenating the eight outputs gives one 128-channel token. All arms reuse the previous block encoder's weights and biases at initialization for each seed. The spectral arms apply an orthonormal DCT-II along time before this step. They keep all eight signed coefficients, including the constant component. Keeping slots separate through the nonlinearity makes their meaning survive the projection. [DCT-II definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.fft.dct.html)

Level 2 reads four disjoint eight-frame blocks ending at observed frames 7, 15, 23 and 31. Its 128-unit GRU predicts eight-frame targets ending at offsets +8, +16 and +32 from frame 31. Level 3 learns two tokens from consecutive pairs of Level 2 blocks. Its own 128-unit GRU reads both tokens and predicts wholly future 16-frame blocks at offsets +1 through +16 and +17 through +32. Each horizon keeps one third of the coarse prediction and SIGReg weight. At +8 it all goes to Level 2. At +16 and +32 the two levels split it equally.

## Matched settings

The configuration inherits the archived eight-frame run. Inputs are 32 observed and 32 future frames at 224 × 224. Level 1 has window 1, stride 1 and context 3. Level 2 has window and stride 8 with four history tokens. Level 3 has window and stride 2 in Level 2 tokens with two history tokens.

Each run uses one L4, BF16, batch 8, and 393 optimizer updates per epoch for five epochs (1,965 updates). AdamW uses learning rate 0.0003, betas (0.9, 0.95), weight decay 0.05, 200 warmup updates, cosine decay to 0.000001 and gradient clipping at 1. SIGReg keeps weight 0.09, 256 projections, 17 knots and per-timestep sampling across the batch. The existing trainer records GPU-hours, peak memory and checkpoint progress.

## Decision

Compare the frozen Level 1 probes at **epoch five**. The spatial pooling of each frame and the temporal mean used by the probe match the archived evaluation. Fit the linear and 15-neighbor regressors on the same 175 training trajectories with training-only standardization. Use the 24 validation trajectories to rank candidates. Report all arms on the same 26 test trajectories, including each seed, its difference from the corresponding control seed, and the two-seed mean.

| Archived two-seed mean test MSE | 15-NN ζ | Linear ζ | 15-NN α | Linear α |
| --- | ---: | ---: | ---: | ---: |
| Eight-frame H-JEPA | 0.643 | 0.233 | 0.039 | 0.086 |
| Flat multi-horizon | 0.606 | 0.328 | 0.017 | 0.090 |

The primary target is a lower 15-NN ζ MSE than flat multi-horizon. Retaining the linear ζ advantage means beating flat's 0.328, with 0.233 the previous H-JEPA mark. Use the unrounded scores for comparisons. Report both α results alongside ζ. The evaluator also logs validation and final test MSE by slot and horizon. These errors are in the learned coordinates assigned to each frame or frequency. The saved evaluation arrays include the probe inputs, neighbor indices and states for subsequent PCA. [Arm configuration](temporal_blocks.yaml)

