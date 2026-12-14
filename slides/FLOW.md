# Presentation flow: representation collapse in a JEPA on Active Matter

4 minutes, 9 slides, then backup. Reworked on 2026-12-12 after the TA asked us to focus on anti-collapse theory and analysis (PCA). This file is the outline to write the spoken script from.
The deck is `presentation.html`: one self-contained file, so download it and open it in Chrome or Firefox (no internet needed).

**Controls:**

- → and ← move between slides.
- The collapse diagrams advance manually. The PCA movie plays on slide 6. On slide 2, each → collapses the next panel, left to right (Complete, Dimensional, Clip average), with the collapsing one highlighted. On slides 3, 4 and 8, → switches to the second state (loophole / after). ← undoes one step. Once the steps are done, → moves on. The on-screen ‹ › buttons do the same.
- **N** shows the draft speaker notes for the current slide. They are a starting point for the script, not the script.
- **B** jumps to the backup slides.
- Buttons on slides 2, 3, 4 and 8 toggle the animations.

**Numbers:** probe scores are MSE on z-scored targets (0 is perfect). On the spectral plots, percentages describe how variance is distributed.

**Course advice the script should follow** (Alfredo):

- Describe the problem on one slide.
- Show the model before and after, not the whole journey.
- Say what every chart's axes are and which direction is better.
- Speak slowly; if anything has to go, cut content rather than speed.

## The story in one line

A JEPA can win its own game by collapsing. Each anti-collapse term checks one statistic and leaves a loophole. We close VICReg's, show SVReg's, and PCA of the trained encoders shows them being used; then a learned hierarchy helps the hardest setting:

1. VICReg's loophole (clip averages) and our fix: regularise the clip averages the probe actually sees.
2. SVReg's loophole: one inflated direction passes every random slice.
3. Introduce the two questions about spread and dimensionality.
4. Analysis: PCA and spread measurements of the trained encoders.
5. Use SVReg to show dimensional collapse and the unregularised JEPA to show scale collapse.
6. H-JEPA (Lucas) for the slow, global physics.

## Slide by slide

### 1 · Title (0:00–0:08)

On screen: "Representation collapse in a JEPA on Active Matter", Lucas · Noga · George.

Say: nothing beyond the title; go straight into the problem.

### 2 · The problem (0:08–0:45)

Title: "The problem: a JEPA can satisfy its loss by collapsing".

On screen:

- A one-line task statement.
- A JEPA strip: context clip → encoder → predictor → ‖ẑ − z‖² ← encoder ← target clip, with "Shortcut: one vector for every clip → loss 0".
- Three animated panels (healthy ↔ collapsed toggle):

| Panel | What it shows | Number |
|---|---|---|
| Complete | every clip on one point | prediction alone loses 97% of the spread |
| Dimensional | clips apart, but along a few directions | SVReg: 4 directions hold 90% of the variance, VICReg 33 |
| Clip average | positions inside a clip vary, but every clip averages to the same vector | none; the probe only sees averages |

Points to make:

- **Task:** active matter means rod-like swimmers stirring a fluid. Two hidden settings: **α**, activity (how hard they push), and **ζ**, alignment (how strongly crowded rods align).
- **No labels:** the model learns by predicting the next clip's embedding. Afterwards the encoder is frozen, and linear and k-NN probes must read α and ζ off it.
- **The catch:** the encoder also produces the targets, so giving every clip the same vector makes the loss zero.
- **Collapse has three forms.** Walk through the panels in order. The third one sets up our fix.

### 3 · VICReg's loophole and our fix: pooled terms (0:45–1:35)

Opens with the idea of a loophole: each anti-collapse term checks one statistic, and a loophole is a way to pass that check and still collapse. VICReg's is the first example.

Title: "Preventing VIGReg collapse with pooling".

On screen:

- **Left:** three clips' feature maps → their averages → two bars, "spread over positions (what VICReg checks)" and "spread across clip averages (what we add)". The toggle switches before/after.
- **Right:** big number 0.284 → 0.234: mean test k-NN error at batch 64, before → after the pooled terms.

Axes: test MSE; 0 is perfect.

Points:

- **The collapse shortcut.** The three feature maps show the same pattern at 0°, 90° and 180°. Every position has a different value across the clips, but all three maps average to 0.54. VICReg’s check passes because positions vary. The probe sees identical averages until the toggle switches to the pooled terms.
- **The theory:** spread over all positions splits into spread within each clip plus spread between the clip averages. VICReg only checks the total, so a model can pass with all of it inside the clips.
- **The mismatch:** the probe only sees each clip's spatial average. VICReg checks spread over every position, so identical-looking averages can still pass. Press the toggle here.
- **The fix:** the pooled terms apply VICReg's variance and covariance penalties to the clip averages, across the batch.
- **Results:** epoch 5 test MSE, averaged over seeds 1 and 2.

| | k-NN | linear |
|---|---|---|
| Team default (batch 256) | 0.354 | 0.338 |
| Batch 64 | 0.284 | **0.204** |
| Batch 64 + pooled terms | **0.234** | 0.224 |

Say: “At the same batch size, k-NN error fell from 0.284 to 0.234, lower on both seeds. The linear probe went the other way, from 0.204 to 0.224.”

If asked: test k-NN at batch 64 went 0.295 → 0.249 on seed 1 and about 0.273 → 0.219 on seed 2 (from the two-seed means). Against the batch-256 team default it went 0.354 → 0.234, which includes the batch recipe change. On validation the matched k-NN gain was smaller (0.233 → 0.224) and seed 2 was nearly tied. Combining pooling with H-JEPA remains an open experiment.

### 4 · SVReg's loophole (1:35–2:09)

Title: "SVReg has a loophole too: it can pass its check and still collapse".

On screen:

- **Left:** an interactive 2-D sketch of SVReg's check. Each dot is one position of one clip (SVReg pools batch, time and space into its samples: Lucas's feature_rows); dashed lines are random slices; the bars ("SVReg sees") are the std of the data's shadow on each slice, with the floor γ = 1. Under the dots, a PCA readout ("what is really there"). The toggle switches "healthy: spread in every direction" (12 of 12 slices clear the floor; PCA 57% / 43%) and "loophole: one inflated direction" (all 12 still clear it, because one long direction casts a long shadow on almost every slice; PCA 100% / 0%).
- **Hover:** pointing at a dashed slice line or at a bar highlights the pair (the others dim) and shows that slice's std. **Click** a line or bar to pin it: every dot slides onto that slice (its shadow), with a ±1 std band and the floor marked as ticks at ±γ. Click again to clear. Good live demo: click a long bar (shadow spreads along the whole line), then the near-perpendicular one (shadow bunched at the centre, just past the floor). Useful to show that the slice nearly perpendicular to the data has the shortest shadow.
- **Right:** SVReg only (checks: every random projection has std ≥ 1; loophole: stretch along one direction; seen: 0% of slices below the floor, yet 4 PCs hold 90% of the variance), then the line "Like VICReg, SVReg acts per position; the probe reads clip averages". VICReg and SIGReg details were removed from the slide (not discussed here); SIGReg's are in the script's "If asked" table, and VICReg's loophole is the slide before.

- Under the demo, a two-line verdict: "SVReg's check: passes" against "The embedding: spread in every direction / collapsed onto one direction". That contrast is the loophole.
- Bottom line: like VICReg, SVReg acts per position; the probe reads clip averages. (Not SIGReg: the team version tests one flattened vector per clip.)

Axes (left): each bar is one random slice; the bar length is the std along it; the dashed line is the floor; bars past it pass.

Points:

- Like VICReg, SVReg checks one statistic, and a model can satisfy it while collapsing somewhere else.
- SVReg: a big direction shows up in almost every random slice, so the floor is met even when the other directions collapse. In the sketch all 12 slices still clear the floor; in 128 dimensions, SVReg's trained features had 0% of slices below the floor.
- SIGReg's loophole is different: it only tests the directions and samples it gets. The team version reused the same directions every step on 4–32 clip vectors, and 85 of 128 channels collapsed on our proxy. Lucas's version worked (2nd-best flat k-NN, used in his best H-JEPA), though its flat-run features were tiny in scale (slide 6); we have not pinned down why.
- SVReg, like VICReg, is applied per position, but the probe reads clip averages: the loophole the previous slide closed for VICReg.

### 5 · Measuring collapse (2:09–2:34)

Only “Measuring collapse” appears, centred on the slide. Introduce the two questions before advancing to the PCA movie. How far apart are the clip averages? How many directions carry that spread?

Slides 6 and 7 use the same five seed-0 runs and the same 175 training clips per model.

For singular values sᵢ of the centred feature matrix, RankMe = exp(−Σ pᵢ ln pᵢ) with pᵢ = sᵢ / Σ sⱼ. PCA variance shares are sᵢ² / Σ sⱼ². Both are invariant to a common positive rescaling. Absolute spread carries the missing scale information. Probe scores separately test how well the variation predicts α and ζ.

[RankMe (Garrido et al., ICML 2023)](https://proceedings.mlr.press/v202/garrido23a.html) · [Training measurements](../notebooks/results/regularizer_rank_spectra.csv)

### 6 · Analysis: PCA of trained encoders (2:34–2:54)

Title: "PCA of trained encoders: the loopholes, measured".

On screen:

- **Left:** Lucas's PCA movie. One validation trajectory, shown on fixed axes fitted separately to each model’s training clips.
- **Right.** The two counts are centred beside the movie. VICReg needs 33 principal components to explain 90% of training variance. SVReg needs 4.

Speaker reference for Lucas’s flat 224×224 JEPA experiments only

| | slices below floor | per-position variance | clip-vector spread |
|---|---|---|---|
| Prediction only | 100% | 7e-7 | 1.0e-7 |
| VICReg | 27% | 129 | 1.9e-5 |
| SIGReg | 100% | 8e-8 | 1.9e-7 |
| SVReg | 0% | 1,440 | 1.6e-5 |
| Slow SVReg | 0% | 7,570 | 3.2e-6 |

What the columns mean: "slices below floor" is the share of 256 random directions with std below 1, measured on per-position (un-pooled) features. "Per-position variance" is the total over channels. "Clip-vector spread" is the validation RMS spread of the pooled vectors the probe reads.

Points:

- **Dimensional collapse, seen:** PCA fitted to 175 pooled training windows gives 33 PCs for 90% of VICReg variance and 4 for SVReg. The movie illustrates a held-out path. This is the SVReg loophole from slide 4 in a trained encoder.
- **Scale collapse, seen:** prediction only and SIGReg have tiny absolute variances and pooled spreads.
- **Clip-average collapse, seen:** SVReg's per-position features clear every slice with high variance, yet its clip vectors spread no more than VICReg's. Per-position spread does not reach what the probe reads.

If asked: a small absolute spread does not mean the probe fails. VICReg's clip vectors have RMS spread 1.9e-5 and its probes still work, so compare spreads between methods, not against 1.

### 7 · Dimensional and scale collapse (2:54–3:11)

The grey curve labelled “JEPA (no regularizer)” comes from the [seed-0 control in the PCA sweep](https://forge.coreweave.com/wandb/noga-nyu/JEPA-anti-collapse/runs/237851092050). All five models have measurements at every epoch.

**Left plot.** The spectrum orders the 128 singular values of the centred training embeddings from largest to smallest. Dividing each by the largest makes the shapes comparable. SVReg’s orange curve drops sharply after the first component. That component carries 81.3% of the training variance for SVReg and 26.4% for VICReg in blue.

**Centre plot.** RankMe measures how many directions contribute to the spread. SVReg finishes at 41.99, the unregularised JEPA at 53.81 and VICReg at 79.55.

**Right plot.** Follow the grey curve. The unregularised JEPA’s RMS spread falls from 3.74 × 10⁻⁵ to 1.10 × 10⁻⁷ between epochs one and five. That roughly 340-fold contraction shows how embeddings can get very close together while still varying in many directions.

[Regulariser measurements](../notebooks/results/regularizer_rank_spectra.csv) · [Matplotlib export](../notebooks/regularizer_plots.py)

### 8 · H-JEPA (3:11–3:40), Lucas's model

Title: "From JEPA to H-JEPA: predict the next frame and whole blocks ahead".

On screen:

- **Before:** a 16-frame context clip predicts the target clip (the next 16 frames).
- **After** (press →):
  - Level 1 keeps one state per frame and predicts the next frame (+1).
  - A learned level 2 summarises every 8 frames into a block (h0–h3).
  - A multi-horizon GRU reads the four summaries in order. A linear layer uses its final state to predict the block embeddings 8, 16 and 32 frames ahead in one pass.
- The horizontal bars compare linear probe errors for ζ and α across Reference JEPA and H-JEPA.

Axes: linear-probe test MSE; 0 is perfect.

Points:

- α and ζ are slow and global, but a regular JEPA only predicts the next clip.
- H-JEPA trains two predictions together: the next frame at level 1, and whole blocks far ahead at level 2.
- **ζ:** 0.342 → 0.233. **α:** 0.441 → 0.086.

If asked:

- A flat model with the same long-range targets but no learned blocks gets α 0.090 and ζ 0.328. So the long targets fix α, and the learned blocks fix ζ.
- Which output is probed: level 1 (frame features averaged over the 32 observed frames). Lucas's level-2 probes read α very well (15-NN 0.006) but not ζ (about 0.9–1.1); level 2's PC1 holds 96.7–99.99% of its variance and tracks α (|r| 0.98–0.99), so level 2 has collapsed onto α.
- On the k-NN probe, that flat model is as good or better.
- Averaging the blocks instead of learning them gives ζ 0.440.

### 9 · Our best results (3:40–4:00)

Four horizontal bar charts show seed 1 probe MSE. Teal marks the lowest error in each chart. Compare lengths within each parameter column.

| Probe | Lowest α error | Lowest ζ error |
|---|---|---|
| Linear | Pooled VICReg · 0.0527 | SVReg · 0.3108 |
| k-NN | Pooled VICReg · 0.0418 | Pooled VICReg · 0.4559 |

Pooling improved α on both probes and ζ on k-NN. SVReg had the lowest error on linear ζ.

Both VICReg variants used batch 64. The three-level H-JEPA run (`hjepa-l3-s8`) uses frozen level-one features. Slide 8 covers a separate two-level H-JEPA experiment with 32 observed frames.

Close with "Thank you".

## Backup slides (for questions only)

| Backup | Use it when asked |
|---|---|
| Rank grid: no single term stands above the rest; VICReg the most consistent | "Why VICReg as the base?" |
| Every term in every setup | "What are the actual numbers behind the ranks?" |
| The best checkpoint depends on the training setup | "Why that checkpoint?" / batch-size results |
| H-JEPA pilot window screening | "How did you pick 8-frame blocks?" |
| Every 64×64 proxy configuration | "What else did you try?" |
| Full H-JEPA explorer | architecture details |
| Hierarchical arms on test probes; level-2 pilot over training | H-JEPA details |
| Collapse and regulariser geometry | how collapse was measured |
| What did not work, and why | negative results |
| Reading the numbers | why numbers on different slides are not directly comparable |

## Still to decide

- Who presents which slide.
- The final script wording. The N-key notes are drafts.
