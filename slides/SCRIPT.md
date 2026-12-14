# Spoken script · Representation collapse in a JEPA on Active Matter

**4:00 · [Nine main slides](presentation.html#1)**

Allow about 3:49 for speech at 140 words per minute, leaving 11 seconds for clicks and handovers. That’s roughly 535 words with decimals and initials read aloud.

Speaker assignments are suggestions. Skip the **[bracketed cues]** when speaking. Press → at each marked animation and once between slides. Stop on slide 9.

## 1 · Title · 0:00–0:08 · Noga

Hi, we’re Lucas, Noga and George. We studied representation collapse in a JEPA trained on active matter.

## 2 · The problem · 0:08–0:45 · Noga

Rod-like swimmers stir this fluid. Alpha controls how hard they push, and zeta how strongly they align.

Our JEPA learns to predict the next clip’s embedding without labels. We freeze the encoder and probe it for both settings.

**[→ Complete]** The encoder makes the targets. Giving every clip the same vector can drive prediction error to zero. That’s complete collapse.

**[→ Dimensional]** In dimensional collapse, only a few directions separate clips.

**[→ Clip average]** Here, positions vary within clips, yet every clip has the same average. That’s all the probe sees.

## 3 · VICReg and our fix · 0:45–1:35 · George

Here’s VICReg’s loophole. Each map is a quarter turn from the last. The values change at every position, but the average stays the same.

The variance VICReg checks has two parts. There’s variation within clips and variation between clip averages. Here, all the variation is within clips. The probe gets three identical vectors.

**[→ After · pooled terms]** We added VICReg’s variance and covariance penalties across clip averages.

**[Compare the batch-64 bars]** These bars show mean squared error on test data. Lower is better. At batch size 64, k-NN improved on both seeds. Mean error fell from 0.284 to 0.234. Linear error rose from 0.204 to 0.224.

## 4 · SVReg’s loophole · 1:35–2:09 · George

Could we catch dimensional collapse by checking lots of directions? We tested that with SVReg.

**[Point to the bars]** We project the features at individual positions onto random directions. Each bar shows one projection’s standard deviation. The dashed line marks the minimum of one.

**[→ Loophole]** Now the points lie on one line. It casts a long shadow in every direction we sampled. All twelve bars still pass, yet PCA shows one direction holds all the variance.

## 5 · Measuring collapse · 2:09–2:34 · Lucas

First we measure how far apart the clip averages are. Then we ask how many directions carry that spread. We call that effective rank and estimate it with RankMe.

With PCA, we ask how many components explain ninety percent of the variance. If just a few are enough, we’ve found evidence of dimensional collapse.

## 6 · PCA of trained encoders · 2:34–2:54 · Lucas

**[The movie starts automatically]** Here, five models trace the same validation trajectory on their own PCA axes.

**[Point to 33 and 4]** Prediction alone and SIGReg show tiny spreads. SVReg clears every slice, yet four components explain ninety percent of its training variance. VICReg needs thirty-three.

## 7 · Dimensional and scale collapse · 2:54–3:11 · Lucas

**[Orange and blue, left]** One direction carries eighty-one percent of SVReg’s variance, compared with twenty-six percent for VICReg.

**[Grey curve, centre and right]** Without a regulariser, JEPA finishes near rank fifty-four, yet its spread shrinks roughly 340-fold. That’s scale collapse.

## 8 · From JEPA to H-JEPA · 3:11–3:40 · Lucas

Could looking further ahead help us predict zeta? Our regular JEPA predicts the next sixteen-frame clip.

**[→ H-JEPA]** H-JEPA predicts the next frame. A second level learns to summarise eight frames at a time and predicts whole blocks up to thirty-two frames ahead.

**[Point to the zeta bars]** With a linear probe on the first level, zeta error fell from 0.342 to 0.233.

## 9 · Our best results · 3:40–4:00 · George

Compared with our default, the smaller batch plus pooled terms cut both probes’ errors by about a third. Pooling alone cut k-NN error by eighteen percent. H-JEPA cut linear zeta error by about a third. Zeta remains our hardest target. Thank you.

---

## If asked · Outside the four minutes

**Which runs are on slide 7?**

The five seed-0 runs match the PCA animation and use the same 175 training clips. The grey line labelled “JEPA (no regularizer)” is the sweep’s unregularised control.

**Why do the PCA counts and RankMe differ?**

PCA weights each direction by its squared singular value. RankMe uses the singular values themselves, so smaller directions count more. RankMe can also stay high if every direction shrinks together. That’s why we measure absolute spread separately.

**What does the scale plot measure?**

We subtract the average embedding from each training clip’s embedding and take the root mean square across clips and features. The unregularised JEPA falls from 3.74 × 10⁻⁵ at epoch one to 1.10 × 10⁻⁷ at epoch five. Each grid step down represents a tenfold decrease.

**What happened to SIGReg?**

In this comparison, SIGReg’s per-position variance and clip-vector spread were both tiny. We haven’t established why. A small spread alone doesn’t tell us how well the probe works. VICReg’s RMS spread was only 1.76 × 10⁻⁵, and its probes still recovered both settings.

**Why start with VICReg?**

In the five-model comparison, VICReg spread variation across more directions than SVReg. We could also test a specific change to VICReg by applying its penalties to the same clip averages our probes use.

**How much did pooling help on each seed?**

At batch 64, test k-NN error fell 15.6% on seed 1 and 20.0% on seed 2. The mean fell from 0.284 to 0.234. The drop from the team default of 0.354 also includes changing the batch size from 256 to 64. On validation, the mean fell from 0.233 to 0.224, with seed 2 nearly tied. We haven’t tested pooled terms with H-JEPA.

**Did the hierarchy help, or was it the longer prediction horizon?**

A flat model with the same 8-, 16- and 32-frame targets reached linear test errors of 0.090 for alpha and 0.328 for zeta. H-JEPA reached 0.086 and 0.233. The longer targets explain most of the improvement for alpha. The learned blocks helped most with zeta. On k-NN, the flat model matched or beat H-JEPA.

**Why avoid zoom augmentation?**

The size of the vortices is a clue to activity. More active systems tend to produce smaller vortices. Zooming would change that clue without changing the label. Rotations and flips preserve the length scale.

**Why is zeta still harder?**

Zeta controls the transition from disorder to alignment. Its effect may be easiest to detect near that transition. That’s a hypothesis we can test by plotting error against zeta.
