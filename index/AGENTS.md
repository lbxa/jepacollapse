# The Experiment Index

The Experiment Index acts as a store of record of all experiments, their results and tacit knowledge.

An experiment should be structured as such

```
index/
├── E001/
│   ├── E001.mdx
│   ├── results.tsv
│   ├── plot1.pdf
│   └── plot2.png
└── E002/
    ├── E002.mdx
    ├── results.tsv
    ├── plot1.pdf
    └── plot2.png
```

All assets used in the experiment documentation should be co-located in its folder.
We should strive to generate publication-grade plots and charts directly into this folder.
It'll be easier to track results when it comes time to compiling a rigoros report.

The example above is purely illustrative.

## Experiment IDs

Use one permanent ID per investigation. A screen can contain multiple configurations,
seeds and run IDs. Keep those run IDs in its results. A new investigation gets a new ID.

Start at `E001`. Among immediate subdirectories matching the regular expression
`^E[0-9]+$`, increment the largest numeric suffix by one. Use at least three
digits (`E009` → `E010`, `E999` → `E1000`).
Ignore the template and example references. Keep retired entries so IDs are never reused.
Reserve the directory with plain `mkdir`. If it already exists, recalculate before writing.

Copy [the MDX template](template/template.mdx) into the new directory. The directory,
filename stem, frontmatter `id` and heading must match, as in [E001](E001/E001.mdx).
Use only existing IDs in relations and leave `relations: []` when none apply.

## Untrained baseline

Report the **Untrained baseline** for every model and seed. Fit the same
probes on frozen step-zero features and use the same validation windows,
readout, labels and tuning grid. For a fixed-k comparison, match k as well.
Keep step zero out of checkpoint selection and the root results ledger.

Show the matched reference on every figure. Use a horizontal line for a
score history, paired marks for endpoints and a labeled step zero for
diagnostics. Keep model quality separate from time and memory axes.
Report trained minus untrained MSE for each probe. Label reconstructed
references and identify missing checkpoints. Never fill gaps in a trajectory
with a different seed. Include the source and the cost of baseline evaluation.

## Run audit

Link every W&B run directly from its results row or a run list in Evidence.
Include all seeds, failed or stopped attempts and retries with distinct IDs.
Check the links against the saved run IDs and the W&B group when available.
If a run has no W&B record, keep its ID and explain the gap. A summary link
in frontmatter alone does not provide run coverage.

## Relations

Stick to the following vocabulary for defining relations

| Relationship | Inverse | Meaning |
|---|---|---|
| `motivated_by` | `motivates` | Inspired this investigation |
| `extends` | `extended_by` | Builds upon previous work |
| `replicates` | `replicated_by` | Attempts to reproduce a finding |
| `supports` | `supported_by` | Provides corroborating evidence |
| `contradicts` | `contradicted_by` | Provides conflicting evidence |
| `invalidates` | `invalidated_by` | Establishes that a previous result is unreliable |
| `supersedes` | `superseded_by` | Replaces an earlier investigation |
| `depends_on` | `dependency_of` | Requires another experiment's findings |
| `related_to` | `related_to` | General association |

Example

```mdx
---
id: E007
name: Temporal SVReg
status: completed
outcome: supported
link: https://wandb.ai/example
description: Investigating temporal regularisation in JEPA
seeds: [42, 123, 456]

relations:
  - type: motivated_by
    experiment: E001
    reason: Poor recovery of zeta despite low prediction loss.

  - type: extends
    experiment: E003
    reason: Introduces within-trajectory regularisation.

  - type: contradicts
    experiment: E004
    reason: Higher effective rank did not improve downstream performance.

  - type: invalidates
    experiment: E006
    reason: Discovered validation data leakage.
---
```
