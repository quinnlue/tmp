# Linear-probe MGD curation on ImageNet-100-LT-16k, and transfer to from-scratch ViT-Tiny

> Part of the consolidated metagradient data-curation research. See [README.md](README.md) for the overview and cross-experiment synthesis.

## Question/Goal

Two questions, run as two stages on the canonical `quinnlue/imagenet100-lt-16k`
dataset (`checkpoint-2`):

1. **Stage 1 — search.** Train a linear map (a single `nn.Linear` classifier) on the
   frozen DINOv2-small embeddings of the long-tail train pool, with per-group
   training-data weights learned by metagradient descent (MGD) against a balanced
   validation objective. Measure the held-out test result for each weighting
   granularity (per-class / per-cluster / per-example) against an unweighted baseline
   and a static class-balancing reference.
2. **Stage 2 — transfer.** Take the per-example training-data weights learned in
   Stage 1 and use them to weight the loss of a ViT-Tiny trained **from scratch on the
   images**, under an otherwise fixed recipe. Measure the held-out test result for
   each weighting against the unweighted recipe.

Both stages use the shared engine described in
[01-metagradient-engine.md](01-metagradient-engine.md). Stage 1 is the
frozen-backbone setting of [06-mgd-granularity-imagenetlt.md](06-mgd-granularity-imagenetlt.md);
Stage 2 is the full-recipe re-evaluation pattern of
[07-mgd-granularity-cifar100lt-vit.md](07-mgd-granularity-cifar100lt-vit.md).

## Setup

### Dataset

`quinnlue/imagenet100-lt-16k`, revision `checkpoint-2` (built by
`experiments/imagenet100_lt_canonical/`). 100 classes.

- **Train:** 16,000 long-tail images (exponential profile, imbalance factor 100;
  per-class count min 7, max 735). Carries a baked-in 384-d `dinov2_embedding`
  (`facebook/dinov2-small`, `last_hidden_state[:,0]`) and a 128-way `cluster_id`
  (spherical k-means fit on train).
- **Validation:** 2,000 images (20/class). Partitioned deterministically per class
  into **10/class = 1,000 objective** images (the metaobjective φ) and **10/class =
  1,000 meta-validation** images (used only for meta-step selection).
- **Test:** 2,000 images (20/class), untouched until final reporting.

### Stage 1 routine and metaparameter

- **Routine A(z):** `ScaledLinearHead(384 → 100)` (a single linear layer; logits
  divided by 10). Inner optimizer: functional Smooth AdamW (lr 1e-2, betas
  (0.9, 0.999), eps 1e-8, weight decay 0), batch 512, 12 inner epochs over the 16,000
  embeddings = **384 inner steps**, fixed seeded batch order.
- **Objective φ:** mean cross-entropy over the 1,000 objective embeddings (a balanced
  set, so mean CE = balanced CE).
- **Granularity (the only variable),** via `effective_group_logits = z + T·log(base)`
  (so `z = 0` reproduces unweighted training for every granularity, temperature
  `T = 1`):
  - `per_class` — 100 groups, `base` = per-class train frequencies.
  - `per_cluster` — 128 groups, `base` = per-cluster train frequencies.
  - `per_example` — 16,000 groups, `base` = uniform `1/16000`.
- **Outer loop:** exact first-order REPLAY metagradient `∂φ/∂z` (branching factor 8),
  followed by a fixed-KL signed update (direction `−sign(g)`, step scaled by bisection
  to a KL move of 1e-3 in the induced group distribution), 100 meta-steps. fp32 with
  TF32 off; `configure_replay_determinism(seed=0, tf32=False)`.
- **Selection:** the meta-step with minimum balanced meta-validation CE.
- **References:** `uniform` (`z = 0`) and a static **class-prior oracle** (per-class
  logits that make the effective per-class training distribution uniform).

### Stage 2 recipe (from-scratch ViT-Tiny)

- **Model:** `VisionTransformerClassifier` — image 128, patch 16, dim 192, depth 12,
  3 heads, MLP ratio 4, mean pooling, pre-norm, GELU, logits ÷10 (~5.37M params).
  Built by `experiments/imagenet100_lt_depth/recipe.py:build_model`.
- **Optimizer/recipe:** torch AdamW, peak LR 1e-3, weight decay 0.05, 75 epochs,
  batch 256, 10% linear warmup + cosine decay, AMP fp16, augmentation = random
  horizontal flip + reflect-padded (pad 16) random crop, ImageNet mean/std
  normalization, seed 0.
- **Weighting:** the per-example multipliers from the Stage-1 selected step (one per
  train image) multiply the per-example cross-entropy:
  `loss = (per_example_CE · w[batch]).mean()`. The `uniform` arm uses unweighted CE.
  All five arms share the same seed, initialization, data order, and augmentation; only
  the per-example weights differ.
- **Selection:** the epoch with maximum balanced validation accuracy; test reported at
  that epoch.

### Metric and weight definitions

- **balanced CE / balanced accuracy:** the mean over classes of the per-class mean CE
  / per-class accuracy.
- **Tiers:** `many` = classes with >100 train images, `medium` = 20–100, `few` = <20.
- **Per-example multiplier** `w_i = m[g(i)] / base[g(i)]`, where `m` is the
  softmax over groups at the selected `z`. By construction `mean_i(w_i) = 1`.
- **ESS (effective sample size)** `= (Σ_i w_i)² / Σ_i w_i²` over the 16,000 train
  multipliers; **within-class ESS** is the mean over classes of the ESS computed within
  each class.
- **% of oracle gain** `= (CE_uniform − CE_method) / (CE_uniform − CE_oracle)`, on test
  balanced CE.

## Method

**Stage 1.** For each granularity, run the 100-step MGD search; record per meta-step
the objective CE, meta-validation and test balanced metrics, the induced-distribution
entropy and ESS, and the outer-update KL. Select the min-meta-val-CE step and save the
per-example multipliers at that step. The `uniform` and `class_prior_oracle` references
are run at `meta_steps = 0`.

**Stage 2.** Load the Stage-1 per-example multipliers (alignment to the image pool is
asserted: the `per_class` group ids equal the image-pool labels and the `per_cluster`
group ids equal the image-pool cluster ids). For each of the five weightings, train the
ViT-Tiny recipe from scratch and report best-val-epoch test metrics.

## Results

### Stage 1 — frozen linear-probe MGD (test at the selected meta-step)

| Method | Groups | Sel. step | Test bal CE | ΔCE vs uniform | % oracle | Test bal acc | Many | Medium | Few | ESS | Entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 100 | 0 | 0.5474 | +0.0000 | 0.0% | 85.95 | 94.65 | 84.00 | 72.05 | 16000 | 4.010 |
| class-prior oracle | 100 | 0 | 0.4207 | +0.1267 | 100.0% | 89.00 | 94.07 | 87.57 | 81.36 | 3259 | 4.605 |
| per_class | 100 | 88 | 0.3907 | +0.1567 | 123.7% | 89.75 | 92.67 | 89.00 | 85.23 | 1306 | 3.930 |
| per_cluster | 128 | 97 | 0.5191 | +0.0283 | 22.3% | 85.75 | 93.72 | 84.29 | 72.50 | 3734 | 3.789 |
| per_example | 16000 | 89 | 0.4126 | +0.1348 | 106.4% | 89.40 | 93.49 | 89.00 | 82.05 | 1712 | 7.826 |

ΔCE vs uniform is positive when test balanced CE is below the uniform baseline (0.5474).

### Stage 1 — MGD search trajectory summary (balanced meta-validation CE)

| Granularity | Groups | Selected step | Meta-val CE (start → selected) | Selected ESS | Within-class ESS |
|---|---:|---:|---|---:|---:|
| per_class | 100 | 88/100 | 0.5548 → 0.4176 | 1306 | 160.0 |
| per_cluster | 128 | 97/100 | 0.5548 → 0.5377 | 3734 | 83.0 |
| per_example | 16000 | 89/100 | 0.5548 → 0.4363 | 1712 | 22.4 |

### Stage 2 — from-scratch ViT-Tiny under the Stage-1 weights (test at best-val epoch)

| Weighting | Val bal acc | Test bal acc | ΔAcc vs uniform | Test bal CE | Many | Medium | Few | Best epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform | 19.50 | 19.30 | +0.00 | 4.1583 | 35.00 | 11.86 | 0.45 | 41 |
| oracle | 13.25 | 13.65 | −5.65 | 4.0386 | 14.88 | 15.71 | 7.95 | 64 |
| per_class | 5.40 | 6.10 | −13.20 | 4.9975 | 5.47 | 7.71 | 4.77 | 56 |
| per_cluster | 7.90 | 7.75 | −11.55 | 4.8675 | 13.49 | 5.57 | 0.00 | 62 |
| per_example | 6.60 | 6.30 | −13.00 | 4.8522 | 12.09 | 3.00 | 0.23 | 65 |

ΔAcc vs uniform is in balanced-test-accuracy points relative to the uniform recipe (19.30).

## Observations

These are direct readouts of the tables above.

1. **Stage 1.** Relative to uniform (test balanced CE 0.5474, accuracy 85.95%):
   per_class reached 0.3907 / 89.75% (ΔCE +0.1567, 123.7% of the oracle gain),
   per_example 0.4126 / 89.40% (+0.1348, 106.4%), per_cluster 0.5191 / 85.75%
   (+0.0283, 22.3%). The static class-prior oracle reached 0.4207 / 89.00% (+0.1267,
   defined as 100%). per_class and per_example had a lower test balanced CE than the
   oracle; per_cluster did not.
2. **Stage 1 selected steps and structure.** per_class selected step 88/100
   (ESS 1306), per_example 89/100 (ESS 1712), per_cluster 97/100 (ESS 3734). All
   started from the same meta-validation balanced CE (0.5548); the selected
   meta-validation CE was 0.4176 (per_class), 0.4363 (per_example), 0.5377
   (per_cluster). per_example within-class ESS was 22.4.
3. **Stage 1 tiers.** Few-shot test accuracy was 72.05 (uniform), 81.36 (oracle),
   85.23 (per_class), 82.05 (per_example), 72.50 (per_cluster). Many-shot test
   accuracy was 94.65 (uniform), 94.07 (oracle), 92.67 (per_class), 93.49
   (per_example), 93.72 (per_cluster).
4. **Stage 2.** The uniform recipe reached test balanced accuracy 19.30%. Every
   weighted arm was below it: oracle 13.65% (−5.65), per_cluster 7.75% (−11.55),
   per_example 6.30% (−13.00), per_class 6.10% (−13.20). Test balanced CE was 4.1583
   (uniform), 4.0386 (oracle), 4.8522 (per_example), 4.8675 (per_cluster), 4.9975
   (per_class).
5. **Stage 2 tiers.** Relative to uniform (many/medium/few = 35.00/11.86/0.45), the
   oracle was 14.88/15.71/7.95; per_cluster 13.49/5.57/0.00; per_example
   12.09/3.00/0.23; per_class 5.47/7.71/4.77.
6. **Cross-stage.** The Stage-1 ordering by test balanced CE was
   per_class < per_example < oracle < per_cluster < uniform. The Stage-2 ordering by
   test balanced accuracy was uniform > oracle > per_cluster > per_example > per_class.

## Reproduction

Environment: vast.ai **Tesla T4** (15 GB), torch 2.12.0+cu126, interpreter
`/venv/main/bin/python`. Stage 1 ran ~5 min per granularity; Stage 2 ran ~8 s/epoch
(~13 min per arm). `HF_TOKEN` (read) is required to download the private dataset.

```bash
# Stage 1 — frozen linear-probe MGD search + controls + report
python -m experiments.imagenet100_lt.linear_mgd --phase baseline
python -m experiments.imagenet100_lt.linear_mgd --phase search \
  --granularities per_class,per_cluster,per_example --meta-steps 100
python -m experiments.imagenet100_lt.render

# Stage 2 — transfer to from-scratch ViT-Tiny
python -m experiments.imagenet100_lt.transfer_train --epochs 75 \
  --weightings uniform,oracle,per_class,per_cluster,per_example
python -m experiments.imagenet100_lt.transfer_train --phase report
```

Code: `experiments/imagenet100_lt/{data.py, linear_mgd.py, render.py, transfer_train.py}`,
reusing the engine (`weighting.py`, `functional_train.py`, `recursive_replay.py`,
`determinism.py`) and the depth recipe
(`experiments/imagenet100_lt_depth/{data.py, recipe.py}`). Tests:
`tests/test_imagenet100_lt_linear_mgd.py` (12 CPU tests).

Artifacts:
- `artifacts/imagenet100_lt_linear_mgd/{baseline.json, search_<g>.json, report.md,
  report.json, report.png, weights_<arm>.pt}` — Stage 1, including the learned
  per-example multipliers per arm.
- `artifacts/imagenet100_lt_transfer/{reeval_<arm>.json, transfer_report.md}` —
  Stage 2.

## Gotchas

- Stage 1 uses `configure_replay_determinism(tf32=False)` (enables
  `use_deterministic_algorithms(True)`). Per-class/cluster reductions
  (`bincount`/`scatter_add`) are performed on CPU so they do not raise on CUDA.
- The DINOv2 embeddings and `cluster_id` are read directly from `checkpoint-2` for all
  splits; no embedding extraction or re-clustering is performed. The frozen-embedding
  inner stream is identical across REPLAY replays, so only `z` varies.
- Stage 2 places the image/label tensors on the GPU before training (the recipe builds
  its shuffle permutation on-device).
- Per-example multiplier ordering is asserted against the image pool via the
  per_class/per_cluster group-id maps before Stage-2 training.
- The T4 used here had no persistent volume; the dataset cache and artifacts were copied
  off-box after each run.

## Source documents

- `experiments/imagenet100_lt/{data.py, linear_mgd.py, render.py, transfer_train.py}`
- `artifacts/imagenet100_lt_linear_mgd/report.{md,json}`,
  `artifacts/imagenet100_lt_transfer/transfer_report.md`
