# MGD Inner-Depth on ImageNet-100-LT / ViT-Tiny: the metagradient explodes with unroll length

> Part of the consolidated metagradient data-curation research. See [README.md](README.md)
> for the overview and cross-experiment synthesis. Builds on the engine
> ([01-metagradient-engine.md](01-metagradient-engine.md)), the per-cluster capstone
> ([07-mgd-granularity-cifar100lt-vit.md](07-mgd-granularity-cifar100lt-vit.md)), and the
> canonical dataset ([06-mgd-granularity-imagenetlt.md](06-mgd-granularity-imagenetlt.md)).

## Question / Goal

Holding the weighting basis fixed (per-cluster, 128 precomputed clusters), **how short can
the inner REPLAY horizon be and still yield a meaningful per-cluster metagradient — and how
does the learned cluster distribution change with depth?** The independent variable is the
inner training depth (epochs); everything else is fixed (model, base masses, batch schedule,
meta-objective, `meta_steps=10`, `outer_step_kl=1e-3`).

## Setup

- **Dataset:** `quinnlue/imagenet100-lt-16k` `@checkpoint-2` — 16k long-tail train (IF=100),
  2k balanced val, 2k balanced test, 100 classes, with the dataset's own 128-way DINOv2
  spherical-kmeans `cluster_id` used directly as the per-cluster basis.
- **Model:** meta-smooth ViT-Tiny at **128px / patch 16** (64 tokens): encoder dim 192,
  depth 12, 3 heads, MLP ratio 4, mean pooling, pre-norm, GELU, **final logits ÷10**.
- **Meta-objective φ:** mean cross-entropy over the full 2k validation split (balanced ⇒ mean
  CE = balanced CE).
- **Search:** fp32 + `configure_replay_determinism(tf32=False)`, fixed seeded batch schedule,
  no augmentation, functional Smooth-AdamW (peak LR 1e-3, weight decay 0.05, cosine+warmup),
  `meta_steps=10`, fixed signed-KL outer step (`target_kl=1e-3`), `branching_factor=4`. The
  metagradient uses a **chunked VJP**: accumulate ∂φ/∂θ over validation chunks, then a single
  REPLAY backward into `z` (keeps a 2k-image objective within 16 GB). Canonical learned
  distribution = the final meta-step `z`; the min-val-CE step is also recorded.
- **Recipe (baseline + reeval):** fp16 + GradScaler (these are V100-SXM2-16GB, compute cap 7.0
  — no bf16 tensor cores), augmented, 150 epochs.
- **Uniform baseline (150 ep):** best epoch 103, **val bal 21.25% / test bal 20.60%**
  (many/medium/few = 34.8 / 15.1 / 1.6). Convergence is slow on 16k images: ~8% @ep12,
  16.5% @ep32, plateau ~21% by ~ep75.
- **Depths:** the data-driven geometric rule (½·final-accuracy floor) selected `{18, 32}`;
  `{9, 64}` were added by request. Final intended set `{9, 18, 32, 64}`; **depth-64 was
  aborted** once its metagradient was confirmed NaN (see below) to save ~4 GPU-hours.

## Results — metagradient health is the headline

`grad@z0` is the L2 norm of ∂φ/∂z at z=0; `max‖grad‖` is the largest norm over the 10
meta-steps. `reeval` is balanced test accuracy under the full 150-epoch recipe with the
learned per-example multipliers.

| Depth | Inner steps | grad@z0 ‖·‖ | max ‖grad‖ | metagrad finite | z moved (L2) | reeval test-bal |
|---:|---:|---:|---:|:--:|---:|---:|
| uniform | — | — | — | — | — | **20.60** |
| 9 | 567 | 1.41e4 | 1.41e4 | yes | 1.66 | 20.10 |
| 18 | 1134 | 2.62e12 | **1.28e18** | yes | 1.42 | 19.50 |
| 32 | 2016 | **NaN** | NaN | **NO (z frozen)** | 0.00 | 20.60 (= baseline) |
| 64 | 4032 | NaN (aborted) | — | NO | 0.00 | (= baseline) |

## Findings

1. **The metagradient explodes ~exponentially with the unroll length.** ‖∂φ/∂z‖ at z=0 grows
   from ~1.4e4 (9 ep) to ~2.6e12 (18 ep, peaking 1.3e18 across meta-steps) and then
   **overflows fp32 to NaN by 32 ep**. This is the classic exploding-gradient pathology of
   differentiating through many optimization steps: the product of ~T per-step Jacobians has
   spectral radius > 1 for this inner trajectory.
2. **NaN ⇒ degenerate curation.** Once the metagradient is NaN, the sign-based outer update
   freezes `z` (it never leaves the base distribution; ESS stays ~uniform), so depth-32 (and
   depth-64) reeval is **bit-identical to the uniform baseline** (20.60%).
3. **Where finite, the direction is unstable across depths.** cos(grad@z0 at d9, grad@z0 at
   d18) ≈ **−0.25** and the learned-deviation cosine ≈ −0.06 — the short-horizon metagradient
   points in essentially unrelated directions at 9 vs 18 epochs. It is dominated by the
   chaotic tail of the unroll, not a consistent curation signal.
4. **No depth beats uniform.** Reevals: d9 20.10, d18 19.50, d32 20.60 vs baseline 20.60.
   (d18 is *worse* because the controlled "final meta-step" canonical kept an unhelpful move;
   its min-val-CE step was 0 — i.e. the start, = baseline.)
5. **Contrast with CIFAR100-LT (research [07]).** There the per-cluster metagradient norms
   were ~**1e-2** and curation gave **+1.3%**. Here they are **1e4–1e18**: the ViT-Tiny inner
   dynamics at 128px on 16k images are *non-contractive*, so naive unrolled differentiation is
   numerically unstable in a way the smaller CIFAR setting was not.

## Conclusion

For this problem the **usable (finite) metagradient horizon is very short (≤ ~18 epochs)**, and
even there the per-cluster signal is too noisy/inconsistent to improve the balanced objective.
Naive unrolled MGD does **not** scale in depth here. Obtaining stable *deep* metagradients would
require a variance-reduced / normalized estimator (truncated BPTT, ES/PES-style smoothing, or
implicit differentiation at the inner optimum), per-step gradient normalization inside the
unroll, a smaller inner learning rate, or stronger metasmoothing of the backbone — i.e. the
answer to "how short can MGD be" is, on this dataset, "short is *required*, and short is not yet
enough."

## Gotchas

- The "convergence-to-deepest" table in `distances.json` is **vacuous** here because the
  deepest computed depth (32) is degenerate (NaN gradient, z frozen at base); the only
  informative cross-depth comparison is the d9–d18 pair. `cosine_similarity` returns NaN for
  any non-finite (degenerate) vector rather than a misleading 0/1.
- Search is fp32/deterministic (`scatter_add`/`bincount` on CPU); the recipe is fp16 (no bf16
  on V100). `final_logit_scale=10` and Smooth-AdamW (eps inside sqrt) did not tame the
  explosion at these depths.

## Reproduction

Code: `experiments/imagenet100_lt_depth/{data,recipe,depth_sweep,distances,render,upload_results}.py`,
node orchestration `run_node.sh` / `run_extra_depths.sh`, tests
`tests/test_imagenet100_lt_depth.py`. Reuses `recursive_replay.py`, `functional_train.py`,
`weighting.py`, `determinism.py`, `model.py`. Branch `imagenet100-lt-depth-mgd`.

```bash
python -m experiments.imagenet100_lt_depth.depth_sweep --phase baseline --epochs 150
python -m experiments.imagenet100_lt_depth.depth_sweep --phase search  --depths 9,18,32 --meta-steps 10
python -m experiments.imagenet100_lt_depth.depth_sweep --phase reeval  --depths 9,18,32 --epochs 150
python -m experiments.imagenet100_lt_depth.distances && python -m experiments.imagenet100_lt_depth.render
```

Artifacts: `artifacts/imagenet100_lt_depth/{baseline,search_depth_<d>,reeval_depth_<d>,distances,report}.{json,md}`
+ `convergence.png`; mirrored to HF `quinnlue/imagenet100-lt-16k-depth-mgd`.
