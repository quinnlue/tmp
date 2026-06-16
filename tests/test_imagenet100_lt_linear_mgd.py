"""CPU correctness tests for the ImageNet-100-LT linear-probe MGD driver.

All tests use synthetic embeddings so they need neither CUDA nor the private HF
dataset. They cover: the z=0 uniform identity, granularity-spec construction, the
fixed-KL outer update, the class-prior oracle, REPLAY vs store-all metagradient
agreement, and end-to-end determinism of a short MGD run.
"""
from __future__ import annotations

import pytest
import torch

from experiments.imagenet100_lt.data import (
    _partition_val,
    class_base_masses,
    class_tier_masks,
    cluster_base_masses,
)
from experiments.imagenet100_lt.linear_mgd import (
    Config,
    DeviceTensors,
    ScaledLinearHead,
    build_granularity_spec,
    build_schedule,
    class_prior_oracle_logits,
    differentiable_mean_ce,
    effective_group_masses,
    fixed_kl_signed_update,
    run_inner_trajectory,
    run_one,
)
from functional_train import SmoothAdamWConfig, initialize_train_state
from weighting import example_multipliers

CPU = torch.device("cpu")


def _synthetic_labels_clusters(n: int, num_classes: int, num_clusters: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    # Guarantee every class and cluster is represented at least once.
    labels = torch.arange(n, dtype=torch.long) % num_classes
    clusters = torch.arange(n, dtype=torch.long) % num_clusters
    perm = torch.randperm(n, generator=generator)
    return labels[perm].contiguous(), clusters[perm].contiguous()


# --------------------------------------------------------------------------- #
# Granularity specs + z = 0 identity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("granularity", ["per_class", "per_cluster", "per_example"])
def test_zero_logits_are_the_uniform_identity(granularity: str) -> None:
    labels, clusters = _synthetic_labels_clusters(60, num_classes=5, num_clusters=8)
    spec = build_granularity_spec(
        granularity, labels, clusters, num_classes=5, num_clusters=8
    )
    # base is positive and sums to one.
    assert torch.all(spec.base > 0)
    torch.testing.assert_close(spec.base.sum(), torch.tensor(1.0))
    assert spec.group_ids.min() >= 0
    assert int(spec.group_ids.max()) < spec.num_groups

    zero = torch.zeros(spec.num_groups, dtype=torch.float32)
    # effective masses at z=0 reproduce the base distribution exactly.
    torch.testing.assert_close(effective_group_masses(zero, spec.base, 1.0), spec.base)
    # every per-example multiplier is one => weighted loss == ordinary mean.
    effective = zero + torch.log(spec.base)
    multipliers = example_multipliers(effective, spec.group_ids, spec.base, 1.0)
    torch.testing.assert_close(multipliers, torch.ones_like(multipliers))


def test_group_counts_match_granularity() -> None:
    labels, clusters = _synthetic_labels_clusters(60, num_classes=5, num_clusters=8)
    assert build_granularity_spec("per_class", labels, clusters, num_classes=5, num_clusters=8).num_groups == 5
    assert build_granularity_spec("per_cluster", labels, clusters, num_classes=5, num_clusters=8).num_groups == 8
    assert build_granularity_spec("per_example", labels, clusters, num_classes=5, num_clusters=8).num_groups == 60


# --------------------------------------------------------------------------- #
# Outer update + oracle
# --------------------------------------------------------------------------- #
def test_fixed_kl_update_hits_target_and_centers() -> None:
    base = torch.tensor([0.1, 0.2, 0.3, 0.4])
    logits = torch.zeros(4, requires_grad=False)
    gradient = torch.tensor([1.0, -1.0, 0.5, -0.5])
    stats = fixed_kl_signed_update(logits, gradient, base, temperature=1.0, target_kl=1e-3)
    assert stats["distribution_kl"] == pytest.approx(1e-3, rel=1e-2)
    assert float(logits.mean().abs()) < 1e-6  # mean-centered gauge


def test_class_prior_oracle_drives_distribution_to_uniform() -> None:
    base = torch.tensor([0.05, 0.15, 0.3, 0.5])
    logits = class_prior_oracle_logits(base)
    masses = effective_group_masses(logits, base, 1.0)
    torch.testing.assert_close(masses, torch.full((4,), 0.25), atol=1e-6, rtol=0)


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def test_partition_val_is_disjoint_and_covers_every_class() -> None:
    val_labels = torch.arange(60, dtype=torch.long) % 3  # 20 per class
    objective, meta_val = _partition_val(
        val_labels, objective_per_class=10, num_classes=3, seed=5678
    )
    assert objective.numel() == 30 and meta_val.numel() == 30
    overlap = set(objective.tolist()) & set(meta_val.tolist())
    assert not overlap
    assert set(objective.tolist()) | set(meta_val.tolist()) == set(range(60))
    for class_id in range(3):
        assert int((val_labels[objective] == class_id).sum()) == 10


def test_class_tier_masks_partition_classes() -> None:
    counts = torch.tensor([150, 50, 10, 200, 5])
    masks = class_tier_masks(counts)
    assert masks["many"].tolist() == [True, False, False, True, False]
    assert masks["medium"].tolist() == [False, True, False, False, False]
    assert masks["few"].tolist() == [False, False, True, False, True]


def test_cluster_base_masses_floor_empty_clusters() -> None:
    clusters = torch.tensor([0, 0, 1, 1, 1])  # cluster 2 (of 3) empty
    masses = cluster_base_masses(clusters, num_clusters=3)
    assert torch.all(masses > 0)
    torch.testing.assert_close(masses.sum(), torch.tensor(1.0))


# --------------------------------------------------------------------------- #
# Engine: REPLAY matches store-all
# --------------------------------------------------------------------------- #
def _tensors_for(train_emb, train_labels, obj_emb, obj_labels) -> DeviceTensors:
    return DeviceTensors(
        train_emb=train_emb,
        train_labels=train_labels,
        train_labels_cpu=train_labels.cpu(),
        obj_emb=obj_emb,
        obj_labels=obj_labels,
        mval_emb=obj_emb,
        mval_labels=obj_labels,
        test_emb=obj_emb,
        test_labels=obj_labels,
    )


def test_replay_matches_store_all_metagradient() -> None:
    torch.manual_seed(0)
    n, dim, num_classes = 40, 8, 4
    train_emb = torch.randn(n, dim, dtype=torch.float64)
    train_labels = torch.arange(n, dtype=torch.long) % num_classes
    clusters = torch.arange(n, dtype=torch.long) % num_classes
    obj_emb = torch.randn(12, dim, dtype=torch.float64)
    obj_labels = torch.arange(12, dtype=torch.long) % num_classes
    spec = build_granularity_spec(
        "per_class", train_labels, clusters, num_classes=num_classes, num_clusters=num_classes
    )
    tensors = _tensors_for(train_emb, train_labels, obj_emb, obj_labels)
    schedule = build_schedule(n, batch_size=10, epochs=2, seed=0)
    optimizer = SmoothAdamWConfig(learning_rate=1e-2, eps=1e-8)

    model = ScaledLinearHead(dim, num_classes, final_logit_scale=10.0).double()
    initial_state = initialize_train_state(model)
    base = spec.base.double()

    def grad_for(backend: str) -> torch.Tensor:
        logits = torch.zeros(spec.num_groups, dtype=torch.float64, requires_grad=True)
        state = run_inner_trajectory(
            model, initial_state, tensors, schedule, spec.group_ids, base, optimizer,
            logits, temperature=1.0, branching_factor=4, backend=backend, device=CPU,
        )
        objective = differentiable_mean_ce(model, state, obj_emb, obj_labels)
        return torch.autograd.grad(objective, logits)[0]

    replay_grad = grad_for("replay")
    store_all_grad = grad_for("store_all")
    assert float(replay_grad.norm()) > 0
    torch.testing.assert_close(replay_grad, store_all_grad, rtol=1e-7, atol=1e-9)


# --------------------------------------------------------------------------- #
# End-to-end: a short MGD run on synthetic data
# --------------------------------------------------------------------------- #
def _run_config(tmp_path) -> Config:
    return Config(
        output_dir=str(tmp_path),
        final_logit_scale=10.0,
        inner_lr=1e-2,
        batch_size=10,
        inner_epochs=1,
        eval_batch_size=64,
        meta_steps=2,
        branching_factor=2,
        device="cpu",
    )


def _synthetic_run(config: Config):
    n, dim, num_classes = 40, 8, 4
    torch.manual_seed(1)
    train_emb = torch.randn(n, dim, dtype=torch.float32)
    train_labels = torch.arange(n, dtype=torch.long) % num_classes
    clusters = torch.arange(n, dtype=torch.long) % num_classes
    obj = torch.randn(16, dim, dtype=torch.float32)
    obj_labels = torch.arange(16, dtype=torch.long) % num_classes
    spec = build_granularity_spec(
        "per_class", train_labels, clusters, num_classes=num_classes, num_clusters=num_classes
    )
    tensors = _tensors_for(train_emb, train_labels, obj, obj_labels)
    schedule = build_schedule(n, config.batch_size, config.inner_epochs, config.seed + 1)
    return run_one(
        config, tensors, spec, schedule, CPU,
        label="per_class", meta_steps=config.meta_steps, num_classes=num_classes,
    )


def test_run_one_smoke_and_step0_invariants(tmp_path) -> None:
    config = _run_config(tmp_path)
    result = _synthetic_run(config)
    assert len(result["history"]) == config.meta_steps + 1
    assert 0 <= result["selected_step"] <= config.meta_steps
    # at z=0 (step 0) every example weight is 1 -> ESS equals the pool size.
    assert result["history"][0]["diagnostics"]["ess_examples"] == pytest.approx(40.0, rel=1e-4)
    # the outer update actually moved the induced distribution by ~the target KL.
    assert result["history"][0]["update"]["distribution_kl"] > 0
    assert (tmp_path / "weights_per_class.pt").exists()


def test_run_one_is_deterministic(tmp_path) -> None:
    first = _synthetic_run(_run_config(tmp_path / "a"))
    second = _synthetic_run(_run_config(tmp_path / "b"))
    first_ce = [record["objective_ce"] for record in first["history"]]
    second_ce = [record["objective_ce"] for record in second["history"]]
    assert first_ce == second_ce
    assert first["selected_step"] == second["selected_step"]
