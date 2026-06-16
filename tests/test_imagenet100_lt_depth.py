from __future__ import annotations

import pytest
import torch

from experiments.imagenet100_lt_depth import depth_sweep as mgd
from experiments.imagenet100_lt_depth.data import cluster_base_masses
from experiments.imagenet100_lt_depth import distances
from model import ViTConfig, VisionTransformerClassifier
from weighting import weighted_example_loss


def _materialized(images, labels, clusters) -> mgd.Materialized:
    counts = torch.bincount(labels, minlength=int(labels.max()) + 1)
    base = cluster_base_masses(
        clusters, num_clusters=int(clusters.max().item()) + 1, eps=0.0
    )
    cluster_counts = torch.bincount(clusters.cpu(), minlength=base.numel())
    return mgd.Materialized(
        train_images=images,
        train_labels=labels,
        train_clusters=clusters,
        val_images=images,
        val_labels=labels,
        test_images=images,
        test_labels=labels,
        train_counts=counts,
        cluster_base_masses=base,
        cluster_counts=cluster_counts,
    )


def test_per_cluster_build_spec_uses_cluster_frequencies() -> None:
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    clusters = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3], dtype=torch.long)
    base = cluster_base_masses(clusters, num_clusters=4, eps=0.0)

    spec = mgd.build_spec(labels, clusters, base, num_classes=4)

    assert spec.num_groups == 4
    torch.testing.assert_close(spec.base_group_masses.sum(), torch.tensor(1.0))
    expected = torch.bincount(clusters.cpu(), minlength=4).float() / clusters.numel()
    torch.testing.assert_close(spec.base_group_masses.cpu(), expected)
    assert torch.equal(spec.group_ids, clusters)


def test_zero_z_recovers_unweighted_loss_for_cluster_base() -> None:
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    clusters = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3], dtype=torch.long)
    base = cluster_base_masses(clusters, num_clusters=4, eps=0.0)
    spec = mgd.build_spec(labels, clusters, base, num_classes=4)
    per_example_loss = torch.tensor([1.0, 2.0, 0.5, 3.0, 0.2, 1.5, 0.8, 2.2])

    z = torch.zeros(spec.num_groups)
    effective = mgd.effective_group_logits(z, spec.base_group_masses, temperature=1.0)
    weighted = weighted_example_loss(
        per_example_loss, effective, spec.group_ids, spec.base_group_masses, 1.0
    )

    torch.testing.assert_close(weighted, per_example_loss.mean(), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(
        mgd.effective_group_masses(z, spec.base_group_masses, 1.0),
        spec.base_group_masses,
        atol=1e-6,
        rtol=0.0,
    )


def test_cluster_base_masses_are_cpu_bincount_over_n() -> None:
    clusters = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3], dtype=torch.long)

    masses = cluster_base_masses(clusters, num_clusters=4, eps=0.0)

    expected = torch.bincount(clusters.cpu(), minlength=4).float() / clusters.numel()
    torch.testing.assert_close(masses, expected)


def test_search_smoke_records_depth_artifact_fields() -> None:
    generator = torch.Generator().manual_seed(0)
    n_pool = 16
    labels = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    clusters = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    images = torch.randint(
        0, 256, (n_pool, 3, 32, 32), dtype=torch.uint8, generator=generator
    )
    data = _materialized(images, labels, clusters)
    model = VisionTransformerClassifier(
        ViTConfig(
            image_size=32,
            patch_size=16,
            encoder_dim=16,
            encoder_depth=1,
            encoder_heads=2,
            mlp_ratio=1.0,
            num_classes=4,
            final_logit_scale=10.0,
        )
    )
    config = mgd.Config(
        seed=0,
        batch_size=8,
        eval_batch_size=8,
        meta_steps=1,
        inner_lr=1e-3,
        weight_decay=0.0,
        temperature=1.0,
        outer_step_kl=1e-3,
        branching_factor=2,
    )
    spec = mgd.build_spec(labels, clusters, data.cluster_base_masses, num_classes=4)

    try:
        result = mgd.run_search_at_depth(
            config,
            spec,
            data,
            depth_epochs=1,
            device=torch.device("cpu"),
            model=model,
        )
    finally:
        torch.use_deterministic_algorithms(False)

    assert result["depth_epochs"] == 1
    assert result["inner_steps"] == 2
    assert len(result["history"]) == config.meta_steps + 1
    assert len(result["z_trajectory"]) == config.meta_steps + 1
    assert len(result["gradient_trajectory"]) == config.meta_steps + 1
    assert result["selected_step"] == config.meta_steps
    assert 0 <= result["min_val_ce_step"] <= config.meta_steps
    assert torch.isfinite(torch.tensor(result["history"][0]["objective_ce"]))
    assert torch.isfinite(torch.tensor(result["history"][0]["gradient_norm"]))
    assert result["history"][0]["gradient_norm"] > 0.0
    assert torch.isfinite(torch.tensor(result["metagradient_at_z0"])).all()
    multipliers = torch.tensor(result["selected_multipliers"])
    assert multipliers.numel() == n_pool
    assert torch.all(multipliers > 0)
    assert torch.isfinite(multipliers).all()


def test_distance_metrics_are_symmetric_and_bounded() -> None:
    p = torch.tensor([0.5, 0.25, 0.25])
    q = torch.tensor([0.25, 0.5, 0.25])

    assert distances.symmetric_kl(p, p) == 0.0
    assert distances.total_variation(p, p) == 0.0
    assert distances.hellinger(p, p) == 0.0
    assert distances.cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert distances.symmetric_kl(p, q) == distances.symmetric_kl(q, p)
    assert distances.symmetric_kl(p, q) > 0.0
    assert 0.0 <= distances.total_variation(p, q) <= 1.0
    assert 0.0 <= distances.hellinger(p, q) <= 1.0


def test_fp64_search_runs_and_is_finite() -> None:
    generator = torch.Generator().manual_seed(0)
    n_pool = 16
    labels = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    clusters = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    images = torch.randint(
        0, 256, (n_pool, 3, 32, 32), dtype=torch.uint8, generator=generator
    )
    data = _materialized(images, labels, clusters)
    model = VisionTransformerClassifier(
        ViTConfig(
            image_size=32,
            patch_size=16,
            encoder_dim=16,
            encoder_depth=1,
            encoder_heads=2,
            mlp_ratio=1.0,
            num_classes=4,
            final_logit_scale=10.0,
        )
    )
    config = mgd.Config(
        seed=0,
        batch_size=8,
        eval_batch_size=8,
        meta_steps=1,
        inner_lr=1e-3,
        weight_decay=0.0,
        temperature=1.0,
        outer_step_kl=1e-3,
        branching_factor=2,
        search_dtype="fp64",
    )
    spec = mgd.build_spec(labels, clusters, data.cluster_base_masses, num_classes=4)

    try:
        result = mgd.run_search_at_depth(
            config, spec, data, depth_epochs=1, device=torch.device("cpu"), model=model
        )
    finally:
        torch.use_deterministic_algorithms(False)

    assert result["search_dtype"] == "fp64"
    assert torch.isfinite(torch.tensor(result["metagradient_at_z0"])).all()
    assert torch.isfinite(torch.tensor(result["history"][0]["gradient_norm"]))
    multipliers = torch.tensor(result["selected_multipliers"])
    assert torch.all(multipliers > 0)
    assert torch.isfinite(multipliers).all()

