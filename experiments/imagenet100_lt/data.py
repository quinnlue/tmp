"""Load the canonical ImageNet-100-LT-16k dataset as frozen DINOv2 embeddings.

Unlike :mod:`experiments.imagenet100_lt_depth.data` (which decodes images and drops
the precomputed embeddings), the linear-probe study consumes the embeddings directly
and never touches the images. ``checkpoint-2`` carries, for every split, a 384-d
``dinov2_embedding`` and a 128-way ``cluster_id``; we read those plus the integer
``label`` and cache them as tensors.

The 2k balanced validation split (20/class) is the metaobjective. We partition it
deterministically into ``objective_per_class`` examples (the objective phi the
metagradient optimizes) and the remainder (a disjoint meta-validation set used only
to select the best meta-step). The 2k test split is never touched here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

HF_DATASET_NAME = "quinnlue/imagenet100-lt-16k"
DEFAULT_REVISION = "checkpoint-2"
NUM_CLASSES = 100
NUM_CLUSTERS = 128
EMBEDDING_DIM = 384
VAL_PER_CLASS = 20
PARTITION_SEED = 5678  # fixed: the val objective/meta-val split is independent of the run seed

# Long-tail tier thresholds on the train per-class count (ImageNet-LT convention).
TIER_MANY_MIN = 100  # many: > 100 train images
TIER_FEW_MAX = 20  # few: < 20 train images (medium is the band in between)


@dataclass(frozen=True)
class LinearProbeData:
    """Frozen-embedding view of ImageNet-100-LT-16k for linear-probe MGD."""

    train_emb: Tensor  # [N, 384] float32
    train_labels: Tensor  # [N] long
    train_clusters: Tensor  # [N] long, 0..127
    val_emb: Tensor  # [V, 384] float32
    val_labels: Tensor  # [V] long
    test_emb: Tensor  # [T, 384] float32
    test_labels: Tensor  # [T] long
    objective_indices: Tensor  # into val_*, objective_per_class per class
    meta_val_indices: Tensor  # into val_*, disjoint from objective_indices
    train_class_counts: Tensor  # [100] long
    cluster_counts: Tensor  # [128] long
    num_classes: int
    num_clusters: int
    embedding_dim: int
    objective_per_class: int
    revision: str


def class_base_masses(labels: Tensor, *, num_classes: int = NUM_CLASSES) -> Tensor:
    """Per-class frequencies over ``labels`` (sums to one, every class present)."""
    counts = torch.bincount(labels.cpu(), minlength=num_classes).to(torch.float32)
    if torch.any(counts <= 0):
        raise ValueError("every class must appear in the training split")
    return counts / counts.sum()


def cluster_base_masses(
    cluster_ids: Tensor, *, num_clusters: int = NUM_CLUSTERS, eps: float = 1e-12
) -> Tensor:
    """Cluster frequencies with an empty-cluster floor (matches the depth loader)."""
    counts = torch.bincount(cluster_ids.cpu(), minlength=num_clusters).to(torch.float32)
    masses = counts / counts.sum()
    if eps > 0.0:
        masses = torch.clamp(masses, min=eps)
        masses = masses / masses.sum()
    return masses


def class_tier_masks(
    train_class_counts: Tensor,
    *,
    many_min: int = TIER_MANY_MIN,
    few_max: int = TIER_FEW_MAX,
) -> dict[str, Tensor]:
    """Boolean per-class masks for the many/medium/few long-tail tiers."""
    counts = train_class_counts.cpu()
    many = counts > many_min
    few = counts < few_max
    medium = ~many & ~few
    return {"many": many, "medium": medium, "few": few}


def _partition_val(
    val_labels: Tensor,
    *,
    objective_per_class: int,
    num_classes: int,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Deterministic per-class split of the val indices into objective + meta-val."""
    rng = np.random.default_rng(seed)
    labels = val_labels.cpu().numpy()
    objective: list[int] = []
    meta_val: list[int] = []
    for class_id in range(num_classes):
        idx = np.where(labels == class_id)[0]
        if idx.size <= objective_per_class:
            raise ValueError(
                f"class {class_id} has only {idx.size} val examples; "
                f"need more than objective_per_class={objective_per_class}"
            )
        perm = rng.permutation(idx)
        objective.extend(int(i) for i in perm[:objective_per_class])
        meta_val.extend(int(i) for i in perm[objective_per_class:])
    objective_t = torch.tensor(sorted(objective), dtype=torch.long)
    meta_val_t = torch.tensor(sorted(meta_val), dtype=torch.long)
    return objective_t, meta_val_t


def load_linear_probe_data(
    cache_dir: str | Path,
    *,
    dataset_name: str = HF_DATASET_NAME,
    revision: str = DEFAULT_REVISION,
    token: str | None = None,
    objective_per_class: int = 10,
    num_classes: int = NUM_CLASSES,
    num_clusters: int = NUM_CLUSTERS,
) -> LinearProbeData:
    """Return the cached embedding view, downloading + caching on first use."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"in100lt_emb_{_safe_revision(revision)}.pt"
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
    else:
        payload = _build_cache_payload(
            dataset_name=dataset_name,
            revision=revision,
            token=token or os.environ.get("HF_TOKEN"),
            cache_dir=root,
        )
        temporary = cache.with_suffix(cache.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(cache)

    train_labels = payload["train_labels"].to(torch.long)
    train_clusters = payload["train_clusters"].to(torch.long)
    val_labels = payload["val_labels"].to(torch.long)
    objective_indices, meta_val_indices = _partition_val(
        val_labels,
        objective_per_class=objective_per_class,
        num_classes=num_classes,
        seed=PARTITION_SEED,
    )
    return LinearProbeData(
        train_emb=payload["train_emb"].to(torch.float32),
        train_labels=train_labels,
        train_clusters=train_clusters,
        val_emb=payload["val_emb"].to(torch.float32),
        val_labels=val_labels,
        test_emb=payload["test_emb"].to(torch.float32),
        test_labels=payload["test_labels"].to(torch.long),
        objective_indices=objective_indices,
        meta_val_indices=meta_val_indices,
        train_class_counts=torch.bincount(train_labels, minlength=num_classes),
        cluster_counts=torch.bincount(train_clusters, minlength=num_clusters),
        num_classes=num_classes,
        num_clusters=num_clusters,
        embedding_dim=int(payload["train_emb"].shape[1]),
        objective_per_class=objective_per_class,
        revision=revision,
    )


def _safe_revision(revision: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in revision)


def _build_cache_payload(
    *, dataset_name: str, revision: str, token: str | None, cache_dir: Path
) -> dict[str, Any]:
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required to download the private ImageNet-100-LT-16k dataset"
        )
    from datasets import load_dataset

    dataset = load_dataset(
        dataset_name,
        revision=revision,
        token=token,
        cache_dir=str(cache_dir / "hf"),
    )
    payload: dict[str, Any] = {}
    split_map = {"train": "train", "validation": "val", "test": "test"}
    for split_name, prefix in split_map.items():
        split = dataset[split_name]
        if "dinov2_embedding" not in split.column_names:
            raise ValueError(
                f"split {split_name!r} lacks dinov2_embedding; "
                f"use revision='checkpoint-2'"
            )
        split = split.with_format("numpy")
        emb = np.asarray(split["dinov2_embedding"], dtype=np.float32)
        if emb.ndim != 2 or emb.shape[1] != EMBEDDING_DIM:
            raise ValueError(f"unexpected embedding shape {emb.shape} for {split_name}")
        payload[f"{prefix}_emb"] = torch.from_numpy(emb).contiguous()
        payload[f"{prefix}_labels"] = torch.from_numpy(
            np.asarray(split["label"], dtype=np.int64)
        )
        if "cluster_id" in split.column_names:
            payload[f"{prefix}_clusters"] = torch.from_numpy(
                np.asarray(split["cluster_id"], dtype=np.int64)
            )
    if "train_clusters" not in payload:
        raise ValueError("train split must include cluster_id values")
    return payload
