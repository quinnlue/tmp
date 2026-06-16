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
IMAGE_SIZE = 128


@dataclass(frozen=True)
class ImageNet100LTData:
    train_images: Tensor  # uint8 [N, C, H, W]
    train_labels: Tensor
    train_clusters: Tensor
    val_images: Tensor
    val_labels: Tensor
    test_images: Tensor
    test_labels: Tensor
    train_class_counts: Tensor
    cluster_base_masses: Tensor
    cluster_counts: Tensor
    revision: str


def cluster_base_masses(
    cluster_ids: Tensor,
    *,
    num_clusters: int = NUM_CLUSTERS,
    eps: float = 1e-12,
) -> Tensor:
    """CPU bincount cluster frequencies, with an empty-cluster floor."""
    if cluster_ids.ndim != 1 or cluster_ids.dtype != torch.long:
        raise ValueError("cluster_ids must be a one-dimensional torch.long tensor")
    if cluster_ids.numel() and (
        torch.any(cluster_ids < 0) or torch.any(cluster_ids >= num_clusters)
    ):
        raise ValueError("cluster_ids contains an invalid cluster index")
    counts = torch.bincount(cluster_ids.cpu(), minlength=num_clusters).to(torch.float32)
    masses = counts / counts.sum()
    if eps > 0.0:
        masses = torch.clamp(masses, min=eps)
        masses = masses / masses.sum()
    return masses


def load_imagenet100_lt(
    cache_dir: str | Path,
    *,
    dataset_name: str = HF_DATASET_NAME,
    revision: str = DEFAULT_REVISION,
    token: str | None = None,
    image_size: int = IMAGE_SIZE,
    num_clusters: int = NUM_CLUSTERS,
    cluster_eps: float = 1e-12,
) -> ImageNet100LTData:
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"imagenet100_lt_16k_{image_size}px_{_safe_revision(revision)}.pt"
    if cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
    else:
        payload = _build_cache_payload(
            dataset_name=dataset_name,
            revision=revision,
            token=token or os.environ.get("HF_TOKEN"),
            cache_dir=root,
            image_size=image_size,
        )
        temporary = cache.with_suffix(cache.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(cache)

    train_clusters = payload["train_clusters"].to(torch.long)
    base = cluster_base_masses(
        train_clusters, num_clusters=num_clusters, eps=cluster_eps
    )
    counts = torch.bincount(train_clusters.cpu(), minlength=num_clusters)
    return ImageNet100LTData(
        train_images=payload["train_images"].to(torch.uint8),
        train_labels=payload["train_labels"].to(torch.long),
        train_clusters=train_clusters,
        val_images=payload["val_images"].to(torch.uint8),
        val_labels=payload["val_labels"].to(torch.long),
        test_images=payload["test_images"].to(torch.uint8),
        test_labels=payload["test_labels"].to(torch.long),
        train_class_counts=torch.bincount(
            payload["train_labels"].to(torch.long).cpu(), minlength=NUM_CLASSES
        ),
        cluster_base_masses=base,
        cluster_counts=counts,
        revision=revision,
    )


def _safe_revision(revision: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in revision)


def _build_cache_payload(
    *,
    dataset_name: str,
    revision: str,
    token: str | None,
    cache_dir: Path,
    image_size: int,
) -> dict[str, Any]:
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required to build the private ImageNet-100-LT cache"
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
        if "dinov2_embedding" in split.column_names:
            split = split.remove_columns(["dinov2_embedding"])
        images, labels, clusters = _decode_split(split, image_size=image_size)
        payload[f"{prefix}_images"] = images
        payload[f"{prefix}_labels"] = labels
        if clusters is not None:
            payload[f"{prefix}_clusters"] = clusters
    if "train_clusters" not in payload:
        raise ValueError("dataset must include train split cluster_id values")
    return payload


def _decode_split(split, *, image_size: int) -> tuple[Tensor, Tensor, Tensor | None]:
    from PIL import Image as PILImage

    n = len(split)
    images = torch.empty((n, 3, image_size, image_size), dtype=torch.uint8)
    labels = torch.empty(n, dtype=torch.long)
    clusters = torch.empty(n, dtype=torch.long) if "cluster_id" in split.column_names else None
    for index, row in enumerate(split):
        image = row["image"].convert("RGB").resize(
            (image_size, image_size), PILImage.BICUBIC
        )
        array = np.asarray(image, dtype=np.uint8)
        images[index] = torch.from_numpy(array).permute(2, 0, 1)
        labels[index] = int(row["label"])
        if clusters is not None:
            clusters[index] = int(row["cluster_id"])
    return images.contiguous(), labels, clusters

