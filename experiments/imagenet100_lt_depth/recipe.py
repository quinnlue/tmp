from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from experiments.cifar100_lt.vit_scale_sweep import (
    configure_training,
    learning_rate_at_step,
    save_json,
)
from model import ViTConfig, VisionTransformerClassifier

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class FullRecipeConfig:
    seed: int = 0
    epochs: int = 150
    batch_size: int = 256
    eval_batch_size: int = 512
    peak_lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_fraction: float = 0.1
    amp: str = "fp16"


@dataclass(frozen=True)
class RecipeData:
    train_images: Tensor
    train_labels: Tensor
    val_images: Tensor
    val_labels: Tensor
    test_images: Tensor
    test_labels: Tensor
    train_counts: Tensor


def build_model() -> VisionTransformerClassifier:
    return VisionTransformerClassifier(
        ViTConfig(
            image_size=128,
            patch_size=16,
            encoder_dim=192,
            encoder_depth=12,
            encoder_heads=3,
            mlp_ratio=4.0,
            num_classes=100,
            pre_norm=True,
            pool="mean",
            smooth_activation=True,
            final_logit_scale=10.0,
        )
    )


def normalize_images(
    images: Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    target_device = device or images.device
    if images.ndim != 4:
        raise ValueError("images must have shape [N, C, H, W] or [N, H, W, C]")
    if images.shape[1] == 3:
        result = images.to(device=target_device, dtype=dtype)
    elif images.shape[-1] == 3:
        result = (
            images.to(device=target_device, dtype=dtype)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
    else:
        raise ValueError("images must have three color channels")
    if images.dtype == torch.uint8:
        result = result.div(255.0)
    mean = result.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = result.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (result - mean) / std


def augment(images: Tensor) -> Tensor:
    batch, channels, height, width = images.shape
    if height != width:
        raise ValueError("only square image augmentation is supported")
    flipped = torch.rand(batch, device=images.device) < 0.5
    images = torch.where(flipped[:, None, None, None], images.flip(-1), images)
    pad = max(1, height // 8)
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect")
    max_offset = pad * 2
    row_offsets = torch.randint(0, max_offset + 1, (batch,), device=images.device)
    column_offsets = torch.randint(0, max_offset + 1, (batch,), device=images.device)
    coordinates = torch.arange(height, device=images.device)
    rows = row_offsets[:, None] + coordinates[None, :]
    columns = column_offsets[:, None] + coordinates[None, :]
    cropped = padded.gather(
        2, rows[:, None, :, None].expand(batch, channels, height, width + 2 * pad)
    )
    return cropped.gather(
        3, columns[:, None, None, :].expand(batch, channels, height, width)
    )


@torch.inference_mode()
def evaluate(
    model: VisionTransformerClassifier,
    images: Tensor,
    labels: Tensor,
    *,
    batch_size: int,
    amp: str,
    train_class_counts: Tensor,
) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    num_classes = int(train_class_counts.numel())
    loss_sums = torch.zeros(num_classes, dtype=torch.float64, device=device)
    correct_sums = torch.zeros_like(loss_sums)
    counts = torch.zeros_like(loss_sums)
    for start in range(0, images.shape[0], batch_size):
        inputs = normalize_images(images[start : start + batch_size], device)
        targets = labels[start : start + batch_size].to(device)
        with _autocast(device, amp):
            logits = model(inputs)
            losses = F.cross_entropy(logits.float(), targets, reduction="none")
        loss_sums.scatter_add_(0, targets, losses.to(torch.float64))
        correct_sums.scatter_add_(0, targets, logits.argmax(1).eq(targets).to(torch.float64))
        counts.scatter_add_(0, targets, torch.ones_like(targets, dtype=torch.float64))
    present = counts > 0
    per_class_loss = loss_sums[present] / counts[present]
    per_class_accuracy = correct_sums[present] / counts[present]
    result: dict[str, Any] = {
        "loss": float(loss_sums.sum().div(counts.sum()).item()),
        "accuracy": float(correct_sums.sum().div(counts.sum()).item()),
        "balanced_loss": float(per_class_loss.mean().item()),
        "balanced_accuracy": float(per_class_accuracy.mean().item()),
    }
    for name, tier in frequency_tiers(train_class_counts).items():
        tier = tier.to(device) & present
        result[f"{name}_accuracy"] = (
            float((correct_sums[tier] / counts[tier]).mean().item())
            if bool(tier.any())
            else float("nan")
        )
    return result


def frequency_tiers(train_class_counts: Tensor) -> dict[str, Tensor]:
    return {
        "many": train_class_counts > 100,
        "medium": (train_class_counts >= 20) & (train_class_counts <= 100),
        "few": train_class_counts < 20,
    }


def train_full_recipe(
    config: FullRecipeConfig,
    data: RecipeData,
    device: torch.device,
    *,
    multipliers: Tensor | None,
    tag: str,
    output_path: Path,
) -> dict[str, Any]:
    configure_training(config.seed)
    torch.use_deterministic_algorithms(False)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.peak_lr,
        weight_decay=config.weight_decay,
        fused=device.type == "cuda",
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda" and config.amp == "fp16"
    )
    n_train = data.train_labels.numel()
    steps_per_epoch = math.ceil(n_train / config.batch_size)
    total_steps = config.epochs * steps_per_epoch
    if multipliers is not None and multipliers.numel() != n_train:
        raise ValueError("multipliers must have one entry per training example")
    weights = None if multipliers is None else multipliers.to(device=device, dtype=torch.float32)

    generator = torch.Generator(device=device).manual_seed(config.seed + 1)
    best_val = -math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    global_step = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        permutation = torch.randperm(n_train, generator=generator, device=device)
        loss_sum = 0.0
        correct = 0
        epoch_started = time.perf_counter()
        for batch_start in range(0, n_train, config.batch_size):
            indices = permutation[batch_start : batch_start + config.batch_size]
            inputs = augment(normalize_images(data.train_images.index_select(0, indices), device))
            targets = data.train_labels.index_select(0, indices).to(device)
            lr = learning_rate_at_step(
                global_step,
                total_steps=total_steps,
                warmup_fraction=config.warmup_fraction,
                peak_learning_rate=config.peak_lr,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config.amp):
                logits = model(inputs)
                if weights is None:
                    loss = F.cross_entropy(logits, targets)
                else:
                    per_example = F.cross_entropy(logits, targets, reduction="none")
                    loss = (per_example * weights.index_select(0, indices)).mean()
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.detach().item()) * targets.numel()
            correct += int(logits.detach().argmax(1).eq(targets).sum().item())
            global_step += 1

        val_metrics = evaluate(
            model,
            data.val_images,
            data.val_labels,
            batch_size=config.eval_batch_size,
            amp=config.amp,
            train_class_counts=data.train_counts,
        )
        epoch_seconds = time.perf_counter() - epoch_started
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / n_train,
            "train_accuracy": correct / n_train,
            "examples_per_second": n_train / epoch_seconds,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "val": val_metrics,
        }
        history.append(record)
        if val_metrics["balanced_accuracy"] > best_val:
            best_val = val_metrics["balanced_accuracy"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(
            f"[{tag}] epoch {epoch:3d}/{config.epochs} "
            f"val_bal={val_metrics['balanced_accuracy']:.4f} "
            f"few={val_metrics['few_accuracy']:.4f}",
            flush=True,
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_metrics = evaluate(
        model,
        data.test_images,
        data.test_labels,
        batch_size=config.eval_batch_size,
        amp=config.amp,
        train_class_counts=data.train_counts,
    )
    result = {
        "tag": tag,
        "best_epoch": best_epoch,
        "val": history[best_epoch - 1]["val"],
        "test": test_metrics,
        "history": history,
        "minutes": (time.perf_counter() - started) / 60.0,
        "weighted": multipliers is not None,
    }
    save_json(output_path, result)
    print(
        f"[{tag}] DONE best_epoch={best_epoch} "
        f"val_bal={result['val']['balanced_accuracy']:.4f} "
        f"test_bal={test_metrics['balanced_accuracy']:.4f}",
        flush=True,
    )
    return {"result": result, "model": model}


def _autocast(device: torch.device, amp: str):
    from contextlib import nullcontext

    if device.type != "cuda" or amp == "off":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)

