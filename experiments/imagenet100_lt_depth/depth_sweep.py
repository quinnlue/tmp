from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# REPLAY needs strict cuBLAS determinism configured before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import Tensor
from torch.func import functional_call

from determinism import configure_replay_determinism
from experiments.cifar100_lt.vit_scale_sweep import (
    learning_rate_at_step,
    resolve_device,
    save_json,
)
from experiments.imagenet100_lt_depth.data import (
    DEFAULT_REVISION,
    HF_DATASET_NAME,
    NUM_CLASSES,
    NUM_CLUSTERS,
    ImageNet100LTData,
    load_imagenet100_lt,
)
from experiments.imagenet100_lt_depth.recipe import (
    FullRecipeConfig,
    RecipeData,
    build_model,
    evaluate,
    normalize_images,
    train_full_recipe,
)
from functional_train import SmoothAdamWConfig, initialize_train_state, weighted_inner_step
from model import VisionTransformerClassifier, per_example_cross_entropy_loss
from recursive_replay import recursive_replay_state
from weighting import group_masses


@dataclass(frozen=True)
class Config:
    cache_dir: str = "./data/imagenet100-lt-depth"
    artifact_dir: str = "artifacts/imagenet100_lt_depth"
    dataset_name: str = HF_DATASET_NAME
    revision: str = DEFAULT_REVISION
    device: str = "auto"
    seed: int = 0
    epochs: int = 150
    batch_size: int = 256
    eval_batch_size: int = 512
    peak_lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_fraction: float = 0.1
    amp: str = "fp16"
    meta_steps: int = 10
    inner_lr: float = 1e-3
    temperature: float = 1.0
    outer_step_kl: float = 1e-3
    branching_factor: int = 4
    num_clusters: int = NUM_CLUSTERS
    budget_cap_depth: int = 32
    # Precision of the REPLAY metagradient search: "fp32" (default) or "fp64".
    # fp64 only changes the overflow ceiling; it does not fix an ill-conditioned
    # (exploding) metagradient. The full recipe / reeval always stay fp16.
    search_dtype: str = "fp32"


@dataclass(frozen=True)
class Materialized:
    train_images: Tensor
    train_labels: Tensor
    train_clusters: Tensor
    val_images: Tensor
    val_labels: Tensor
    test_images: Tensor
    test_labels: Tensor
    train_counts: Tensor
    cluster_base_masses: Tensor
    cluster_counts: Tensor


@dataclass(frozen=True)
class MgdSpec:
    name: str
    group_ids: Tensor
    base_group_masses: Tensor
    group_class_ids: Tensor

    @property
    def num_groups(self) -> int:
        return int(self.base_group_masses.numel())


def materialize(data: ImageNet100LTData, device: torch.device) -> Materialized:
    return Materialized(
        train_images=data.train_images.to(device),
        train_labels=data.train_labels.to(device),
        train_clusters=data.train_clusters.to(device),
        val_images=data.val_images.to(device),
        val_labels=data.val_labels.to(device),
        test_images=data.test_images.to(device),
        test_labels=data.test_labels.to(device),
        train_counts=data.train_class_counts.to(device),
        cluster_base_masses=data.cluster_base_masses.to(device),
        cluster_counts=data.cluster_counts,
    )


def as_recipe_data(data: Materialized) -> RecipeData:
    return RecipeData(
        train_images=data.train_images,
        train_labels=data.train_labels,
        val_images=data.val_images,
        val_labels=data.val_labels,
        test_images=data.test_images,
        test_labels=data.test_labels,
        train_counts=data.train_counts,
    )


def build_spec(
    pool_labels: Tensor,
    train_clusters: Tensor,
    cluster_base_masses: Tensor,
    *,
    num_classes: int = NUM_CLASSES,
) -> MgdSpec:
    group_ids = train_clusters.to(device=pool_labels.device, dtype=torch.long)
    base = cluster_base_masses.to(device=pool_labels.device, dtype=torch.float32)
    base = base / base.sum()
    num_groups = int(base.numel())
    labels_cpu = pool_labels.cpu()
    group_ids_cpu = group_ids.cpu()
    group_class_ids = torch.zeros(num_groups, dtype=torch.long)
    for cluster in range(num_groups):
        members = labels_cpu[group_ids_cpu == cluster]
        if members.numel():
            group_class_ids[cluster] = torch.bincount(
                members, minlength=num_classes
            ).argmax()
    return MgdSpec(
        name="per_cluster",
        group_ids=group_ids,
        base_group_masses=base,
        group_class_ids=group_class_ids.to(pool_labels.device),
    )


def effective_group_logits(z: Tensor, base_group_masses: Tensor, temperature: float) -> Tensor:
    return z + temperature * torch.log(base_group_masses.to(z.device))


def effective_group_masses(z: Tensor, base_group_masses: Tensor, temperature: float) -> Tensor:
    return group_masses(effective_group_logits(z, base_group_masses, temperature), temperature)


def mass_summary(z: Tensor, spec: MgdSpec, *, num_classes: int, temperature: float) -> dict[str, Any]:
    masses = effective_group_masses(z.detach(), spec.base_group_masses, temperature)
    class_masses = torch.zeros(num_classes, dtype=masses.dtype)
    class_masses.scatter_add_(0, spec.group_class_ids.cpu(), masses.cpu())
    class_masses = class_masses.to(masses.device)
    entropy = float(-(masses * masses.log()).sum().item())
    ess = float((1.0 / masses.square().sum()).item())
    return {
        "entropy": entropy,
        "effective_sample_size": ess,
        "max_class_mass": float(class_masses.max().item()),
        "min_class_mass": float(class_masses.min().item()),
    }


def build_inner_schedule(
    n_pool: int,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> list[Tensor]:
    generator = torch.Generator().manual_seed(seed + 1)
    schedule: list[Tensor] = []
    for _ in range(epochs):
        permutation = torch.randperm(n_pool, generator=generator)
        for start in range(0, n_pool, batch_size):
            schedule.append(permutation[start : start + batch_size].to(device))
    return schedule


@torch.no_grad()
def eval_pooled(
    model: VisionTransformerClassifier,
    state,
    images: Tensor,
    labels: Tensor,
    *,
    batch_size: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[float, float]:
    total_loss = 0.0
    correct = 0
    n = labels.numel()
    device = labels.device
    for start in range(0, n, batch_size):
        chunk_images = normalize_images(images[start : start + batch_size], device, dtype=dtype)
        chunk_labels = labels[start : start + batch_size]
        logits = functional_call(model, (state.parameters, state.buffers), (chunk_images,))
        total_loss += float(per_example_cross_entropy_loss(logits, chunk_labels).sum().item())
        correct += int(logits.argmax(1).eq(chunk_labels).sum().item())
    return total_loss / n, correct / n


def objective_ce(
    model: VisionTransformerClassifier,
    state,
    images: Tensor,
    labels: Tensor,
    *,
    batch_size: int,
) -> Tensor:
    total = torch.zeros((), dtype=torch.float32, device=labels.device)
    n = labels.numel()
    for start in range(0, n, batch_size):
        chunk_images = normalize_images(images[start : start + batch_size], labels.device)
        chunk_labels = labels[start : start + batch_size]
        logits = functional_call(model, (state.parameters, state.buffers), (chunk_images,))
        total = total + per_example_cross_entropy_loss(logits, chunk_labels).sum()
    return total / float(n)


def objective_ce_and_parameter_grads(
    model: VisionTransformerClassifier,
    state,
    images: Tensor,
    labels: Tensor,
    *,
    batch_size: int,
    dtype: torch.dtype = torch.float32,
) -> tuple[float, tuple[Tensor, ...]]:
    """Full validation CE plus its adjoint wrt final parameters.

    Building one autograd graph for all 2k validation images is too large on
    16GB V100s. This computes the same mean-CE objective but accumulates
    gradients wrt the final train state chunk by chunk, then REPLAY consumes the
    accumulated adjoint in one backward call.
    """
    parameters = tuple(state.parameters.values())
    gradients = tuple(torch.zeros_like(parameter) for parameter in parameters)
    total_loss = 0.0
    n = labels.numel()
    for start in range(0, n, batch_size):
        chunk_images = normalize_images(images[start : start + batch_size], labels.device, dtype=dtype)
        chunk_labels = labels[start : start + batch_size]
        logits = functional_call(model, (state.parameters, state.buffers), (chunk_images,))
        losses = per_example_cross_entropy_loss(logits, chunk_labels)
        total_loss += float(losses.detach().sum().item())
        chunk_objective = losses.sum() / float(n)
        chunk_grads = torch.autograd.grad(chunk_objective, parameters)
        gradients = tuple(
            previous + current.detach()
            for previous, current in zip(gradients, chunk_grads, strict=True)
        )
    return total_loss / float(n), gradients


def fixed_kl_signed_update(
    z: Tensor,
    gradient: Tensor,
    base_group_masses: Tensor,
    *,
    temperature: float,
    target_kl: float,
) -> dict[str, float]:
    old = effective_group_masses(z.detach(), base_group_masses, temperature)
    direction = -gradient.sign()
    if not torch.any(direction):
        return {"distribution_kl": 0.0, "logit_scale": 0.0}

    def kl_at(scale: float) -> float:
        proposal = effective_group_masses(
            z.detach() + direction * scale, base_group_masses, temperature
        )
        return float((proposal * (proposal.log() - old.log())).sum().item())

    lower, upper = 0.0, 1.0
    while kl_at(upper) < target_kl and upper < 256.0:
        upper *= 2.0
    for _ in range(48):
        middle = 0.5 * (lower + upper)
        if kl_at(middle) < target_kl:
            lower = middle
        else:
            upper = middle
    scale = 0.5 * (lower + upper)
    with torch.no_grad():
        z.add_(direction, alpha=scale)
        z.sub_(z.mean())
        new = effective_group_masses(z, base_group_masses, temperature)
        actual_kl = float((new * (new.log() - old.log())).sum().item())
    return {"distribution_kl": actual_kl, "logit_scale": float(scale)}


def run_search_at_depth(
    config: Config,
    spec: MgdSpec,
    data: Materialized,
    *,
    depth_epochs: int,
    device: torch.device,
    model: VisionTransformerClassifier | None = None,
) -> dict[str, Any]:
    configure_replay_determinism(config.seed, tf32=False)
    dtype = torch.float64 if config.search_dtype == "fp64" else torch.float32
    if model is None:
        model = build_model()
    model = model.to(device=device, dtype=dtype)
    model.train()
    initial_state = initialize_train_state(model)
    schedule = build_inner_schedule(
        data.train_labels.numel(),
        epochs=depth_epochs,
        batch_size=config.batch_size,
        seed=config.seed,
        device=device,
    )
    total_steps = len(schedule)
    steps_per_epoch = math.ceil(data.train_labels.numel() / config.batch_size)
    base = spec.base_group_masses.to(dtype)
    betas = (0.9, 0.999)

    def replay_step(state, step_index: int, replay_z: Tensor, create_graph: bool):
        positions = schedule[step_index]
        images = normalize_images(data.train_images.index_select(0, positions), device, dtype=dtype)
        labels = data.train_labels.index_select(0, positions)
        group_ids = spec.group_ids.index_select(0, positions)
        effective = effective_group_logits(replay_z, base, config.temperature)
        lr = learning_rate_at_step(
            step_index,
            total_steps=total_steps,
            warmup_fraction=config.warmup_fraction,
            peak_learning_rate=config.inner_lr,
        )
        opt_cfg = SmoothAdamWConfig(
            learning_rate=lr, betas=betas, eps=1e-8, weight_decay=config.weight_decay
        )
        next_state, _ = weighted_inner_step(
            model,
            state,
            images,
            labels,
            group_ids,
            effective,
            base,
            opt_cfg,
            temperature=config.temperature,
            create_graph=create_graph,
        )
        return next_state

    z = torch.zeros(spec.num_groups, dtype=dtype, device=device, requires_grad=True)
    history: list[dict[str, Any]] = []
    z_trajectory: list[Tensor] = []
    gradient_trajectory: list[Tensor] = []
    for step in range(config.meta_steps + 1):
        step_started = time.perf_counter()
        z_trajectory.append(z.detach().clone())
        final_state = recursive_replay_state(
            initial_state,
            z,
            total_steps,
            replay_step,
            branching_factor=config.branching_factor,
        )
        objective_value, final_parameter_grads = objective_ce_and_parameter_grads(
            model,
            final_state,
            data.val_images,
            data.val_labels,
            batch_size=config.eval_batch_size,
            dtype=dtype,
        )
        (gradient,) = torch.autograd.grad(
            tuple(final_state.parameters.values()),
            z,
            grad_outputs=final_parameter_grads,
        )
        val_ce, val_acc = eval_pooled(
            model,
            final_state,
            data.val_images,
            data.val_labels,
            batch_size=config.eval_batch_size,
            dtype=dtype,
        )
        gradient_trajectory.append(gradient.detach().clone())
        record: dict[str, Any] = {
            "step": step,
            "objective_ce": objective_value,
            "objective_balanced_acc": val_acc,
            "validation_ce": val_ce,
            "validation_balanced_acc": val_acc,
            "gradient_norm": float(gradient.norm().item()),
            "seconds": time.perf_counter() - step_started,
            **mass_summary(
                z, spec, num_classes=NUM_CLASSES, temperature=config.temperature
            ),
        }
        if step < config.meta_steps:
            record["update"] = fixed_kl_signed_update(
                z,
                gradient,
                base,
                temperature=config.temperature,
                target_kl=config.outer_step_kl,
            )
        history.append(record)
        print(
            f"[search/depth={depth_epochs}] step {step:2d}/{config.meta_steps} "
            f"val_CE={record['objective_ce']:.4f} "
            f"val_acc={val_acc:.4f} "
            f"ess={record['effective_sample_size']:.1f} "
            f"({record['seconds']:.1f}s)",
            flush=True,
        )

    min_val_ce_step = min(range(len(history)), key=lambda i: history[i]["objective_ce"])
    z_final = z_trajectory[-1]
    z_min = z_trajectory[min_val_ce_step]
    final_masses = effective_group_masses(
        z_final, base, config.temperature
    ).detach()
    min_masses = effective_group_masses(
        z_min, base, config.temperature
    ).detach()
    effective = effective_group_logits(z_final, base, config.temperature)
    target = group_masses(effective, config.temperature)
    multipliers = (target[spec.group_ids] / base[spec.group_ids]).detach()
    return {
        "depth_epochs": depth_epochs,
        "inner_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "meta_steps": config.meta_steps,
        "outer_step_kl": config.outer_step_kl,
        "temperature": config.temperature,
        "num_clusters": spec.num_groups,
        "seed": config.seed,
        "search_dtype": config.search_dtype,
        "selected_step": config.meta_steps,
        "min_val_ce_step": min_val_ce_step,
        "cluster_base_masses": base.detach().cpu().tolist(),
        "z_trajectory": [snapshot.cpu().tolist() for snapshot in z_trajectory],
        "learned_masses_final": final_masses.cpu().tolist(),
        "learned_masses_min_ce": min_masses.cpu().tolist(),
        "metagradient_at_z0": gradient_trajectory[0].cpu().tolist(),
        "gradient_trajectory": [gradient.cpu().tolist() for gradient in gradient_trajectory],
        "selected_multipliers": multipliers.cpu().tolist(),
        "history": history,
    }


def choose_depths_from_baseline(
    baseline: dict[str, Any],
    *,
    ratio: float = 2.0,
    budget_cap: int = 32,
) -> tuple[int, ...]:
    history = baseline.get("history", [])
    if not history:
        raise ValueError("baseline history is empty")
    accuracies = [float(record["val"]["balanced_accuracy"]) for record in history]
    final_acc = max(accuracies)
    if final_acc <= 0.0:
        return (1,)
    e_lo = next(
        index + 1 for index, acc in enumerate(accuracies) if acc >= 0.5 * final_acc
    )
    e_hi = next(
        (index + 1 for index, acc in enumerate(accuracies) if acc >= 0.95 * final_acc),
        len(accuracies),
    )
    cap = max(e_lo, min(e_hi, budget_cap))
    depths: list[int] = []
    value = float(e_lo)
    while round(value) <= cap:
        depths.append(max(1, int(round(value))))
        value *= ratio
    if depths[-1] != cap:
        depths.append(cap)
    if e_hi <= budget_cap and e_hi not in depths:
        depths.append(e_hi)
    return tuple(sorted(set(depths)))


def phase_cache(config: Config) -> None:
    data = load_imagenet100_lt(
        config.cache_dir,
        dataset_name=config.dataset_name,
        revision=config.revision,
        num_clusters=config.num_clusters,
    )
    print(
        "[cache] "
        f"train={data.train_labels.numel()} val={data.val_labels.numel()} "
        f"test={data.test_labels.numel()} "
        f"clusters_min={int(data.cluster_counts.min().item())} "
        f"clusters_max={int(data.cluster_counts.max().item())} "
        f"clusters_empty={int((data.cluster_counts == 0).sum().item())}",
        flush=True,
    )


def phase_baseline(config: Config, data: Materialized, device: torch.device) -> None:
    artifact = Path(config.artifact_dir)
    recipe_config = FullRecipeConfig(
        seed=config.seed,
        epochs=config.epochs,
        batch_size=config.batch_size,
        eval_batch_size=config.eval_batch_size,
        peak_lr=config.peak_lr,
        weight_decay=config.weight_decay,
        warmup_fraction=config.warmup_fraction,
        amp=config.amp,
    )
    train_full_recipe(
        recipe_config,
        as_recipe_data(data),
        device,
        multipliers=None,
        tag="baseline",
        output_path=artifact / "baseline.json",
    )


def phase_search(
    config: Config,
    data: Materialized,
    device: torch.device,
    depths: tuple[int, ...],
) -> None:
    artifact = Path(config.artifact_dir)
    spec = build_spec(data.train_labels, data.train_clusters, data.cluster_base_masses)
    for depth in depths:
        result = run_search_at_depth(
            config,
            spec,
            data,
            depth_epochs=depth,
            device=device,
        )
        save_json(artifact / f"search_depth_{depth}.json", result)


def phase_reeval(
    config: Config,
    data: Materialized,
    device: torch.device,
    depths: tuple[int, ...],
) -> None:
    artifact = Path(config.artifact_dir)
    recipe_config = FullRecipeConfig(
        seed=config.seed,
        epochs=config.epochs,
        batch_size=config.batch_size,
        eval_batch_size=config.eval_batch_size,
        peak_lr=config.peak_lr,
        weight_decay=config.weight_decay,
        warmup_fraction=config.warmup_fraction,
        amp=config.amp,
    )
    for depth in depths:
        search_path = artifact / f"search_depth_{depth}.json"
        payload = json.loads(search_path.read_text(encoding="utf-8"))
        multipliers = torch.tensor(
            payload["selected_multipliers"], dtype=torch.float32, device=device
        )
        train_full_recipe(
            recipe_config,
            as_recipe_data(data),
            device,
            multipliers=multipliers,
            tag=f"reeval_depth_{depth}",
            output_path=artifact / f"reeval_depth_{depth}.json",
        )


def resolve_depths(config: Config, depths_text: str | None) -> tuple[int, ...]:
    if depths_text:
        return tuple(int(item) for item in depths_text.split(",") if item.strip())
    baseline_path = Path(config.artifact_dir) / "baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    depths = choose_depths_from_baseline(
        baseline, budget_cap=config.budget_cap_depth
    )
    print(f"[depths] selected {','.join(str(depth) for depth in depths)}", flush=True)
    return depths


def parse_args() -> tuple[Config, str, str | None]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("cache", "baseline", "search", "reeval", "all", "depths"),
        default="all",
    )
    parser.add_argument("--depths", default=None)
    parser.add_argument("--cache-dir", default=Config.cache_dir)
    parser.add_argument("--artifact-dir", default=Config.artifact_dir)
    parser.add_argument("--dataset-name", default=Config.dataset_name)
    parser.add_argument("--revision", default=Config.revision)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=Config.eval_batch_size)
    parser.add_argument("--peak-lr", type=float, default=Config.peak_lr)
    parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
    parser.add_argument("--warmup-fraction", type=float, default=Config.warmup_fraction)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default=Config.amp)
    parser.add_argument("--meta-steps", type=int, default=Config.meta_steps)
    parser.add_argument("--inner-lr", type=float, default=Config.inner_lr)
    parser.add_argument("--temperature", type=float, default=Config.temperature)
    parser.add_argument("--outer-step-kl", type=float, default=Config.outer_step_kl)
    parser.add_argument("--branching-factor", type=int, default=Config.branching_factor)
    parser.add_argument("--num-clusters", type=int, default=Config.num_clusters)
    parser.add_argument("--budget-cap-depth", type=int, default=Config.budget_cap_depth)
    parser.add_argument("--search-dtype", choices=("fp32", "fp64"), default=Config.search_dtype)
    args = parser.parse_args()
    config = Config(
        cache_dir=args.cache_dir,
        artifact_dir=args.artifact_dir,
        dataset_name=args.dataset_name,
        revision=args.revision,
        device=args.device,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        peak_lr=args.peak_lr,
        weight_decay=args.weight_decay,
        warmup_fraction=args.warmup_fraction,
        amp=args.amp,
        meta_steps=args.meta_steps,
        inner_lr=args.inner_lr,
        temperature=args.temperature,
        outer_step_kl=args.outer_step_kl,
        branching_factor=args.branching_factor,
        num_clusters=args.num_clusters,
        budget_cap_depth=args.budget_cap_depth,
        search_dtype=args.search_dtype,
    )
    return config, args.phase, args.depths


def main() -> None:
    config, phase, depths_text = parse_args()
    Path(config.artifact_dir).mkdir(parents=True, exist_ok=True)
    if phase == "cache":
        phase_cache(config)
        return
    if phase == "depths":
        resolve_depths(config, depths_text)
        return

    device = resolve_device(config.device)
    data = materialize(
        load_imagenet100_lt(
            config.cache_dir,
            dataset_name=config.dataset_name,
            revision=config.revision,
            num_clusters=config.num_clusters,
        ),
        device,
    )
    if phase in ("baseline", "all"):
        phase_baseline(config, data, device)
    if phase in ("search", "reeval", "all"):
        depths = resolve_depths(config, depths_text)
    else:
        depths = ()
    if phase in ("search", "all"):
        phase_search(config, data, device, depths)
    if phase in ("reeval", "all"):
        phase_reeval(config, data, device, depths)


if __name__ == "__main__":
    main()

