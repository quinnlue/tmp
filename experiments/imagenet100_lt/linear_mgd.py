"""Linear-probe metagradient dataset curation on canonical ImageNet-100-LT-16k.

Routine ``A(z)``: a single ``nn.Linear(384 -> 100)`` head (logits divided by a fixed
scale) trained on the frozen DINOv2-small embeddings of the 16k long-tail train pool,
with per-group training-data weights ``z`` learned by metagradient descent.

* Metaobjective ``phi`` = cross-entropy on the val-objective subset (10/class).
* Step selection = balanced CE on the disjoint val meta-validation subset (10/class).
* Final report = balanced CE / accuracy on the untouched 2k test split.

Granularities (the only experimental variable) reuse the group-softmax
reparameterization ``effective_group_logits = z + T*log(base)`` so ``z = 0`` is
ordinary training for every granularity. This is the frozen-backbone analogue of
``research/06-mgd-granularity-imagenetlt.md`` on the project's canonical dataset,
with a 10x-larger balanced objective than [06] (which made per-example overfit).

The whole study is cheap (a linear head on fixed embeddings) and runs locally in
fp32 with exact REPLAY metagradients; the inner image stream is bit-identical across
replays by construction (only ``z`` varies).

Phases (``--phase``):
  baseline  run the uniform + class-prior-oracle controls -> baseline.json
  search    run the requested granularities                -> search_<g>.json
  report    render the comparison table + trajectory plot   -> report.md
  all       baseline -> search(all) -> report
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import functional_call

from determinism import assert_replay_determinism, configure_replay_determinism
from functional_train import (
    SmoothAdamWConfig,
    TrainState,
    initialize_train_state,
    weighted_inner_step,
)
from model import per_example_cross_entropy_loss
from recursive_replay import recursive_replay_state
from weighting import group_masses

from experiments.imagenet100_lt.data import (
    class_base_masses,
    cluster_base_masses,
    load_linear_probe_data,
    LinearProbeData,
)

Granularity = Literal["per_class", "per_cluster", "per_example"]
InnerBackward = Literal["replay", "store_all"]
ALL_GRANULARITIES: tuple[Granularity, ...] = ("per_class", "per_cluster", "per_example")


@dataclass(frozen=True)
class Config:
    cache_dir: str = "./data/imagenet100-lt-linear"
    output_dir: str = "artifacts/imagenet100_lt_linear_mgd"
    revision: str = "checkpoint-2"
    seed: int = 0
    final_logit_scale: float = 10.0
    inner_lr: float = 1e-2
    inner_weight_decay: float = 0.0
    inner_beta1: float = 0.9
    inner_beta2: float = 0.999
    inner_eps: float = 1e-8
    batch_size: int = 512
    inner_epochs: int = 12
    eval_batch_size: int = 4096
    meta_steps: int = 100
    outer_step_kl: float = 1e-3
    temperature: float = 1.0
    branching_factor: int = 8
    objective_per_class: int = 10
    inner_backward: InnerBackward = "replay"
    device: str = "auto"
    granularities: tuple[Granularity, ...] = ALL_GRANULARITIES


@dataclass(frozen=True)
class GranularitySpec:
    name: str
    group_ids: Tensor  # [N] long, values in [0, num_groups)
    base: Tensor  # [num_groups] float32, positive, sums to one
    group_class_ids: Tensor  # [num_groups] long, group -> (majority) class

    @property
    def num_groups(self) -> int:
        return int(self.base.numel())


@dataclass
class DeviceTensors:
    train_emb: Tensor
    train_labels: Tensor
    train_labels_cpu: Tensor
    obj_emb: Tensor
    obj_labels: Tensor
    mval_emb: Tensor
    mval_labels: Tensor
    test_emb: Tensor
    test_labels: Tensor


# --------------------------------------------------------------------------- #
# Model + group-softmax reparameterization
# --------------------------------------------------------------------------- #
class ScaledLinearHead(nn.Module):
    """Linear classifier on frozen features, logits divided by a fixed scale."""

    def __init__(self, embedding_dim: int, num_classes: int, *, final_logit_scale: float) -> None:
        super().__init__()
        if embedding_dim <= 0 or num_classes <= 0:
            raise ValueError("embedding_dim and num_classes must be positive")
        if final_logit_scale <= 0:
            raise ValueError("final_logit_scale must be positive")
        self.linear = nn.Linear(embedding_dim, num_classes)
        self.final_logit_scale = float(final_logit_scale)

    def forward(self, features: Tensor) -> Tensor:
        return self.linear(features) / self.final_logit_scale


def effective_group_logits(logits: Tensor, base: Tensor, temperature: float) -> Tensor:
    return logits + temperature * torch.log(base.to(logits.device))


def effective_group_masses(logits: Tensor, base: Tensor, temperature: float) -> Tensor:
    return group_masses(effective_group_logits(logits, base, temperature), temperature)


def class_prior_oracle_logits(base: Tensor) -> Tensor:
    """Per-class logits that drive the effective class distribution to uniform."""
    target = torch.full_like(base, 1.0 / float(base.numel()))
    logits = torch.log(target) - torch.log(base)
    return logits - logits.mean()


def majority_label_per_cluster(
    train_labels: Tensor, train_clusters: Tensor, *, num_classes: int, num_clusters: int
) -> Tensor:
    out = torch.zeros(num_clusters, dtype=torch.long)
    for cluster_id in range(num_clusters):
        members = train_labels[train_clusters == cluster_id]
        if members.numel():
            out[cluster_id] = int(torch.bincount(members, minlength=num_classes).argmax())
    return out


def build_granularity_spec(
    name: Granularity,
    train_labels: Tensor,
    train_clusters: Tensor,
    *,
    num_classes: int,
    num_clusters: int,
) -> GranularitySpec:
    if name == "per_class":
        group_ids = train_labels.clone()
        base = class_base_masses(train_labels, num_classes=num_classes)
        group_class_ids = torch.arange(num_classes, dtype=torch.long)
    elif name == "per_cluster":
        group_ids = train_clusters.clone()
        base = cluster_base_masses(train_clusters, num_clusters=num_clusters)
        group_class_ids = majority_label_per_cluster(
            train_labels, train_clusters, num_classes=num_classes, num_clusters=num_clusters
        )
    elif name == "per_example":
        n = int(train_labels.numel())
        group_ids = torch.arange(n, dtype=torch.long)
        base = torch.full((n,), 1.0 / float(n), dtype=torch.float32)
        group_class_ids = train_labels.clone()
    else:
        raise ValueError(f"unknown granularity: {name}")
    return GranularitySpec(name=name, group_ids=group_ids, base=base, group_class_ids=group_class_ids)


# --------------------------------------------------------------------------- #
# Inner training, objective, evaluation
# --------------------------------------------------------------------------- #
def build_schedule(n: int, batch_size: int, epochs: int, seed: int) -> tuple[Tensor, ...]:
    """Deterministic seeded per-epoch shuffle of the train pool into batches."""
    generator = torch.Generator().manual_seed(seed)
    batches: list[Tensor] = []
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, batch_size):
            batches.append(perm[start : start + batch_size])
    return tuple(batches)


def run_inner_trajectory(
    model: nn.Module,
    initial_state: TrainState,
    tensors: DeviceTensors,
    schedule: tuple[Tensor, ...],
    spec_group_ids: Tensor,
    base_device: Tensor,
    optimizer_config: SmoothAdamWConfig,
    logits: Tensor,
    *,
    temperature: float,
    branching_factor: int,
    backend: InnerBackward,
    device: torch.device,
) -> TrainState:
    def step(state: TrainState, step_index: int, replay_logits: Tensor, create_graph: bool) -> TrainState:
        positions = schedule[step_index].to(device)
        emb = tensors.train_emb.index_select(0, positions)
        labels = tensors.train_labels.index_select(0, positions)
        group_ids = spec_group_ids.index_select(0, positions)
        effective = effective_group_logits(replay_logits, base_device, temperature)
        next_state, _ = weighted_inner_step(
            model,
            state,
            emb,
            labels,
            group_ids,
            effective,
            base_device,
            optimizer_config,
            temperature=temperature,
            create_graph=create_graph,
        )
        return next_state

    if backend == "replay":
        return recursive_replay_state(
            initial_state, logits, len(schedule), step, branching_factor=branching_factor
        )
    state = initial_state
    for step_index in range(len(schedule)):
        state = step(state, step_index, logits, True)
    return state


def differentiable_mean_ce(model: nn.Module, state: TrainState, emb: Tensor, labels: Tensor) -> Tensor:
    predictions = functional_call(model, (state.parameters, state.buffers), (emb,))
    return per_example_cross_entropy_loss(predictions, labels).mean()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    state: TrainState,
    emb: Tensor,
    labels: Tensor,
    *,
    num_classes: int,
    batch_size: int,
) -> dict[str, Any]:
    """Balanced + empirical metrics. Per-class reductions run on CPU (deterministic-safe)."""
    loss_sums = torch.zeros(num_classes, dtype=torch.float64)
    correct_sums = torch.zeros(num_classes, dtype=torch.float64)
    count_sums = torch.zeros(num_classes, dtype=torch.float64)
    for start in range(0, emb.shape[0], batch_size):
        chunk_emb = emb[start : start + batch_size]
        chunk_labels = labels[start : start + batch_size]
        predictions = functional_call(model, (state.parameters, state.buffers), (chunk_emb,))
        losses = per_example_cross_entropy_loss(predictions, chunk_labels).to(torch.float64).cpu()
        correct = (predictions.argmax(dim=1) == chunk_labels).to(torch.float64).cpu()
        labels_cpu = chunk_labels.cpu()
        loss_sums += torch.bincount(labels_cpu, weights=losses, minlength=num_classes)
        correct_sums += torch.bincount(labels_cpu, weights=correct, minlength=num_classes)
        count_sums += torch.bincount(labels_cpu, minlength=num_classes).to(torch.float64)
    nonzero = count_sums > 0
    per_class_ce = torch.zeros(num_classes, dtype=torch.float64)
    per_class_acc = torch.zeros(num_classes, dtype=torch.float64)
    per_class_ce[nonzero] = loss_sums[nonzero] / count_sums[nonzero]
    per_class_acc[nonzero] = correct_sums[nonzero] / count_sums[nonzero]
    return {
        "mean_ce": float(loss_sums.sum().item() / count_sums.sum().item()),
        "balanced_ce": float(per_class_ce[nonzero].mean().item()),
        "balanced_acc": float(per_class_acc[nonzero].mean().item()),
        "per_class_ce": per_class_ce.tolist(),
        "per_class_acc": per_class_acc.tolist(),
        "counts": count_sums.to(torch.long).tolist(),
    }


def distribution_diagnostics(
    logits_cpu: Tensor,
    spec: GranularitySpec,
    *,
    temperature: float,
    train_labels_cpu: Tensor,
    num_classes: int,
) -> dict[str, Any]:
    """Entropy / effective-sample-size structure of the induced training distribution."""
    base = spec.base.cpu()
    masses = effective_group_masses(logits_cpu, base, temperature)
    group_ids = spec.group_ids.cpu()
    multipliers = masses[group_ids] / base[group_ids]
    ess_examples = float((multipliers.sum() ** 2 / multipliers.square().sum()).item())
    within: list[float] = []
    for class_id in range(num_classes):
        member = multipliers[train_labels_cpu == class_id]
        if member.numel():
            within.append(float((member.sum() ** 2 / member.square().sum()).item()))
    class_masses = torch.zeros(num_classes, dtype=masses.dtype)
    class_masses.scatter_add_(0, spec.group_class_ids.cpu(), masses)
    return {
        "group_entropy": float(-(masses * masses.clamp_min(1e-30).log()).sum().item()),
        "ess_examples": ess_examples,
        "within_class_ess_mean": float(np.mean(within)) if within else 0.0,
        "class_masses": class_masses.tolist(),
    }


# --------------------------------------------------------------------------- #
# A single MGD run (one granularity, or a control with meta_steps overridden)
# --------------------------------------------------------------------------- #
def run_one(
    config: Config,
    tensors: DeviceTensors,
    spec: GranularitySpec,
    schedule: tuple[Tensor, ...],
    device: torch.device,
    *,
    label: str,
    meta_steps: int,
    initial_logits: Tensor | None = None,
    num_classes: int,
) -> dict[str, Any]:
    configure_replay_determinism(config.seed, tf32=False)
    model = ScaledLinearHead(
        tensors.train_emb.shape[1], num_classes, final_logit_scale=config.final_logit_scale
    ).to(device=device, dtype=torch.float32)
    model.train()
    optimizer_config = SmoothAdamWConfig(
        learning_rate=config.inner_lr,
        betas=(config.inner_beta1, config.inner_beta2),
        eps=config.inner_eps,
        weight_decay=config.inner_weight_decay,
    )
    initial_state = initialize_train_state(model)
    if initial_logits is None:
        logits = torch.zeros(spec.num_groups, dtype=torch.float32, device=device)
    else:
        if initial_logits.shape != (spec.num_groups,):
            raise ValueError("initial_logits has the wrong shape")
        logits = initial_logits.detach().to(device=device, dtype=torch.float32).clone()
    logits.requires_grad_(True)
    base_device = spec.base.to(device)
    group_ids_device = spec.group_ids.to(device)

    history: list[dict[str, Any]] = []
    logit_snapshots: list[Tensor] = []
    for step in range(meta_steps + 1):
        step_start = time.perf_counter()
        state = run_inner_trajectory(
            model,
            initial_state,
            tensors,
            schedule,
            group_ids_device,
            base_device,
            optimizer_config,
            logits,
            temperature=config.temperature,
            branching_factor=config.branching_factor,
            backend=config.inner_backward,
            device=device,
        )
        objective = differentiable_mean_ce(model, state, tensors.obj_emb, tensors.obj_labels)
        diagnostics = distribution_diagnostics(
            logits.detach().cpu(),
            spec,
            temperature=config.temperature,
            train_labels_cpu=tensors.train_labels_cpu,
            num_classes=num_classes,
        )
        record: dict[str, Any] = {
            "step": step,
            "objective_ce": float(objective.detach().item()),
            "meta_val_metrics": evaluate(
                model, state, tensors.mval_emb, tensors.mval_labels,
                num_classes=num_classes, batch_size=config.eval_batch_size,
            ),
            "test_metrics": evaluate(
                model, state, tensors.test_emb, tensors.test_labels,
                num_classes=num_classes, batch_size=config.eval_batch_size,
            ),
            "diagnostics": diagnostics,
            "seconds": time.perf_counter() - step_start,
        }
        logit_snapshots.append(logits.detach().cpu().clone())
        if step < meta_steps:
            (gradient,) = torch.autograd.grad(objective, logits)
            record["gradient_norm"] = float(gradient.norm().item())
            record["update"] = fixed_kl_signed_update(
                logits, gradient, base_device,
                temperature=config.temperature, target_kl=config.outer_step_kl,
            )
        history.append(record)

    selected_step = min(
        range(len(history)),
        key=lambda idx: history[idx]["meta_val_metrics"]["balanced_ce"],
    )
    selected_logits = logit_snapshots[selected_step]
    weights_path = Path(config.output_dir) / f"weights_{label}.pt"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    selected_masses = effective_group_masses(selected_logits, spec.base.cpu(), config.temperature)
    torch.save(
        {
            "label": label,
            "granularity": spec.name,
            "selected_step": selected_step,
            "logits": selected_logits,
            "group_masses": selected_masses,
            "example_multipliers": selected_masses[spec.group_ids.cpu()]
            / spec.base.cpu()[spec.group_ids.cpu()],
            "group_ids": spec.group_ids.cpu(),
        },
        weights_path,
    )
    return {
        "label": label,
        "granularity": spec.name,
        "num_groups": spec.num_groups,
        "meta_steps": meta_steps,
        "selection_rule": "minimum balanced meta-validation CE",
        "selected_step": selected_step,
        "weights_artifact": str(weights_path),
        "history": history,
    }


def fixed_kl_signed_update(
    logits: Tensor,
    gradient: Tensor,
    base: Tensor,
    *,
    temperature: float,
    target_kl: float,
) -> dict[str, float]:
    """Signed-gradient step, scaled by bisection to a fixed KL move of the induced dist."""
    old_masses = effective_group_masses(logits.detach(), base, temperature)
    direction = -gradient.sign()
    if not torch.any(direction):
        return {"distribution_kl": 0.0, "logit_scale": 0.0}

    def kl_at(scale: float) -> float:
        proposal = effective_group_masses(logits.detach() + direction * scale, base, temperature)
        return float((proposal * (proposal.log() - old_masses.log())).sum().item())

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
        logits.add_(direction, alpha=scale)
        logits.sub_(logits.mean())
        new_masses = effective_group_masses(logits, base, temperature)
        actual_kl = float((new_masses * (new_masses.log() - old_masses.log())).sum().item())
    return {"distribution_kl": actual_kl, "logit_scale": float(scale)}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def resolve_device(name: str) -> torch.device:
    normalized = name.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(normalized)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def build_device_tensors(data: LinearProbeData, device: torch.device) -> DeviceTensors:
    return DeviceTensors(
        train_emb=data.train_emb.to(device),
        train_labels=data.train_labels.to(device),
        train_labels_cpu=data.train_labels.cpu(),
        obj_emb=data.val_emb.index_select(0, data.objective_indices).to(device),
        obj_labels=data.val_labels.index_select(0, data.objective_indices).to(device),
        mval_emb=data.val_emb.index_select(0, data.meta_val_indices).to(device),
        mval_labels=data.val_labels.index_select(0, data.meta_val_indices).to(device),
        test_emb=data.test_emb.to(device),
        test_labels=data.test_labels.to(device),
    )


def design_payload(config: Config, data: LinearProbeData, schedule: tuple[Tensor, ...]) -> dict[str, Any]:
    return {
        "config": asdict(config),
        "dataset": {
            "revision": data.revision,
            "num_classes": data.num_classes,
            "num_clusters": data.num_clusters,
            "embedding_dim": data.embedding_dim,
            "num_train": int(data.train_labels.numel()),
            "num_objective": int(data.objective_indices.numel()),
            "num_meta_val": int(data.meta_val_indices.numel()),
            "num_test": int(data.test_labels.numel()),
            "objective_per_class": data.objective_per_class,
            "train_class_counts": data.train_class_counts.tolist(),
            "cluster_counts": data.cluster_counts.tolist(),
            "inner_steps": len(schedule),
        },
    }


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def run_baseline(config: Config, data: LinearProbeData, tensors: DeviceTensors,
                 schedule: tuple[Tensor, ...], device: torch.device) -> dict[str, Any]:
    per_class = build_granularity_spec(
        "per_class", data.train_labels, data.train_clusters,
        num_classes=data.num_classes, num_clusters=data.num_clusters,
    )
    payload = design_payload(config, data, schedule)
    payload["controls"] = {
        "uniform": run_one(
            config, tensors, per_class, schedule, device,
            label="uniform", meta_steps=0, num_classes=data.num_classes,
        ),
        "class_prior_oracle": run_one(
            config, tensors, per_class, schedule, device,
            label="class_prior_oracle", meta_steps=0,
            initial_logits=class_prior_oracle_logits(per_class.base),
            num_classes=data.num_classes,
        ),
    }
    save_json(Path(config.output_dir) / "baseline.json", payload)
    return payload


def run_search(config: Config, data: LinearProbeData, tensors: DeviceTensors,
               schedule: tuple[Tensor, ...], device: torch.device) -> None:
    for granularity in config.granularities:
        spec = build_granularity_spec(
            granularity, data.train_labels, data.train_clusters,
            num_classes=data.num_classes, num_clusters=data.num_clusters,
        )
        payload = design_payload(config, data, schedule)
        payload["method"] = run_one(
            config, tensors, spec, schedule, device,
            label=granularity, meta_steps=config.meta_steps, num_classes=data.num_classes,
        )
        save_json(Path(config.output_dir) / f"search_{granularity}.json", payload)


def main(config: Config, phase: str) -> None:
    device = resolve_device(config.device)
    configure_replay_determinism(config.seed, tf32=False)
    assert_replay_determinism(tf32=False, require_cuda=device.type == "cuda")
    data = load_linear_probe_data(
        config.cache_dir,
        revision=config.revision,
        objective_per_class=config.objective_per_class,
    )
    tensors = build_device_tensors(data, device)
    schedule = build_schedule(
        int(data.train_labels.numel()), config.batch_size, config.inner_epochs, config.seed + 1
    )
    if phase in ("baseline", "all"):
        run_baseline(config, data, tensors, schedule, device)
    if phase in ("search", "all"):
        run_search(config, data, tensors, schedule, device)
    if phase in ("report", "all"):
        from experiments.imagenet100_lt.render import build_report

        build_report(config.output_dir)


def parse_granularities(value: str) -> tuple[Granularity, ...]:
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    valid = set(ALL_GRANULARITIES)
    if not items or any(item not in valid for item in items) or len(set(items)) != len(items):
        raise argparse.ArgumentTypeError(
            "--granularities must be a comma-separated subset of per_class, per_cluster, per_example"
        )
    return items  # type: ignore[return-value]


def parse_args() -> tuple[Config, str]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("baseline", "search", "report", "all"), default="all")
    parser.add_argument("--cache-dir", default=Config.cache_dir)
    parser.add_argument("--output-dir", default=Config.output_dir)
    parser.add_argument("--revision", default=Config.revision)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--final-logit-scale", type=float, default=Config.final_logit_scale)
    parser.add_argument("--inner-lr", type=float, default=Config.inner_lr)
    parser.add_argument("--inner-weight-decay", type=float, default=Config.inner_weight_decay)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--inner-epochs", type=int, default=Config.inner_epochs)
    parser.add_argument("--eval-batch-size", type=int, default=Config.eval_batch_size)
    parser.add_argument("--meta-steps", type=int, default=Config.meta_steps)
    parser.add_argument("--outer-step-kl", type=float, default=Config.outer_step_kl)
    parser.add_argument("--temperature", type=float, default=Config.temperature)
    parser.add_argument("--branching-factor", type=int, default=Config.branching_factor)
    parser.add_argument("--objective-per-class", type=int, default=Config.objective_per_class)
    parser.add_argument("--inner-backward", choices=("replay", "store_all"), default=Config.inner_backward)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument("--granularities", type=parse_granularities, default=ALL_GRANULARITIES)
    args = parser.parse_args()
    config = Config(
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        revision=args.revision,
        seed=args.seed,
        final_logit_scale=args.final_logit_scale,
        inner_lr=args.inner_lr,
        inner_weight_decay=args.inner_weight_decay,
        batch_size=args.batch_size,
        inner_epochs=args.inner_epochs,
        eval_batch_size=args.eval_batch_size,
        meta_steps=args.meta_steps,
        outer_step_kl=args.outer_step_kl,
        temperature=args.temperature,
        branching_factor=args.branching_factor,
        objective_per_class=args.objective_per_class,
        inner_backward=args.inner_backward,
        device=args.device,
        granularities=args.granularities,
    )
    return config, args.phase


if __name__ == "__main__":
    cfg, phase_arg = parse_args()
    main(cfg, phase_arg)
