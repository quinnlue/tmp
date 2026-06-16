from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from experiments.cifar100_lt.vit_scale_sweep import save_json


def as_distribution(values: Tensor | list[float], *, eps: float = 1e-12) -> Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float64)
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise ValueError("distribution must be a non-empty vector")
    tensor = torch.clamp(tensor, min=eps)
    return tensor / tensor.sum()


def kl_divergence(p: Tensor, q: Tensor) -> float:
    p = as_distribution(p)
    q = as_distribution(q)
    return float((p * (p.log() - q.log())).sum().item())


def symmetric_kl(p: Tensor, q: Tensor) -> float:
    return 0.5 * (kl_divergence(p, q) + kl_divergence(q, p))


def total_variation(p: Tensor, q: Tensor) -> float:
    p = as_distribution(p)
    q = as_distribution(q)
    return float(0.5 * (p - q).abs().sum().item())


def jensen_shannon(p: Tensor, q: Tensor) -> float:
    p = as_distribution(p)
    q = as_distribution(q)
    midpoint = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, midpoint) + 0.5 * kl_divergence(q, midpoint)


def hellinger(p: Tensor, q: Tensor) -> float:
    p = as_distribution(p)
    q = as_distribution(q)
    return float(torch.sqrt(0.5 * (p.sqrt() - q.sqrt()).square().sum()).item())


def cosine_similarity(a: Tensor | list[float], b: Tensor | list[float]) -> float:
    left = torch.as_tensor(a, dtype=torch.float64)
    right = torch.as_tensor(b, dtype=torch.float64)
    if left.shape != right.shape:
        raise ValueError("cosine vectors must have the same shape")
    # A degenerate depth (NaN/Inf metagradient that froze z) has no meaningful
    # direction; report NaN rather than a misleading 0/1.
    if not bool(torch.isfinite(left).all()) or not bool(torch.isfinite(right).all()):
        return float("nan")
    left_norm = float(left.norm().item())
    right_norm = float(right.norm().item())
    if left_norm == 0.0 and right_norm == 0.0:
        return 1.0
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(torch.dot(left, right).div(left_norm * right_norm).item())


def distribution_metrics(p: Tensor | list[float], q: Tensor | list[float]) -> dict[str, float]:
    left = as_distribution(p)
    right = as_distribution(q)
    return {
        "symmetric_kl": symmetric_kl(left, right),
        "total_variation": total_variation(left, right),
        "jensen_shannon": jensen_shannon(left, right),
        "hellinger": hellinger(left, right),
    }


def load_search_payloads(artifact_dir: Path) -> list[dict[str, Any]]:
    payloads = []
    for path in sorted(artifact_dir.glob("search_depth_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payloads.append(payload)
    if not payloads:
        raise FileNotFoundError(f"no search_depth_*.json files under {artifact_dir}")
    return sorted(payloads, key=lambda payload: int(payload["depth_epochs"]))


def compute_distances(payloads: list[dict[str, Any]]) -> dict[str, Any]:
    records = [
        {
            "depth": int(payload["depth_epochs"]),
            "masses": payload["learned_masses_final"],
            "z": payload["z_trajectory"][-1],
            "metagradient_at_z0": payload["metagradient_at_z0"],
        }
        for payload in payloads
    ]
    pairwise: list[dict[str, Any]] = []
    for i, left in enumerate(records):
        for right in records[i + 1 :]:
            metrics = distribution_metrics(left["masses"], right["masses"])
            metrics["z_deviation_cosine"] = cosine_similarity(left["z"], right["z"])
            metrics["metagradient_at_z0_cosine"] = cosine_similarity(
                left["metagradient_at_z0"], right["metagradient_at_z0"]
            )
            pairwise.append(
                {
                    "depth_a": left["depth"],
                    "depth_b": right["depth"],
                    **metrics,
                }
            )
    deepest = records[-1]
    convergence = []
    for record in records:
        metrics = distribution_metrics(record["masses"], deepest["masses"])
        metrics["z_deviation_cosine"] = cosine_similarity(record["z"], deepest["z"])
        metrics["metagradient_at_z0_cosine"] = cosine_similarity(
            record["metagradient_at_z0"], deepest["metagradient_at_z0"]
        )
        convergence.append(
            {"depth": record["depth"], "reference_depth": deepest["depth"], **metrics}
        )
    return {
        "depths": [record["depth"] for record in records],
        "deepest_depth": deepest["depth"],
        "pairwise": pairwise,
        "convergence_to_deepest": convergence,
    }


def write_markdown_table(path: Path, distances: dict[str, Any]) -> None:
    lines = [
        "# Depth Distribution Distances",
        "",
        f"Deepest reference depth: {distances['deepest_depth']}",
        "",
        "## Convergence To Deepest",
        "",
        "| Depth | Sym KL | TV | JS | Hellinger | z cosine | grad@z0 cosine |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in distances["convergence_to_deepest"]:
        lines.append(
            "| {depth} | {symmetric_kl:.6g} | {total_variation:.6g} | "
            "{jensen_shannon:.6g} | {hellinger:.6g} | "
            "{z_deviation_cosine:.6g} | {metagradient_at_z0_cosine:.6g} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Pairwise",
            "",
            "| Depth A | Depth B | Sym KL | TV | JS | Hellinger | z cosine | grad@z0 cosine |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in distances["pairwise"]:
        lines.append(
            "| {depth_a} | {depth_b} | {symmetric_kl:.6g} | "
            "{total_variation:.6g} | {jensen_shannon:.6g} | "
            "{hellinger:.6g} | {z_deviation_cosine:.6g} | "
            "{metagradient_at_z0_cosine:.6g} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_convergence_plot(path: Path, distances: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    rows = distances["convergence_to_deepest"]
    depths = [row["depth"] for row in rows]
    metrics = ["symmetric_kl", "total_variation", "jensen_shannon", "hellinger"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for metric in metrics:
        values = [row[metric] for row in rows]
        ax.plot(depths, values, marker="o", label=metric.replace("_", " "))
    ax.set_xlabel("Inner depth (epochs)")
    ax.set_ylabel("Distance to deepest")
    ax.set_title("MGD cluster-mass convergence by inner depth")
    ax.set_xscale("log", base=2)
    finite_positive = [
        row[metric]
        for row in rows
        for metric in metrics
        if math.isfinite(row[metric]) and row[metric] > 0.0
    ]
    if finite_positive:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="artifacts/imagenet100_lt_depth")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    distances = compute_distances(load_search_payloads(artifact_dir))
    output = Path(args.output) if args.output else artifact_dir / "distances.json"
    save_json(output, distances)
    write_markdown_table(artifact_dir / "distances.md", distances)
    write_convergence_plot(artifact_dir / "convergence.png", distances)
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()

