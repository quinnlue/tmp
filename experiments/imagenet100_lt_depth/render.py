from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def metric(payload: dict[str, Any], split: str, name: str) -> str:
    return fmt(payload.get(split, {}).get(name, float("nan")))


def build_report(artifact_dir: Path) -> str:
    lines = ["# ImageNet-100-LT MGD Depth Study", ""]
    baseline_path = artifact_dir / "baseline.json"
    if baseline_path.exists():
        baseline = load_json(baseline_path)
        lines.extend(
            [
                "## Uniform Baseline",
                "",
                "| Run | Best epoch | Val bal acc | Test bal acc | Test many | Test medium | Test few |",
                "|---|---:|---:|---:|---:|---:|---:|",
                "| uniform | {best_epoch} | {val_bal} | {test_bal} | {many} | {medium} | {few} |".format(
                    best_epoch=baseline.get("best_epoch", ""),
                    val_bal=metric(baseline, "val", "balanced_accuracy"),
                    test_bal=metric(baseline, "test", "balanced_accuracy"),
                    many=metric(baseline, "test", "many_accuracy"),
                    medium=metric(baseline, "test", "medium_accuracy"),
                    few=metric(baseline, "test", "few_accuracy"),
                ),
                "",
            ]
        )

    search_paths = sorted(
        artifact_dir.glob("search_depth_*.json"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if search_paths:
        lines.extend(
            [
                "## Search Summary",
                "",
                "| Depth | Inner steps | Min CE step | Final CE | Final acc | Entropy | ESS |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for path in search_paths:
            payload = load_json(path)
            final = payload["history"][-1]
            lines.append(
                "| {depth} | {inner_steps} | {min_step} | {ce} | {acc} | {entropy} | {ess} |".format(
                    depth=payload["depth_epochs"],
                    inner_steps=payload["inner_steps"],
                    min_step=payload["min_val_ce_step"],
                    ce=fmt(final["objective_ce"]),
                    acc=fmt(final["objective_balanced_acc"]),
                    entropy=fmt(final["entropy"]),
                    ess=fmt(final["effective_sample_size"]),
                )
            )
        lines.append("")

    reeval_paths = sorted(
        artifact_dir.glob("reeval_depth_*.json"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if reeval_paths:
        lines.extend(
            [
                "## Full Recipe Reeval",
                "",
                "| Run | Best epoch | Val bal acc | Test bal acc | Test many | Test medium | Test few |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        if baseline_path.exists():
            baseline = load_json(baseline_path)
            lines.append(
                "| uniform | {best_epoch} | {val_bal} | {test_bal} | {many} | {medium} | {few} |".format(
                    best_epoch=baseline.get("best_epoch", ""),
                    val_bal=metric(baseline, "val", "balanced_accuracy"),
                    test_bal=metric(baseline, "test", "balanced_accuracy"),
                    many=metric(baseline, "test", "many_accuracy"),
                    medium=metric(baseline, "test", "medium_accuracy"),
                    few=metric(baseline, "test", "few_accuracy"),
                )
            )
        for path in reeval_paths:
            payload = load_json(path)
            depth = path.stem.split("_")[-1]
            lines.append(
                "| depth {depth} | {best_epoch} | {val_bal} | {test_bal} | {many} | {medium} | {few} |".format(
                    depth=depth,
                    best_epoch=payload.get("best_epoch", ""),
                    val_bal=metric(payload, "val", "balanced_accuracy"),
                    test_bal=metric(payload, "test", "balanced_accuracy"),
                    many=metric(payload, "test", "many_accuracy"),
                    medium=metric(payload, "test", "medium_accuracy"),
                    few=metric(payload, "test", "few_accuracy"),
                )
            )
        lines.append("")

    distances_path = artifact_dir / "distances.json"
    if distances_path.exists():
        distances = load_json(distances_path)
        lines.extend(
            [
                "## Convergence To Deepest",
                "",
                f"Reference depth: {distances['deepest_depth']}",
                "",
                "| Depth | Sym KL | TV | JS | Hellinger | z cosine | grad@z0 cosine |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in distances["convergence_to_deepest"]:
            lines.append(
                "| {depth} | {symmetric_kl:.6g} | {total_variation:.6g} | "
                "{jensen_shannon:.6g} | {hellinger:.6g} | "
                "{z_deviation_cosine:.6g} | {metagradient_at_z0_cosine:.6g} |".format(
                    **row
                )
            )
        lines.append("")
        if (artifact_dir / "convergence.png").exists():
            lines.extend(["![Convergence](convergence.png)", ""])

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="artifacts/imagenet100_lt_depth")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    output = Path(args.output) if args.output else artifact_dir / "report.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_report(artifact_dir), encoding="utf-8")
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()

