from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def fmt_sci(value: float) -> str:
    if value != value:  # NaN
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "inf"
    return f"{value:.2e}"


def metagradient_stats(payload: dict[str, Any]) -> dict[str, Any]:
    """Summarize the metagradient magnitude / numerical health for a depth.

    The headline finding of this study: |dphi/dz| explodes with the inner unroll
    length and overflows to NaN at deep horizons, so report grad@z0 norm, the max
    norm over meta-steps, and whether the metagradient stayed finite.
    """
    g0 = payload.get("metagradient_at_z0", []) or []
    g0_finite = bool(g0) and all(math.isfinite(x) for x in g0)
    g0_norm = math.sqrt(sum(x * x for x in g0)) if g0_finite else float("nan")
    norms = [h.get("gradient_norm", float("nan")) for h in payload.get("history", [])]
    finite_norms = [x for x in norms if isinstance(x, (int, float)) and math.isfinite(x)]
    max_norm = max(finite_norms) if finite_norms else float("nan")
    all_finite = g0_finite and len(finite_norms) == len(norms) and bool(norms)
    return {
        "g0_norm": g0_norm,
        "max_norm": max_norm,
        "finite": "yes" if all_finite else "NO",
    }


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
                "Metagradient health is the headline: `grad@z0` is the L2 norm of "
                "dphi/dz at z=0, `max||grad||` the largest norm over meta-steps. The "
                "norm explodes with the inner unroll length and overflows to NaN at "
                "deep horizons; once NaN, the sign-based outer step freezes z, so that "
                "depth's curation collapses to the uniform baseline.",
                "",
                "| Depth | Inner steps | grad@z0 norm | max \\|\\|grad\\|\\| | metagrad finite | Min CE step | Final CE | Final acc | ESS |",
                "|---:|---:|---:|---:|:--:|---:|---:|---:|---:|",
            ]
        )
        for path in search_paths:
            payload = load_json(path)
            final = payload["history"][-1]
            stats = metagradient_stats(payload)
            lines.append(
                "| {depth} | {inner_steps} | {g0} | {mx} | {finite} | {min_step} | {ce} | {acc} | {ess} |".format(
                    depth=payload["depth_epochs"],
                    inner_steps=payload["inner_steps"],
                    g0=fmt_sci(stats["g0_norm"]),
                    mx=fmt_sci(stats["max_norm"]),
                    finite=stats["finite"],
                    min_step=payload["min_val_ce_step"],
                    ce=fmt(final["objective_ce"]),
                    acc=fmt(final["objective_balanced_acc"]),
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

