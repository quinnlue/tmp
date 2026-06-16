"""Render the ImageNet-100-LT linear-probe MGD comparison as a table + plot.

Reads artifacts written by ``experiments.imagenet100_lt.linear_mgd``:
  baseline.json        -> controls: uniform, class_prior_oracle
  search_<g>.json      -> the MGD search trajectory for granularity g

Produces ``report.md``, ``report.json``, and ``report.png`` (meta-val CE trajectory)
under the artifact directory.

Usage: python -m experiments.imagenet100_lt.render [--artifact-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from experiments.imagenet100_lt.data import class_tier_masks

GRANULARITIES = ("per_class", "per_cluster", "per_example")


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(value: float) -> str:
    return "nan" if math.isnan(value) else f"{100.0 * value:.2f}"


def tier_accuracy(per_class_acc: list[float], masks: dict[str, torch.Tensor]) -> dict[str, float]:
    acc = torch.tensor(per_class_acc, dtype=torch.float64)
    out: dict[str, float] = {}
    for name, mask in masks.items():
        out[name] = float(acc[mask].mean().item()) if bool(mask.any()) else float("nan")
    return out


def _selected_record(run: dict[str, Any]) -> dict[str, Any]:
    return run["history"][run["selected_step"]]


def summarize_run(run: dict[str, Any], masks: dict[str, torch.Tensor]) -> dict[str, Any]:
    record = _selected_record(run)
    test = record["test_metrics"]
    tiers = tier_accuracy(test["per_class_acc"], masks)
    return {
        "label": run["label"],
        "granularity": run["granularity"],
        "num_groups": run["num_groups"],
        "selected_step": run["selected_step"],
        "meta_steps": run["meta_steps"],
        "test_balanced_ce": test["balanced_ce"],
        "test_balanced_acc": test["balanced_acc"],
        "test_mean_ce": test["mean_ce"],
        "tier_acc": tiers,
        "meta_val_balanced_ce": record["meta_val_metrics"]["balanced_ce"],
        "group_entropy": record["diagnostics"]["group_entropy"],
        "ess_examples": record["diagnostics"]["ess_examples"],
        "within_class_ess_mean": record["diagnostics"]["within_class_ess_mean"],
    }


def build_report(artifact_dir: str | Path) -> dict[str, Any]:
    root = Path(artifact_dir)
    baseline = _load(root / "baseline.json")
    searches = {g: _load(root / f"search_{g}.json") for g in GRANULARITIES}

    dataset = None
    for payload in (baseline, *searches.values()):
        if payload is not None and "dataset" in payload:
            dataset = payload["dataset"]
            break
    if dataset is None:
        raise FileNotFoundError(f"no baseline.json or search_*.json found under {root}")
    masks = class_tier_masks(torch.tensor(dataset["train_class_counts"], dtype=torch.long))

    summaries: dict[str, dict[str, Any]] = {}
    if baseline is not None:
        for key, run in baseline.get("controls", {}).items():
            summaries[key] = summarize_run(run, masks)
    for granularity, payload in searches.items():
        if payload is not None:
            summaries[granularity] = summarize_run(payload["method"], masks)

    uniform_ce = summaries.get("uniform", {}).get("test_balanced_ce")
    oracle_ce = summaries.get("class_prior_oracle", {}).get("test_balanced_ce")
    for summary in summaries.values():
        delta = None if uniform_ce is None else uniform_ce - summary["test_balanced_ce"]
        summary["test_balanced_ce_delta_vs_uniform"] = delta
        if uniform_ce is not None and oracle_ce is not None and uniform_ce - oracle_ce > 1e-9:
            summary["fraction_of_oracle_gain"] = (delta or 0.0) / (uniform_ce - oracle_ce)
        else:
            summary["fraction_of_oracle_gain"] = None

    markdown = _render_markdown(dataset, summaries, searches)
    (root / "report.md").write_text(markdown, encoding="utf-8")
    report = {"dataset": dataset, "summaries": summaries}
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _render_plot(root, searches)
    print(markdown)
    return report


def _frac(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:.1f}%"


def _delta(value: float | None) -> str:
    return "-" if value is None else f"{value:+.4f}"


def _render_markdown(
    dataset: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
    searches: dict[str, dict[str, Any] | None],
) -> str:
    order = ["uniform", "class_prior_oracle", *GRANULARITIES]
    display = {
        "uniform": "uniform (baseline)",
        "class_prior_oracle": "class-prior oracle",
        "per_class": "per_class",
        "per_cluster": "per_cluster",
        "per_example": "per_example",
    }
    lines: list[str] = []
    lines.append("## ImageNet-100-LT-16k -- linear-probe MGD curation granularity")
    lines.append("")
    lines.append(
        f"Frozen DINOv2-small ({dataset['embedding_dim']}-d) linear head on "
        f"{dataset['num_train']} long-tail train images. Objective phi = "
        f"{dataset['num_objective']} val images ({dataset['objective_per_class']}/class); "
        f"selection on a disjoint {dataset['num_meta_val']}-image meta-val set; "
        f"report on {dataset['num_test']} test images. {dataset['inner_steps']} inner steps."
    )
    lines.append("")
    lines.append(
        "| Method | Groups | Sel.step | Test bal CE | dCE vs unif | %oracle | "
        "Test bal acc | Many | Medium | Few | ESS | Entropy |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key in order:
        summary = summaries.get(key)
        if summary is None:
            continue
        tiers = summary["tier_acc"]
        lines.append(
            f"| {display[key]} | {summary['num_groups']} | {summary['selected_step']} | "
            f"{summary['test_balanced_ce']:.4f} | {_delta(summary['test_balanced_ce_delta_vs_uniform'])} | "
            f"{_frac(summary['fraction_of_oracle_gain'])} | {_pct(summary['test_balanced_acc'])} | "
            f"{_pct(tiers['many'])} | {_pct(tiers['medium'])} | {_pct(tiers['few'])} | "
            f"{summary['ess_examples']:.0f} | {summary['group_entropy']:.3f} |"
        )
    lines.append("")
    lines.append("### MGD search summary (balanced meta-validation CE)")
    lines.append("")
    lines.append("| Granularity | Groups | Selected step | Meta-val CE (start -> selected) | Final ESS | Within-class ESS |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for granularity in GRANULARITIES:
        payload = searches.get(granularity)
        if payload is None:
            continue
        method = payload["method"]
        history = method["history"]
        selected = method["selected_step"]
        start_ce = history[0]["meta_val_metrics"]["balanced_ce"]
        sel_ce = history[selected]["meta_val_metrics"]["balanced_ce"]
        diag = history[selected]["diagnostics"]
        lines.append(
            f"| {granularity} | {method['num_groups']} | {selected}/{len(history) - 1} | "
            f"{start_ce:.4f} -> {sel_ce:.4f} | {diag['ess_examples']:.0f} | "
            f"{diag['within_class_ess_mean']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_plot(root: Path, searches: dict[str, dict[str, Any] | None]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"[render] skipping plot (matplotlib unavailable: {exc})")
        return
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for granularity in GRANULARITIES:
        payload = searches.get(granularity)
        if payload is None:
            continue
        history = payload["method"]["history"]
        steps = [record["step"] for record in history]
        ce = [record["meta_val_metrics"]["balanced_ce"] for record in history]
        axis.plot(steps, ce, label=granularity, marker=".")
        selected = payload["method"]["selected_step"]
        axis.scatter([selected], [ce[selected]], zorder=5)
    axis.set_xlabel("meta-step")
    axis.set_ylabel("meta-validation balanced CE")
    axis.set_title("ImageNet-100-LT linear-probe MGD: meta-val CE trajectory")
    axis.legend()
    figure.tight_layout()
    figure.savefig(root / "report.png", dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", default="artifacts/imagenet100_lt_linear_mgd")
    args = parser.parse_args()
    build_report(args.artifact_dir)


if __name__ == "__main__":
    main()
