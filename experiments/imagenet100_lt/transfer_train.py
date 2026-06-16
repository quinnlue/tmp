"""Transfer test: train a ViT-Tiny from scratch under the linear-probe MGD weights.

The linear-probe study (``experiments.imagenet100_lt.linear_mgd``) learned per-example
training-data weights against a val objective using a cheap frozen-DINOv2 linear head.
This driver asks the real question: do those learned distributions help an *actual*
model trained from scratch on the images?

For each weighting (uniform / per_class / per_cluster / per_example / oracle) it trains
the canonical ImageNet-100-LT ViT-Tiny (``experiments.imagenet100_lt_depth.recipe``)
from scratch with the per-example weights applied to the cross-entropy loss, under an
identical recipe/seed/data-order/augmentation (only the loss weights differ -- the
Stage-2 full-recipe re-eval pattern of research doc [07]). Reports balanced test
accuracy / CE + many/medium/few tiers.

Usage:
  python -m experiments.imagenet100_lt.transfer_train --epochs 75 \
      --weightings uniform,per_class,per_cluster,per_example
  python -m experiments.imagenet100_lt.transfer_train --phase report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from experiments.imagenet100_lt_depth.data import load_imagenet100_lt
from experiments.imagenet100_lt_depth.recipe import (
    FullRecipeConfig,
    RecipeData,
    train_full_recipe,
)

# weighting name -> linear-probe weights artifact (None = plain unweighted CE)
WEIGHTS_FILE = {
    "uniform": None,
    "per_class": "weights_per_class.pt",
    "per_cluster": "weights_per_cluster.pt",
    "per_example": "weights_per_example.pt",
    "oracle": "weights_class_prior_oracle.pt",
}
DEFAULT_WEIGHTINGS = ("uniform", "per_class", "per_cluster", "per_example")


def load_multipliers(
    weighting: str,
    *,
    weights_dir: Path,
    train_labels: Tensor,
    train_clusters: Tensor,
) -> Tensor | None:
    """Load the per-example loss multipliers, asserting alignment with the image pool."""
    filename = WEIGHTS_FILE[weighting]
    if filename is None:
        return None
    payload = torch.load(weights_dir / filename, map_location="cpu", weights_only=False)
    multipliers = payload["example_multipliers"].to(torch.float32)
    group_ids = payload["group_ids"]
    # The linear-probe weights were indexed over the train pool in canonical dataset
    # order; the image loader uses the same order. Verify via the label/cluster maps.
    if weighting == "per_class" and not torch.equal(group_ids, train_labels):
        raise ValueError("per_class group_ids do not match the image-pool labels (ordering mismatch)")
    if weighting == "per_cluster" and not torch.equal(group_ids, train_clusters):
        raise ValueError("per_cluster group_ids do not match the image-pool clusters (ordering mismatch)")
    if multipliers.numel() != train_labels.numel():
        raise ValueError("multipliers must have one entry per training example")
    return multipliers


def recipe_data_from(data, device: torch.device) -> RecipeData:
    # The recipe builds its shuffle permutation on `device`, so the image/label
    # tensors must live there too (mirrors depth_sweep.materialize).
    return RecipeData(
        train_images=data.train_images.to(device),
        train_labels=data.train_labels.to(device),
        val_images=data.val_images.to(device),
        val_labels=data.val_labels.to(device),
        test_images=data.test_images.to(device),
        test_labels=data.test_labels.to(device),
        train_counts=data.train_class_counts.to(device),
    )


def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(args.weights_dir)

    data = load_imagenet100_lt(args.cache_dir, revision=args.revision)
    recipe_data = recipe_data_from(data, device)
    config = FullRecipeConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        peak_lr=args.peak_lr,
        weight_decay=args.weight_decay,
        amp=args.amp,
    )

    for weighting in args.weightings:
        multipliers = load_multipliers(
            weighting,
            weights_dir=weights_dir,
            train_labels=data.train_labels,
            train_clusters=data.train_clusters,
        )
        train_full_recipe(
            config,
            recipe_data,
            device,
            multipliers=multipliers,
            tag=weighting,
            output_path=output_dir / f"reeval_{weighting}.json",
        )
    build_report(output_dir)


def build_report(output_dir: str | Path) -> str:
    root = Path(output_dir)
    order = ["uniform", "oracle", "per_class", "per_cluster", "per_example"]
    rows: list[tuple[str, dict[str, Any]]] = []
    uniform_test = None
    for weighting in order:
        path = root / f"reeval_{weighting}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        rows.append((weighting, result))
        if weighting == "uniform":
            uniform_test = result["test"]

    lines: list[str] = []
    lines.append("## ImageNet-100-LT ViT-Tiny from scratch -- transfer of linear-probe MGD weights")
    lines.append("")
    lines.append(
        "Balanced final-test metrics, identical 128px ViT-Tiny recipe/seed/augmentation, "
        "differing only in the per-example loss weights learned by the frozen-linear-probe MGD."
    )
    lines.append("")
    lines.append("| Weighting | Val bal acc | Test bal acc | dAcc vs unif | Test bal CE | Many | Medium | Few | Best ep | Min |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for weighting, result in rows:
        test = result["test"]
        val = result["val"]
        dacc = "-" if uniform_test is None else f"{100.0 * (test['balanced_accuracy'] - uniform_test['balanced_accuracy']):+.2f}"
        lines.append(
            f"| {weighting} | {100 * val['balanced_accuracy']:.2f} | "
            f"**{100 * test['balanced_accuracy']:.2f}** | {dacc} | {test['balanced_loss']:.4f} | "
            f"{100 * test['many_accuracy']:.2f} | {100 * test['medium_accuracy']:.2f} | "
            f"{100 * test['few_accuracy']:.2f} | {result['best_epoch']} | {result['minutes']:.0f} |"
        )
    lines.append("")
    markdown = "\n".join(lines)
    (root / "transfer_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("train", "report"), default="train")
    parser.add_argument("--cache-dir", default="./data/imagenet100-lt-depth")
    parser.add_argument("--weights-dir", default="artifacts/imagenet100_lt_linear_mgd")
    parser.add_argument("--output-dir", default="artifacts/imagenet100_lt_transfer")
    parser.add_argument("--revision", default="checkpoint-2")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--amp", choices=("fp16", "bf16", "off"), default="fp16")

    def _weightings(value: str) -> tuple[str, ...]:
        items = tuple(part.strip() for part in value.split(",") if part.strip())
        if any(item not in WEIGHTS_FILE for item in items):
            raise argparse.ArgumentTypeError(f"weightings must be a subset of {sorted(WEIGHTS_FILE)}")
        return items

    parser.add_argument("--weightings", type=_weightings, default=DEFAULT_WEIGHTINGS)
    return parser.parse_args()


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.phase == "report":
        build_report(parsed.output_dir)
    else:
        run(parsed)
