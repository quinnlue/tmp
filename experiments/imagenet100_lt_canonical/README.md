# Canonical ImageNet-100-LT-16k

Builds the fixed dataset used as a constant across experiments and publishes it to
[`quinnlue/imagenet100-lt-16k`](https://huggingface.co/datasets/quinnlue/imagenet100-lt-16k)
(private). **Do not rebuild for individual experiments — load the published checkpoint.**

```python
from datasets import load_dataset
ds = load_dataset("quinnlue/imagenet100-lt-16k", revision="checkpoint-2")
# revision="checkpoint-1" for images-only (no embeddings/clusters)
```

## What it is

Source: [`clane9/imagenet-100`](https://huggingface.co/datasets/clane9/imagenet-100)
(revision pinned in the uploaded `manifest.json`). Images standardized to **256×256 RGB
JPEG q95** (convert RGB → resize shorter side to 256 bicubic → center crop).

| Split | Rows | How |
|---|---:|---|
| `train` | 16,000 | exponential long tail, imbalance factor 100 (7–735 per class), seed 1234 |
| `validation` | 2,000 | 20 per class from the official val split, seed 5678 |
| `test` | 2,000 | 20 per class, disjoint from validation |

Two checkpoints (Hub git tags):

- **`checkpoint-1`** — `image`, `label` (100-way `ClassLabel`), `source_split`,
  `source_row_id`, `image_sha256`.
- **`checkpoint-2`** — the above **+** `dinov2_embedding` (384-d float32,
  `facebook/dinov2-small` `last_hidden_state[:,0]`) **+** `cluster_id` (0–127, spherical
  k-means k=128 — L2-normalize + KMeans seed 0 — fit on `train` only, every split assigned
  to its nearest centroid). Clustering follows Vo et al. (arXiv:2405.15613), simplified to a
  single flat 128-way pass.

## Scripts

- `make_dataset.py` — download, standardize, long-tail, split, embed (DINOv2-small), cluster,
  and write both checkpoints' parquet locally (`OUT`, default `/workspace/out`). No HF token.
- `upload.py` — push both checkpoints to the Hub as tagged commits. Needs `HF_TOKEN` (write).

All seeds are module constants in `make_dataset.py`; the build is deterministic. Ran on a
2×V100 vast.ai VM in ~2 minutes end to end.
