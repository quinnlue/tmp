"""Build a self-contained, canonical ImageNet-100-LT dataset from clane9/imagenet-100.

Checkpoint 1: 16k long-tail train + 2k val + 2k test, all standardized to 256x256 RGB.
Checkpoint 2: same, plus per-row DINOv2-small embeddings and a 128-way cluster id.

Everything is deterministic given the seeds below. No HF token needed for this script;
it only writes local parquet + manifests under OUT/. Upload is a separate step.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# ----------------------------- config ---------------------------------------
SOURCE = "clane9/imagenet-100"
DINOV2 = "facebook/dinov2-small"
DINOV2_REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
OUT = Path(os.environ.get("OUT", "/workspace/out"))

NUM_CLASSES = 100
TARGET = 256              # stored image is TARGET x TARGET RGB JPEG q95
JPEG_Q = 95
TRAIN_TOTAL = 16000       # long-tail train budget
IMBALANCE = 100           # n_max / n_min of the exponential profile
VAL_PER_CLASS = 20
TEST_PER_CLASS = 20
NUM_CLUSTERS = 128
NUM_PROC = int(os.environ.get("NUM_PROC", "32"))
EMB_BATCH = 128

SEED_LT = 1234            # which/how-many train examples per class
SEED_EVAL = 5678          # val/test partition of the official val split
SEED_KMEANS = 0


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# --------------------------- image standardize ------------------------------
def _resize_center_crop(im, size=TARGET):
    from PIL import Image as PILImage

    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), PILImage.BICUBIC)
    left = (nw - size) // 2
    top = (nh - size) // 2
    return im.crop((left, top, left + size, top + size))


def standardize_batch(batch):
    """map() fn: PIL -> 256x256 RGB JPEG bytes + content hash. Top-level for num_proc."""
    images, hashes = [], []
    for im in batch["image"]:
        im = _resize_center_crop(im)
        digest = hashlib.sha256()
        digest.update(TARGET.to_bytes(8, "little"))
        digest.update(TARGET.to_bytes(8, "little"))
        digest.update(im.tobytes())
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=JPEG_Q)
        images.append({"bytes": buf.getvalue(), "path": None})
        hashes.append(digest.hexdigest())
    return {
        "image": images,
        "image_sha256": hashes,
        "label": batch["label"],
        "source_split": batch["source_split"],
        "source_row_id": batch["source_row_id"],
    }


# ------------------------------- selection ----------------------------------
def long_tail_counts(avail):
    """Exponential profile summing to TRAIN_TOTAL, clamped to availability, seeded class order."""
    ratio = (1.0 / IMBALANCE) ** (1.0 / (NUM_CLASSES - 1))
    base = ratio ** np.arange(NUM_CLASSES)
    counts = np.floor(base / base.sum() * TRAIN_TOTAL).astype(int)
    counts = np.maximum(counts, 1)
    resid = TRAIN_TOTAL - int(counts.sum())
    order = np.argsort(-counts)
    i = 0
    while resid != 0:
        c = order[i % NUM_CLASSES]
        step = 1 if resid > 0 else -1
        if counts[c] + step >= 1:
            counts[c] += step
            resid -= step
        i += 1
    # assign rank -> class by a seeded permutation, then make feasible vs availability
    rng = np.random.default_rng(SEED_LT)
    perm = rng.permutation(NUM_CLASSES)
    target = np.zeros(NUM_CLASSES, dtype=int)
    target[perm] = counts
    deficit = int(np.maximum(target - avail, 0).sum())
    target = np.minimum(target, avail)
    head = np.argsort(-target)
    j = 0
    while deficit > 0:
        c = head[j % NUM_CLASSES]
        if target[c] < avail[c]:
            target[c] += 1
            deficit -= 1
        j += 1
    assert target.sum() == TRAIN_TOTAL, target.sum()
    assert (target <= avail).all() and (target >= 1).all()
    return target


def pick_train_indices(labels):
    avail = np.bincount(labels, minlength=NUM_CLASSES)
    target = long_tail_counts(avail)
    rng = np.random.default_rng(SEED_LT + 1)
    chosen = []
    for c in range(NUM_CLASSES):
        idx = np.where(labels == c)[0]
        sel = rng.choice(idx, size=int(target[c]), replace=False)
        chosen.append(sel)
    chosen = np.sort(np.concatenate(chosen))
    return chosen, target


def pick_eval_indices(labels):
    rng = np.random.default_rng(SEED_EVAL)
    val, test = [], []
    for c in range(NUM_CLASSES):
        idx = np.where(labels == c)[0]
        perm = rng.permutation(idx)
        val.append(perm[:VAL_PER_CLASS])
        test.append(perm[VAL_PER_CLASS:VAL_PER_CLASS + TEST_PER_CLASS])
    return np.sort(np.concatenate(val)), np.sort(np.concatenate(test))


# ------------------------------- building -----------------------------------
def build_split(src, indices, source_split, class_names):
    from datasets import ClassLabel, Features, Image, Value

    sub = src.select([int(i) for i in indices])
    sub = sub.add_column("source_split", [source_split] * len(sub))
    sub = sub.add_column("source_row_id", [int(i) for i in indices])
    out_features = Features(
        {
            "image": Image(),
            "label": ClassLabel(names=class_names),
            "source_split": Value("string"),
            "source_row_id": Value("int64"),
            "image_sha256": Value("string"),
        }
    )
    return sub.map(
        standardize_batch,
        batched=True,
        batch_size=64,
        num_proc=NUM_PROC,
        remove_columns=sub.column_names,
        features=out_features,
        desc=f"standardize {source_split}",
    )


def extract_embeddings(ds, device="cuda:0"):
    import torch
    from transformers import AutoImageProcessor, AutoModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    proc = AutoImageProcessor.from_pretrained(DINOV2, revision=DINOV2_REV, use_fast=True)
    model = AutoModel.from_pretrained(DINOV2, revision=DINOV2_REV, attn_implementation="eager")
    model.eval().to(device=device, dtype=torch.float32)
    for p in model.parameters():
        p.requires_grad_(False)

    n = len(ds)
    out = np.empty((n, 384), dtype=np.float32)
    for start in range(0, n, EMB_BATCH):
        stop = min(start + EMB_BATCH, n)
        imgs = [im.convert("RGB") for im in ds[start:stop]["image"]]
        px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(device=device, dtype=torch.float32)
        with torch.inference_mode():
            feats = model(pixel_values=px).last_hidden_state[:, 0]
        out[start:stop] = feats.to("cpu", dtype=torch.float32).numpy()
        if (start // EMB_BATCH) % 20 == 0:
            log(f"  embed {stop}/{n}")
    return out


def cluster(train_emb, eval_embs):
    """Spherical k-means (L2-normalize + KMeans) fit on train; assign all splits."""
    from sklearn.cluster import KMeans

    def norm(x):
        x = x.astype(np.float64)
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

    km = KMeans(n_clusters=NUM_CLUSTERS, n_init=10, max_iter=300, random_state=SEED_KMEANS)
    train_ids = km.fit_predict(norm(train_emb))
    assigned = {"train": train_ids.astype(np.int64)}
    for name, emb in eval_embs.items():
        assigned[name] = km.predict(norm(emb)).astype(np.int64)
    return assigned, km


# ------------------------------- output -------------------------------------
README = """---
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---

# ImageNet-100-LT (16k) — canonical

A self-contained, deterministic long-tail subset of
[`clane9/imagenet-100`](https://huggingface.co/datasets/clane9/imagenet-100),
built as a fixed constant for fair comparison across experiments.

| Split | Rows | Notes |
|---|---:|---|
| `train` | 16,000 | exponential long tail, imbalance factor {IMBALANCE} |
| `validation` | 2,000 | 20 per class, from the official val split |
| `test` | 2,000 | 20 per class, disjoint from validation |

All images are RGB, resized (shorter side -> {TARGET}) and center-cropped to
{TARGET}x{TARGET}, stored as JPEG q{JPEG_Q}.

**Columns** — `image`, `label` (100-way ClassLabel), `source_split`,
`source_row_id`, `image_sha256`{ckpt2cols}.

{ckpt2text}
See `manifest.json` for seeds, per-class counts, and provenance.
"""


def write_hub(out_dir, splits, manifest, *, with_emb):
    data = out_dir / "data"
    data.mkdir(parents=True, exist_ok=True)
    for f in data.glob("*.parquet"):
        f.unlink()
    shards = {"train": 4, "validation": 1, "test": 1}
    for name, ds in splits.items():
        k = shards[name]
        for i in range(k):
            part = ds.shard(num_shards=k, index=i, contiguous=True)
            part.to_parquet(str(data / f"{name}-{i:05d}-of-{k:05d}.parquet"))
    ckpt2cols = ", `dinov2_embedding` (384-d float32), `cluster_id` (0-127)" if with_emb else ""
    ckpt2text = (
        "DINOv2-small (`last_hidden_state[:,0]`) embeddings and a 128-way spherical "
        "k-means `cluster_id` (k-means fit on train only, all splits assigned to the "
        "nearest centroid) are included.\n"
        if with_emb
        else ""
    )
    (out_dir / "README.md").write_text(
        README.format(IMBALANCE=IMBALANCE, TARGET=TARGET, JPEG_Q=JPEG_Q,
                      ckpt2cols=ckpt2cols, ckpt2text=ckpt2text),
        encoding="utf-8",
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi

    OUT.mkdir(parents=True, exist_ok=True)
    rev = HfApi().dataset_info(SOURCE).sha
    log("source", SOURCE, "@", rev)
    src_tr = load_dataset(SOURCE, split="train", revision=rev)
    src_va = load_dataset(SOURCE, split="validation", revision=rev)
    class_names = src_tr.features["label"].names
    tr_labels = np.array(src_tr["label"])
    va_labels = np.array(src_va["label"])
    log("source train", len(src_tr), "val", len(src_va))

    train_idx, target = pick_train_indices(tr_labels)
    val_idx, test_idx = pick_eval_indices(va_labels)
    log("selected train", len(train_idx), "val", len(val_idx), "test", len(test_idx))
    log("train per-class min/max", int(target.min()), int(target.max()))

    splits = {
        "train": build_split(src_tr, train_idx, "train", class_names),
        "validation": build_split(src_va, val_idx, "validation", class_names),
        "test": build_split(src_va, test_idx, "test", class_names),
    }
    for k, v in splits.items():
        log("standardized", k, len(v))

    base_manifest = {
        "source": SOURCE, "source_revision": rev,
        "num_classes": NUM_CLASSES, "class_names": class_names,
        "image": {"size": TARGET, "format": "JPEG", "quality": JPEG_Q,
                  "preprocess": "convert RGB; resize shorter->size (bicubic); center crop"},
        "long_tail": {"total": TRAIN_TOTAL, "imbalance_factor": IMBALANCE,
                      "profile": "exponential", "seed": SEED_LT,
                      "per_class_counts": target.tolist()},
        "eval": {"val_per_class": VAL_PER_CLASS, "test_per_class": TEST_PER_CLASS,
                 "source_split": "validation", "seed": SEED_EVAL},
        "splits": {k: len(v) for k, v in splits.items()},
    }
    write_hub(OUT / "hub_ckpt1", splits, base_manifest, with_emb=False)
    log("wrote checkpoint-1 parquet ->", OUT / "hub_ckpt1")

    # ---- embeddings + clusters (checkpoint 2) ----
    emb = {}
    for name, ds in splits.items():
        cache = OUT / f"emb_{name}.npy"
        if cache.exists():
            emb[name] = np.load(cache)
            log("loaded cached embeddings", name, emb[name].shape)
        else:
            log("extracting embeddings", name, len(ds))
            emb[name] = extract_embeddings(ds)
            np.save(cache, emb[name])
        log("emb", name, emb[name].shape)

    assigned, km = cluster(emb["train"], {"validation": emb["validation"], "test": emb["test"]})
    sizes = np.bincount(assigned["train"], minlength=NUM_CLUSTERS)
    log("clusters: min/max/empty", int(sizes.min()), int(sizes.max()), int((sizes == 0).sum()))

    from datasets import Sequence, Value
    splits2 = {}
    for name, ds in splits.items():
        ds = ds.add_column("dinov2_embedding", [e.tolist() for e in emb[name].astype(np.float32)])
        ds = ds.cast_column("dinov2_embedding", Sequence(Value("float32"), length=384))
        ds = ds.add_column("cluster_id", assigned[name].tolist())
        splits2[name] = ds

    manifest2 = dict(base_manifest)
    manifest2["embeddings"] = {"model": DINOV2, "revision": DINOV2_REV,
                               "feature": "last_hidden_state[:,0]", "dim": 384, "dtype": "float32"}
    manifest2["clustering"] = {"algorithm": "spherical_kmeans", "num_clusters": NUM_CLUSTERS,
                               "fit_on": "train", "assign": "nearest_centroid",
                               "normalize": "L2", "seed": SEED_KMEANS,
                               "cluster_sizes_train": sizes.tolist()}
    write_hub(OUT / "hub_ckpt2", splits2, manifest2, with_emb=True)
    log("wrote checkpoint-2 parquet ->", OUT / "hub_ckpt2")
    log("DONE")


if __name__ == "__main__":
    sys.exit(main())
