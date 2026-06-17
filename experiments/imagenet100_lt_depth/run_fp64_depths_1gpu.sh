#!/usr/bin/env bash
# fp64 rerun of the ImageNet-100-LT MGD depth sweep {9,18,32,64} on a single-GPU box.
#
# Tests whether the depth-32 NaN (fp32 overflow) becomes a finite metagradient in fp64
# (V100 fp64 is 1:2 ratio, ~2× slower). Depths run sequentially so a late-depth crash
# never loses earlier saved search_depth_{d}.json. Only the REPLAY search is fp64;
# the 150-epoch recipe/reeval stays fp16 (precision-independent).
set -uo pipefail

ROOT=/workspace/meta-grad-descent-w-clustering
CACHE=/workspace/data/in100lt
ART="$ROOT/artifacts/imagenet100_lt_depth_fp64"
FP32_ART="$ROOT/artifacts/imagenet100_lt_depth"
LOG=/workspace/logs/meta-grad-depth-fp64
mkdir -p "$ART" "$LOG"

cd "$ROOT"
source /venv/main/bin/activate
set -a
. /workspace/.env
set +a

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

ts() { date +"%Y-%m-%d %H:%M:%S"; }

# Reuse the fp32 uniform baseline (fp16 recipe → precision-independent).
if [ ! -f "$ART/baseline.json" ] && [ -f "$FP32_ART/baseline.json" ]; then
  cp "$FP32_ART/baseline.json" "$ART/baseline.json"
  echo "[$(ts)] copied baseline.json from fp32 artifacts"
fi

# --- SEARCH (fp64, sequential per depth) ---
for d in 9 18 32 64; do
  out="$ART/search_depth_${d}.json"
  if [ -f "$out" ]; then
    echo "[$(ts)] skipping search depth=$d (already exists)"
    continue
  fi
  echo "[$(ts)] fp64 search depth=$d"
  python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase search --depths "$d" \
    --search-dtype fp64 --meta-steps 10 --eval-batch-size 64 \
    --cache-dir "$CACHE" --artifact-dir "$ART" \
    2>&1 | tee "$LOG/search_${d}.log"
done

# --- REEVAL (fp16 recipe, sequential per depth) ---
for d in 9 18 32 64; do
  out="$ART/reeval_depth_${d}.json"
  if [ -f "$out" ]; then
    echo "[$(ts)] skipping reeval depth=$d (already exists)"
    continue
  fi
  echo "[$(ts)] reeval depth=$d"
  python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase reeval --depths "$d" \
    --epochs 150 --eval-batch-size 256 \
    --cache-dir "$CACHE" --artifact-dir "$ART" \
    2>&1 | tee "$LOG/reeval_${d}.log"
done

# --- ANALYSIS ---
echo "[$(ts)] distances"
python -m experiments.imagenet100_lt_depth.distances \
  --artifact-dir "$ART" 2>&1 | tee "$LOG/distances.log"

echo "[$(ts)] render"
python -m experiments.imagenet100_lt_depth.render \
  --artifact-dir "$ART" 2>&1 | tee "$LOG/render.log"

echo "[$(ts)] complete"
