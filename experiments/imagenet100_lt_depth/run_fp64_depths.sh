#!/usr/bin/env bash
# fp64 rerun of the ImageNet-100-LT MGD depth sweep {9,18,32} on a 2x V100 box.
#
# Tests whether the depth-32 (and 18) metagradient that overflowed fp32 to NaN
# becomes a finite, *meaningful* metagradient in fp64 (V100 fp64 is 1:2, ~2x
# slower than fp32). Only the REPLAY search is fp64; the 150-epoch reeval stays
# fp16 (the recipe). Results land in a separate artifact dir so the fp32 run is
# untouched, enabling a direct fp32-vs-fp64 comparison.
#
# GPU0: depth 32 (heaviest). GPU1: depths 9 then 18. Then distances + render.
set -uo pipefail

ROOT=/workspace/meta-grad-descent-w-clustering
CACHE=/workspace/data/in100lt
ART="$ROOT/artifacts/imagenet100_lt_depth_fp64"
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

ts() { date +"%Y-%m-%d %H:%M:%S"; }

# Reuse the fp32 uniform baseline (precision-independent: it is the fp16 recipe)
# so the report has its comparison row without re-training 150 epochs.
if [ ! -f "$ART/baseline.json" ] && [ -f "$ROOT/artifacts/imagenet100_lt_depth/baseline.json" ]; then
  cp "$ROOT/artifacts/imagenet100_lt_depth/baseline.json" "$ART/baseline.json"
fi

run() {
  local gpu="$1"; local depths="$2"
  echo "[$(ts)] GPU$gpu fp64 search depths=$depths"
  CUDA_VISIBLE_DEVICES="$gpu" python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase search --depths "$depths" --search-dtype fp64 --meta-steps 10 \
    --eval-batch-size 64 --cache-dir "$CACHE" --artifact-dir "$ART"
  echo "[$(ts)] GPU$gpu reeval depths=$depths"
  CUDA_VISIBLE_DEVICES="$gpu" python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase reeval --depths "$depths" --epochs 150 --eval-batch-size 256 \
    --cache-dir "$CACHE" --artifact-dir "$ART"
}

run 0 32 > "$LOG/gpu0.log" 2>&1 &
P0=$!
run 1 9,18 > "$LOG/gpu1.log" 2>&1 &
P1=$!
wait "$P1" || echo "[$(ts)] GPU1 pipeline returned nonzero"
wait "$P0" || echo "[$(ts)] GPU0 pipeline returned nonzero"
echo "[$(ts)] search+reeval done; regenerating analysis"

python -m experiments.imagenet100_lt_depth.distances --artifact-dir "$ART" > "$LOG/distances.log" 2>&1 || echo "[$(ts)] distances failed"
python -m experiments.imagenet100_lt_depth.render --artifact-dir "$ART" > "$LOG/render.log" 2>&1 || echo "[$(ts)] render failed"
echo "[$(ts)] complete"
