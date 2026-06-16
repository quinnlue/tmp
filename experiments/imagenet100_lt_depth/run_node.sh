#!/usr/bin/env bash
set -euo pipefail

ROOT=/workspace/meta-grad-descent-w-clustering
CACHE=/workspace/data/in100lt
ART="$ROOT/artifacts/imagenet100_lt_depth"
LOG=/workspace/logs/meta-grad-depth
mkdir -p "$ART" "$LOG"

cd "$ROOT"
source /venv/main/bin/activate
set -a
. /workspace/.env
set +a

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ts() {
  date +"%Y-%m-%d %H:%M:%S"
}

echo "[$(ts)] starting ImageNet-100-LT depth experiment"
echo "[$(ts)] artifacts: $ART"

if [ ! -f "$ART/baseline.json" ]; then
  echo "[$(ts)] phase baseline on GPU0"
  CUDA_VISIBLE_DEVICES=0 python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase baseline \
    --epochs 150 \
    --eval-batch-size 256 \
    --cache-dir "$CACHE" \
    --artifact-dir "$ART" 2>&1 | tee "$LOG/baseline.log"
else
  echo "[$(ts)] baseline.json exists; skipping baseline"
fi

python -m experiments.imagenet100_lt_depth.depth_sweep \
  --phase depths \
  --cache-dir "$CACHE" \
  --artifact-dir "$ART" \
  --budget-cap-depth 32 2>&1 | tee "$LOG/depths.log"

DEPTHS=$(grep -oE "selected [0-9,]+" "$LOG/depths.log" | awk '{print $2}' | tail -1)
if [ -z "${DEPTHS:-}" ]; then
  echo "failed to parse selected depths" >&2
  exit 1
fi
echo "[$(ts)] selected depths: $DEPTHS"

read -r GPU0_DEPTHS GPU1_DEPTHS < <(python - "$DEPTHS" <<'PY'
import sys
depths = sorted([int(x) for x in sys.argv[1].split(",") if x], reverse=True)
groups = [[], []]
sums = [0, 0]
for depth in depths:
    index = 0 if sums[0] <= sums[1] else 1
    groups[index].append(depth)
    sums[index] += depth
print(",".join(map(str, sorted(groups[0]))), ",".join(map(str, sorted(groups[1]))))
PY
)
echo "[$(ts)] GPU0 depths: ${GPU0_DEPTHS:-none}"
echo "[$(ts)] GPU1 depths: ${GPU1_DEPTHS:-none}"

SEARCH_PIDS=()
if [ -n "${GPU0_DEPTHS:-}" ]; then
  (
    cd "$ROOT"
    echo "[$(ts)] phase search GPU0 depths=$GPU0_DEPTHS"
    CUDA_VISIBLE_DEVICES=0 python -m experiments.imagenet100_lt_depth.depth_sweep \
      --phase search \
      --depths "$GPU0_DEPTHS" \
      --meta-steps 10 \
      --eval-batch-size 64 \
      --cache-dir "$CACHE" \
      --artifact-dir "$ART"
  ) > "$LOG/search_gpu0.log" 2>&1 &
  SEARCH_PIDS+=($!)
fi
if [ -n "${GPU1_DEPTHS:-}" ]; then
  (
    cd "$ROOT"
    echo "[$(ts)] phase search GPU1 depths=$GPU1_DEPTHS"
    CUDA_VISIBLE_DEVICES=1 python -m experiments.imagenet100_lt_depth.depth_sweep \
      --phase search \
      --depths "$GPU1_DEPTHS" \
      --meta-steps 10 \
      --eval-batch-size 64 \
      --cache-dir "$CACHE" \
      --artifact-dir "$ART"
  ) > "$LOG/search_gpu1.log" 2>&1 &
  SEARCH_PIDS+=($!)
fi
for pid in "${SEARCH_PIDS[@]}"; do
  wait "$pid"
done
echo "[$(ts)] search complete"

REEVAL_PIDS=()
if [ -n "${GPU0_DEPTHS:-}" ]; then
  (
    cd "$ROOT"
    echo "[$(ts)] phase reeval GPU0 depths=$GPU0_DEPTHS"
    CUDA_VISIBLE_DEVICES=0 python -m experiments.imagenet100_lt_depth.depth_sweep \
      --phase reeval \
      --depths "$GPU0_DEPTHS" \
      --epochs 150 \
      --eval-batch-size 256 \
      --cache-dir "$CACHE" \
      --artifact-dir "$ART"
  ) > "$LOG/reeval_gpu0.log" 2>&1 &
  REEVAL_PIDS+=($!)
fi
if [ -n "${GPU1_DEPTHS:-}" ]; then
  (
    cd "$ROOT"
    echo "[$(ts)] phase reeval GPU1 depths=$GPU1_DEPTHS"
    CUDA_VISIBLE_DEVICES=1 python -m experiments.imagenet100_lt_depth.depth_sweep \
      --phase reeval \
      --depths "$GPU1_DEPTHS" \
      --epochs 150 \
      --eval-batch-size 256 \
      --cache-dir "$CACHE" \
      --artifact-dir "$ART"
  ) > "$LOG/reeval_gpu1.log" 2>&1 &
  REEVAL_PIDS+=($!)
fi
for pid in "${REEVAL_PIDS[@]}"; do
  wait "$pid"
done
echo "[$(ts)] reeval complete"

python -m experiments.imagenet100_lt_depth.distances --artifact-dir "$ART" \
  2>&1 | tee "$LOG/distances.log"
python -m experiments.imagenet100_lt_depth.render --artifact-dir "$ART" \
  2>&1 | tee "$LOG/render.log"

echo "[$(ts)] attempting HF upload"
python -m experiments.imagenet100_lt_depth.upload_results \
  --artifact-dir "$ART" \
  --repo quinnlue/imagenet100-lt-16k-depth-mgd \
  2>&1 | tee "$LOG/upload.log" || echo "[$(ts)] HF upload failed; artifacts remain local"

echo "[$(ts)] experiment complete"
