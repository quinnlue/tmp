#!/usr/bin/env bash
# Companion orchestration for the ImageNet-100-LT MGD depth study.
#
# The main run (run_imagenet100_depth.sh) auto-selected depths {18, 32}. This
# script ADDS the user-requested depths 9 (short probe) and 64 (near-converged
# deep anchor). It self-gates: it waits until the main orchestration has exited
# and both GPUs are free, then runs depth-64 on GPU0 and depth-9 on GPU1
# (search + 150-epoch reeval each), and finally regenerates the COMBINED
# distances/render across all four depths {9,18,32,64} and re-uploads to HF.
#
# Artifact filenames are depth-keyed, so the new depths merge into the same
# artifacts/imagenet100_lt_depth/ directory with no collisions.
set -uo pipefail

ROOT=/workspace/meta-grad-descent-w-clustering
CACHE=/workspace/data/in100lt
ART="$ROOT/artifacts/imagenet100_lt_depth"
LOG=/workspace/logs/meta-grad-depth
mkdir -p "$LOG"

cd "$ROOT"
source /venv/main/bin/activate
set -a
. /workspace/.env
set +a

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ts() { date +"%Y-%m-%d %H:%M:%S"; }

echo "[$(ts)] extra-depths orchestration started (waiting for main run to release GPUs)"
# Gate 1: wait until the main orchestration bash script has exited.
while pgrep -f run_imagenet100_depth.sh >/dev/null 2>&1; do sleep 60; done
# Gate 2: wait until no depth_sweep search/reeval python procs remain.
while pgrep -f "experiments.imagenet100_lt_depth.depth_sweep" >/dev/null 2>&1; do sleep 30; done
echo "[$(ts)] GPUs free; launching depth 64 (GPU0) and depth 9 (GPU1)"

run_depth() {
  local gpu="$1"; local depth="$2"
  echo "[$(ts)] GPU$gpu depth=$depth search"
  CUDA_VISIBLE_DEVICES="$gpu" python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase search --depths "$depth" --meta-steps 10 --eval-batch-size 64 \
    --cache-dir "$CACHE" --artifact-dir "$ART"
  echo "[$(ts)] GPU$gpu depth=$depth reeval"
  CUDA_VISIBLE_DEVICES="$gpu" python -m experiments.imagenet100_lt_depth.depth_sweep \
    --phase reeval --depths "$depth" --epochs 150 --eval-batch-size 256 \
    --cache-dir "$CACHE" --artifact-dir "$ART"
}

run_depth 0 64 > "$LOG/extra_gpu0_depth64.log" 2>&1 &
PID0=$!
run_depth 1 9 > "$LOG/extra_gpu1_depth9.log" 2>&1 &
PID1=$!
wait "$PID1" || echo "[$(ts)] depth-9 pipeline returned nonzero"
wait "$PID0" || echo "[$(ts)] depth-64 pipeline returned nonzero"
echo "[$(ts)] extra searches+reevals done; regenerating combined analysis"

python -m experiments.imagenet100_lt_depth.distances --artifact-dir "$ART" \
  > "$LOG/distances_final.log" 2>&1 || echo "[$(ts)] distances failed"
python -m experiments.imagenet100_lt_depth.render --artifact-dir "$ART" \
  > "$LOG/render_final.log" 2>&1 || echo "[$(ts)] render failed"
python -m experiments.imagenet100_lt_depth.upload_results --artifact-dir "$ART" \
  --repo quinnlue/imagenet100-lt-16k-depth-mgd \
  > "$LOG/upload_final.log" 2>&1 || echo "[$(ts)] HF upload failed; artifacts remain local"

echo "[$(ts)] extra-depths orchestration complete"
