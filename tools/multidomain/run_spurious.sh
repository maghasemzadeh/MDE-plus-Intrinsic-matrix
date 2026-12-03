#!/usr/bin/env bash
# Spurious-correlation study.
#   STAGE=probe  battery (tools/multidomain/spurious_probe.py) on the final pair md1_P / md1_C,
#                the clean control md1_C0 and the two released DA2 metric models
#   STAGE=fix    train the v1 recipe + --photo-aug (P8 camera-aware, C8 matched control; same seed and
#                geometric draws as md1), then standard eval on the eight sets + the battery
# Run on lingotube from the repo root inside tmux. Log: logs/spurious-$STAGE.log, last line EXIT_CODE=<n>.
# Stops llm-qwen for the GPU and always restarts it.
set -u
cd ~/projects/MDE-plus-Intrinsic-matrix && source venv/bin/activate
STAGE=${STAGE:-probe}
N=${N:-100}
mkdir -p logs results/spurious
LOG=logs/spurious-$STAGE.log
D=nyu,kitti,cityscapes,diode_outdoor,sunrgbd_kv1,sunrgbd_kv2,sunrgbd_realsense,sunrgbd_xtion
CK_DIR=models/raw_models/DepthAnythingV2-revised/checkpoints
PR="python tools/multidomain/spurious_probe.py --max-items $N"
EV="python tools/multidomain/eval_multidomain.py"
FAIL=0
trap 'docker start llm-qwen >/dev/null 2>&1 && echo "llm-qwen restarted"' EXIT

run() {
  local label=$1; shift
  echo "=== STEP $label: $(date '+%m-%d %H:%M')"
  "$@"
  local rc=$?
  echo "=== STEP_DONE $label rc=$rc"
  [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
  return $rc
}
probe() {  # name, args...
  local name=$1; shift
  [ -e results/spurious/$name/summary.json ] && { echo "=== SKIP probe $name"; return; }
  run "probe-$name" $PR "$@" --out-dir results/spurious/$name
}

{
  echo "spurious STAGE=$STAGE N=$N  commit: $(git rev-parse --short HEAD) (+ working tree)  $(date)"
  docker stop llm-qwen >/dev/null 2>&1 && echo "llm-qwen stopped"
  if [ $STAGE = probe ]; then
    for arm in P C C0; do
      CK=$(ls -t experiments/md_v1/$arm/*/best.pth 2>/dev/null | head -1)
      [ -n "$CK" ] || { echo "NO CHECKPOINT md_v1/$arm"; FAIL=$((FAIL + 1)); continue; }
      probe md1_$arm --checkpoint "$CK"
    done
    probe da2_hypersim --released hypersim --datasets nyu,sunrgbd_kv1,sunrgbd_kv2,sunrgbd_realsense,sunrgbd_xtion
    probe da2_vkitti --released vkitti --datasets kitti,cityscapes,diode_outdoor
  else
    BASE="--encoder vitl --model-type metric --epochs 12 --bs 4 --lr 0.000005 --head-lr-multiplier 10.0 --grad-clip 1.0 \
      --max-depth 250 --min-depth 0.001 --silog-lambda 0.5 --seed 42 --amp --freeze-dinov2 --val-per-domain 50 \
      --multidomain nyu:1500,kitti:1500,vkitti:1500,cityscapes:1500 --kitti-rgb jpg --zoom-max 2.0 --focal-jitter 1.6 \
      --photo-aug --num-workers 8 --pretrained-from $CK_DIR/depth_anything_v2_vitl.pth"
    for arm in ${ARMS:-P C}; do
      if [ $arm = P ]; then VAR="--model-variant revised --use-camera-intrinsics"; else VAR="--model-variant base"; fi
      SAVE=experiments/md_v8/$arm
      if ! ls $SAVE/*/best.pth >/dev/null 2>&1; then
        run "train-md8_$arm" python train.py $BASE $VAR --save-path $SAVE || continue
      fi
      CK=$(ls -t $SAVE/*/best.pth | head -1)
      [ -e results/multidomain/md8_$arm/summary.json ] || \
        run "eval-md8_$arm" $EV --checkpoint "$CK" --datasets $D --out-dir results/multidomain/md8_$arm
      probe md8_$arm --checkpoint "$CK"
      rm -f "$(dirname "$CK")/latest.pth"
    done
  fi
  echo "FAILED_STEPS=$FAIL"
  echo "EXIT_CODE=$FAIL"
} 2>&1 | tee -a $LOG
