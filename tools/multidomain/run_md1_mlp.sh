#!/usr/bin/env bash
# Camera-encoder redesign test: the md_v1 recipe of the final model (md1_P, seed 42) with the
# plain-MLP camera encoder (--cam-encoder mlp) instead of the 2-layer MLP + 4 transformer blocks.
# Trains one arm (md1_M), evaluates it on the eight thesis test sets plus the K diagnostics of
# md1_P (K withheld, focal x0.7 / x1.4, centre zoom x1.5), then compares it with md1_P and md1_C.
#
# Run on lingotube from the repo root inside tmux; log logs/md1-mlp.log, last line EXIT_CODE=<n>.
# Other sessions share the GPU: waits for free memory before training (retries after an OOM); stops
# llm-qwen and restarts it on exit unless another training/probe job is still running.
set -u
cd ~/projects/MDE-plus-Intrinsic-matrix && source venv/bin/activate
mkdir -p logs
LOG=logs/md1-mlp.log
D=nyu,kitti,cityscapes,diode_outdoor,sunrgbd_kv1,sunrgbd_kv2,sunrgbd_realsense,sunrgbd_xtion
DK=nyu,kitti,diode_outdoor
CK_DIR=models/raw_models/DepthAnythingV2-revised/checkpoints
R=results/multidomain
EV="python tools/multidomain/eval_multidomain.py"
SAVE=experiments/md_v1_mlp/P
FAIL=0

busy() { pgrep -f "run_spurious.sh|spurious_probe.py|run_lora.sh|spur_queue.sh|run_bench.sh|train.py" >/dev/null; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
# other sessions share the GPU: start only when NEED MiB have been free for two checks a minute apart
wait_gpu() {
  local need=${NEED:-12000} ok=0
  while [ $ok -lt 2 ]; do
    if [ "$(free_mib)" -ge $need ]; then ok=$((ok + 1)); else ok=0; echo "waiting for $need MiB free (now $(free_mib))  $(date '+%H:%M')"; fi
    sleep 60
  done
}
restart_llm() { busy || { docker start llm-qwen >/dev/null 2>&1 && echo "llm-qwen restarted"; }; }
trap restart_llm EXIT

run() {
  local label=$1; shift
  echo "=== STEP $label: $(date '+%m-%d %H:%M')"
  "$@"
  local rc=$?
  echo "=== STEP_DONE $label rc=$rc"
  [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
  return $rc
}
ev() {  # out-name, extra args...
  local out=$1; shift
  [ -e $R/$out/summary.json ] && { echo "=== SKIP $out"; return; }
  run "eval-$out" $EV --checkpoint "$CK" --out-dir $R/$out "$@"
}

{
  echo "md1-mlp  commit: $(git rev-parse --short HEAD) (+ working tree)  $(date)"
  docker stop llm-qwen >/dev/null 2>&1 && echo "llm-qwen stopped"
  for attempt in 1 2 3 4 5 6; do
    ls $SAVE/*/best.pth >/dev/null 2>&1 && break
    wait_gpu
    run train-md1_M-try$attempt python train.py --encoder vitl --model-type metric --epochs 12 --bs 4 --lr 0.000005 \
      --head-lr-multiplier 10.0 --grad-clip 1.0 --max-depth 250 --min-depth 0.001 --silog-lambda 0.5 --seed 42 \
      --amp --freeze-dinov2 --val-per-domain 50 \
      --multidomain nyu:1500,kitti:1500,vkitti:1500,cityscapes:1500 --kitti-rgb jpg --zoom-max 2.0 --focal-jitter 1.6 \
      --num-workers 8 --pretrained-from $CK_DIR/depth_anything_v2_vitl.pth \
      --model-variant revised --use-camera-intrinsics --cam-encoder mlp --save-path $SAVE
  done
  CK=$(ls -t $SAVE/*/best.pth 2>/dev/null | head -1)
  if [ -n "$CK" ]; then
    NEED=8000 wait_gpu
    ev md1_M --datasets $D
    ev md1_M_zoom1.5 --datasets $D --center-zoom 1.5
    ev md1_M_noK --datasets $DK --withhold-k
    ev md1_M_kscale0.7 --datasets $DK --k-scale 0.7
    ev md1_M_kscale1.4 --datasets $DK --k-scale 1.4
    run cmp-M-vs-P python tools/multidomain/compare_runs.py $R/md1_M $R/md1_P --names M,P --json $R/cmp_md1_M_vs_P.json
    run cmp-M-vs-C python tools/multidomain/compare_runs.py $R/md1_M $R/md1_C --names M,C --json $R/cmp_md1_M_vs_C.json
    run cmp-zoom-M-vs-P python tools/multidomain/compare_runs.py $R/md1_M_zoom1.5 $R/md1_P_zoom1.5 --names M,P --json $R/cmp_md1_M_vs_P_zoom1.5.json
    rm -f "$(dirname "$CK")/latest.pth"
  else
    echo "NO CHECKPOINT"; FAIL=$((FAIL + 1))
  fi
  echo "FAILED_STEPS=$FAIL"
  echo "EXIT_CODE=$FAIL"
} 2>&1 | tee -a $LOG
