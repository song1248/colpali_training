#!/bin/bash
# v4 학습 완료 후 자동 평가 스크립트
LOG="/DATA3/users/share/03.project/colpali_training/output/train_v4.log"
EVAL_LOG="/DATA3/users/share/03.project/colpali_training/output/eval_v4.log"
TRAIN_PID=219398

echo "[MONITOR] Waiting for training PID $TRAIN_PID to finish..."

while kill -0 $TRAIN_PID 2>/dev/null; do
    sleep 30
done

echo "[MONITOR] Training finished."
tail -5 "$LOG"

V4_DIR="/DATA3/users/share/03.project/colpali_training/output/colgemma3_korean_v4"
if [ ! -f "$V4_DIR/adapter_model.safetensors" ]; then
    echo "[ERROR] adapter_model.safetensors not found"; exit 1
fi

echo "[EVAL] Starting evaluation on GPU 4..."
export CUDA_VISIBLE_DEVICES=4
cd /DATA3/users/share/03.project/colpali_training
python3 04_evaluate.py --dataset both --max-v1 500 --gpu 4 > "$EVAL_LOG" 2>&1

echo "[DONE] Results:"
tail -35 "$EVAL_LOG"
