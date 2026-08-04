#!/bin/bash
# ColPali Korean LoRA - 테스트 학습 실행 스크립트
# GPU 0, 5 사용 (CUDA_VISIBLE_DEVICES=0,5)

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================"
echo " ColPali Korean LoRA Test Training"
echo " GPUs: 0, 5  (torchrun DDP)"
echo "========================================"

export CUDA_VISIBLE_DEVICES=0,4
export TOKENIZERS_PARALLELISM=false

echo "[INFO] Launching with torchrun (2 GPUs)..."
torchrun --nproc_per_node=2 --master_port=29502 \
    "$SCRIPT_DIR/02_test_train.py" \
    --test \
    --batch-size 2 \
    --lr 2e-4 \
    --output-dir "$SCRIPT_DIR/output/colpali_korean_lora_test"

echo ""
echo "[DONE] Test training completed!"
echo "Output: $SCRIPT_DIR/output/colpali_korean_lora_test"
