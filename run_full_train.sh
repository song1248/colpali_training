#!/bin/bash
# ColPali Korean LoRA - 전체 학습 실행 스크립트
# colnetrane_train_setting.txt 기준:
#   LoRA r=32, alpha=32, dropout=0.1
#   2 epochs, batch_size=32/GPU, lr=2e-4, warmup=100 steps
#
# 실행 전: GPU들을 비워두고 CUDA_VISIBLE_DEVICES를 설정하세요
# 예시: CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 (6 GPUs)
#       CUDA_VISIBLE_DEVICES=0,5          (2 GPUs)

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── 설정 ────────────────────────────────────────────────────────────────────
GPUS="${CUDA_VISIBLE_DEVICES:-0,4}"
N_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
DATA_DIR="${1:-/DATA3/users/share/01.DATA/colpali_korean_trainning_data/dataset_200}"
OUTPUT_DIR="${2:-$SCRIPT_DIR/output/colpali_korean_lora_full}"
BATCH_SIZE="${3:-4}"    # per device (실제: BATCH_SIZE * N_GPUS)
EPOCHS="${4:-2}"

echo "========================================"
echo " ColPali Korean LoRA Full Training"
echo " GPUs     : $GPUS ($N_GPUS GPUs)"
echo " Data dir : $DATA_DIR"
echo " Output   : $OUTPUT_DIR"
echo " Batch    : $BATCH_SIZE/GPU x $N_GPUS = $(( BATCH_SIZE * N_GPUS )) total"
echo " Epochs   : $EPOCHS"
echo "========================================"

export CUDA_VISIBLE_DEVICES="$GPUS"
export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node="$N_GPUS" --master_port=29503 \
    "$SCRIPT_DIR/02_test_train.py" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --lr 2e-4 \
    --epochs "$EPOCHS"

echo ""
echo "[DONE] Full training completed!"
echo "Output: $OUTPUT_DIR"
