#!/bin/bash
# ColPali 한국어 학습 전체 파이프라인
# 1. 데이터 빌드 완료 대기
# 2. nayana_korean 통합
# 3. GPU 0,4로 학습 시작
#
# 사용법:
#   bash run_train_pipeline.sh                  # 빌드 완료 대기 후 학습
#   bash run_train_pipeline.sh --skip-wait      # 빌드 대기 없이 기존 dataset으로 바로 학습
#   CUDA_VISIBLE_DEVICES=0,4 bash run_train_pipeline.sh

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GPUS="${CUDA_VISIBLE_DEVICES:-0,4}"
N_GPUS=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES="$GPUS"
export TOKENIZERS_PARALLELISM=false

DATA_BASE="/DATA3/users/share/01.DATA/colpali_korean_trainning_data"
BUILD_LOG="$DATA_BASE/build.log"
V1_DATASET="$DATA_BASE/colpali_korean_v1/dataset"
NAYANA_DATASET="$DATA_BASE/nayana_korean"
COMBINED_DATASET="$DATA_BASE/colpali_korean_combined"
OUTPUT_DIR="$SCRIPT_DIR/output/colpali_korean_lora_v1"
BATCH_SIZE="${BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-2}"

echo "========================================"
echo " ColPali Korean LoRA Training Pipeline"
echo " GPUs: $GPUS ($N_GPUS GPUs)"
echo " Batch: $BATCH_SIZE/GPU x $N_GPUS = $((BATCH_SIZE * N_GPUS)) total"
echo " Epochs: $EPOCHS"
echo "========================================"

# ── Step 1: 빌드 완료 대기 ────────────────────────────────────────────────
if [[ "$1" != "--skip-wait" ]]; then
    BUILD_PID=$(pgrep -f "03_build_from_pdfs.py" | head -1)
    if [[ -n "$BUILD_PID" ]]; then
        echo "[WAIT] 데이터 빌드 진행 중 (PID: $BUILD_PID), 완료 대기..."
        while kill -0 "$BUILD_PID" 2>/dev/null; do
            SHARDS=$(ls "$DATA_BASE/colpali_korean_v1/shards/" 2>/dev/null | wc -l)
            LOG_TAIL=$(tail -1 "$BUILD_LOG" 2>/dev/null || echo "")
            echo "  [$(date '+%H:%M:%S')] shard: ${SHARDS}개 | $LOG_TAIL"
            sleep 60
        done
        echo "[DONE] 빌드 완료"
    else
        echo "[INFO] 빌드 프로세스 없음, 기존 데이터 사용"
    fi
fi

# ── Step 2: dataset finalize 확인 ─────────────────────────────────────────
if [[ ! -d "$V1_DATASET" ]]; then
    echo "[FINALIZE] shard → dataset 변환 중..."
    python3 03_build_from_pdfs.py \
        --finalize \
        --output-dir "$DATA_BASE/colpali_korean_v1"
fi

V1_TRAIN=$(python3 -c "
from datasets import load_from_disk
ds = load_from_disk('$V1_DATASET')
print(len(ds['train']))
" 2>/dev/null || echo "0")
echo "[INFO] colpali_korean_v1 train: ${V1_TRAIN}개"

# ── Step 3: nayana_korean 통합 ────────────────────────────────────────────
if [[ ! -d "$COMBINED_DATASET" ]]; then
    echo "[COMBINE] nayana_korean과 통합 중..."
    python3 - <<'PYEOF'
import os
from datasets import load_from_disk, DatasetDict, concatenate_datasets
import random

data_base = os.environ.get("DATA_BASE", "/DATA3/users/share/01.DATA/colpali_korean_trainning_data")
v1 = load_from_disk(f"{data_base}/colpali_korean_v1/dataset")
nayana = load_from_disk(f"{data_base}/nayana_korean")

def strip(ds):
    cols = [c for c in ['query', 'image'] if c in ds.column_names]
    return ds.select_columns(cols)

train_all = concatenate_datasets([strip(v1['train']), strip(nayana['train'])]).shuffle(seed=42)
test_all  = concatenate_datasets([strip(v1['test']),  strip(nayana['test'])]).shuffle(seed=42)

combined = DatasetDict({"train": train_all, "test": test_all})
combined.save_to_disk(f"{data_base}/colpali_korean_combined")
print(f"[COMBINE] 완료: train={len(train_all)}, test={len(test_all)}")
PYEOF
    DATA_DIR="$COMBINED_DATASET"
else
    echo "[INFO] 기존 통합 데이터셋 사용: $COMBINED_DATASET"
    DATA_DIR="$COMBINED_DATASET"
fi

TRAIN_SIZE=$(python3 -c "
from datasets import load_from_disk
ds = load_from_disk('$DATA_DIR')
print(len(ds['train']))
" 2>/dev/null || echo "0")
TEST_SIZE=$(python3 -c "
from datasets import load_from_disk
ds = load_from_disk('$DATA_DIR')
print(len(ds['test']))
" 2>/dev/null || echo "0")
echo "[INFO] 최종 학습 데이터: train=${TRAIN_SIZE}개, test=${TEST_SIZE}개"

# ── Step 4: 학습 시작 ────────────────────────────────────────────────────
echo ""
echo "[TRAIN] GPU ${GPUS}로 학습 시작..."
echo "[TRAIN] Output: $OUTPUT_DIR"
echo ""

torchrun \
    --nproc_per_node="$N_GPUS" \
    --master_port=29505 \
    "$SCRIPT_DIR/02_test_train.py" \
    --data-dir "$DATA_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --batch-size "$BATCH_SIZE" \
    --lr 2e-4 \
    --epochs "$EPOCHS" \
    --warmup-steps 100 \
    --early-stopping-patience 3

echo ""
echo "[DONE] 학습 완료! 모델: $OUTPUT_DIR"
