"""
ColPali Korean LoRA Training Script
GPU: CUDA_VISIBLE_DEVICES=0,4 torchrun --nproc_per_node=2

Training settings from colnetrane_train_setting.txt:
  LoRA r=32, alpha=32, dropout=0.1
  2 epochs, lr=2e-4, warmup=100, logging=10, save=500

Evaluation:
  - eval_steps 계산: steps_per_epoch // 5  (epoch당 5회 평가)
  - load_best_model_at_end=True
  - EarlyStoppingCallback(patience=3)
  - train_loss vs eval_loss 비교로 과적합 모니터링
"""

import math
import os
import sys
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainingArguments, EarlyStoppingCallback

sys.path.insert(0, "/DATA3/users/share/03.project/colpali_training/colpali")

from colpali_engine.collators import VisualRetrieverCollator
from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.loss.late_interaction_losses import ColbertLoss
from colpali_engine.models import ColPali, ColPaliProcessor
from colpali_engine.trainer.colmodel_training import ColModelTraining, ColModelTrainingConfig
from colpali_engine.trainer.contrastive_trainer import ContrastiveTrainer
from colpali_engine.utils.gpu_stats import print_summary

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path("/DATA3/users/share/03.project/colpali_training")
DATA_BASE  = Path("/DATA3/users/share/01.DATA/colpali_korean_trainning_data")
OUTPUT_DIR = BASE_DIR / "output" / "colpali_korean_lora"

MODEL_ID     = "vidore/colpaligemma-3b-pt-448-base"
PROCESSOR_ID = "vidore/colpali-v1.2"


# ── ColModelTraining 확장: callbacks 지원 ────────────────────────────────────
class ColModelTrainingWithCallbacks(ColModelTraining):
    """callbacks를 지원하는 ColModelTraining 서브클래스."""

    def __init__(self, config: ColModelTrainingConfig, callbacks=None):
        super().__init__(config)
        self.callbacks = callbacks or []

    def train(self) -> None:
        trainer = ContrastiveTrainer(
            model=self.model,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            args=self.config.tr_args,
            data_collator=self.collator,
            loss_func=self.config.loss_func,
            is_vision_model=self.config.processor is not None,
            callbacks=self.callbacks,
        )
        trainer.args.remove_unused_columns = False
        result = trainer.train(resume_from_checkpoint=self.config.tr_args.resume_from_checkpoint)
        print_summary(result)


# ── 합성 데이터 ───────────────────────────────────────────────────────────────
def make_synthetic_dataset(n_samples: int = 40) -> ColPaliEngineDataset:
    korean_queries = [
        "농업 경제 개발 예산 및 관리 현황",
        "표에서 가장 높은 수치는 얼마인가요?",
        "이 보고서의 결론은 무엇인가요?",
        "계약서의 주요 조건은 무엇인가요?",
        "문서에서 언급된 날짜는 언제인가요?",
        "페이지 하단 각주 내용은 무엇인가요?",
        "그래프에서 최대값은 얼마인가요?",
        "인증 기관의 이름은 무엇인가요?",
    ]
    samples = []
    for i in range(n_samples):
        img = Image.new("RGB", (448, 448), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 428, 428], outline=(200, 200, 200), width=2)
        draw.text((30, 30), f"문서 {i+1}", fill=(0, 0, 0))
        draw.text((30, 70), f"페이지 내용 {i+1}", fill=(50, 50, 50))
        samples.append({"query": korean_queries[i % len(korean_queries)], "image": img})

    hf_ds = Dataset.from_list(samples)
    return ColPaliEngineDataset(hf_ds, pos_target_column_name="image")


# ── 인수 파싱 ─────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="ColPali 한국어 LoRA 학습")
    p.add_argument("--test", action="store_true", default=False,
                   help="합성 데이터로 파이프라인 검증")
    p.add_argument("--data-dir", type=str,
                   default=str(DATA_BASE / "colpali_korean_v1" / "dataset"),
                   help="HuggingFace Dataset 경로 (train/test split 포함)")
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    p.add_argument("--epochs", type=int, default=2,
                   help="학습 에폭 (colnetrane: 2)")
    p.add_argument("--batch-size", type=int, default=4,
                   help="per_device_train_batch_size")
    p.add_argument("--lr", type=float, default=2e-4,
                   help="학습률 (colnetrane: 2e-4)")
    p.add_argument("--warmup-steps", type=int, default=100,
                   help="warmup 스텝 (colnetrane: 100)")
    p.add_argument("--early-stopping-patience", type=int, default=3,
                   help="EarlyStopping patience (eval 횟수 기준)")
    p.add_argument("--no-early-stopping", action="store_true",
                   help="EarlyStopping 비활성화")
    return p.parse_args()


# ── eval_steps 계산 ───────────────────────────────────────────────────────────
def compute_eval_steps(train_size: int, batch_size: int, n_gpus: int,
                       evals_per_epoch: int = 5) -> int:
    """
    epoch당 evals_per_epoch 회 평가가 되도록 eval_steps 계산.
    DDP에서 실효 batch = batch_size × n_gpus
    """
    steps_per_epoch = math.ceil(train_size / (batch_size * n_gpus))
    eval_steps = max(10, steps_per_epoch // evals_per_epoch)
    return eval_steps


# ── 메인 ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # GPU 수 감지 (DDP 환경)
    n_gpus = int(os.environ.get("WORLD_SIZE", 1))

    print(f"[INFO] Output      : {args.output_dir}")
    print(f"[INFO] Model       : {MODEL_ID}")
    print(f"[INFO] Test mode   : {args.test}")
    print(f"[INFO] GPUs        : {os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')} (world={n_gpus})")
    print(f"[INFO] Batch/GPU   : {args.batch_size} (effective: {args.batch_size * n_gpus})")

    # ── 프로세서 로드 ──────────────────────────────────────────────────────────
    print("[INFO] Loading processor...")
    processor = ColPaliProcessor.from_pretrained(PROCESSOR_ID, max_length=50)

    # ── 모델 로드 ──────────────────────────────────────────────────────────────
    print("[INFO] Loading model...")
    model = ColPali.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    # tied weight fix: lm_head는 meta tensor로 남아있어 DDP 시 오류 발생
    model.model.lm_head.weight = model.model.model.language_model.embed_tokens.weight
    model.config.use_cache = False

    # ── 데이터셋 ───────────────────────────────────────────────────────────────
    if args.test:
        print("[INFO] Using SYNTHETIC data (pipeline validation)...")
        train_dataset = make_synthetic_dataset(n_samples=40)
        eval_dataset  = make_synthetic_dataset(n_samples=8)
        train_size    = 40
        max_steps     = 20
        eval_steps    = 10
        save_steps    = 10
        warmup_steps  = 5
        logging_steps = 5
    else:
        print(f"[INFO] Loading dataset from {args.data_dir}...")
        from datasets import load_from_disk
        ds = load_from_disk(args.data_dir)
        train_dataset = ColPaliEngineDataset(ds["train"], pos_target_column_name="image")
        eval_dataset  = ColPaliEngineDataset(ds["test"],  pos_target_column_name="image")
        train_size    = len(ds["train"])
        max_steps     = -1
        eval_steps    = compute_eval_steps(train_size, args.batch_size, n_gpus, evals_per_epoch=5)
        save_steps    = eval_steps          # best checkpoint 저장과 eval 동기화
        warmup_steps  = args.warmup_steps
        logging_steps = 10                  # colnetrane 설정값

        print(f"[INFO] Train: {train_size}개 | Test: {len(ds['test'])}개")
        print(f"[INFO] eval_steps={eval_steps} (epoch당 ~5회 평가)")

    # ── 손실 함수 ──────────────────────────────────────────────────────────────
    loss_func = ColbertLoss(
        temperature=0.02,
        normalize_scores=True,
        use_smooth_max=False,
        pos_aware_negative_filtering=False,
    )

    # ── LoRA 설정 (colnetrane 논문 기준) ──────────────────────────────────────
    peft_config = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.1,
        init_lora_weights="gaussian",
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=(
            "(.*(language_model).*(down_proj|gate_proj|up_proj|k_proj|q_proj|v_proj|o_proj).*$"
            "|.*(custom_text_proj).*$)"
        ),
    )

    # ── TrainingArguments ──────────────────────────────────────────────────────
    # 공식 ColPali/ColNETRAE 설정 기준:
    #   eval_steps=100, save_steps=500, save_total_limit=1, logging_steps=10
    # 추가: load_best_model_at_end=True (과적합 방지용 best model 복원)
    tr_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size // 2),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # 평가 설정 (공식: eval_steps=100)
        eval_strategy="steps",
        eval_steps=eval_steps,
        eval_on_start=True,           # 학습 시작 전 baseline eval_loss 기록
        # 저장 설정 (공식: save_steps=500, save_total_limit=1)
        # load_best_model_at_end: eval과 save step 일치 필요 → save_steps=eval_steps
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,           # best + latest 유지
        load_best_model_at_end=True,  # eval_loss 기준 최적 모델 복원
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # 최적화 (공식: bf16, lr=2e-4, warmup=100)
        bf16=True,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        dataloader_num_workers=4,
        # 로깅 (공식: logging_steps=10)
        logging_steps=logging_steps,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
    )

    # ── EarlyStopping 설정 ────────────────────────────────────────────────────
    # 주의: 공식 ColPali/ColNETRAE는 EarlyStopping 미사용 (고정 epochs 완주)
    # 우리 설정에서는 소규모 데이터 과적합 방지를 위해 선택적 활성화
    callbacks = []
    if not args.no_early_stopping and not args.test:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=0.001,
            )
        )
        print(f"[INFO] EarlyStopping: patience={args.early_stopping_patience} (공식 미사용, 선택적 활성화)")

    # ── ColModelTrainingConfig ─────────────────────────────────────────────────
    config = ColModelTrainingConfig(
        output_dir=args.output_dir,
        processor=processor,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        run_eval=True,
        loss_func=loss_func,
        tr_args=tr_args,
        peft_config=peft_config,
    )

    # ── 학습 ──────────────────────────────────────────────────────────────────
    print("[INFO] Starting training...")
    print("[INFO] Overfitting 모니터링: train_loss vs eval_loss 비교")
    print(f"[INFO]   eval_loss 상승 감지 시 EarlyStopping(patience={args.early_stopping_patience})")
    trainer = ColModelTrainingWithCallbacks(config, callbacks=callbacks)
    trainer.train()
    trainer.save()

    print(f"\n[INFO] Model saved: {args.output_dir}")
    print(f"[INFO] Best model (eval_loss 기준) 자동 복원 완료")


if __name__ == "__main__":
    main()
