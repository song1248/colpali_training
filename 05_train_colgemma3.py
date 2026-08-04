"""
ColGemma3 한국어 LoRA Fine-tuning (v2)
Base: Cognitive-Lab/ColNetraEmbed (Gemma3-4B-IT 기반 multilingual ColBERT)

1차 학습 실패 원인 수정:
  - effective batch 4 → 128 (batch_size=16, grad_accum=8)
  - PaliGemma base → Gemma3-4B-IT (multilingual instruction-tuned)
  - max_length 50 → 64

학습 목표: nayana_test R@1 85%+

Usage:
  CUDA_VISIBLE_DEVICES=4 python3 05_train_colgemma3.py
  CUDA_VISIBLE_DEVICES=4 python3 05_train_colgemma3.py --test
  CUDA_VISIBLE_DEVICES=4 python3 05_train_colgemma3.py --batch-size 8 --grad-accum 16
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

# transformers PEFT 통합의 'llava'/'gemma3' model_type KeyError 우회
try:
    from transformers.integrations import peft as _peft_int
    _orig_convert = _peft_int._convert_peft_config_moe
    def _patched_convert(peft_config, model_type):
        try:
            return _orig_convert(peft_config, model_type)
        except KeyError:
            return peft_config
    _peft_int._convert_peft_config_moe = _patched_convert
except Exception:
    pass

from colpali_engine.collators import VisualRetrieverCollator
from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.loss.late_interaction_losses import ColbertLoss
from colpali_engine.models import ColGemma3, ColGemmaProcessor3
from colpali_engine.trainer.colmodel_training import ColModelTraining, ColModelTrainingConfig
from colpali_engine.trainer.contrastive_trainer import ContrastiveTrainer
from colpali_engine.utils.gpu_stats import print_summary

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
BASE_DIR      = Path("/DATA3/users/share/03.project/colpali_training")
DATA_BASE     = Path("/DATA3/users/share/01.DATA/colpali_korean_trainning_data")
COLNETRA_PATH = "/DATA3/users/share/02.models/ColNetraEmbed"
OUTPUT_DIR    = BASE_DIR / "output" / "colgemma3_korean_v1"


# ── ColModelTraining 확장: callbacks 지원 ─────────────────────────────────────
class ColModelTrainingWithCallbacks(ColModelTraining):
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


# ── 합성 데이터 (테스트용) ─────────────────────────────────────────────────────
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
        img = Image.new("RGB", (896, 896), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 20, 876, 876], outline=(200, 200, 200), width=2)
        draw.text((30, 30), f"문서 {i+1}", fill=(0, 0, 0))
        draw.text((30, 70), f"페이지 내용 {i+1}", fill=(50, 50, 50))
        samples.append({"query": korean_queries[i % len(korean_queries)], "image": img})
    hf_ds = Dataset.from_list(samples)
    return ColPaliEngineDataset(hf_ds, pos_target_column_name="image")


# ── 인수 파싱 ──────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="ColGemma3 한국어 LoRA Fine-tuning")
    p.add_argument("--test", action="store_true", default=False)
    p.add_argument("--data-dir", type=str,
                   default=str(DATA_BASE / "colpali_korean_combined"))
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16,
                   help="per_device_train_batch_size (H100 95GB 기준 16 권장)")
    p.add_argument("--grad-accum", type=int, default=8,
                   help="gradient_accumulation_steps (effective batch = batch_size × grad_accum)")
    p.add_argument("--lr", type=float, default=5e-5,
                   help="fine-tuning LR (1차 2e-4보다 낮게)")
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--early-stopping-patience", type=int, default=3)
    p.add_argument("--no-early-stopping", action="store_true")
    p.add_argument("--max-length", type=int, default=64,
                   help="쿼리 max token length (한국어: 64 권장)")
    p.add_argument("--eval-samples", type=int, default=500,
                   help="eval 속도를 위한 test set 샘플 수 제한 (0=전체)")
    return p.parse_args()


# ── eval_steps 계산 ───────────────────────────────────────────────────────────
def compute_eval_steps(train_size: int, batch_size: int, grad_accum: int,
                       evals_per_epoch: int = 5) -> int:
    """
    effective_batch = batch_size × grad_accum
    eval_steps: epoch당 evals_per_epoch 회 평가
    """
    steps_per_epoch = math.ceil(train_size / batch_size)  # 실제 optimizer step 수 = steps / grad_accum
    optimizer_steps_per_epoch = math.ceil(steps_per_epoch / grad_accum)
    eval_steps = max(10, optimizer_steps_per_epoch // evals_per_epoch)
    return eval_steps


# ── 메인 ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    effective_batch = args.batch_size * args.grad_accum
    n_gpus = int(os.environ.get("WORLD_SIZE", 1))

    print(f"[INFO] ===== ColGemma3 Korean Fine-tuning v2 =====")
    print(f"[INFO] Base model  : {COLNETRA_PATH}")
    print(f"[INFO] Output      : {args.output_dir}")
    print(f"[INFO] GPU         : {os.environ.get('CUDA_VISIBLE_DEVICES', 'ALL')} (world={n_gpus})")
    print(f"[INFO] Batch/GPU   : {args.batch_size}")
    print(f"[INFO] Grad accum  : {args.grad_accum}")
    print(f"[INFO] Effective B : {effective_batch}  ← 1차(4)의 {effective_batch//4}배")
    print(f"[INFO] LR          : {args.lr}  ← 1차(2e-4)보다 낮게")
    print(f"[INFO] LoRA r/alpha: {args.lora_r}/{args.lora_alpha}")
    print(f"[INFO] Max length  : {args.max_length}")

    # ── 프로세서 로드 ──────────────────────────────────────────────────────────
    print("\n[INFO] Loading ColGemmaProcessor3...")
    processor = ColGemmaProcessor3.from_pretrained(
        COLNETRA_PATH,
        use_fast=True,
        max_length=args.max_length,
    )

    # ── 모델 로드 (ColNetraEmbed base) ─────────────────────────────────────────
    print("[INFO] Loading ColNetraEmbed as base model...")
    model = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    print(f"[INFO] Model dtype: {model.dtype} | params: {sum(p.numel() for p in model.parameters()):,}")

    # ── 데이터셋 ───────────────────────────────────────────────────────────────
    if args.test:
        print("[INFO] Using SYNTHETIC data (pipeline validation)...")
        train_dataset = make_synthetic_dataset(n_samples=64)
        eval_dataset  = make_synthetic_dataset(n_samples=16)
        train_size    = 64
        max_steps     = 20
        eval_steps    = 10
        save_steps    = 10
        warmup_steps  = 2
        logging_steps = 2
    else:
        print(f"\n[INFO] Loading dataset from {args.data_dir}...")
        from datasets import load_from_disk
        ds = load_from_disk(args.data_dir)
        train_dataset = ColPaliEngineDataset(ds["train"], pos_target_column_name="image")
        # eval set 크기 제한 (eval 속도: 500개 ≈ 4분, 4133개 ≈ 50분)
        eval_ds = ds["test"]
        if args.eval_samples > 0 and len(eval_ds) > args.eval_samples:
            eval_ds = eval_ds.select(range(args.eval_samples))
        eval_dataset  = ColPaliEngineDataset(eval_ds, pos_target_column_name="image")
        train_size    = len(ds["train"])
        max_steps     = -1
        eval_steps    = compute_eval_steps(train_size, args.batch_size, args.grad_accum, evals_per_epoch=5)
        save_steps    = eval_steps
        warmup_steps  = args.warmup_steps
        logging_steps = 10

        optimizer_steps_total = math.ceil(
            train_size / (args.batch_size * args.grad_accum)
        ) * args.epochs
        print(f"[INFO] Train: {train_size:,}개 | Test(전체): {len(ds['test']):,}개 | Eval(사용): {len(eval_ds):,}개")
        print(f"[INFO] Optimizer steps/epoch: {optimizer_steps_total // args.epochs}")
        print(f"[INFO] eval_steps={eval_steps} (epoch당 ~5회 평가)")

    # ── 손실 함수 ──────────────────────────────────────────────────────────────
    loss_func = ColbertLoss(
        temperature=0.02,
        normalize_scores=True,
        use_smooth_max=False,
        pos_aware_negative_filtering=False,
    )

    # ── LoRA 설정 ──────────────────────────────────────────────────────────────
    # Gemma3 LLM 파트만 타겟 (vision_tower 제외)
    # custom_text_proj 포함 (ColBERT projection layer)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        init_lora_weights="gaussian",
        bias="none",
        task_type="FEATURE_EXTRACTION",
        target_modules=(
            "(.*(language_model).*(down_proj|gate_proj|up_proj|k_proj|q_proj|v_proj|o_proj).*$"
            "|.*(custom_text_proj).*$)"
        ),
    )

    # ── TrainingArguments ──────────────────────────────────────────────────────
    tr_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=max_steps,

        # 배치 설정 — effective batch = batch_size × grad_accum = 128
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(4, args.batch_size // 2),
        gradient_accumulation_steps=args.grad_accum,

        # 메모리 최적화 (H100 95GB 최대 활용)
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,

        # 평가 설정
        eval_strategy="steps",
        eval_steps=eval_steps,
        eval_on_start=True,

        # 저장 설정
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # 최적화
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",   # fine-tuning에 cosine 적합

        # 로깅
        logging_steps=logging_steps,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
    )

    # ── EarlyStopping ──────────────────────────────────────────────────────────
    callbacks = []
    if not args.no_early_stopping and not args.test:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=0.001,
            )
        )

    # ── 학습 ──────────────────────────────────────────────────────────────────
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

    print(f"\n[INFO] ===== 학습 시작 =====")
    print(f"[INFO] Effective batch: {effective_batch} (1차 대비 {effective_batch//4}배 향상)")
    print(f"[INFO] eval_loss 기준 best model 자동 복원")
    print(f"[INFO] EarlyStopping: patience={args.early_stopping_patience}")

    trainer = ColModelTrainingWithCallbacks(config, callbacks=callbacks)

    # trainable params 출력
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"[INFO] Trainable params: {trainable:,} / {total:,} ({trainable/total*100:.3f}%)")

    trainer.train()
    trainer.save()

    print(f"\n[INFO] Model saved: {args.output_dir}")
    print(f"[INFO] Best model (eval_loss 기준) 자동 복원 완료")


if __name__ == "__main__":
    main()
