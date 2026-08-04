"""
ColPali 한국어 모델 비교 평가 스크립트

비교 대상:
  1. Cognitive-Lab/ColNetraEmbed  (ColNETRAE 공개 모델)
  2. vidore/colpali-v1.2          (ColPali 공식 베이스라인)
  3. 우리 학습 모델               (ColPali base + Korean LoRA)

평가 데이터:
  - nayana_korean test  (18쌍, 고품질 수동 작성)
  - colpali_korean_v1 test (4115쌍, 자동 생성)  -- 선택적

메트릭:
  - Recall@1, Recall@5, Recall@10
  - MRR (Mean Reciprocal Rank)
  - NDCG@10

사용법:
  python3 04_evaluate.py
  python3 04_evaluate.py --dataset nayana        # nayana만
  python3 04_evaluate.py --dataset v1            # v1 test만
  python3 04_evaluate.py --dataset both          # 둘 다
  python3 04_evaluate.py --skip-colnetra         # ColNetraEmbed 스킵
"""

import argparse
import sys
import os
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/DATA3/users/share/03.project/colpali_training/colpali")

# transformers PEFT 통합의 'llava' model_type KeyError 우회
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

# ── 경로 설정 ─────────────────────────────────────────────────────────────────
COLNETRA_PATH      = "/DATA3/users/share/02.models/ColNetraEmbed"
OUR_LORA_PATH      = "/DATA3/users/share/03.project/colpali_training/output/colpali_korean_lora_v1"
OUR_COLGEMMA3_PATH   = "/DATA3/users/share/03.project/colpali_training/output/colgemma3_korean_v1"
OUR_COLGEMMA3_V3_PATH = "/DATA3/users/share/03.project/colpali_training/output/colgemma3_korean_v3"
OUR_COLGEMMA3_V4_PATH = "/DATA3/users/share/03.project/colpali_training/output/colgemma3_korean_v4"
COLPALI_BASE       = "vidore/colpali-v1.2"
COLPALI_PT         = "vidore/colpaligemma-3b-pt-448-base"

NAYANA_PATH    = "/DATA3/users/share/01.DATA/colpali_korean_trainning_data/nayana_korean"
V1_PATH        = "/DATA3/users/share/01.DATA/colpali_korean_trainning_data/colpali_korean_v1/dataset"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ── 메트릭 계산 ───────────────────────────────────────────────────────────────
def compute_metrics(scores: np.ndarray, ks=(1, 5, 10)) -> dict:
    """
    scores: (n_queries, n_docs) — 대각선이 정답 (query i → doc i)
    """
    n = scores.shape[0]
    ranks = []
    for i in range(n):
        row = scores[i]
        # 내림차순 정렬 후 정답 위치
        order = np.argsort(-row)
        rank = np.where(order == i)[0][0] + 1  # 1-indexed
        ranks.append(rank)

    ranks = np.array(ranks)
    metrics = {}
    for k in ks:
        metrics[f"Recall@{k}"] = float((ranks <= k).mean())
    metrics["MRR"] = float((1.0 / ranks).mean())
    metrics["NDCG@10"] = float(np.mean([
        1.0 / np.log2(r + 1) if r <= 10 else 0.0 for r in ranks
    ]))
    return metrics


def print_metrics(name: str, metrics: dict, n: int):
    print(f"\n{'='*50}")
    print(f"  {name}  (n={n})")
    print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}  ({v*100:.2f}%)")


# ── 임베딩 추출 ───────────────────────────────────────────────────────────────
def pad_and_stack(emb_list: list) -> torch.Tensor:
    """가변 길이 임베딩 텐서 리스트를 최대 길이로 패딩하여 스택."""
    max_len = max(e.shape[1] for e in emb_list)
    dim = emb_list[0].shape[2]
    out = torch.zeros(len(emb_list), max_len, dim, dtype=emb_list[0].dtype)
    for i, e in enumerate(emb_list):
        out[i, :e.shape[1]] = e[0]
    return out


def embed_colpali(model, processor, queries, images, q_batch=32, i_batch=16):
    """ColPali/ColNetraEmbed 임베딩 추출 — 배치 처리로 GPU 최대 활용."""
    model.eval()
    q_embs_list, i_embs_list = [], []

    # 쿼리: 배치 단위로 처리 (같은 배치 내에서 processor가 알아서 패딩)
    for start in tqdm(range(0, len(queries), q_batch), desc="  query embed"):
        batch_q = queries[start:start+q_batch]
        with torch.no_grad():
            inputs = processor.process_queries(batch_q).to(DEVICE)
            emb = model(**inputs)          # (b, sq, dim)
        for j in range(emb.shape[0]):
            q_embs_list.append(emb[j:j+1].cpu().half())

    # 이미지: 배치 처리
    for start in tqdm(range(0, len(images), i_batch), desc="  image embed"):
        batch_i = images[start:start+i_batch]
        with torch.no_grad():
            inputs = processor.process_images(batch_i).to(DEVICE)
            emb = model(**inputs)          # (b, si, dim)
        for j in range(emb.shape[0]):
            i_embs_list.append(emb[j:j+1].cpu().half())

    q_embs = pad_and_stack(q_embs_list)   # (n_q, max_sq, dim)
    i_embs = pad_and_stack(i_embs_list)   # (n_i, max_si, dim)
    return q_embs, i_embs


def colbert_score_matrix_safe(q_embs, i_embs, q_chunk=16, d_chunk=100) -> np.ndarray:
    """
    ColBERT MaxSim 배치 스코어링.
    q_chunk × d_chunk 단위로 처리해 GPU 메모리 절약.
    score(q,d) = Σ_t max_s  q_t · d_s
    """
    n_q = q_embs.shape[0]
    n_d = i_embs.shape[0]
    scores = np.zeros((n_q, n_d), dtype=np.float32)

    with tqdm(total=n_q, desc="  scoring") as pbar:
        for qi in range(0, n_q, q_chunk):
            qb = q_embs[qi:qi+q_chunk].to(DEVICE)        # (bq, sq, d)
            row = torch.zeros(qb.shape[0], n_d, device=DEVICE)
            for di in range(0, n_d, d_chunk):
                db = i_embs[di:di+d_chunk].to(DEVICE)    # (bd, sd, d)
                # (bq, sq, bd, sd)
                sim = torch.einsum("bqd,nsd->bqns", qb.float(), db.float())
                maxsim = sim.amax(dim=-1)                 # (bq, sq, bd)
                row[:, di:di+d_chunk] = maxsim.sum(dim=1) # (bq, bd)
                del db, sim, maxsim
            scores[qi:qi+q_chunk] = row.cpu().numpy()
            del qb, row
            torch.cuda.empty_cache()
            pbar.update(min(q_chunk, n_q - qi))

    return scores


# ── 데이터셋 로드 ─────────────────────────────────────────────────────────────
def load_dataset_pairs(path: str, split: str = "test", max_samples: int = 0):
    from datasets import load_from_disk
    ds = load_from_disk(path)
    data = ds[split]
    if max_samples > 0:
        data = data.select(range(min(max_samples, len(data))))
    queries = data["query"]
    images  = [img.convert("RGB") for img in data["image"]]
    print(f"  Loaded {len(queries)} samples from {Path(path).name}/{split}")
    return queries, images


# ── 모델 로드 함수들 ──────────────────────────────────────────────────────────
def load_colnetra():
    """ColNetraEmbed 로드 (ColGemma3 아키텍처 기반)."""
    print("\n[LOAD] ColNetraEmbed (ColGemma3)...")
    from colpali_engine.models import ColGemma3, ColGemmaProcessor3
    processor = ColGemmaProcessor3.from_pretrained(COLNETRA_PATH, use_fast=True)
    model = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    return model, processor


def load_colpali_base():
    """vidore/colpali-v1.2 베이스라인 로드."""
    print("\n[LOAD] ColPali-v1.2 (baseline)...")
    from colpali_engine.models import ColPali, ColPaliProcessor
    processor = ColPaliProcessor.from_pretrained(COLPALI_BASE, max_length=50)
    model = ColPali.from_pretrained(COLPALI_BASE, torch_dtype=torch.bfloat16)
    # tied weight fix: lm_head가 meta tensor로 남는 문제 방지
    model.model.lm_head.weight = model.model.model.language_model.embed_tokens.weight
    model.config.use_cache = False
    model = model.to(DEVICE)
    model.eval()
    return model, processor


def load_our_model():
    """우리 학습 모델 (ColPali base + Korean LoRA) 로드."""
    print("\n[LOAD] Our Korean LoRA model...")
    from colpali_engine.models import ColPali, ColPaliProcessor
    from peft import LoraConfig, get_peft_model
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    import json

    processor = ColPaliProcessor.from_pretrained(OUR_LORA_PATH, max_length=50)
    base = ColPali.from_pretrained(COLPALI_PT, torch_dtype=torch.bfloat16)
    base.model.lm_head.weight = base.model.model.language_model.embed_tokens.weight
    base.config.use_cache = False

    # adapter_config.json에서 LoRA 설정 로드
    adapter_cfg_path = Path(OUR_LORA_PATH) / "adapter_config.json"
    with open(adapter_cfg_path) as f:
        adapter_cfg = json.load(f)
    lora_config = LoraConfig(
        r=adapter_cfg["r"],
        lora_alpha=adapter_cfg["lora_alpha"],
        lora_dropout=adapter_cfg["lora_dropout"],
        bias=adapter_cfg["bias"],
        task_type=adapter_cfg.get("task_type", "FEATURE_EXTRACTION"),
        target_modules=adapter_cfg["target_modules"],
        init_lora_weights=adapter_cfg.get("init_lora_weights", "gaussian"),
    )
    model = get_peft_model(base, lora_config)

    # safetensors 가중치 직접 로드 (transformers PEFT 통합 우회)
    weights_path = Path(OUR_LORA_PATH) / "adapter_model.safetensors"
    adapter_weights = load_file(str(weights_path))
    set_peft_model_state_dict(model, adapter_weights)

    model = model.to(DEVICE)
    model.eval()
    return model, processor


def load_our_colgemma3_model():
    """v2: ColNetraEmbed base + Korean LoRA fine-tuning."""
    print("\n[LOAD] Ours-v2 (ColGemma3 KorLoRA)...")
    from colpali_engine.models import ColGemma3, ColGemmaProcessor3
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    import json

    processor = ColGemmaProcessor3.from_pretrained(OUR_COLGEMMA3_PATH, use_fast=True)
    base = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16)
    base.config.use_cache = False

    adapter_cfg_path = Path(OUR_COLGEMMA3_PATH) / "adapter_config.json"
    with open(adapter_cfg_path) as f:
        adapter_cfg = json.load(f)
    lora_config = LoraConfig(
        r=adapter_cfg["r"],
        lora_alpha=adapter_cfg["lora_alpha"],
        lora_dropout=adapter_cfg["lora_dropout"],
        bias=adapter_cfg["bias"],
        task_type=adapter_cfg.get("task_type", "FEATURE_EXTRACTION"),
        target_modules=adapter_cfg["target_modules"],
        init_lora_weights=adapter_cfg.get("init_lora_weights", "gaussian"),
    )
    model = get_peft_model(base, lora_config)
    weights_path = Path(OUR_COLGEMMA3_PATH) / "adapter_model.safetensors"
    adapter_weights = load_file(str(weights_path))
    set_peft_model_state_dict(model, adapter_weights)
    model = model.to(DEVICE)
    model.eval()
    return model, processor


def load_our_colgemma3_v4_model():
    """v4: ColNetraEmbed base + Korean LoRA (r=16, effective_batch=512, lr=5e-5)."""
    print("\n[LOAD] Ours-v4 (ColGemma3 KorLoRA batch512)...")
    from colpali_engine.models import ColGemma3, ColGemmaProcessor3
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    import json

    processor = ColGemmaProcessor3.from_pretrained(OUR_COLGEMMA3_V4_PATH, use_fast=True)
    base = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16)
    base.config.use_cache = False

    adapter_cfg_path = Path(OUR_COLGEMMA3_V4_PATH) / "adapter_config.json"
    with open(adapter_cfg_path) as f:
        adapter_cfg = json.load(f)
    lora_config = LoraConfig(
        r=adapter_cfg["r"],
        lora_alpha=adapter_cfg["lora_alpha"],
        lora_dropout=adapter_cfg["lora_dropout"],
        bias=adapter_cfg["bias"],
        task_type=adapter_cfg.get("task_type", "FEATURE_EXTRACTION"),
        target_modules=adapter_cfg["target_modules"],
        init_lora_weights=adapter_cfg.get("init_lora_weights", "gaussian"),
    )
    model = get_peft_model(base, lora_config)
    weights_path = Path(OUR_COLGEMMA3_V4_PATH) / "adapter_model.safetensors"
    adapter_weights = load_file(str(weights_path))
    set_peft_model_state_dict(model, adapter_weights)
    model = model.to(DEVICE)
    model.eval()
    return model, processor


def load_our_colgemma3_v3_model():
    """v3: ColNetraEmbed base + Korean LoRA fine-tuning (r=32)."""
    print("\n[LOAD] Ours-v3 (ColGemma3 KorLoRA r=32)...")
    from colpali_engine.models import ColGemma3, ColGemmaProcessor3
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    import json

    processor = ColGemmaProcessor3.from_pretrained(OUR_COLGEMMA3_V3_PATH, use_fast=True)
    base = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16)
    base.config.use_cache = False

    adapter_cfg_path = Path(OUR_COLGEMMA3_V3_PATH) / "adapter_config.json"
    with open(adapter_cfg_path) as f:
        adapter_cfg = json.load(f)
    lora_config = LoraConfig(
        r=adapter_cfg["r"],
        lora_alpha=adapter_cfg["lora_alpha"],
        lora_dropout=adapter_cfg["lora_dropout"],
        bias=adapter_cfg["bias"],
        task_type=adapter_cfg.get("task_type", "FEATURE_EXTRACTION"),
        target_modules=adapter_cfg["target_modules"],
        init_lora_weights=adapter_cfg.get("init_lora_weights", "gaussian"),
    )
    model = get_peft_model(base, lora_config)
    weights_path = Path(OUR_COLGEMMA3_V3_PATH) / "adapter_model.safetensors"
    adapter_weights = load_file(str(weights_path))
    set_peft_model_state_dict(model, adapter_weights)
    model = model.to(DEVICE)
    model.eval()
    return model, processor


# ── 단일 모델 평가 ─────────────────────────────────────────────────────────────
def evaluate_model(name, model, processor, datasets: dict, max_v1=500) -> dict:
    results = {}
    for ds_name, (queries, images) in datasets.items():
        print(f"\n[EVAL] {name} on {ds_name}...")
        q_embs, i_embs = embed_colpali(model, processor, queries, images)
        scores = colbert_score_matrix_safe(q_embs, i_embs)
        metrics = compute_metrics(scores)
        print_metrics(f"{name} / {ds_name}", metrics, len(queries))
        results[ds_name] = metrics

    return results


# ── 메인 ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["nayana", "v1", "both"], default="nayana")
    p.add_argument("--max-v1", type=int, default=500, help="v1 test 최대 샘플 수")
    p.add_argument("--skip-colnetra", action="store_true")
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--skip-ours", action="store_true")
    p.add_argument("--skip-v2", action="store_true")
    p.add_argument("--skip-v3", action="store_true")
    p.add_argument("--skip-v4", action="store_true")
    p.add_argument("--gpu", type=str, default="0")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print(f"[INFO] Device: {DEVICE} (GPU {args.gpu})")

    # 데이터셋 로드
    datasets = {}
    if args.dataset in ("nayana", "both"):
        q, i = load_dataset_pairs(NAYANA_PATH, split="test")
        datasets["nayana_test"] = (q, i)
    if args.dataset in ("v1", "both"):
        q, i = load_dataset_pairs(V1_PATH, split="test", max_samples=args.max_v1)
        datasets["v1_test"] = (q, i)

    all_results = {}

    # 1. ColNetraEmbed
    if not args.skip_colnetra:
        if not Path(COLNETRA_PATH).exists():
            print(f"[SKIP] ColNetraEmbed not found at {COLNETRA_PATH}")
        else:
            model, proc = load_colnetra()
            all_results["ColNetraEmbed"] = evaluate_model("ColNetraEmbed", model, proc, datasets)
            del model; torch.cuda.empty_cache()

    # 2. ColPali-v1.2 베이스라인
    if not args.skip_baseline:
        model, proc = load_colpali_base()
        all_results["ColPali-v1.2"] = evaluate_model("ColPali-v1.2", model, proc, datasets)
        del model; torch.cuda.empty_cache()

    # 3. 우리 모델 (v1: ColPali KorLoRA)
    if not args.skip_ours:
        if not Path(OUR_LORA_PATH).exists():
            print(f"[SKIP] Ours(KorLoRA) not found at {OUR_LORA_PATH}")
        else:
            model, proc = load_our_model()
            all_results["Ours-v1(KorLoRA)"] = evaluate_model("Ours-v1(KorLoRA)", model, proc, datasets)
            del model; torch.cuda.empty_cache()

    # 4. 우리 모델 (v2: ColGemma3 KorLoRA)
    if not args.skip_v2:
        if not Path(OUR_COLGEMMA3_PATH).exists():
            print(f"[SKIP] Ours-v2 not found at {OUR_COLGEMMA3_PATH}")
        else:
            model, proc = load_our_colgemma3_model()
            all_results["Ours-v2(ColGemma3)"] = evaluate_model("Ours-v2(ColGemma3)", model, proc, datasets)
            del model; torch.cuda.empty_cache()

    # 5. 우리 모델 (v3: ColGemma3 KorLoRA r=32, effective=512, lr=3e-5)
    if not args.skip_v3:
        if not Path(OUR_COLGEMMA3_V3_PATH).exists():
            print(f"[SKIP] Ours-v3 not found at {OUR_COLGEMMA3_V3_PATH}")
        else:
            model, proc = load_our_colgemma3_v3_model()
            all_results["Ours-v3(r=32)"] = evaluate_model("Ours-v3(r=32)", model, proc, datasets)
            del model; torch.cuda.empty_cache()

    # 6. 우리 모델 (v4: ColGemma3 KorLoRA r=16, effective=512, lr=5e-5)
    if not args.skip_v4:
        if not Path(OUR_COLGEMMA3_V4_PATH).exists():
            print(f"[SKIP] Ours-v4 not found at {OUR_COLGEMMA3_V4_PATH}")
        else:
            model, proc = load_our_colgemma3_v4_model()
            all_results["Ours-v4(batch512)"] = evaluate_model("Ours-v4(batch512)", model, proc, datasets)
            del model; torch.cuda.empty_cache()

    # ── 최종 비교표 출력 ──────────────────────────────────────────────────────
    print("\n\n" + "="*70)
    print("  최종 비교 결과")
    print("="*70)

    for ds_name in datasets:
        print(f"\n  [ {ds_name} ]")
        header = f"  {'Model':<20}" + "  ".join(f"{'R@'+str(k):<10}" for k in [1,5,10]) + f"  {'MRR':<10}  {'NDCG@10':<10}"
        print(header)
        print("  " + "-"*68)
        for model_name, res in all_results.items():
            if ds_name not in res:
                continue
            m = res[ds_name]
            row = f"  {model_name:<20}"
            for k in [1, 5, 10]:
                v = m.get(f"Recall@{k}", 0)
                row += f"  {v:.4f}    "
            row += f"  {m.get('MRR',0):.4f}    "
            row += f"  {m.get('NDCG@10',0):.4f}"
            print(row)

    # JSON 저장
    import json
    out_path = Path("/DATA3/users/share/03.project/colpali_training/output/eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
