"""
ViDoRe (영어) 벤치마크 평가
비교: ColNetraEmbed vs ColPali-v1.2 vs Ours-v2(ColGemma3KorLoRA)

영어 성능 저하 여부 확인용.
ViDoRe 표준 메트릭: NDCG@5

사용법:
  CUDA_VISIBLE_DEVICES=4 python3 06_evaluate_vidore.py
  CUDA_VISIBLE_DEVICES=4 python3 06_evaluate_vidore.py --skip-baseline --skip-ours
"""

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, "/DATA3/users/share/03.project/colpali_training/colpali")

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

# ── 경로 ──────────────────────────────────────────────────────────────────────
COLNETRA_PATH     = "/DATA3/users/share/02.models/ColNetraEmbed"
OUR_V2_PATH       = "/DATA3/users/share/03.project/colpali_training/output/colgemma3_korean_v1"
COLPALI_BASE      = "vidore/colpali-v1.2"
COLPALI_PT        = "vidore/colpaligemma-3b-pt-448-base"
VIDORE_ROOT       = "/DATA3/users/ssh/VAIVRAG_project/DATA/ViDoRe"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── ViDoRe 데이터셋 목록 ──────────────────────────────────────────────────────
VIDORE_DATASETS = {
    "arxivqa":        "arxivqa_test_subsampled",
    "docvqa":         "docvqa_test_subsampled",
    "infovqa":        "infovqa_test_subsampled",
    "tabfquad":       "tabfquad_test_subsampled",
    "shiftproject":   "shiftproject_test",
    "synth_ai":       "syntheticDocQA_artificial_intelligence_test",
    "synth_energy":   "syntheticDocQA_energy_test",
    "synth_gov":      "syntheticDocQA_government_reports_test",
    "synth_health":   "syntheticDocQA_healthcare_industry_test",
    "tatdqa":         "tatdqa_test",
}


# ── Arrow 파일 로드 ───────────────────────────────────────────────────────────
def find_arrow_files(dataset_dir: Path):
    return sorted(dataset_dir.rglob("*.arrow"))


def load_vidore_dataset(name: str, ds_subdir: str, max_samples: int = 0):
    ds_path = Path(VIDORE_ROOT) / ds_subdir
    arrow_files = find_arrow_files(ds_path)
    if not arrow_files:
        print(f"  [SKIP] No arrow files in {ds_path}")
        return None, None

    tables = []
    for af in arrow_files:
        reader = pa.ipc.open_stream(af)
        tables.append(reader.read_all())
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]

    if max_samples > 0:
        table = table.slice(0, min(max_samples, len(table)))

    raw_queries = table["query"].to_pylist()
    raw_images = table["image"].to_pylist()
    queries, images = [], []
    for q, row in zip(raw_queries, raw_images):
        if q is None:
            continue
        img = Image.open(io.BytesIO(row["bytes"])).convert("RGB")
        queries.append(q)
        images.append(img)

    print(f"  [{name}] {len(queries)} samples")
    return queries, images


# ── 메트릭 ────────────────────────────────────────────────────────────────────
def compute_metrics(scores: np.ndarray, ks=(1, 5, 10)) -> dict:
    n = scores.shape[0]
    ranks = []
    for i in range(n):
        order = np.argsort(-scores[i])
        rank = np.where(order == i)[0][0] + 1
        ranks.append(rank)
    ranks = np.array(ranks)
    metrics = {}
    for k in ks:
        metrics[f"R@{k}"] = float((ranks <= k).mean())
    metrics["MRR"] = float((1.0 / ranks).mean())
    metrics["NDCG@5"] = float(np.mean([
        1.0 / np.log2(r + 1) if r <= 5 else 0.0 for r in ranks
    ]))
    return metrics


# ── 임베딩 ────────────────────────────────────────────────────────────────────
def pad_and_stack(emb_list):
    max_len = max(e.shape[1] for e in emb_list)
    dim = emb_list[0].shape[2]
    out = torch.zeros(len(emb_list), max_len, dim, dtype=emb_list[0].dtype)
    for i, e in enumerate(emb_list):
        out[i, :e.shape[1]] = e[0]
    return out


def embed_colpali(model, processor, queries, images, q_batch=128, i_batch=128):
    model.eval()
    q_list, i_list = [], []
    for start in tqdm(range(0, len(queries), q_batch), desc="  query", leave=False):
        with torch.no_grad():
            inp = processor.process_queries(queries[start:start+q_batch]).to(DEVICE)
            emb = model(**inp)
        for j in range(emb.shape[0]):
            q_list.append(emb[j:j+1].cpu().half())

    for start in tqdm(range(0, len(images), i_batch), desc="  image", leave=False):
        with torch.no_grad():
            inp = processor.process_images(images[start:start+i_batch]).to(DEVICE)
            inp = {k: v for k, v in inp.items() if k != "labels"}
            emb = model(**inp)
        for j in range(emb.shape[0]):
            i_list.append(emb[j:j+1].cpu().half())

    return pad_and_stack(q_list), pad_and_stack(i_list)


def colbert_score(q_embs, i_embs, q_chunk=16, d_chunk=100):
    n_q, n_d = q_embs.shape[0], i_embs.shape[0]
    scores = np.zeros((n_q, n_d), dtype=np.float32)
    for qi in range(0, n_q, q_chunk):
        qb = q_embs[qi:qi+q_chunk].to(DEVICE)
        row = torch.zeros(qb.shape[0], n_d, device=DEVICE)
        for di in range(0, n_d, d_chunk):
            db = i_embs[di:di+d_chunk].to(DEVICE)
            sim = torch.einsum("bqd,nsd->bqns", qb.float(), db.float())
            row[:, di:di+d_chunk] = sim.amax(dim=-1).sum(dim=1)
            del db, sim
        scores[qi:qi+q_chunk] = row.cpu().numpy()
        del qb, row
        torch.cuda.empty_cache()
    return scores


# ── 모델 로더 ─────────────────────────────────────────────────────────────────
def load_colnetra():
    print("\n[LOAD] ColNetraEmbed...")
    from colpali_engine.models import ColGemma3, ColGemmaProcessor3
    proc = ColGemmaProcessor3.from_pretrained(COLNETRA_PATH, use_fast=True)
    model = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16).to(DEVICE)
    model.eval()
    return model, proc


def load_colpali_base():
    print("\n[LOAD] ColPali-v1.2...")
    from colpali_engine.models import ColPali, ColPaliProcessor
    proc = ColPaliProcessor.from_pretrained(COLPALI_BASE, max_length=50)
    model = ColPali.from_pretrained(COLPALI_BASE, torch_dtype=torch.bfloat16)
    # lm_head 비활성화: ColPali는 hidden_states만 사용, logits 불필요
    # batch×seq×vocab(257K) float 할당 방지 (63GB+ OOM 원인)
    import torch.nn as nn
    class _NoOpHead(nn.Module):
        def forward(self, x):
            return x.new_zeros(*x.shape[:-1], 1)
    model.model.lm_head = _NoOpHead()
    model.config.use_cache = False
    model = model.to(DEVICE)
    model.eval()
    return model, proc


def load_ours_v2():
    print("\n[LOAD] Ours-v2 (ColGemma3 KorLoRA)...")
    from colpali_engine.models import ColGemma3, ColGemmaProcessor3
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    import json

    proc = ColGemmaProcessor3.from_pretrained(OUR_V2_PATH, use_fast=True)
    base = ColGemma3.from_pretrained(COLNETRA_PATH, torch_dtype=torch.bfloat16)
    base.config.use_cache = False

    with open(Path(OUR_V2_PATH) / "adapter_config.json") as f:
        cfg = json.load(f)
    lora_config = LoraConfig(
        r=cfg["r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        bias=cfg["bias"], task_type=cfg.get("task_type", "FEATURE_EXTRACTION"),
        target_modules=cfg["target_modules"],
        init_lora_weights=cfg.get("init_lora_weights", "gaussian"),
    )
    model = get_peft_model(base, lora_config)
    weights = load_file(str(Path(OUR_V2_PATH) / "adapter_model.safetensors"))
    set_peft_model_state_dict(model, weights)
    model = model.to(DEVICE)
    model.eval()
    return model, proc


# ── 단일 모델 평가 ────────────────────────────────────────────────────────────
def evaluate_model_on_vidore(name, model, processor, datasets, q_batch=128, i_batch=128):
    results = {}
    for ds_name, (queries, images) in datasets.items():
        if queries is None:
            continue
        q_embs, i_embs = embed_colpali(model, processor, queries, images, q_batch=q_batch, i_batch=i_batch)
        scores = colbert_score(q_embs, i_embs)
        m = compute_metrics(scores)
        results[ds_name] = m
        print(f"  {name}/{ds_name}: R@1={m['R@1']:.4f} NDCG@5={m['NDCG@5']:.4f}")
    return results


# ── 메인 ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-colnetra",  action="store_true")
    p.add_argument("--skip-baseline",  action="store_true")
    p.add_argument("--skip-ours",      action="store_true")
    p.add_argument("--gpu",            type=str, default="4")
    p.add_argument("--max-samples",    type=int, default=0, help="0=전체")
    p.add_argument("--out-json",       type=str, default="output/eval_vidore_results.json")
    p.add_argument("--i-batch",        type=int, default=128, help="image embedding batch size")
    p.add_argument("--q-batch",        type=int, default=128, help="query embedding batch size")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    print(f"[INFO] Device: {DEVICE} | GPU: {args.gpu}")

    # 데이터 로드
    print("\n[INFO] Loading ViDoRe datasets...")
    datasets = {}
    for short_name, subdir in VIDORE_DATASETS.items():
        q, i = load_vidore_dataset(short_name, subdir, args.max_samples)
        if q is not None:
            datasets[short_name] = (q, i)

    all_results = {}

    # 1. ColNetraEmbed
    if not args.skip_colnetra:
        model, proc = load_colnetra()
        all_results["ColNetraEmbed"] = evaluate_model_on_vidore("ColNetraEmbed", model, proc, datasets, args.q_batch, args.i_batch)
        del model; torch.cuda.empty_cache()

    # 2. ColPali-v1.2
    if not args.skip_baseline:
        model, proc = load_colpali_base()
        all_results["ColPali-v1.2"] = evaluate_model_on_vidore("ColPali-v1.2", model, proc, datasets, args.q_batch, args.i_batch)
        del model; torch.cuda.empty_cache()

    # 3. Ours-v2
    if not args.skip_ours:
        if not Path(OUR_V2_PATH).exists():
            print(f"[SKIP] Ours-v2 not found at {OUR_V2_PATH}")
        else:
            model, proc = load_ours_v2()
            all_results["Ours-v2(KorLoRA)"] = evaluate_model_on_vidore("Ours-v2", model, proc, datasets, args.q_batch, args.i_batch)
            del model; torch.cuda.empty_cache()

    # ── 비교표 출력 ────────────────────────────────────────────────────────────
    print("\n\n" + "="*80)
    print("  ViDoRe 영어 벤치마크 최종 비교")
    print("="*80)

    ds_names = list(datasets.keys())
    model_names = list(all_results.keys())

    # 헤더
    header = f"  {'Dataset':<18}" + "".join(f"  {m[:18]:<20}" for m in model_names)
    print(f"\n  {'':18}" + "".join(f"  {'R@1':>8}{'NDCG@5':>10}" for _ in model_names))
    print("  " + "-"*76)

    ndcg_sums = {m: 0.0 for m in model_names}
    r1_sums   = {m: 0.0 for m in model_names}

    for ds in ds_names:
        row = f"  {ds:<18}"
        for mn in model_names:
            if mn in all_results and ds in all_results[mn]:
                m = all_results[mn][ds]
                row += f"  {m['R@1']:>7.4f} {m['NDCG@5']:>9.4f}"
                ndcg_sums[mn] += m["NDCG@5"]
                r1_sums[mn]   += m["R@1"]
            else:
                row += f"  {'N/A':>7} {'N/A':>9}"
        print(row)

    # 평균
    n = len(ds_names)
    print("  " + "-"*76)
    avg_row = f"  {'AVG':<18}"
    for mn in model_names:
        avg_row += f"  {r1_sums[mn]/n:>7.4f} {ndcg_sums[mn]/n:>9.4f}"
    print(avg_row)

    # JSON 저장
    import json
    out = Path(args.out_json)
    with open(out, "w") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVED] {out}")


if __name__ == "__main__":
    main()
