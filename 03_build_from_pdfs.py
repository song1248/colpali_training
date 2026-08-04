"""
ColPali 한국어 학습 데이터 생성 스크립트
소스: /DATA3/users/share/01.DATA/colpali_korean_trainning_data/pdfs/
VLM: OpenRouter google/gemini-2.5-flash-lite
출력: HuggingFace Dataset (query + image)

Features:
- 중간 저장: --save-every N PDFs마다 shard 저장 (재시작 가능)
- 진행 상황: progress.json에 처리된 PDF 기록
- 필터링: 길이·지시어 검사로 저품질 쿼리 제거
- 3종 쿼리: broad(주제형) / specific(세부사실형) / visual(시각요소형)

Usage:
    python3 03_build_from_pdfs.py --max-pdfs 1000 --save-every 100
    python3 03_build_from_pdfs.py --dry-run --max-pdfs 5   # API 없이 파이프라인 검증
    python3 03_build_from_pdfs.py --finalize                # shard 합쳐서 최종 dataset 생성
"""

import argparse
import base64
import io
import json
import os
import random
import time
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


# ── 환경 변수 로드 ─────────────────────────────────────────────────────────────
def load_env():
    for p in [Path(__file__).parent / ".env", Path.cwd() / ".env"]:
        if p.exists():
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())

load_env()


# ── 프롬프트 ──────────────────────────────────────────────────────────────────
QUERY_GENERATION_PROMPT = """당신은 한국어 멀티모달 문서 검색 시스템을 위한 쿼리 생성 전문가입니다.

이 PDF 페이지 이미지를 보고, 사용자가 대규모 문서 코퍼스에서 이 페이지를 찾기 위해
사용할 수 있는 3가지 유형의 검색 쿼리를 생성하세요.

[쿼리 유형]
1. 주제형(broad): 이 페이지의 핵심 주제나 내용을 다루는 폭넓은 검색 쿼리
2. 세부사실형(specific): 이 페이지의 특정 수치, 이름, 날짜, 사실에 집중하는 쿼리
3. 시각요소형(visual): 이 페이지의 표, 그래프, 차트, 로고, 도식 등 시각 정보에 관한 쿼리
   (시각 요소가 없으면 다른 유형의 세부 쿼리로 대체)

[규칙]
- 사용자가 이 문서의 존재를 모른다는 가정하에 쿼리를 작성하세요
- 쿼리의 답은 반드시 이 페이지 이미지에서 찾을 수 있어야 합니다
- 쿼리 길이: 10~60자 (너무 짧거나 긴 것 금지)
- "이 페이지", "이 문서", "여기서", "본 페이지" 등의 지시어 사용 금지
- 각 쿼리가 왜 효과적인지 한 줄로 먼저 설명하세요 (explain-then-generate)

반드시 다음 JSON 형식으로만 응답하세요:
{
  "broad": {
    "why": "효과적인 이유",
    "query": "주제형 쿼리",
    "answer": ["핵심 답변 단어1", "답변 단어2"]
  },
  "specific": {
    "why": "효과적인 이유",
    "query": "세부사실형 쿼리",
    "answer": ["핵심 답변 단어1"]
  },
  "visual": {
    "why": "효과적인 이유",
    "query": "시각요소형 쿼리",
    "answer": ["핵심 답변 단어1", "답변 단어2"]
  }
}
쿼리를 생성하기 어려운 페이지(빈 페이지, 목차만 있는 페이지 등)는 null을 반환하세요."""


# ── VLM 클라이언트 ─────────────────────────────────────────────────────────────
def get_client():
    from openai import OpenAI
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set")
    return OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")


def image_to_base64(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode()


def generate_queries(client, img: Image.Image, model: str) -> dict | None:
    b64 = image_to_base64(img)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"}},
                    {"type": "text", "text": QUERY_GENERATION_PROMPT},
                ],
            }],
            max_tokens=700,
            temperature=0.7,
        )
        text = resp.choices[0].message.content.strip()
        if text.lower() in ("null", "none", ""):
            return None
        if "```" in text:
            for p in text.split("```"):
                p = p.lstrip("json").strip()
                if p.startswith("{"):
                    text = p
                    break
        return json.loads(text)
    except Exception as e:
        print(f"      [WARN] VLM 실패: {e}")
        return None


# ── 쿼리 필터링 ───────────────────────────────────────────────────────────────
FORBIDDEN_PREFIXES = ["이 페이지", "이 문서", "여기서", "본 페이지", "해당 페이지", "위 페이지"]


def is_valid_query(q: str, a: list) -> bool:
    if not isinstance(q, str):
        return False
    q = q.strip()
    if not (10 <= len(q) <= 60):
        return False
    if not a or not any(str(x).strip() for x in a):
        return False
    for prefix in FORBIDDEN_PREFIXES:
        if q.startswith(prefix):
            return False
    return True


def extract_samples(result: dict | None, img: Image.Image) -> list[dict]:
    if not result or not isinstance(result, dict):
        return []
    samples = []
    for qtype in ["broad", "specific", "visual"]:
        item = result.get(qtype)
        if not isinstance(item, dict):
            continue
        q = (item.get("query") or "").strip()
        a = item.get("answer") or []
        if is_valid_query(q, a):
            samples.append({"query": q, "answer": a, "type": qtype, "image": img})
    return samples


# ── PDF 처리 ──────────────────────────────────────────────────────────────────
def sample_pages(pdf_path: Path, n: int = 3, dpi: int = 150, max_size: int = 1120) -> list[Image.Image]:
    images = []
    try:
        doc = fitz.open(str(pdf_path))
        total = len(doc)
        if total == 0:
            return images

        candidates = list(range(total))
        if total > 4:
            candidates = candidates[1:-1]

        if len(candidates) <= n:
            selected = candidates
        else:
            step = len(candidates) / n
            selected = [candidates[int(i * step)] for i in range(n)]

        for idx in selected:
            page = doc[idx]
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.LANCZOS)
            images.append(img)

        doc.close()
    except Exception as e:
        print(f"    [WARN] PDF 렌더링 실패: {e}")
    return images


# ── shard 저장/로드 ────────────────────────────────────────────────────────────
def save_shard(samples: list[dict], shard_dir: Path, shard_idx: int):
    """샘플 목록을 parquet shard로 저장."""
    from datasets import Dataset
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"shard_{shard_idx:04d}"
    ds = Dataset.from_list([
        {"query": s["query"], "image": s["image"], "answer": s["answer"], "type": s["type"]}
        for s in samples
    ])
    ds.save_to_disk(str(shard_path))
    print(f"  [SHARD] {shard_path.name} 저장: {len(samples)}개 샘플")


def finalize_dataset(shard_dir: Path, output_dir: Path, train_ratio: float = 0.9):
    """모든 shard를 합쳐 최종 train/test dataset 생성."""
    from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk

    shard_paths = sorted(shard_dir.glob("shard_*"))
    if not shard_paths:
        print("[ERROR] shard 없음")
        return

    print(f"[FINALIZE] {len(shard_paths)}개 shard 로드 중...")
    all_ds = []
    for sp in shard_paths:
        try:
            ds = load_from_disk(str(sp))
            all_ds.append(ds)
        except Exception as e:
            print(f"  [WARN] {sp.name} 로드 실패: {e}")

    if not all_ds:
        print("[ERROR] 로드된 shard 없음")
        return

    combined = concatenate_datasets(all_ds)
    combined = combined.shuffle(seed=42)
    total = len(combined)
    split = max(1, int(total * train_ratio))

    ds_dict = DatasetDict({
        "train": combined.select(range(split)),
        "test":  combined.select(range(split, total)),
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(output_dir))

    print(f"[FINALIZE] 완료: {output_dir}")
    print(f"  전체: {total}개 | Train: {split}개 | Test: {total-split}개")

    from collections import Counter
    type_dist = Counter(combined["type"])
    print(f"  유형 분포: {dict(type_dist)}")
    return ds_dict


# ── 진행 상황 관리 ─────────────────────────────────────────────────────────────
def load_progress(progress_file: Path) -> set:
    if progress_file.exists():
        with open(progress_file) as f:
            return set(json.load(f))
    return set()


def save_progress(progress_file: Path, done: set):
    with open(progress_file, "w") as f:
        json.dump(list(done), f)


# ── 메인 ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pdf-dir", default="/DATA3/users/share/01.DATA/colpali_korean_trainning_data/pdfs")
    p.add_argument("--output-dir", default="/DATA3/users/share/01.DATA/colpali_korean_trainning_data/colpali_korean_v1")
    p.add_argument("--max-pdfs", type=int, default=0, help="처리할 최대 PDF 수 (0=전체)")
    p.add_argument("--pages-per-pdf", type=int, default=3)
    p.add_argument("--vlm-model", default="google/gemini-2.5-flash-lite")
    p.add_argument("--request-delay", type=float, default=0.5)
    p.add_argument("--save-every", type=int, default=100, help="N개 PDF마다 shard 저장")
    p.add_argument("--train-ratio", type=float, default=0.9)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--finalize", action="store_true", help="기존 shard를 합쳐 최종 dataset 생성")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir   = Path(args.output_dir)
    shard_dir = out_dir / "shards"
    progress_file = out_dir / "progress.json"

    # --finalize 모드
    if args.finalize:
        finalize_dataset(shard_dir, out_dir / "dataset", args.train_ratio)
        return

    pdf_dir = Path(args.pdf_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    done_pdfs = load_progress(progress_file)
    pdf_files = sorted(pdf_dir.glob("*"))
    pdf_files = [f for f in pdf_files if f.is_file() and str(f) not in done_pdfs]
    if args.max_pdfs > 0:
        pdf_files = pdf_files[:args.max_pdfs]

    # 현재 shard 번호 계산
    existing_shards = sorted(shard_dir.glob("shard_*")) if shard_dir.exists() else []
    shard_idx = len(existing_shards)

    print(f"[INFO] PDF 디렉토리: {pdf_dir}")
    print(f"[INFO] 처리할 PDF: {len(pdf_files)}개 (이미 완료: {len(done_pdfs)}개)")
    print(f"[INFO] 모델: {args.vlm_model}")
    print(f"[INFO] {args.save_every}개 PDF마다 shard 저장 (현재 shard #{shard_idx}부터)")
    print(f"[INFO] 출력: {out_dir}")

    client = None if args.dry_run else get_client()
    batch_samples = []
    stats = {"pdf": 0, "page": 0, "sample": 0, "api_fail": 0, "filtered": 0}

    for pdf_path in pdf_files:
        stats["pdf"] += 1
        print(f"\n[{stats['pdf']}/{len(pdf_files)}] {pdf_path.name[:60]}", flush=True)

        pages = sample_pages(pdf_path, n=args.pages_per_pdf)
        if not pages:
            print("  → 렌더링 실패, 스킵", flush=True)
            done_pdfs.add(str(pdf_path))
            continue

        for page_idx, img in enumerate(pages):
            stats["page"] += 1
            print(f"  Page {page_idx+1}/{len(pages)}: {img.size}", end=" → ", flush=True)

            if args.dry_run:
                result = {
                    "broad":    {"why": "test", "query": f"테스트 주제형 쿼리 {stats['page']}", "answer": ["테스트"]},
                    "specific": {"why": "test", "query": f"테스트 세부사실형 쿼리 {stats['page']}", "answer": ["값"]},
                    "visual":   {"why": "test", "query": f"테스트 시각요소형 쿼리 {stats['page']}", "answer": ["표"]},
                }
            else:
                result = generate_queries(client, img, args.vlm_model)
                if result is None:
                    stats["api_fail"] += 1
                    print("VLM null/실패", flush=True)
                    time.sleep(args.request_delay)
                    continue
                time.sleep(args.request_delay)

            samples = extract_samples(result, img)
            stats["filtered"] += 3 - len(samples)
            stats["sample"] += len(samples)
            batch_samples.extend(samples)
            print(f"{len(samples)}개 쿼리 (누적: {stats['sample']}개)", flush=True)

        done_pdfs.add(str(pdf_path))

        # N개 PDF마다 shard 저장
        if stats["pdf"] % args.save_every == 0 and batch_samples:
            save_shard(batch_samples, shard_dir, shard_idx)
            shard_idx += 1
            batch_samples = []
            save_progress(progress_file, done_pdfs)
            print(f"\n[CHECKPOINT] PDF:{stats['pdf']} | 총 샘플:{stats['sample']} | 실패:{stats['api_fail']}\n", flush=True)

    # 마지막 남은 samples 저장
    if batch_samples:
        save_shard(batch_samples, shard_dir, shard_idx)
        save_progress(progress_file, done_pdfs)

    print(f"\n[DONE] 처리 완료")
    print(f"  PDF: {stats['pdf']}개 | 페이지: {stats['page']}개")
    print(f"  생성: {stats['sample']}개 | 필터 제거: {stats['filtered']}개 | API 실패: {stats['api_fail']}개")
    print(f"\n최종 dataset 생성:")
    print(f"  python3 03_build_from_pdfs.py --finalize --output-dir {out_dir}")

    # 자동 finalize
    finalize_dataset(shard_dir, out_dir / "dataset", args.train_ratio)


if __name__ == "__main__":
    main()
