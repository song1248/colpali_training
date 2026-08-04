"""
Korean ColPali Training Data Preparation (OpenRouter VLM)
=========================================================
소스: HuggingFaceFW/finepdfs (kor_Hang config, 한국어만)
처리:
  1. 스트리밍으로 한국어 문서 로드 (전체 다운로드 없음)
  2. URL에서 PDF 다운로드 (개별 파일만)
  3. PyMuPDF로 페이지별 이미지 렌더링
  4. OpenRouter VLM으로 페이지에 대한 한국어 질문 생성
  5. HuggingFace Dataset으로 저장

Usage:
    # .env에서 OPENROUTER_API_KEY 로드 (자동)
    python 01_prepare_korean_data.py --max-samples 200 --output-dir data/korean_colpali
    python 01_prepare_korean_data.py --max-samples 20 --output-dir data/korean_test --dry-run
"""

import argparse
import base64
import io
import json
import os
import random
import time
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import fitz  # PyMuPDF
import requests
from PIL import Image

# .env 로드
def load_env(env_path: str = None):
    """현재 디렉토리 또는 지정 경로의 .env 파일 로드."""
    paths = [
        env_path,
        Path(__file__).parent / ".env",
        Path.cwd() / ".env",
    ]
    for p in paths:
        if p and Path(p).exists():
            with open(p) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())
            print(f"[ENV] Loaded from {p}")
            return
    print("[ENV] No .env file found, using environment variables")

load_env()


# ── OpenRouter VLM 클라이언트 ────────────────────────────────────────────────
def get_openrouter_client():
    from openai import OpenAI
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set in .env or environment")
    return OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )


def image_to_base64(img: Image.Image, format: str = "JPEG", quality: int = 85) -> str:
    """PIL 이미지를 base64 문자열로 변환."""
    buf = io.BytesIO()
    img_rgb = img.convert("RGB")
    img_rgb.save(buf, format=format, quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def generate_questions_for_page(
    client,
    img: Image.Image,
    model: str = "google/gemini-2.0-flash-exp:free",
    n_questions: int = 3,
) -> List[str]:
    """
    OpenRouter VLM으로 페이지 이미지에 대한 한국어 질문 생성.
    반환: 질문 문자열 리스트
    """
    b64 = image_to_base64(img)
    prompt = f"""이 문서 페이지 이미지를 보고, 이 페이지의 내용으로 답할 수 있는 구체적인 한국어 질문 {n_questions}개를 생성해주세요.

요구사항:
- 질문은 이 페이지의 실제 내용을 기반으로 해야 합니다
- 단순한 "무엇인가요?" 형태보다 구체적인 질문이 좋습니다
- 각 질문은 반드시 한국어로 작성하세요
- JSON 배열 형식으로만 응답하세요: ["질문1", "질문2", "질문3"]
- 다른 설명 없이 JSON만 출력하세요"""

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64}",
                            "detail": "auto",
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
            max_tokens=512,
            temperature=0.7,
        )
        text = resp.choices[0].message.content.strip()
        # JSON 파싱
        if text.startswith("["):
            questions = json.loads(text)
            return [q for q in questions if isinstance(q, str) and len(q) > 5]
        # JSON 블록 추출 시도
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            questions = json.loads(text[start:end])
            return [q for q in questions if isinstance(q, str) and len(q) > 5]
    except Exception as e:
        print(f"    [WARN] VLM call failed: {e}")
    return []


# ── PDF 처리 ─────────────────────────────────────────────────────────────────
def download_pdf(url: str, timeout: int = 30) -> Optional[bytes]:
    """URL에서 PDF 다운로드."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
        resp = requests.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200 and len(resp.content) > 1000:
            # PDF 매직 바이트 확인
            if resp.content[:4] == b"%PDF":
                return resp.content
    except Exception:
        pass
    return None


def render_pdf_pages(
    pdf_bytes: bytes,
    max_pages: int = 3,
    dpi: int = 150,
    max_size: int = 1024,
) -> List[Image.Image]:
    """PDF 바이트에서 페이지 이미지 렌더링."""
    images = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        n = min(len(doc), max_pages)
        for i in range(n):
            page = doc[i]
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            # 최대 크기 제한
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.LANCZOS)
            images.append(img)
        doc.close()
    except Exception as e:
        print(f"    [WARN] PDF render failed: {e}")
    return images


# ── 메인 파이프라인 ───────────────────────────────────────────────────────────
def collect_samples(
    max_samples: int = 200,
    max_pages_per_doc: int = 2,
    vlm_model: str = "google/gemini-2.5-flash-lite",
    n_questions_per_page: int = 3,
    dry_run: bool = False,
    request_delay: float = 1.0,
) -> List[dict]:
    """
    finepdfs kor_Hang 스트리밍 → PDF 다운로드 → 페이지 렌더링 → 질문 생성.
    dry_run=True이면 VLM 호출 없이 더미 질문 사용.
    """
    from datasets import load_dataset

    client = None if dry_run else get_openrouter_client()

    print(f"[INFO] Loading HuggingFaceFW/finepdfs kor_Hang (streaming only)...")
    ds = load_dataset(
        "HuggingFaceFW/finepdfs",
        "kor_Hang",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    samples = []
    doc_count = 0

    for doc in ds:
        if len(samples) >= max_samples:
            break

        url = doc.get("url", "")
        if not url or not url.lower().strip().endswith(".pdf"):
            continue

        # 교육 품질 필터 (있을 경우)
        edu = doc.get("fw_edu_scores") or []
        if edu and max(edu) < 0.2:
            continue

        doc_count += 1
        print(f"\n[Doc {doc_count}] {url[:80]}")

        # PDF 다운로드
        pdf_bytes = download_pdf(url)
        if not pdf_bytes:
            print("  → Skip: download failed")
            time.sleep(0.3)
            continue

        # 페이지 렌더링
        pages = render_pdf_pages(pdf_bytes, max_pages=max_pages_per_doc)
        if not pages:
            print("  → Skip: render failed")
            continue

        # 각 페이지에 대해 질문 생성
        for page_idx, img in enumerate(pages):
            if len(samples) >= max_samples:
                break

            if dry_run:
                questions = [
                    f"이 페이지({page_idx+1})의 주요 내용은 무엇인가요?",
                    f"문서에서 언급된 핵심 정보는 무엇인가요?",
                ]
            else:
                print(f"  Page {page_idx+1}/{len(pages)}: generating questions...")
                questions = generate_questions_for_page(
                    client, img,
                    model=vlm_model,
                    n_questions=n_questions_per_page,
                )
                if not questions:
                    print("  → Skip: no questions generated")
                    continue
                time.sleep(request_delay)

            for q in questions:
                if len(samples) >= max_samples:
                    break
                samples.append({
                    "query": q,
                    "image": img,
                    "source_url": url,
                    "page_idx": page_idx,
                })
                print(f"  ✓ [{len(samples)}/{max_samples}] Q: {q[:60]}")

    print(f"\n[DONE] Collected {len(samples)} samples from {doc_count} docs")
    return samples


def save_dataset(samples: List[dict], output_dir: str):
    """샘플을 HuggingFace Dataset 형식으로 저장."""
    from datasets import Dataset, DatasetDict

    if not samples:
        print("[ERROR] No samples to save")
        return

    random.shuffle(samples)
    split = max(1, int(len(samples) * 0.9))
    train_s, test_s = samples[:split], samples[split:]

    def to_ds(lst):
        return Dataset.from_list([{"query": s["query"], "image": s["image"]} for s in lst])

    ds = DatasetDict({"train": to_ds(train_s), "test": to_ds(test_s)})
    ds.save_to_disk(output_dir)
    print(f"[INFO] Saved → {output_dir}")
    print(f"[INFO] Train: {len(ds['train'])}, Test: {len(ds['test'])}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=200,
                        help="수집할 최대 (query, image) 쌍 수")
    parser.add_argument("--output-dir", type=str,
                        default="/DATA3/users/share/01.DATA/colpali_korean_trainning_data/dataset_200",
                        help="저장 경로")
    parser.add_argument("--vlm-model", type=str,
                        default="google/gemini-2.5-flash-lite",
                        help="OpenRouter VLM 모델 ID")
    parser.add_argument("--n-questions", type=int, default=3,
                        help="페이지당 생성할 질문 수")
    parser.add_argument("--max-pages-per-doc", type=int, default=2,
                        help="문서당 최대 처리 페이지 수")
    parser.add_argument("--dry-run", action="store_true",
                        help="VLM 호출 없이 더미 질문 사용 (API 비용 없음)")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Target samples   : {args.max_samples}")
    print(f"[INFO] VLM model        : {args.vlm_model}")
    print(f"[INFO] Pages per doc    : {args.max_pages_per_doc}")
    print(f"[INFO] Questions/page   : {args.n_questions}")
    print(f"[INFO] Dry run          : {args.dry_run}")
    print(f"[INFO] Output dir       : {args.output_dir}")

    samples = collect_samples(
        max_samples=args.max_samples,
        max_pages_per_doc=args.max_pages_per_doc,
        vlm_model=args.vlm_model,
        n_questions_per_page=args.n_questions,
        dry_run=args.dry_run,
        request_delay=1.0,
    )
    save_dataset(samples, args.output_dir)


if __name__ == "__main__":
    main()
