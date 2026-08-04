"""
finepdfs kor_Hang 전체 한국어 PDF 다운로드 스크립트
저장 위치: /DATA3/users/share/01.DATA/colpali_korean_trainning_data/pdfs/
- 이미 다운로드된 파일은 스킵 (재시작 가능)
- 실패 URL은 failed_urls.txt에 기록
- 진행 상황을 progress.log에 기록
"""

import hashlib
import os
import time
from pathlib import Path

import requests
from datasets import load_dataset

SAVE_DIR = Path("/DATA3/users/share/01.DATA/colpali_korean_trainning_data/pdfs")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = SAVE_DIR.parent / "download_progress.log"
FAIL_FILE = SAVE_DIR.parent / "failed_urls.txt"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)"}
TIMEOUT = 30
DELAY = 0.3  # 요청 간 딜레이(초)


def url_to_filename(url: str) -> str:
    h = hashlib.md5(url.encode()).hexdigest()[:10]
    # URL 마지막 부분에서 파일명 추출
    base = url.rstrip("/").split("/")[-1][:50]
    base = "".join(c if c.isalnum() or c in "._-" else "_" for c in base)
    return f"{h}_{base}"


def download_pdf(url: str, save_path: Path) -> bool:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True)
        if resp.status_code != 200:
            return False
        content = resp.content
        if len(content) < 1000 or content[:4] != b"%PDF":
            return False
        save_path.write_bytes(content)
        return True
    except Exception:
        return False


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def main():
    log("=== 한국어 PDF 전체 다운로드 시작 ===")
    log(f"저장 경로: {SAVE_DIR}")

    ds = load_dataset(
        "HuggingFaceFW/finepdfs",
        "kor_Hang",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    total = 0
    downloaded = 0
    skipped = 0
    failed = 0

    fail_f = open(FAIL_FILE, "a")

    for doc in ds:
        url = doc.get("url", "").strip()
        if not url or not url.lower().endswith(".pdf"):
            total += 1
            continue

        total += 1
        fname = url_to_filename(url)
        save_path = SAVE_DIR / fname

        if save_path.exists():
            skipped += 1
        else:
            ok = download_pdf(url, save_path)
            if ok:
                downloaded += 1
            else:
                failed += 1
                fail_f.write(url + "\n")
                fail_f.flush()
            time.sleep(DELAY)

        if total % 100 == 0:
            log(
                f"진행: {total}개 처리 | 다운로드: {downloaded} | 스킵: {skipped} | 실패: {failed}"
            )

    fail_f.close()
    log("=== 완료 ===")
    log(f"총 처리: {total} | 다운로드: {downloaded} | 스킵: {skipped} | 실패: {failed}")
    log(f"저장된 PDF: {len(list(SAVE_DIR.glob('*.pdf')))}개")


if __name__ == "__main__":
    main()
