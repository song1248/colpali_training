# ColPali 한국어 LoRA 학습 계획서

> 작성일: 2026-04-04  
> 목적: 한국어 문서 검색에 특화된 ColPali LoRA 모델 학습

---

## 1. 참조 데이터셋 분석

### 1.1 `vidore/colpali_train_set`

| 항목 | 내용 |
|------|------|
| 규모 | train 118,000행 / test 500행 |
| 이미지 소스 | ① arxiv 논문 그림·표 (arxiv_qa) ② 실제 PDF 페이지 (pdf) |
| 쿼리 생성 모델 | GPT-4V + Claude Sonnet |
| 쿼리 유형 | MCQ(객관식) + 개방형 |
| 답변 형식 | 단어 리스트 `["answer_word1", "answer_word2", ...]` |

**실제 사용된 쿼리 생성 프롬프트 (원문):**

```
You are an assistant specialized in Multimodal RAG tasks.
The task is the following: given an image from a pdf page, you will have to
generate questions that can be asked by a user to retrieve information from
a large documentary corpus.
The question should be relevant to the page, and should not be too specific
or too general. The question should be about the subject of the page, and
the answer need to be found in the page.
Remember that the question is asked by a user to get some information from a
large documentary corpus that contains multimodal data. Generate a question
that could be asked by a user without knowing the existence and the content
of the corpus.
Generate as well the answer to the question, which should be found in the
page. And the format of the answer should be a list of words answering the
question.
Generate at most THREE pairs of questions and answers per page in a
dictionary with the following format, answer ONLY this dictionary NOTHING ELSE:
{
  "questions": [
    {"question": "XXXXXX", "answer": ["YYYYYY"]},
    {"question": "XXXXXX", "answer": ["YYYYYY"]},
    {"question": "XXXXXX", "answer": ["YYYYYY"]}
  ]
}
Note: If there are no questions to ask about the page, return an empty list.
Focus on making relevant questions concerning the page.
```

**핵심 설계 원칙:**
- 페이지당 **최대 3쌍** (question, answer)
- 너무 구체적이거나 너무 일반적이지 않게
- 사용자가 corpus의 존재를 모르는 상황 가정
- 답은 페이지에서 찾을 수 있어야 함

---

### 1.2 `danielvanstrien.xyz` 블로그 파이프라인 (업데이트)

**실제 사용 VLM**: `Qwen/Qwen2-VL-7B-Instruct` (Apache 2.0, 무료 로컬 실행 가능)  
**PDF 소스**: Internet Archive UFO 뉴스레터 PDF 컬렉션 (212 이미지)  
**파싱 검증**: Pydantic 모델로 구조화된 출력 검증 (95/100 성공률)

**쿼리 생성 프롬프트 3종:**

#### 프롬프트 A: 원본 ColPali 프롬프트 (Q&A 방식, 위 1.1과 동일)

#### 프롬프트 B: 검색 중심 프롬프트 (`"general"`) ← **권장**

```
You are an AI assistant specialized in document retrieval tasks. Given an image of a
document page, your task is to generate retrieval queries that someone might use to
find this document in a large corpus.

Please generate 3 different types of retrieval queries:
1. A broad topical query: This should cover the main subject of the document.
2. A specific detail query: This should focus on a particular fact, figure, or point.
3. A visual element query: This should reference a chart, graph, image, or other
   visual component in the document, if present.

Important guidelines:
- Frame the queries as if someone is searching for this document, not asking
  questions about its content.
- Make the queries diverse and representative of different search strategies.
For each query, also provide a brief explanation of why this query would be effective.

Format your response as a JSON object:
{
  "broad_topical_query": "...",
  "broad_topical_explanation": "...",
  "specific_detail_query": "...",
  "specific_detail_explanation": "...",
  "visual_element_query": "...",
  "visual_element_explanation": "..."
}
```

> **핵심 인사이트**: "explain then generate" 패턴 — 설명(explanation)을 함께 생성하도록 요청하면 쿼리 품질이 향상됨. 설명 없이 쿼리만 생성하면 단순한 쿼리가 나오는 경향.

#### 추가 프롬프트 유형 (Appendix에 수록):
- `"comparison"`: 문서 비교/대조 쿼리 (2개)
- `"domain"`: 도메인 전문가 스타일 쿼리 (3개)
- `"visual"`: 시각 요소 집중 쿼리 (3개)
- `"temporal"`: 시간/메타데이터 쿼리 (3개)
- `"difficulty"`: 난이도별 쿼리 (simple/complex/ambiguous)
- `"multilingual"`: 다국어 쿼리 (3개)

---

### 1.3 `Cognitive-Lab/NayanaIR-CrossBench` (업데이트)

| 항목 | 내용 |
|------|------|
| 총 corpus 이미지 | 5,870개 |
| 총 쿼리 | 1,000개 (20개 언어) |
| 한국어(ko) 쿼리 | **56개** |
| 한국어 관련 corpus | **~293개** doc-id `_ko` 포함 |
| 한국어 (query, image) 쌍 | **172개** (score=2: 완전 관련) |
| 쿼리 생성 모델 | Llama 3.1 90B Vision + Llama 4 Scout |
| 쿼리 유형 | 사실형(factual), 단락간 추론, 키워드 검색 |
| 논문 | arXiv 2512.03514 (M3DR) |
| 저장 위치 | `.../nayana_korean` (train:154, test:18) |

**한국어 쿼리 예시 (실제):**

| 유형 | 쿼리 | 답변 |
|------|------|------|
| 수치형 | "부동산의 총 평방 피트는 얼마입니까?" | "13,663 평방 피트" |
| 활동형 | "2학년 학생들에게 던지기에 대해 어떤 질문이 제기됩니까?" | "가장 길고 가장 짧은 던지기의 차이" |
| 인물정보형 | "KPIED®의 창립자들은 어떤 경험을 가지고 있습니까?" | "마케팅, 지적 재산, 비즈니스 인텔리전스..." |
| 목적형 | "텍스트에 언급된 시트의 목적은 무엇입니까?" | "해야 할 일, 순서, 책임자 해결" |
| 역사/시대형 | "'전염병 아카이브' 커버는 어느 시대입니까?" | "1960년대~현재" |

---

## 2. 쿼리 심층 분석

### 2.1 쿼리 유형 분류 체계

문서 검색에서 실제 사용자가 던지는 쿼리를 **6가지 유형**으로 분류:

| 유형 | 설명 | 예시 | 난이도 |
|------|------|------|--------|
| **TYPE-1 수치/사실형** | 문서 내 특정 수치·날짜·이름 추출 | "이 계약의 유효 기간은?" | 낮음 |
| **TYPE-2 목적/기능형** | 특정 항목·제도·기관의 목적 파악 | "이 위원회의 역할은?" | 보통 |
| **TYPE-3 절차/방법형** | 문서에 기술된 방법·단계 파악 | "승인 절차는 어떻게 되나요?" | 보통 |
| **TYPE-4 비교/분석형** | 여러 항목 비교 또는 원인 분석 | "A와 B의 차이점은?" | 높음 |
| **TYPE-5 시각 요소형** | 표·그래프·로고·다이어그램 내용 | "그래프에서 최고값은?" | 보통 |
| **TYPE-6 주제/요약형** | 페이지 전체 주제·결론 파악 | "이 절의 핵심 내용은?" | 높음 |

### 2.2 현재 데이터셋 쿼리 품질 분석

#### `dataset_200` (OpenRouter gemini-2.5-flash-lite 생성)

**강점:**
- 자연스러운 한국어 표현
- 페이지 내용과 연관성 높음
- 다양한 도메인 (법률, 교육, 종교, 기업)

**약점:**
- TYPE-4, TYPE-5 (비교형, 시각 요소형) 비율 낮음
- 답변 형식 없음 (query만 있고 answer 미포함)
- 페이지당 3개 질문이 모두 비슷한 유형 편향
- 일부 너무 긴 쿼리 (분석적 서술 형태)

**쿼리 길이 분포 (추정):**
- 짧음 (10자 미만): ~10%
- 보통 (10–40자): ~55%
- 긴 것 (40자 초과): ~35% → **과도하게 긴 쿼리 존재**

#### `nayana_korean` (NayanaIR CrossBench)

**강점:**
- 명확한 ground truth 답변 포함
- 완전한 relevance 판단 (score=2)
- 실제 검색 시나리오 기반
- 고해상도 이미지 (2546×3300px)

**약점:**
- 한국어 쿼리 수 적음 (56개, 172 pairs)
- 질문 스타일이 번역체 느낌 (원문은 다른 언어에서 번역)
- 특정 도메인(의료, 교육, 비즈니스) 편중

### 2.3 쿼리 품질 기준 (학습 데이터 기준)

```
✅ 좋은 쿼리:
  - 페이지 이미지만 보면 답할 수 있음
  - 10~50자 길이
  - 구체적이지만 지나치게 세부적이지 않음
  - 사용자가 실제로 문서에서 찾고 싶을 법한 내용
  - 한국어 자연스러운 표현

❌ 나쁜 쿼리:
  - "이 페이지의 내용은 무엇인가요?" (너무 일반적)
  - 페이지 번호, 헤더/푸터만 참조하는 질문
  - 이미지 없이도 알 수 있는 상식적 질문
  - 50자 초과의 서술형 질문
  - 답이 이미지 밖에 있는 질문
```

---

## 3. 데이터 소스 현황

> `dataset_200`은 파이프라인 검증용 임시 데이터로 **실제 학습에 사용하지 않음**

| 데이터 소스 | 경로 | 규모 | 상태 | 학습 활용 |
|------------|------|------|------|-----------|
| **pdfs/** | `.../pdfs/` | 2,318개 PDF (8GB) | 다운로드 진행 중 | **주 소스** — 쿼리 생성 필요 |
| **nayana_korean** | `.../nayana_korean` | 172 (query, image) 쌍 | 완료 (train:154, test:18) | **보조 소스** — 즉시 사용 가능 |
| dataset_200 | `.../dataset_200` | 200쌍 | 완료 | ❌ 미사용 (테스트용) |

**pdfs/ 통계:**
- 다운로드 성공률: ~53% (7,300개 URL 처리 중 2,229개 성공)
- 평균 PDF 크기: ~3.5MB
- 도메인: 법률, 교육, 기업, 정부, 학술, 종교 등 다양

---

## 4. 한국어 학습 데이터 구축 계획

### 4.1 전체 파이프라인 개요

```
[소스 A] pdfs/ (2,318개 한국어 PDF)
    → PDF 페이지 렌더링 (PyMuPDF, 150 DPI)
    → 페이지 품질 필터링
    → OpenRouter gemini-2.5-flash-lite로 쿼리+답변 생성
    → 쿼리 품질 필터링
    → HuggingFace Dataset 저장
           ↓
    목표: ~5,000–7,000 (query, image) 쌍

[소스 B] nayana_korean (172 쌍, 즉시 사용 가능)
    → 기존 형식 그대로 사용 (query + image)
    → 고품질 factual 쿼리 포함
           ↓
    기여: 172 쌍

[최종 통합]
    소스 A + 소스 B 병합 → 셔플 → 9:1 train/test split
    → 약 5,000–7,000 쌍 학습 데이터셋
```

---

### 4.2 소스 A: pdfs/ → 학습 데이터 생성

#### 4.2.1 PDF 페이지 렌더링 전략

```python
import fitz  # PyMuPDF

def render_pages(pdf_path: str, dpi: int = 150, max_size: int = 1120) -> list[Image]:
    """
    PDF에서 학습에 적합한 페이지 이미지 추출.
    - DPI 150: ColPali 기본 해상도 (448×448 패치 기준)
    - max_size 1120: 비율 유지하며 긴 변 제한
    """
    doc = fitz.open(pdf_path)
    images = []
    total = len(doc)

    for i, page in enumerate(doc):
        # 첫 페이지(표지)와 마지막 페이지(참고문헌) 제외
        if total > 4 and (i == 0 or i == total - 1):
            continue

        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        # 크기 제한 (비율 유지)
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.LANCZOS)

        images.append(img)

    return images
```

**페이지 선택 전략:**
- PDF당 최대 **3페이지** 선택 (균등 간격 샘플링)
- 표지/뒷표지 제외
- 페이지 면적의 5% 미만 텍스트인 이미지 스킵 (순수 이미지 페이지)

#### 4.2.2 쿼리 생성 프롬프트 (gemini-2.5-flash-lite)

**모델**: `google/gemini-2.5-flash-lite` via OpenRouter  
**전략**: "explain then generate" 패턴 + 3가지 쿼리 유형 동시 생성

```python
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
- "이 페이지", "이 문서", "여기서" 등의 지시어 사용 금지
- 각 쿼리가 왜 이 페이지를 검색하는 데 효과적인지 한 줄로 설명하세요 (explain-then-generate)

반드시 다음 JSON 형식으로만 응답하세요:
{
  "broad": {
    "query": "주제형 쿼리",
    "why": "효과적인 이유",
    "answer": ["핵심 답변 단어1", "답변 단어2"]
  },
  "specific": {
    "query": "세부사실형 쿼리",
    "why": "효과적인 이유",
    "answer": ["핵심 답변 단어1"]
  },
  "visual": {
    "query": "시각요소형 쿼리",
    "why": "효과적인 이유",
    "answer": ["핵심 답변 단어1", "답변 단어2"]
  }
}
쿼리를 생성하기 어려운 페이지(빈 페이지, 목차만 있는 페이지 등)는 null을 반환하세요."""
```

#### 4.2.3 API 호출 및 파싱

```python
from openai import OpenAI
import json, base64, io

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
)

def generate_queries(img: Image.Image) -> dict | None:
    """gemini-2.5-flash-lite로 3종 쿼리 생성. 실패 시 None 반환."""
    b64 = image_to_base64(img)
    try:
        resp = client.chat.completions.create(
            model="google/gemini-2.5-flash-lite",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": QUERY_GENERATION_PROMPT},
                ],
            }],
            max_tokens=600,
            temperature=0.7,
        )
        text = resp.choices[0].message.content.strip()
        # JSON 추출 (마크다운 코드블록 처리)
        if "```" in text:
            text = text.split("```")[1].lstrip("json").strip()
        return json.loads(text) if text != "null" else None
    except Exception as e:
        print(f"    [WARN] API 실패: {e}")
        return None
```

#### 4.2.4 쿼리 품질 필터링

```python
GENERIC_ENDINGS = [
    "무엇인가요?", "어떻게 되나요?", "있나요?", "나요?",
]
FORBIDDEN_PREFIXES = ["이 페이지", "이 문서", "여기서", "본 페이지"]

def is_valid_query(q: str, a: list) -> bool:
    # 길이 검사
    if not (10 <= len(q) <= 60):
        return False
    # 답변 존재 여부
    if not a or not any(str(x).strip() for x in a):
        return False
    # 지시어 금지
    for prefix in FORBIDDEN_PREFIXES:
        if q.startswith(prefix):
            return False
    # 너무 일반적인 종결
    generic_count = sum(1 for e in GENERIC_ENDINGS if q.endswith(e))
    if generic_count and len(q) < 20:   # 짧고 일반적이면 제거
        return False
    return True

def extract_valid_queries(result: dict, img: Image.Image) -> list[dict]:
    """API 결과에서 유효한 (query, image, answer) 추출."""
    samples = []
    if not result:
        return samples
    for qtype in ["broad", "specific", "visual"]:
        item = result.get(qtype)
        if not item:
            continue
        q = item.get("query", "").strip()
        a = item.get("answer", [])
        if is_valid_query(q, a):
            samples.append({"query": q, "answer": a, "type": qtype, "image": img})
    return samples
```

#### 4.2.5 예상 수율 계산

| 항목 | 수치 |
|------|------|
| 다운로드된 PDF | 2,318개 |
| PDF당 렌더링 페이지 | 3페이지 |
| 전체 렌더링 페이지 | ~6,954개 |
| API 성공률 | ~90% |
| 페이지당 유효 쿼리 | ~2.5개 (3종 중 필터 후) |
| **예상 최종 쌍 수** | **~15,000개** |
| API 비용 (gemini-2.5-flash-lite) | ~$2–5 (매우 저렴) |

---

### 4.3 소스 B: nayana_korean 활용 방법

**특징 및 활용 전략:**

| 항목 | 내용 |
|------|------|
| 규모 | 172 (query, image) 쌍 |
| 품질 | 높음 (Llama 90B Vision 생성, human-verified ground truth) |
| 쿼리 스타일 | factual, 번역체 한국어 |
| 이미지 해상도 | 고해상도 (2546×3300px) → **학습 전 리사이즈 필요** |
| 답변 | ground truth 포함 |

**이미지 전처리:**
```python
# NayanaIR 이미지는 고해상도 → ColPali 입력 크기에 맞게 리사이즈
def preprocess_nayana_image(img: Image.Image, max_size: int = 1120) -> Image.Image:
    if max(img.size) > max_size:
        img = img.copy()
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    return img
```

**활용 전략:**
- soure A (pdfs/)와 혼합 시 비율 유지: nayana는 전체의 약 3~5%
- 쿼리 스타일 다양성 확보 (factual 보완)
- test split: nayana_korean test 18개 → 평가용 유지 (학습에 섞지 않음)

---

### 4.4 최종 통합 데이터셋 구성

```python
# 통합 방법
train_data = [
    *source_a_train,      # pdfs/ 생성 쿼리 (90%)
    *nayana_train,        # NayanaIR 한국어 (10%)
]
random.shuffle(train_data)

test_data = [
    *source_a_test,       # pdfs/ 중 일부 (50%)
    *nayana_test,         # NayanaIR test 고정 (50%)
]

# 저장
dataset = DatasetDict({
    "train": Dataset.from_list([{"query": s["query"], "image": s["image"]} for s in train_data]),
    "test":  Dataset.from_list([{"query": s["query"], "image": s["image"]} for s in test_data]),
})
dataset.save_to_disk("/DATA3/.../colpali_korean_v1")
```

**목표 데이터셋 규모:**

| 단계 | train | test | 비고 |
|------|-------|------|------|
| Phase 1 (즉시) | 154 | 18 | nayana만 사용, 학습 가능 여부 확인 |
| Phase 2 (단기) | 3,000 | 300 | pdfs/ 1,000개 PDF 처리 |
| Phase 3 (중기) | 10,000 | 1,000 | 전체 pdfs/ + nayana 통합 |

---

### 4.5 데이터 구축 실행 순서

```bash
# Step 1: pdfs/ → 학습 데이터 생성 (새 스크립트 필요)
python3 03_build_from_pdfs.py \
    --pdf-dir /DATA3/users/share/01.DATA/colpali_korean_trainning_data/pdfs \
    --output-dir /DATA3/users/share/01.DATA/colpali_korean_trainning_data/colpali_korean_v1 \
    --max-pdfs 1000 \        # Phase 2: 1,000개부터 시작
    --pages-per-pdf 3 \
    --vlm-model google/gemini-2.5-flash-lite \
    --request-delay 0.5      # API rate limit 대응

# Step 2: nayana_korean과 통합
python3 04_combine_datasets.py \
    --sources colpali_korean_v1 nayana_korean \
    --output colpali_korean_v1_combined

# Step 3: 학습
CUDA_VISIBLE_DEVICES=0,5 torchrun --nproc_per_node=2 --master_port=29503 \
    02_test_train.py \
    --data-dir .../colpali_korean_v1_combined \
    --output-dir output/colpali_korean_lora_v1 \
    --batch-size 4 --lr 2e-4 --epochs 2
```

---

### 4.6 쿼리 다양성 관리

3종 쿼리 유형별 목표 비율:

| 유형 | 목표 비율 | 설명 |
|------|----------|------|
| broad (주제형) | 35% | 문서 주제·결론을 묻는 폭넓은 검색 |
| specific (세부사실형) | 40% | 수치·이름·날짜 등 구체적 사실 |
| visual (시각요소형) | 25% | 표·그래프·차트·다이어그램 |

시각 요소가 없는 페이지는 specific 2개로 대체 → 전체 쿼리 풀에서 비율 사후 조정.

---

### 4.7 Hard Negative Mining (Phase 3)

```python
# 같은 도메인의 다른 페이지를 Hard Negative로 활용
# pdfs/ 파일명에서 도메인 추론 후 그룹화
# ColbertLoss(pos_aware_negative_filtering=True) 활성화
```

---

## 5. 학습 설정 계획

### 5.1 데이터 규모별 학습 전략

| 단계 | 데이터 | GPU | batch/GPU | epochs | 예상 시간 |
|------|--------|-----|-----------|--------|-----------|
| **현재 테스트** | 370개 | 0,5 (2x) | 4 | 2 | ~5분 |
| **Phase 2 중간** | 1,000개 | 0,5 (2x) | 4 | 2 | ~15분 |
| **Phase 2 전체** | 2,000개 | 전체 GPU | 4 | 2 | ~30분 |
| **Phase 3 최종** | 5,000개+ | 전체 GPU | 8 | 3 | ~2시간 |

### 5.2 LoRA 설정 (고정)

```python
LoraConfig(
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
```

### 5.3 TrainingArguments 권장값

```python
TrainingArguments(
    num_train_epochs=2,
    per_device_train_batch_size=4,   # GPU당 (실효 batch = 4 × N_GPU)
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    bf16=True,
    learning_rate=2e-4,
    warmup_steps=100,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=500,
    dataloader_num_workers=4,
    remove_unused_columns=False,
)
```

---

## 6. 실행 로드맵

### 완료
- [x] finepdfs kor_Hang 한국어 PDF 전체 다운로드 진행 중 (현재 2,318개)
- [x] nayana_korean 다운로드 완료 (train:154, test:18)
- [x] 파이프라인 검증 학습 성공 (GPU 0+5, loss: 0.75)

### 즉시 (다음 단계)
- [ ] **`03_build_from_pdfs.py` 스크립트 작성** (4.2항 기반)
  - pdfs/ → 페이지 렌더링 → gemini-2.5-flash-lite 쿼리 생성 → 필터링 → 저장
- [ ] **Phase 2 데이터 생성**: pdfs/ 1,000개 처리 → ~3,000 쌍
- [ ] **nayana_korean과 통합** → colpali_korean_v1_combined

### GPU 확보 후
- [ ] Phase 2 학습 (GPU 전체, batch 4/GPU × N_GPU)
- [ ] 전체 pdfs/ 처리 → Phase 3 데이터셋 (~10,000 쌍)
- [ ] Phase 3 최종 학습

### 중기
- [ ] 5,000개+ 데이터셋 구축
- [ ] Phase 3 최종 학습
- [ ] vidore 벤치마크로 성능 평가

---

## 7. 평가 계획

### 7.1 학습 중 모니터링
- `train_loss`: 감소 확인 (목표: < 0.5)
- `eval_loss`: 과적합 방지
- `grad_norm`: 폭발 방지 (< 100)

### 7.2 학습 후 평가
```bash
# vidore 공식 벤치마크 (ViDoRe benchmark)
# DocVQA, InfoVQA, TabFact, ArxivQA 등
python evaluate_colpali.py --model-path output/colpali_korean_lora_v1
```

### 7.3 한국어 특화 평가
- NayanaIR-CrossBench 한국어 test split (18개)
- nDCG@5, Recall@5 측정
- 영어 성능 유지 여부 확인 (catastrophic forgetting 방지)

---

## 8. 파일 구조

```
/DATA3/users/share/
├── 01.DATA/colpali_korean_trainning_data/
│   ├── dataset_200/        # finepdfs 200개 (train:180, test:20)
│   ├── nayana_korean/      # NayanaIR 한국어 172개 (train:154, test:18)
│   ├── combined_370/       # [생성 예정] 통합 데이터셋
│   ├── pdfs/               # [다운로드 중] 한국어 PDF 전체
│   ├── preview/            # 데이터 시각화 이미지
│   ├── download_progress.log
│   └── failed_urls.txt
└── 03.project/colpali_training/
    ├── 01_prepare_korean_data.py   # 데이터 수집 스크립트
    ├── 02_test_train.py            # 학습 스크립트
    ├── download_all_korean_pdfs.py # PDF 전체 다운로드
    ├── run_test_train.sh           # 테스트 학습 실행
    ├── run_full_train.sh           # 전체 학습 실행
    ├── TRAINING_PLAN.md            # 이 문서
    └── output/
        ├── colpali_korean_lora_test/   # 합성 데이터 테스트 모델
        └── colpali_korean_lora_200/    # 실제 200개 학습 모델
```
