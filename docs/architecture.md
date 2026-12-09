# 아키텍처와 수정 내역

## 모듈 지도

| 모듈 | 책임 |
| --- | --- |
| `paths.py` | 데이터/체크포인트/색인/대화 경로. 런타임에 바꿀 수 있음 |
| `console.py` | CLI와 웹이 공유하는 `say()`와 제한된 로그 버퍼 |
| `config.py` | `GPTConfig` 검증, 프리셋, 파라미터 수 계산, auto-fit 사다리 |
| `hardware.py` | 장치 선택, RAM/VRAM, 학습·추론 메모리 추정, auto-fit |
| `tokenizers.py` | 문자 토크나이저, BPE 학습/인코딩, `safe_encode` |
| `model.py` | GPT-2 블록, 현대 블록(GQA/MLA/MoE/MTP), KV 캐시, 생성 |
| `data.py` | 코퍼스 읽기, PDF/docx/pptx 추출, 배치, SFT/선호도 로딩 |
| `train.py` | 사전학습 루프, AMP, 그래디언트 누적, 평가, 체크포인트 |
| `posttrain.py` | SFT, DPO, 보상 모델, GRPO, YaRN 문맥 확장, 스케일 실험 |
| `checkpoints.py` | 저장/로드, JSON 사이드카, 빠른 스캔, 서빙 체크포인트 선택 |
| `inference.py` | `do_generate`, `chat_reply`, `ask` |
| `rag.py` | BM25 색인/검색, 대목 추출, 프롬프트 구성 |
| `corpus.py` | 대량 폴더 → 정제 텍스트, 병렬 추출, 매니페스트 |
| `ingest.py` | GitHub URL 검증, shallow clone, 라이선스 감지, 텍스트화 |
| `chats.py` | 대화 JSON 저장/목록/이름 변경/삭제 |
| `web.py` | 로컬 HTTP 서버, JSON API, 업로드, 백그라운드 학습 |
| `static/index.html` | 한국어 단일 페이지 UI (innerHTML 미사용) |
| `cli.py` | `mygpt` 명령 파서와 디스패치 |
| `_selftest.py` | 의존성 없는 내장 테스트 49개 |

## 데이터 흐름

### 사전학습

```
폴더/파일
  → data.load_corpus()            # PDF/docx/pptx/텍스트 추출, 오류는 건너뜀
  → CharTokenizer / BPETokenizer  # 코퍼스에서 어휘 구성
  → data.tokenize_text()          # int32 배열, 큰 입력은 청크
  → (선택) .tokens.npy 메모리맵 캐시
  → train.train()
       get_batch → GPT.forward → masked cross entropy
       AMP + grad accum + clip + AdamW + cosine
  → checkpoints.save_checkpoint() # .pt + .json 사이드카
```

### 후속 학습

```
체크포인트 ── SFT (Q/A, 응답 토큰만 손실)
            ├─ DPO (chosen/rejected, 참조 모델 고정)
            ├─ RM  (마지막 토큰 특징 → 스칼라 보상)
            ├─ GRPO(그룹 샘플 → 상대 보상 → clipped policy gradient + KL)
            └─ extend (RoPE scale/orig_ctx 수정 후 같은 가중치 저장)
```

각 단계 결과는 `root` 메타데이터를 공유합니다. 서버는 같은 계열 중
`pretrain < sft < dpo < rl` 순위와 최신 시각으로 하나를 고릅니다.

### RAG

```
data/corpus/papers.txt
  → rag_chunks()       # 700자, 120자 겹침, 문단/문장 경계 우선
  → rag_tokens()       # 영어 단어 + 카멜케이스 분해 + 한글 2-gram
  → BM25 역색인 (rag_index/papers.json)
  → rag_load().search()
  → rag_snippet()      # 질문 단어 주변만 잘라 표시
```

## 원본에서 고친 것

### 1. `gpt3-13B` 폭 오류

원본 프리셋은 `n_embd=5140`이었습니다. `n_head=40`으로 나누어떨어지지 않아
모델 생성 시점에 실패합니다. 실제 GPT-3 13B 폭인 **5120**으로 고쳤고,
`GPTConfig.validate()`가 같은 실수를 조기에 잡습니다.

### 2. 웹/CLI 로그가 서로 다른 전역을 보던 문제

원본은 트레이너의 `WEB_LOG`와 서버의 `WEB_LOG`가 별도 전역이라, 학습 로그가
UI에 보이지 않거나 재시작 후 끊겼습니다. `console.WEB_LOG` 하나로 합치고
`console.reset_log()`로만 초기화합니다. 로그는 최대 500줄로 제한됩니다.

### 3. 체크포인트 스캔이 모든 가중치를 읽던 문제

`*.pt` 옆에 `*.json` 사이드카(설정/토크나이저 종류/메타데이터)를 저장합니다.
`scan_checkpoints()`는 사이드카가 최신이면 그것만 읽습니다. 사이드카가 없는
예전 파일은 기존처럼 가중치를 읽는 느린 경로로 대체합니다.

### 4. GPT-2 생성이 매 토큰 전체 문맥을 다시 계산하던 문제

`CausalSelfAttention`에 KV 캐시를 추가하고, 마스크/캐시 유무에 따라
`F.scaled_dot_product_attention`을 고릅니다. 생성 루프는 캐시가 있으면 마지막
토큰만 순전파합니다. 캐시 경로와 전체 순전파의 로짓이 같은지 테스트합니다.

### 5. BPE가 느리고 어긋나던 문제

- 학습: 쌍 빈도를 증분 갱신하고 lazy max-heap을 사용해 매 merge마다 전체를
  다시 세지 않습니다.
- 인코딩: 연결 리스트 + rank 힙으로 “가장 낮은 rank의 merge부터” 적용합니다.
- 결과가 단순 순차 merge와 같은지 테스트로 고정했습니다.

### 6. 큰 코퍼스에서 메모리가 터지던 문제

- 토큰을 Python `list` 대신 **int32 NumPy 배열**로 저장합니다.
- `np.save`는 임시 파일 후 `os.replace`로 원자적으로 씁니다.
- 학습은 `mmap_mode="r"`로 읽어 코퍼스 크기와 무관하게 RAM을 유지합니다.
- 400만 자 단위로 나눠 토크나이즈하고, 가능한 줄바꿈에서 자릅니다.

### 7. 안전하지 않은 경로/요청

- `paths.data_path()`는 절대 경로를 거부합니다.
- 웹의 학습 데이터 선택은 `DATA_DIR` 안으로 정규화하고 `..` 탈출을 거부합니다.
- 업로드는 파일명을 basename으로 줄이고, 지원 확장자만 허용하며, 충돌 시
  `-1`, `-2`를 붙입니다.
- 대화 ID는 `^[0-9a-f]{12}$`만 허용합니다.
- JSON 본문 2MB, 업로드 200MB, 파일 32개 제한.
- 서버는 기본 `127.0.0.1` 바인딩, CSP/`nosniff`/`no-referrer` 헤더.

### 8. UI의 `innerHTML`

모든 DOM 생성은 `document.createElement` + `textContent`로 합니다. 사용자
입력이나 모델 출력이 HTML로 해석되지 않습니다.

### 9. auto-fit 데이터 상한의 방향 오류

원본은 “토큰 수의 5배”를 파라미터 상한으로 잡아, 데이터가 적을수록 더 큰
모델을 고르는 역방향 버그가 있었습니다. **토큰 수 / 5**(최소 1M)로 고쳐
데이터가 적으면 작은 모델을 고릅니다.

### 10. 설정 검증 부재

`GPTConfig.validate()`가 다음을 조기에 거부합니다.

- `n_embd % n_head != 0`
- 현대 아키텍처의 홀수 head 차원(RoPE 불가)
- `n_head % n_kv_head != 0`
- GPT-2 + MoE/MTP/MLA 조합
- 음수/0 크기, dropout 범위, rope scale/theta

### 11. 토크나이저 오류 처리

`encode()`는 어휘에 없는 문자를 만나면 `ValueError`를 냅니다. 대화/샘플링처럼
사용자 입력을 받는 곳은 `safe_encode()`로 문자 하나를 공백 하나로 바꿔
디코드 길이를 보존합니다(대화 기록 슬라이싱이 어긋나지 않도록).

## 성능 메모

- **SDPA**: GPT-2/현대 경로 모두 PyTorch fused attention을 사용합니다.
  GQA는 `enable_gqa=True`를 우선 시도하고, 구버전에서는 K/V를 명시적으로
  반복합니다.
- **KV 캐시**: GPT-2, GQA, MLA 모두 캐시를 지원합니다. MLA는 latent `c`와
  decoupled RoPE key만 저장해 캐시가 작습니다.
- **메모리맵 토큰**: `get_batch`는 요청한 배치만 materialise합니다.
- **사이드카 스캔**: 수백 체크포인트 목록이 밀리초 단위입니다.
- **BM25 캐시**: 역색인을 `*.json.bm25.npz`에 NumPy 배열로 저장합니다.
  64,744개 대목 기준 최초 계산 약 100초, 재시작 후 로드 약 2초, 검색 0.01초입니다.
  예전처럼 프로세스를 띄울 때마다 45MB를 다시 토큰화하지 않습니다.
- **지연 torch import**: `mygpt/__init__.py`는 `GPT`를 처음 쓸 때만 가져오고,
  `data.py`는 배치 함수 안에서 torch를 가져옵니다. `import mygpt`는 1초 미만,
  `mygpt rag ask`는 torch 없이 7초 안쪽에 시작합니다(이 PC 기준).
- **`torch.compile`**: `--compile`로 선택적으로 켤 수 있습니다(CPU에서는
  이득이 작을 수 있음).
- **AMP**: CUDA에서 bf16/fp16 자동 선택, fp16이면 GradScaler 사용.
- **병렬 추출**: `mygpt corpus --workers N`은 `ProcessPoolExecutor`로 PDF를
  병렬 파싱합니다.

## 모델 변형

| 기능 | 설정 | 요점 |
| --- | --- | --- |
| GPT-2 | `arch="gpt2"` | learned position, LayerNorm, GELU, tied embedding |
| GQA | `arch="modern", attn="gqa"` | RoPE, RMSNorm, SwiGLU, QK norm 선택 |
| MLA | `arch="modern", attn="mla"` | latent KV + decoupled RoPE key |
| MoE | `n_expert>0` | top-k 라우팅, shared expert, aux loss |
| MTP | `n_mtp>0` | 추가 블록으로 k+1번째 토큰 예측 |
| YaRN | `rope_scale`, `rope_orig_ctx` | 저주파 보간 + 주파수별 gamma |

MoE 구현은 “읽기 쉬운 참조 구현”입니다. 토큰을 expert별로 모아 계산하므로
대규모 학습 커널(예: grouped GEMM)보다 느립니다. 정확성과 가독성을 우선했습니다.

## 테스트 전략

`mygpt selftest`와 `pytest`는 같은 함수를 실행합니다. 주요 불변식:

- `param_count(cfg) == GPT(cfg).num_params()` (GPT-2와 현대 구조)
- KV 캐시 순전파 == 전체 순전파 (GPT-2/GQA/MLA)
- 미래 토큰을 바꿔도 과거 로짓이 변하지 않음(인과성)
- BPE 인코딩 == 순차 merge 결과
- 체크포인트 저장/로드/사이드카/단계 선택
- PDF/docx 추출, 코퍼스 중복 제거, 매니페스트
- RAG 검색 순위, 한국어 토큰화
- 채팅 저장/삭제/경로 traversal 거부
- 웹 API 전체 흐름(메타, 모델, 채팅, RAG, 업로드, 학습 검증)
- UI에 `innerHTML`이 없음

## 확장 아이디어

- PDF 표/그림 캡션 추출, OCR 연동
- 벡터 검색 + BM25 하이브리드
- 토크나이저 byte-level BPE
- expert-parallel MoE, FlashAttention 백엔드
- 학습 재개(resume optimizer state)
- 데이터 라이선스/출처 대시보드
