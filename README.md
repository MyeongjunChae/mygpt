# mygpt

읽고 고칠 수 있는 작은 GPT 프로젝트입니다. 원본 단일 파일 구현의 기능을 모두
유지하면서, 버그를 고치고 학습·추론·검색 파이프라인을 모듈로 다시 만들었습니다.

- **학습**: 문자/BPE 토크나이저, GPT-2 및 Llama/DeepSeek 스타일 모델, AMP,
  그래디언트 누적, 코사인 스케줄, 자동 메모리 맞춤(`auto`)
- **후속 학습**: SFT, DPO, 보상 모델(RM), GRPO 강화학습, YaRN 문맥 확장
- **검색**: 외부 의존성 없는 BM25 RAG (PDF·docx·pptx·텍스트·코드)
- **데이터**: 대량 PDF 폴더 → 정제된 텍스트 코퍼스, GitHub 저장소 수집
- **UI**: 한국어 로컬 웹 UI (대화/이어쓰기/검색/학습/업로드)
- **검증**: `mygpt selftest` 50개 테스트 + `pytest`

## 설치

Python 3.10 이상이 필요합니다.

```powershell
cd C:\Users\onlya\mygpt
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# GPU가 없다면 CPU 전용 torch (작고 빠르게 설치)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e ".[pdf,dev]"
mygpt doctor
```

Linux/macOS:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU만 쓸 때
pip install -e ".[pdf,dev]"
mygpt doctor
```

`pypdf`는 PDF 추출에만 필요합니다. 없으면 PDF를 건너뛰고 나머지 형식으로
계속 진행합니다.

`mygpt` 명령이 “인식되지 않습니다”로 실패하면(Microsoft Store Python은
Scripts 폴더를 PATH에 자동 추가하지 않음) `python -m mygpt ...`로 실행하거나
안내된 Scripts 폴더를 PATH에 추가하세요. 저장소 안에서는 두 방식 모두 동작합니다.

## 30초 빠른 시작

```powershell
# 1) 아주 작은 모델을 예제 텍스트로 학습
mygpt train --data examples/sample.txt --preset cpu-demo --steps 60 `
  --batch-size 8 --block-size 64 --tokenizer char --no-tokens-cache --tag quickstart

# 2) 이어쓰기 (방금 만든 체크포인트를 지정)
mygpt sample --base checkpoints/quickstart.pt --prompt "인공지능은" `
  --tokens 120 --temp 0.8 --top-k 40

# 3) 웹 UI
mygpt serve
# 브라우저에서 http://127.0.0.1:8000/
```

`mygpt train`은 `checkpoints/`에, 대화 기록은 `chats/`, 색인은 `rag_index/`에
저장합니다. 모두 `.gitignore` 대상입니다.

## 자주 쓰는 명령

| 명령 | 설명 |
| --- | --- |
| `mygpt models` | 프리셋과 파라미터 수 |
| `mygpt fit` | 이 PC 메모리에서 학습/서빙 가능한 크기 |
| `mygpt doctor` | torch/CUDA/pypdf/경로 점검 |
| `mygpt train --data FILE --preset auto` | 사전학습 |
| `mygpt sample --prompt "..."` | 이어쓰기 |
| `mygpt chat` | 터미널 Q/A 대화 |
| `mygpt serve` | 로컬 웹 UI |
| `mygpt sft --data pairs.jsonl` | 지도 미세조정 |
| `mygpt dpo --prefs prefs.jsonl` | 선호도 학습 |
| `mygpt rm --prefs prefs.jsonl` | 보상 모델 |
| `mygpt rl --prompts prompts.txt --reward "match:정답"` | GRPO |
| `mygpt extend --ctx 4096` | YaRN 문맥 확장 |
| `mygpt rag build --name docs --source __all__` | BM25 색인 |
| `mygpt rag ask --name docs --question "..."` | 근거 검색 |
| `mygpt corpus --source FOLDER` | PDF/문서 → 텍스트 |
| `mygpt ingest --url https://github.com/owner/repo` | 저장소 텍스트 |
| `mygpt selftest` | 내장 테스트 50개 |

전체 옵션은 `mygpt <명령> --help`로 확인하세요.

## 대량 PDF 폴더를 학습에 쓰는 방법

`C:\Users\onlya\OneDrive\문서\임시공간`을 실제로 조사하고 추출한 결과입니다.

- PDF 403개, **9,380페이지**, 약 **2.09GB**
- PDF에서 뽑히는 텍스트는 대략 **35MB(문자 기준 약 3,500만 자)**
- 403개 중 8개는 첫 페이지에서 텍스트가 거의 나오지 않음(스캔 이미지 가능성)
- 같은 폴더에 ZIP 90개(1.62GB)와 PNG 460개(1.38GB)도 있음 — ZIP 안에
  추가 PDF/텍스트가 있을 수 있으니 먼저 압축을 풀어 확인하세요.
- 실제 추출 결과: **429개 파일, 419개 문서, 35.5MB**, RAG 색인 **64,744개 대목**
  (`data/corpus/papers.txt`, `rag_index/papers.json`)

**추천 순서는 “검색 먼저, 학습은 그다음”입니다.** 35MB 전체를 한 모델에
학습시키는 것보다, RAG로 사실을 찾고 학습은 도메인별로 나누는 편이 훨씬
현실적입니다.

```powershell
# 0) 샘플로 추출 품질과 속도 확인 (파일 쓰지 않음)
mygpt corpus --source "C:\Users\onlya\OneDrive\문서\임시공간" `
  --dry-run --max-files 20 --pdf-pages 3 --workers 4

# 1) 전체 텍스트 추출 (중복 제거 + 머리글/쪽번호 정리 + 재시작 캐시)
mygpt corpus --source "C:\Users\onlya\OneDrive\문서\임시공간" `
  --out data/corpus/papers.txt --workers 6 --resume --max-mb 300

# 2) 바로 쓸 수 있는 근거 검색 (학습 없이 동작)
mygpt rag build --name papers --source data/corpus/papers.txt
mygpt rag ask --name papers --question "quantum entanglement" --k 5

# 3) 도메인별로 나누고 관심 도메인 하나를 학습
python examples/split_domains.py --corpus data/corpus/papers.txt `
  --out data/corpus/domains
mygpt train --data data/corpus/domains/Ai.txt --preset auto `
  --block-size 256 --batch-size 32 --steps 2000 `
  --tokenizer char --tokens-cache --tag ai-small
```

`data/corpus/domains/*.txt`는 `# FILE:` 구분자를 기준으로 전체 코퍼스를
최상위 폴더별로 나눈 것입니다. 하나의 거대한 코퍼스보다 도메인별 학습이
작은 모델에 훨씬 유리합니다. 전체 35MB는 문자 토크나이저로 약 3,500만
토큰이고, 이 PC(CPU)에서 0.36M 모델 기준 **약 2,700 토큰/초**로 측정되어
Ai 6MB 1에폭은 약 37분, 전체 35.5MB 1에폭은 약 3.6시간입니다. `auto`가 전체
코퍼스에서 고르는 2.9M 모델은 더 느려 6~10시간으로 보세요. GPU가 있으면
`--device cuda --amp auto`가 훨씬 빠릅니다. 실제로 Ai 6MB에서 300스텝(약
400초)을 돌린 검증 손실은 **2.30 nats/char**였습니다. 0.36M 문자 모델이라
문장 품질은 아직 거칠지만, 학습·저장·샘플링 파이프라인 검증에는 충분합니다.

`--preset auto`는 데이터 토큰 수의 약 1/5을 파라미터 상한으로 잡습니다.
35MB 전체라면 상한이 약 700만이지만, 실제로는 작은 모델이 더 빨리 수렴합니다.
더 큰 모델을 강제하려면 `--no-data-cap`을 주거나 `--preset custom`에서 크기를
직접 지정하세요.

> **검색 언어**: PDF 대부분이 영어라 BM25는 한국어 질문과 영어 본문 사이에
> 겹치는 단어가 없습니다. 한국어로 질문했는데 결과가 없으면
> `quantum entanglement`, `black hole formation`처럼 영어 키워드로 바꿔
> 검색하세요. CLI와 웹 UI 모두 이 경우 안내 문구를 보여 줍니다.

BM25 역색인은 `rag_index/papers.json.bm25.npz`에 한 번만 계산해 둡니다.
64,744개 대목 기준 최초 계산은 약 100초, 이후 프로세스를 새로 띄워도 첫
검색은 약 2초, 같은 프로세스에서는 0.01초 수준입니다.

자세한 측정값, 품질 필터, 라이선스 주의사항은 [docs/data.md](docs/data.md)에
정리했습니다.

## 웹 UI

`mygpt serve` 후 `http://127.0.0.1:8000/`:

- **문답 / 이어쓰기 / 검색** 모드
- 모델 카드: 서빙 중인 체크포인트, 파라미터, 문맥, 검증 손실
- 대화 저장·이름 변경·삭제 (`chats/*.json`)
- PDF 포함 파일 업로드 (지원 형식만, 파일명 안전 처리)
- 웹에서 바로 학습 시작 + 진행 로그/진행 바
- RAG 색인 생성 및 출처 포함 검색

서버는 기본적으로 `127.0.0.1`에만 열리고 인증이 없습니다. `--host 0.0.0.0`은
신뢰하는 네트워크에서만 사용하세요.

## 데이터 형식

**사전학습**: `.txt .md .rst .json .jsonl .csv .py .js .ts .c .cpp .go .rs ...`
그리고 `.pdf .docx .pptx`(pypdf 필요). 폴더를 주면 재귀 탐색합니다.
`mygpt ingest`는 기본적으로 비ASCII 문자를 `?`로 바꿉니다. 한국어 저장소를
그대로 쓰려면 `--keep-unicode`를 추가하세요(대신 토크나이저 어휘가 커집니다).

**SFT** (`--data`): JSONL

```json
{"prompt": "질문", "response": "답변"}
```

또는 빈 줄로 구분된 `Q: ... / A: ...` 텍스트.

**선호도** (`--prefs`): JSONL

```json
{"prompt": "질문", "chosen": "좋은 답", "rejected": "나쁜 답"}
```

**강화학습** (`--prompts`): 한 줄에 하나의 프롬프트. 보상은
`match:<정규식>`, `chars:<문자집합>`, `rm:<보상모델.pt>` 중 하나입니다.

## 체크포인트

각 `*.pt` 옆에 작은 `*.json` 사이드카가 생깁니다. 서빙/목록 조회는 사이드카만
읽으므로 체크포인트가 수백 개여도 빠릅니다. 사이드카가 없으면(예전 파일) 무거운
가중치를 읽는 느린 경로로 자동 대체합니다.

후속 학습 결과는 원본 루트를 기억해 `원본이름-sft.pt`, `원본이름-dpo.pt`,
`원본이름-rl.pt`처럼 저장되고, 서버는 같은 계열 중 가장 최신 단계를 고릅니다.

## 프로젝트 구조

```
src/mygpt/
  config.py      모델 설정/프리셋/파라미터 계산
  hardware.py    장치·메모리 추정·auto-fit
  tokenizers.py  문자/BPE 토크나이저 (빠른 BPE 인코더)
  model.py       GPT-2 블록 + 현대적 스택(GQA/MLA/MoE/MTP)
  data.py        코퍼스 읽기, PDF/docx 추출, 배치
  train.py       사전학습 루프
  posttrain.py   SFT/DPO/RM/GRPO/문맥 확장
  checkpoints.py 저장·로드·사이드카·서빙 선택
  rag.py         BM25 검색
  corpus.py      대량 폴더 → 텍스트 파이프라인
  ingest.py      GitHub 저장소 수집
  web.py         로컬 HTTP API/UI
  static/        한국어 단일 페이지 UI
  cli.py         `mygpt` 명령
docs/            데이터·아키텍처 문서
examples/        예제 데이터와 빠른 시작 스크립트
tests/           pytest (내장 selftest 재사용)
```

## 검증

```powershell
mygpt selftest     # 의존성 없는 내장 테스트 50개
pytest             # 같은 테스트를 pytest로 실행
```

테스트는 설정 검증, 파라미터 수 일치, KV 캐시 == 전체 순전파, 인과 마스크,
BPE 인코딩, PDF/docx 추출, 체크포인트 사이드카, RAG, 채팅 저장, 웹 API,
경로 traversal 거부까지 포함합니다.

## 알려진 한계

- 기본 모델은 “작은 실험용”입니다. 35MB 코퍼스로 학습한 0.4~3M 모델은
  지식 문답보다 문체 흉내에 강합니다. 사실 기반 답변은 RAG를 쓰세요.
- 검색은 BM25라서 한국어 질문과 영어 코퍼스 사이를 자동 번역하지 않습니다.
  영어 키워드로 검색하거나, 한국어 코퍼스를 별도로 색인하세요.
- 스캔 PDF는 OCR이 필요합니다. 내장 OCR은 없습니다.
- BPE 학습은 Python 구현이라 수십만 자 샘플까지만 권장합니다. 대량 코퍼스는
  문자 토크나이저가 안전합니다. 또한 BPE는 서로 다른 문자를 256개까지만
  허용합니다. 한글 음절은 수천 개라서 한국어 코퍼스에서는 문자 토크나이저를
  쓰세요(현재 `--tokenizer bpe` + 한글은 명확한 오류로 중단됩니다).
- MoE/MLA는 읽기 쉬운 참조 구현이며, 대규모 서빙 최적화 커널은 아닙니다.
- 웹 서버에는 인증이 없습니다. 인터넷에 직접 노출하지 마세요.

## 라이선스

MIT. 학습 데이터의 라이선스는 별개입니다. GitHub 수집은 퍼미시브 라이선스만
자동 감지해 경고하며, 최종 판단은 사용자에게 있습니다.
