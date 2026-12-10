# 대량 PDF 폴더를 코퍼스로 만들기

이 문서는 `C:\Users\onlya\OneDrive\문서\임시공간` 같은 “수백 개 PDF가 섞인
폴더”를 학습·검색에 쓰는 실제 절차를 정리합니다.

## 1. 이 폴더의 실제 크기 (측정값)

2026-12 기준으로 PDF 403개를 전부 열어 페이지 수와 첫 페이지 텍스트를
조사했습니다.

| 항목 | 값 |
| --- | ---: |
| PDF 파일 | 403개 |
| 총 페이지 | 9,380쪽 |
| PDF 용량 | 약 2.09 GB |
| 첫 페이지에서 텍스트가 나온 PDF | 395 / 403 |
| 첫 페이지 평균 텍스트 | 약 3,746자 |
| **추출 텍스트 추정량** | **약 35 MB (3,500만 자)** |
| 문자 토크나이저 기준 토큰 | 약 3,500만 |

실제로 전체 추출을 돌린 결과(2026-12-09):

| 항목 | 값 |
| --- | ---: |
| 처리한 파일 | 429개 (PDF + txt/csv/py 등) |
| 성공한 문서 | 419개 |
| 건너뜀 / 중복 | 7 / 3 |
| 오류 | 0 |
| **추출 텍스트** | **35.5 MB** |
| RAG 대목 | **64,744개** |
| 소요 시간 | 약 14.5분 (`--workers 6`) |

폴더별 분포:

| 폴더 | PDF | 페이지 |
| --- | ---: | ---: |
| physics | 138 | 2,468 |
| astronomy history | 70 | 1,127 |
| biology | 48 | 951 |
| Ai | 52 | 1,798 |
| mathematics | 37 | 1,638 |
| other | 31 | 668 |
| crypto | 20 | 393 |
| 루트의 잡지/지도 PDF | 7 | 337 |

추출 후 `data/corpus/domains/`에 최상위 폴더별 코퍼스를 만들어 두면 학습이
쉽습니다. 아래 표는 `papers.txt`의 `# FILE:` 헤더를 최상위 폴더로 묶어
`examples/split_domains.py`로 다시 만들 수 있습니다.

```powershell
python examples/split_domains.py --corpus data/corpus/papers.txt `
  --out data/corpus/domains
```

| 도메인 파일 | 문서 | 텍스트 |
| --- | ---: | ---: |
| `physics.txt` | 134 | 9.3 MB |
| `Ai.txt` | 52 | 6.0 MB |
| `astronomy history.txt` | 70 | 4.9 MB |
| `mathematics.txt` | 37 | 4.4 MB |
| `biology.txt` | 44 | 4.1 MB |
| `other.txt` | 30 | 2.0 MB |
| `crypto.txt` | 20 | 0.7 MB |
| `root.txt` / `Indicator.txt` / `making-llm.txt` | 7 / 13 / 12 | 1.4 / 1.4 / 1.2 MB |

작은 모델 하나에 35MB 전체를 넣는 것보다, `Ai.txt`나 `biology.txt`처럼
관심 도메인 하나로 시작하는 편이 품질과 학습 시간 모두에서 유리합니다.

같은 폴더에 ZIP 90개(1.62GB)와 PNG 460개(1.38GB)도 있습니다. ZIP 안에
PDF나 텍스트가 더 있을 수 있으므로, 먼저 압축을 풀어 `mygpt corpus`에 함께
넣는 것이 좋습니다. PNG는 내장 OCR이 없어 그대로는 사용할 수 없습니다.

> 핵심: 2GB PDF라고 해서 2GB 텍스트가 아닙니다. 실제 텍스트는 **35MB 정도**로,
> 작은 모델을 문체·주제에 맞추기에는 충분하지만, 수십억 파라미터 모델을
> 처음부터 학습하기에는 부족합니다.

## 2. 추출 파이프라인이 하는 일

`mygpt corpus`는 폴더를 재귀 탐색해 지원 형식만 읽고, 다음을 수행합니다.

1. **텍스트 추출**: `.pdf`(pypdf), `.docx`/`.pptx`(내장 XML 파서), 일반 텍스트/코드
2. **정규화**: CRLF, NUL, 제어문자 제거, 빈 줄 3개 이상 축소
3. **PDF 머리글/쪽번호 제거**: 같은 줄이 4회 넘게 반복되고 80자 미만이면 제거,
   숫자만 있는 줄 제거
4. **품질 필터**: 최소 글자 수(기본 80), PDF/docx/pptx는 문자 비율(기본 0.15),
   대체문자(`�`) 과다 제거
5. **중복 제거**: 정규화된 텍스트의 SHA-256이 같으면 한 번만 저장
6. **크기 제한**: `--max-mb`, `--max-chars-per-file`, `--pdf-pages`
7. **재시작 캐시**: `--resume`이면 문서별 추출 결과를 `.corpus-cache/`에 저장
8. **매니페스트**: `papers.txt.manifest.json`에 파일별 상태/글자 수/오류/설정 기록

깨진 PDF, 암호화 PDF, 스캔 PDF는 전체 작업을 중단시키지 않고 건너뜁니다.
건너뛴 이유는 매니페스트와 콘솔 요약에서 확인할 수 있습니다.

## 3. 샘플로 먼저 확인

전체 403개를 돌리기 전에 20개, 3페이지만 추출해 품질과 속도를 봅니다.
`--dry-run`은 파일을 쓰지 않습니다.

```powershell
mygpt corpus --source "C:\Users\onlya\OneDrive\문서\임시공간" `
  --dry-run --max-files 20 --pdf-pages 3 --workers 4
```

출력 예:

```
files 8 | ok 8 | skipped 0 | duplicates 0 | errors 0 | text 0.1MB | .pdf 0.1MB
dry run: 아무 파일도 쓰지 않았습니다
```

## 4. 전체 추출

```powershell
mygpt corpus --source "C:\Users\onlya\OneDrive\문서\임시공간" `
  --out data/corpus/papers.txt `
  --workers 6 --resume --max-mb 300
```

- `--workers 6`: PDF 파싱은 CPU 작업입니다. 코어 수의 절반~전체를 쓰세요.
- `--resume`: 중간에 끊겨도 이미 뽑은 문서를 다시 파싱하지 않습니다.
- `--max-mb 300`: 안전 상한. 35MB 예상이므로 실제로는 닿지 않습니다.
- `--pdf-pages 0`(기본): 모든 페이지.
- `--split`: 문서별로 `data/corpus/*.txt`를 따로 만들고 싶을 때.
- `--include "physics/*" --exclude "*/old/*"`: 파일 선택.

이 PC에서는 429개 파일, 9,380페이지를 **약 14.5분**에 처리했습니다
(`--workers 6`). PDF에 따라 파서 경고가 많이 나오지만, 오류로 집계되지 않는 한
계속 진행됩니다.

결과:

```
data/corpus/papers.txt
data/corpus/papers.txt.manifest.json
```

매니페스트에서 `status`가 `error`/`skipped`인 파일과 이유를 확인하세요.

## 5. 먼저 RAG로 쓰기 (학습 없이 가능)

35MB 코퍼스는 검색에 매우 적합합니다. 학습 전에도 근거 있는 답을 얻을 수
있습니다.

```powershell
mygpt rag build --name papers --source data/corpus/papers.txt
mygpt rag ask --name papers --question "quantum entanglement" --k 5
mygpt rag ask --name papers --question "black hole formation" --k 5
```

- BM25 키워드 검색이라 한국어는 2글자 단위, 영어는 단어/카멜케이스 분해로
  색인합니다.
- 색인은 `rag_index/papers.json`에 저장되고, 문서 원문은 밖으로 나가지 않습니다.
- BM25 역색인은 한 번 계산해 `rag_index/papers.json.bm25.npz`에 캐시합니다.
  64,744개 대목 기준 첫 계산은 약 100초, 이후 서버/CLI 재시작 후 첫 검색은
  약 2초, 같은 프로세스의 다음 검색은 0.01초 수준입니다.
- 웹 UI의 **검색** 모드에서도 같은 색인을 사용합니다.
- **언어 주의**: PDF 대부분이 영어라서 “양자 얽힘” 같은 한국어 질문은 영어
  본문과 겹치는 토큰이 없습니다. 이 경우 `quantum entanglement`처럼 영어
  키워드로 검색하세요. CLI와 웹 UI는 한국어 질문으로 결과가 없을 때 이 안내를
  표시합니다.
- `--generate`를 붙이면 상위 대목을 모델에 넣어 읽게 할 수 있지만, 작은 모델은
  여전히 틀릴 수 있습니다. 근거 대목 자체를 먼저 신뢰하세요.

## 6. 학습 레시피

### 권장: 도메인 하나 + 작은 모델 + 1~2 에폭

```powershell
# 가장 먼저 해볼 것: Ai 도메인 6MB
mygpt train --data data/corpus/domains/Ai.txt --preset auto `
  --block-size 256 --batch-size 32 --steps 2000 `
  --tokenizer char --tokens-cache --tag ai-small
```

- `auto`는 이 PC 메모리와 데이터 양을 함께 보고 크기를 고릅니다.
  데이터 상한은 “토큰 수 / 5”를 파라미터 상한으로 잡습니다(최소 1M).
  Ai 6MB면 상한 약 120만 → **0.36M 모델(auto-xs)**이 선택되었습니다.
  35MB 전체라면 상한 약 700만, 메모리까지 고려해 **2.9M(auto-s)**이 선택됩니다.
- 더 큰 모델을 강제하려면 `--no-data-cap` 또는 `--preset custom`을 쓰세요.
  과적합 위험이 커집니다.
- 문자 토크나이저는 35MB에서도 토큰 수가 3,500만으로 같습니다(압축 1자/토큰).
  BPE는 `--bpe-max-chars` 샘플로만 학습하므로 대량 코퍼스에서는 문자 토크나이저가
  예측 가능하고 빠릅니다. BPE는 서로 다른 문자를 256개까지만 허용하므로, 한글
  음절이 수천 개인 한국어 코퍼스에는 쓸 수 없습니다. 이때는 문자 토크나이저를
  사용하세요.
- `--tokens-cache`는 `papers.txt.<서명>.c<글자수>.p<페이지>.tokens.npy`를 만들어 다음 실행을
  빠르게 합니다. 토큰 배열은 int32 메모리맵으로 읽습니다.

이 PC(CPU 16스레드)에서 0.36M 모델, `block-size 256`, `batch-size 32`로
**약 2,700 토큰/초**를 측정했습니다. 따라서:

- Ai 6MB 1에폭 ≈ **37분**
- 전체 35.5MB 1에폭 ≈ **3.6시간** (0.36M 기준)
- 2.9M(auto-s) 모델은 더 느려 전체 1에폭이 대략 **6~10시간**

GPU가 있으면 `--device cuda --amp auto`로 훨씬 빠릅니다. 처음에는 200~500
스텝만 돌려 손실이 내려가는지 확인하고, 만족하면 `--steps`를 늘리세요.
`--save-every N`으로 중간 체크포인트를 남길 수 있습니다. 옵티마이저 상태까지
이어서 재개하는 기능은 아직 없으므로, 중단 후에는 남은 체크포인트에서 새 학습이나
후속 학습을 시작하세요. 이 PC에서 Ai 6MB로 300스텝(약 400초)을
돌린 실측 검증 손실은 **2.30 nats/char**였습니다. 0.36M 문자 모델이라 문장은 아직
거칠지만, 데이터 파이프라인과 체크포인트 저장·샘플링을 확인하기에는 충분합니다.

### 더 나은 품질을 위한 선택

- **도메인을 나눠 학습**: 이미 `data/corpus/domains/*.txt`로 나눠 두었습니다.
  physics만, Ai만 따로 학습하면 작은 모델도 문체를 더 잘 잡습니다.
- **잡지/잡음 제외**: 매니페스트에서 `skipped` 비율이 높은 하위 폴더를 빼고
  다시 추출하세요.
- **RAG + 작은 모델**: 사실 문답은 RAG, 문장 생성은 모델로 역할을 나누는 것이
  가장 현실적입니다.
- **후속 학습**: `examples/pairs.jsonl` 형식으로 Q/A를 만들고 `mygpt sft`로
  문답 형식을 가르친 뒤 웹 UI의 문답 모드를 쓰세요.

## 7. 스캔 PDF와 OCR

첫 페이지에서 텍스트가 거의 안 나온 PDF가 8개 있었습니다. 이런 문서는 페이지
전체가 이미지일 가능성이 큽니다. 내장 OCR은 없으므로 다음 중 하나를 쓰세요.

- Adobe Acrobat/ABBYY 등으로 OCR 후 PDF 저장 → 다시 `mygpt corpus`
- 외부 OCR로 페이지 이미지를 텍스트로 바꾼 뒤 `.txt`로 저장 → `mygpt corpus`

PNG 460개도 같은 이유로 바로 학습할 수 없습니다. OCR 결과를 텍스트로 넣으세요.

## 8. 라이선스·개인정보

- PDF의 저작권은 각 문서에 있습니다. 학습 데이터로 쓰는 것과 모델을 배포하는
  것은 별개 문제입니다. 배포 전에 약관을 확인하세요.
- GitHub 수집(`mygpt ingest`)은 퍼미시브 라이선스(MIT/Apache/BSD/Unlicense)를
  자동 감지해 경고하지만, 최종 판단은 사용자 몫입니다. 기본값은 비ASCII 문자를
  `?`로 바꿔 어휘를 작게 유지합니다. 한국어 문서를 보존하려면
  `--keep-unicode`를 쓰세요(문자 토크나이저 어휘가 커집니다).
- 학습된 체크포인트는 원문을 일부 외울 수 있습니다. 원본 데이터와 같은 수준으로
  보호하세요.
- 이 프로젝트의 웹 서버는 로컬 전용이며 인증이 없습니다. 데이터가 PC 밖으로
  나가지 않지만, 포트를 인터넷에 열지 마세요.

## 9. 문제 해결

| 증상 | 해결 |
| --- | --- |
| `PDF extraction needs pypdf` | `pip install pypdf` |
| 텍스트가 거의 0MB | `--pdf-pages 3`으로 샘플 확인, 스캔 PDF 여부 확인 |
| 추출이 너무 느림 | `--workers`를 코어 수에 맞춤, `--pdf-pages`로 제한 |
| 메모리 부족 | `--workers 2`, `--max-mb` 제한, `--max-chars-per-file` |
| 중간에 끊김 | 같은 명령에 `--resume`을 붙여 재실행 |
| 학습이 느림 | `--preset auto`, `--block-size 128`, `--batch-size`/`--grad-accum` 조정 |
| `corpus has N tokens but block_size is ...` | `--block-size`를 줄이거나 데이터를 늘림 |
