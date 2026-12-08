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
  --workers 8 --resume --max-mb 300
```

- `--workers 8`: PDF 파싱은 CPU 작업입니다. 코어 수의 절반~전체를 쓰세요.
- `--resume`: 중간에 끊겨도 이미 뽑은 문서를 다시 파싱하지 않습니다.
- `--max-mb 300`: 안전 상한. 35MB 예상이므로 실제로는 닿지 않습니다.
- `--pdf-pages 0`(기본): 모든 페이지.
- `--split`: 문서별로 `data/corpus/*.txt`를 따로 만들고 싶을 때.
- `--include "physics/*" --exclude "*/old/*"`: 파일 선택.

예상 시간은 이 PC에서 대략 **10~30분**입니다(9,380페이지, pypdf 기준).
PDF에 따라 파서 경고가 많이 나오지만, 오류로 집계되지 않는 한 계속 진행됩니다.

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
mygpt rag build --name papers --source __corpus__
mygpt rag ask --name papers --question "양자 얽힘의 핵심은?" --k 5
```

- BM25 키워드 검색이라 한국어는 2글자 단위, 영어는 단어/카멜케이스 분해로
  색인합니다.
- 색인은 `rag_index/papers.json`에 저장되고, 문서 원문은 밖으로 나가지 않습니다.
- 웹 UI의 **검색** 모드에서도 같은 색인을 사용합니다.
- `--generate`를 붙이면 상위 대목을 모델에 넣어 읽게 할 수 있지만, 작은 모델은
  여전히 틀릴 수 있습니다. 근거 대목 자체를 먼저 신뢰하세요.

## 6. 학습 레시피

### 권장: 작은 모델 + 1~2 에폭

```powershell
mygpt train --data data/corpus/papers.txt --preset auto `
  --block-size 256 --batch-size 16 --grad-accum 2 `
  --steps 4000 --tokenizer char --tokens-cache
```

- `auto`는 이 PC 메모리와 데이터 양을 함께 보고 크기를 고릅니다.
  데이터 상한은 “토큰 수 / 5”를 파라미터 상한으로 잡습니다(최소 1M).
  3,500만 토큰이면 상한 약 700만 → 보통 3M 안팎의 모델이 선택됩니다.
- 더 큰 모델을 강제하려면 `--no-data-cap` 또는 `--preset custom`을 쓰세요.
  과적합 위험이 커집니다.
- 문자 토크나이저는 35MB에서도 토큰 수가 3,500만으로 같습니다(압축 1자/토큰).
  BPE는 `--bpe-max-chars` 샘플로만 학습하므로 대량 코퍼스에서는 문자 토크나이저가
  예측 가능하고 빠릅니다.
- `--tokens-cache`는 `papers.txt.<서명>.tokens.npy`를 만들어 다음 실행을
  빠르게 합니다. 토큰 배열은 int32 메모리맵으로 읽습니다.

CPU 기준 처리량은 모델 크기와 스레드에 따라 대략 2,000~20,000 토큰/초입니다.
3,500만 토큰 1에폭은 0.5~5시간, 작은 모델이면 그 범위의 아래쪽입니다. GPU가
있으면 `--device cuda --amp auto`로 훨씬 빠릅니다.

### 더 나은 품질을 위한 선택

- **도메인을 나눠 학습**: physics만, Ai만 따로 학습하면 작은 모델도 문체를 더
  잘 잡습니다. `--source "...\physics"`처럼 폴더 단위로 실행하세요.
- **잡지/잡음 제외**: 매니페스트에서 `skipped` 비율이 높은 하위 폴더를 빼고
  다시 추출하세요.
- **RAG + 작은 모델**: 사실问答은 RAG, 문장 생성은 모델로 역할을 나누는 것이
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
  자동 감지해 경고하지만, 최종 판단은 사용자 몫입니다.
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
