# data/

학습·검색에 쓸 파일을 두는 곳입니다.

```
data/
  demo.txt          # 작은 실습용 텍스트 (직접 만들면 됩니다)
  corpus/           # mygpt corpus 로 PDF/문서에서 뽑아낸 텍스트
  github/           # mygpt ingest 로 가져온 저장소 텍스트
```

`data/` 아래 파일은 기본적으로 git에 커밋되지 않습니다(`.gitignore`).
PDF 원본을 여기에 복사해도 되고, `mygpt corpus --source <폴더>`로
필요한 텍스트만 추출해도 됩니다.

대량 PDF 폴더는 [docs/data.md](../docs/data.md)를 먼저 읽어 보세요.
