# Math OCR v8 · 인쇄 문서와 표의 숫자열 인식

Windows 11, Python 3.12 x64에서 검증했습니다. 가로쓰기 흑백 또는 컬러 이미지 한 장을 입력해 UTF-8 일반 텍스트를 얻습니다. 180ppi로 준비한 이미지가 기준입니다. 기존 v7.2의 자체 문자 인식 경로와 추가 숫자·기호 인덱스를 사용합니다. 비교용 모델이나 인터넷 연결은 일반 인식에 필요하지 않습니다.

[비교 보고서 PDF](results/ocr-v8-180ppi.pdf) · [문서별 결과 CSV](results/ocr-v8-results.csv) · [입력 자료와 인덱스 출처](v8/files.json)

## 180ppi 스캔 평가

| 평가 입력 | 숫자열 완전 일치 | 공백·줄바꿈 포함 문자 정확도 | 평균 처리 시간 |
|---|---:|---:|---:|
| 기존 24건 | 901/922 (97.72%) | 97.23% | 2.035초 |
| 신규 7건 | 369/399 (92.48%) | 95.82% | 2.054초 |

신규 자료는 인식 코드를 고정한 뒤 평가한 표 발췌 6건과 전체 페이지 1건입니다. 숫자열은 부호, 소수점, 쉼표, 값의 경계까지 모두 일치해야 합니다. 예를 들어 `5.3 ± 1.5`는 공백까지 포함해 한 건으로 셉니다. 신규 자료에서 `±`를 포함한 31건 중 19건을 맞혔습니다.

처리 시간은 Intel Core i7-1360P에서 CPU 스레드를 1개로 설정하고 예열한 뒤 측정했습니다. 입력마다 3회 측정한 중앙값의 평균이며 입력 크기는 서로 다릅니다.

## 실행

Windows PowerShell에서 아래 명령을 실행합니다. `page.png`는 인식할 이미지의 경로로 바꾸세요.

```powershell
git clone https://github.com/leemg1476/math-ocr.git
Set-Location math-ocr
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r v8\requirements.txt
.\.venv\Scripts\python.exe v8\checks.py
.\.venv\Scripts\python.exe v8\recognize.py page.png --output page.txt --profile layout.json
.\.venv\Scripts\python.exe v8\recognize.py page.png --mode v7.2 --output baseline.txt
```

- 기본 모드는 v8입니다. --mode v8-optical은 일반 한글 문자 및 영문 단어 빈도를 끕니다. 이 모드에서도 숫자 모양과 배열의 규칙은 그대로 적용합니다.
- Windows 기본 글꼴인 굴림, 맑은 고딕, 바탕을 권장합니다. 설치 글꼴로 newcache에 보완 인덱스를 만드는 첫 실행은 시간이 더 걸릴 수 있습니다. v5cache, v7cache, v8cache의 기본 인덱스는 배포본에 있습니다.
- profile에는 인식 경로에 따라 한글 인쇄 추정치, 글자 간격, 후보 행 수, 재판정한 행 수 등이 기록됩니다. 문서에 따라 일부 값은 없습니다. 열과 행의 구조를 인식에 활용하며 출력은 텍스트입니다. 병합 셀이나 원래 표 모양을 엑셀로 복원하는 기능은 없습니다.

## 무엇을 계산하나

1. region.py가 기존 인식 결과를 만들고 gridocr.py가 숫자 밀도, 고정폭 인쇄 여부와 페이지 상태에 따라 재분석합니다. 문자 입력은 픽셀만 사용합니다.
2. tableprep.py에서 주변 종이의 밝기, 기울기와 긴 선을 추정합니다. 붙은 행은 그대로 읽는 후보와 잉크가 적은 지점에서 자르는 후보를 동시에 준비합니다.
3. digits.py는 합성 글자에서 얻은 공분산과 방향별 특징, 선형 회귀를 사용합니다. joint.py는 숫자·부호의 모양, 획을 자르는 비용, 기준선과 주변 열 정렬을 결합합니다. 동적 계획법으로 문자와 숫자열의 분할·연결을 정하고 3회에 걸쳐 열 및 행 선택을 갱신합니다. 전역 최적해 보장은 없습니다.
4. 두 경로의 대응 행을 정렬하고 숫자 필드를 갱신합니다. 셀의 수치가 타당한지까지 판단하지 않습니다. 소수점, 천 단위 쉼표, ±, 음수, 식별자, 금액은 원본과 대조하세요.

## 시험 재현

배포본에 문서 전사 전문, 원본 스캔, 비교 모델, 원본 폰트는 포함하지 않았습니다. 위 인식 예제는 저장소에 포함된 인덱스로 실행할 수 있습니다. 기존 비교 실험 전체를 다시 실행하려면 실험 당시의 `scanpages`, `scanref`, `scanmodels` 폴더를 별도로 준비해야 합니다. 아래 경로는 세 폴더가 들어 있는 상위 폴더 예시입니다. PowerShell에서 다음 순서로 실행합니다.

```powershell
$source = 'C:\datasets\math-ocr'
.\.venv\Scripts\python.exe -m pip install -r v8\compare-requirements.txt
.\.venv\Scripts\python.exe v8\reuse.py $source
.\.venv\Scripts\python.exe v8\measure.py base 3
.\.venv\Scripts\python.exe v8\measure.py v8 3
.\.venv\Scripts\python.exe v8\measure.py new 3
.\.venv\Scripts\python.exe v8\evaluate.py 3
```

measure.py의 base는 기존 입력 25건에 비교 엔진 3개를 실행합니다. v8은 같은 25건에 자체 엔진을 실행하고 new는 처음 보는 7건에 4개 엔진을 모두 실행합니다. 결과는 v8res에 저장합니다. 모델 초기화와 별도 예열을 제외하고 PNG 읽기부터 문자열 반환까지의 시간을 기록합니다. 같은 입력에서 3회 측정한 중앙값을 입력별로 평균했습니다. 실제 소요 시간은 CPU 부하에 따라 달라집니다. PP-OCRv5는 모바일 검출 및 한국어 인식 ONNX 모델을 RapidOCR로 구동했습니다. 공식 PaddleOCR Python 패키지 전체의 직접 실행 시간과 다를 수 있습니다.

## 기록과 해석

- v8/final.json은 기존 25건, v8/holdout.json은 신규 7건의 원본 페이지, 해상도, PNG와 정답의 해시를 기록합니다. PDF 페이지는 1부터 시작합니다. crop은 180ppi 이미지의 왼쪽과 위쪽 좌표, 폭, 높이 순서입니다. files.json은 원본과 모델 출처, frozen.json은 인식기 코드와 인덱스의 해시입니다. 신규 자료의 이미지는 평가 영역을 고를 때 확인했으며 출력 확인 전 인식기 코드를 확정했습니다. audit.json은 U6의 원본 재확인에 따른 전사 한 자리 수정과 모든 비교기의 수정 전후 점수입니다.
- results/ocr-v8-results.csv는 한글 요약입니다. groups.csv와 per_input.csv는 모든 집합과 개별 점수, trials.csv는 384회 측정과 결과 해시, field_alignment.csv는 문서의 정답 행과 위치별 숫자열 일치 여부, edits.csv는 문자 편집 위치, layout.csv는 구조 분석 기록입니다.
- old는 X1을 제외한 기존 24건, old25는 X1 포함, test는 기존 주 평가 T1~T6, former_blind는 앞 버전에서 보류했던 S1과 S2입니다. 기존 자료는 이번 버전의 개발에 썼습니다. new가 최종 독립 검증입니다. 전체 쪽 1건과 발췌 6건으로 모든 실문서의 성능을 추정할 수 없습니다.
- strict는 전체 문자 정확도입니다. 부호나 공백 하나의 오류도 한 편집입니다. fields_recall은 같은 위치에서 내용과 경계가 모두 일치한 숫자열 수를 정답 수로 나눈 값입니다. fields_precision은 같은 수를 출력 수로 나눕니다. legacy는 직전 버전의 채점식입니다. 이번 기준에서는 ±로 연결된 값과 오차를 하나로 묶고, 공백 뒤에 부호가 다음 값에 붙은 경우는 별도 값으로 봅니다. 선행 0이 생략된 소수도 포함합니다. 쉼표·소수점·부호별 열은 해당 기호가 있는 숫자열 전체가 완전히 맞은 비율입니다. 각 종류는 중복될 수 있습니다.


## 인덱스 출처

- 한글 빈도는 [세종 말뭉치 어휘 통계](https://github.com/lovit/sejong_corpus)를 가공했습니다. 생성 코드는 [counts.py](v8/counts.py)에 있습니다.
- 영어 빈도는 [Peter Norvig의 단어 빈도 자료](https://norvig.com/ngrams/)를 가공했습니다. 생성 코드는 [vocabulary.py](v8/vocabulary.py)에 있습니다.
- 문자 모양 인덱스에는 설치 글꼴에서 계산한 특징과 통계량을 담았습니다. 원본 글꼴과 외부 OCR 가중치는 포함하지 않습니다.
