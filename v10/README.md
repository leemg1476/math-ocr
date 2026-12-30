# v10 설계와 실험 재현

[주요 비교 결과](../README.md) · [입력별 원본 링크와 지표](../results/v10/ocr-v10-results.csv) · [원본과 영역 정보](unseen.json) · [이전 v9.2](../V9.md)

## 변경 범위

기존 v8과 v9 디렉터리는 비교 기준이자 예전 실험 기록이므로 그대로 뒀습니다. v10은 이미지에서 텍스트를 만드는 상위 경로를 교체했습니다. 예전 인식기가 출력한 문자열에 추가 보정만 입히는 호출은 없습니다. v10은 Tesseract와 PaddleOCR을 가져오지 않습니다.

| 단계 | 구현 | 계산 |
|---|---|---|
| 페이지 | [document.py](document.py) | 페이지 상태 초기화, 글자 관측, 분포 추정, 행 구성과 한글 결합 |
| 스캔 처리 | [geometry.py](geometry.py) | Otsu 이진화, 투영 집중도를 이용한 기울기, 연결 성분의 획 폭과 문자 높이, 선과 행 구간 |
| 분포 | [distributions.py](distributions.py) | 등분산 두 집단의 최소 제곱 오차와 BIC 비교, 로그 간격의 사분위 범위, 원형 통계 기반 고정폭 추정 |
| 글자 분할 | [optical.py](optical.py) | 글꼴로 잰 높이·폭·하강 길이, 기존 후보 격자, 점수 분포와 획 절단 비용을 적용한 동적 계획법 |
| 판독 | [classify.py](classify.py) | 문서의 상위 점수 차이로 유사도를 보정하고 글자별 위치·크기 중앙값과 산포를 추정. 숫자와 문자 빈도로 점수 갱신 |
| 열·공백 | [flow.py](flow.py) | 같은 열과 같은 자릿수의 기호를 다른 행에서 수집. 로그 빈도와 모양 점수를 합산. 한글 비율과 공백 경계를 추정 |
| 여백 실험 | [margins.py](margins.py), [revised.py](revised.py) | 연결 성분 크기와 가장자리 잡음 밀도에 따라 여백을 지우는 v10.1. 본문 손실이 있어 선택적으로만 실행 |

`modes`는 서로 다른 값 사이의 모든 분할점을 조사합니다. 각 쪽에 두 관측 이상을 요구하며 한 집단의 잔차제곱합을 S1, 최선의 두 집단의 합을 S2로 놓습니다. `n log(S1/S2) − 2 log(n)`이 양수일 때만 두 집단으로 나눕니다. 동점은 쪼개지 않습니다. 표본이 부족하면 중앙값이나 기존 글꼴 분포로 돌아갑니다. 단일 쪽 안에서만 추정하며 앞선 파일의 결과를 다음 파일의 학습 자료로 쓰지 않습니다.

### 입력별 추정값

[profiles.csv](../results/v10/profiles.csv)에는 첫 실행에서 얻은 두 버전의 추정값 116건을 실었습니다. `angle`은 보정 각도(도), `stroke`, `height`, `pitch`는 획 폭, 문자 높이, 고정 피치(픽셀)입니다. `gap`은 문자 높이에 대한 간격 비율, `score_scale`은 후보 점수 차이의 척도입니다. `fitted_shapes`는 모양 통계를 보정한 문자 종류 수, `columns`는 열과 자릿수로 묶인 기호 집단 수, `symbol_changes`는 이 단계에서 바뀐 기호 수입니다. `retained_bounds`는 여백 실험에서 유지한 영역의 좌·상·우·하 좌표입니다.

- J1은 `pitch=3`을 얻어 고정폭 경로로 들어가면서 한글 후보 계산을 생략했습니다. J3 전보에서는 18.04픽셀 고정폭을 적용했습니다. 나머지 신규 4건에서는 고정폭을 적용하지 않았습니다.
- v10의 열 투표가 기존 11건에서 기호 44개를 변경했습니다. 신규 6건의 변경 횟수는 0입니다. 신규 자료의 숫자열 점수 차이를 열 투표의 효과로 해석할 근거가 없습니다. 투표 이전의 모양 추정과 분할 결과는 이미 v9.2와 다릅니다.

### 남아 있는 수작업 판단

[review.csv](../results/v10/review.csv)는 [audit.py](audit.py)에 나열한 파일을 AST로 읽어 추출합니다. 버전별로 같은 검사기를 사용했습니다. 아래는 비교식이나 호출이 등장하는 소스 위치 수입니다.

| 범위 | 실수 리터럴 비교 | 정수 리터럴 비교 | 치환 계열 호출 |
|---|---:|---:|---:|
| 이전 v8·v9에서 교체한 12개 모듈 | 255 | 308 | 95 |
| v10 기본 6개 모듈 | 4 | 37 | 1 |
| v10.1 여백 실험 포함 8개 모듈 | 4 | 40 | 1 |

- 비교식에 숫자 리터럴이 포함됐는지를 셉니다. 정수 비교에는 길이 검사도 들어갑니다. 변수에 미리 대입한 수치와 비교식 밖의 계수는 셀 수 없습니다. 호출 수는 `sub`, `subn`, `replace`, `translate`를 합산했습니다. v10의 한 건은 한글 비율을 구할 때 공백을 제외하는 부분입니다.
- 이 검사는 수동 임계값 총수나 실제 실행 횟수를 측정하지 않습니다. 추정 방식 선택, 최소 표본 수, 탐색 범위, 픽셀 단위 허용차, 문자 종류 분류, 숫자 형식과 글꼴 집합에는 여전히 설계자의 선택이 들어갑니다.
- 공유하는 [한글 적응 인식기](../v8/adaptive.py), [글자 분할 후보 생성](../v8/roman.py), [숫자 글꼴 인덱스](../v8/digits.py)와 그 하위 기능은 위 비교에서 제외했습니다. 기존 한글 경로에는 경험적 규칙이 있습니다. [backend.py](backend.py)에서 예전 모듈의 경로를 연결합니다. 완전히 독립된 재구현은 아닙니다.

## 사전 고정과 한계

1. 기존 52건의 오답을 보면서 코드와 분포 추정 방식을 개발했습니다. X1은 150ppi 확대본으로 분리했습니다. 기존 입력에서 v9.2와 Tesseract의 출력 해시 104개가 직전 기록과 모두 일치했습니다.
2. 원본 PDF를 직접 보고 새 6건의 발행처, 용도, 영역과 정답을 결정했습니다. [입력 명세](unseen.json)의 페이지 번호는 1부터 시작합니다. `crop`은 왼쪽, 위쪽, 너비, 높이 순이며 `null`은 전체 쪽입니다. PDF의 가장 큰 이미지와 인쇄 크기로 원본 해상도를 추정했습니다. 180ppi로 렌더링한 이미지를 사용했습니다.
3. 기본 인식 코드를 고정하고 실행했습니다. 기존 U7의 문서 가장자리 문제를 보고 여백 실험을 추가했습니다. 새 입력의 일부 원시 출력 파일이 이미 생성된 시점이었으며 그 결과를 열어 보기 전에 v10.1을 고정했습니다. 기존 코어는 그대로 유지하고 실행기에 `v101` 선택지를 추가했습니다. [고정 해시](frozen.json)에 두 버전이 사용하는 파일을 기록했습니다. 최초 실행기의 SHA-256은 `54b3b081e6a58a152df0f3ed98fab17f360d821cbee8d35b041f23ba82ad7398`입니다.
4. 최종 점수를 본 뒤 신규 시험에 맞춰 인식기를 재조정하지 않았습니다. 목차의 점선에 따른 민감도 분석은 사후 집계입니다. 두 후보의 실측 결과를 모두 남겼습니다. 표본이 적고 각 양식이 한 건이므로 일반적인 성능을 추정할 수 없습니다.
5. J1과 J2는 전체 쪽이며 나머지는 발췌입니다. 신규의 한국어 입력은 전부 전체 쪽이고 영문 입력은 전부 발췌라서 두 언어 점수의 차이에 지면 구성도 영향을 줍니다. 출처는 발행처와 원본 파일 단위로, 양식은 페이지의 용도와 구조로 구분했습니다. 표와 본문 같은 공통 구성 요소는 있습니다.
6. 정답은 원본을 보며 전사했고 제2 검수자의 교차 확인은 없었습니다. 단어와 셀 사이를 공백 한 칸으로, 행 사이를 LF로 표기했습니다. 빈칸용 선과 표 테두리는 제외했습니다. 점선 안내선은 개별 점으로 전사하고 글자 형태의 선택지와 체크박스를 포함했습니다. 숫자열의 정의는 [v8 채점식](../v8/evaluate.py)을 따릅니다. 원문자는 일반 아라비아 숫자에 포함되지 않습니다.

## 재현 절차

### 저장소와 일반 의존성만 사용하는 검증

Windows PowerShell과 Python 3.12 x64에서 저장소 루트를 기준으로 실행합니다. 로컬 글꼴과 특징 인덱스는 [v8 설치 정보](../V8.md)를 참고하세요.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r v8\requirements.txt
& $python v10\checks.py
& $python v10\verify.py
& $python v10\audit.py
```

`verify.py`는 [입력별 점수](../results/v10/per_input.csv), [숫자열 정렬](../results/v10/fields.csv), [실행 기록](../results/v10/trials.csv), [그룹 집계](../results/v10/groups.csv)와 한글 요약을 대조합니다. 공개 기록의 일관성을 검산합니다. 정답 자체의 정확성을 입증하지는 않습니다.

### 원본과 출력 대조

원본 PDF와 전사·인식 전문, 비교용 모델은 저장소에 올리지 않았습니다. 명세의 URL에서 원본을 받아 `scansrc` 폴더에 저장합니다. 파일명은 `source` 값에 `.pdf`를 붙입니다. 새 6건만 대조하려면 아래 명령을 사용합니다.

```powershell
& $python -m pip install pymupdf==2.3
& $python v10\rebuild.py scansrc
& $python v10\replay.py new
& $python v10\replay.py new --method v101
```

기존 52건은 [v9의 재생성 절차](../v9/README.md)를 사용한 뒤 `v10\replay.py old`를 실행합니다. 재생성 및 대조는 SHA-256을 검사합니다. `replay.py`는 비교기와 채점기 및 교체한 상위 모듈을 불러오지 못하게 차단합니다. 설치된 글꼴, 라이브러리와 이미지 압축 버전이 달라지면 해시가 달라질 수 있습니다.

### 기존 정답을 가지고 전체 측정

Tesseract용 `kor.traineddata`와 `eng.traineddata`의 출처는 [files.json](../v8/files.json)에 있습니다. PaddleOCR은 별도 가상환경을 사용합니다. [공식 검출 모델](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det)과 [공식 한국어 인식 모델](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec)의 `inference.json`, `inference.yml`, `inference.pdiparams`를 [models.json](models.json)의 경로와 해시에 맞게 둡니다.

```powershell
& $python -m pip install tesserocr==2.13.0
py -3.12 -m venv .paddle
$pp = '.\.paddle\Scripts\python.exe'
& $pp -m pip install -r v10\paddle-requirements.txt
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
foreach ($m in 'v92','v10','tess','paddle','v101') {
    $exe = if ($m -eq 'paddle') { $pp } else { $python }
    & $exe v10\bench.py $m old --loops 1
    if ($LASTEXITCODE -ne 0) { throw $m }
    & $exe v10\bench.py $m new --loops 3
    if ($LASTEXITCODE -ne 0) { throw $m }
}
& $python v10\score.py
& $python v10\export_results.py
```

- 입력과 정답은 `scanpages/ID.png`, `scanref/ID.txt`에 둡니다. 정답은 채점 시점에만 필요합니다. 계산 결과는 `v10res`에 쓰며 같은 실행 번호는 덮어씁니다.
- 공개 측정은 Windows 11, i7-1360P, CPU 스레드 1개 설정입니다. 초기화와 별도 예열을 제외하고 PNG 읽기부터 문자열 생성까지 잰 벽시계 시간과 프로세스 CPU 시간을 기록했습니다. 기존 52건은 첫 실행 기준이며 v9.2와 Tesseract는 추가 반복 결과를 집계하지 않았습니다. 입력·모델별로 같은 실행 횟수를 집계했습니다.
- 기존 PaddleOCR은 `--workers 3 --shard 0`, `1`, `2`로 나눈 별도 프로세스를 동시에 구동했습니다. 다른 작업 역시 일부 겹쳤습니다. 위 재현 예제는 부하가 작은 순차 실행입니다. 신규는 각 엔진을 차례로 실행하고 입력별 3회 중앙값을 평균했습니다. 서로 다른 시점의 부하에 따라 시간은 달라집니다.
- Tesseract 5.5.4는 v8의 비교기와 동일하게 `kor+eng` 자동 배치로 실행하고 빈 행과 중복 공백을 정리합니다. [PaddleOCR 실행기](paddle_adapter.py)는 PaddleOCR 3.8.0, PaddlePaddle 3.2.2, oneDNN CPU, 모바일 검출과 한국어 인식 모델을 사용했습니다. 방향 분류와 문서 보정을 끄고 인식 상자를 행으로 묶었습니다. 이전 보고서의 RapidOCR 측정치와 실행 조건이 다릅니다.
