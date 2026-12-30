# v9 구현과 검증

[프로젝트 개요와 결과](../README.md) · [문서별 지표](../results/v9/per_input.csv) · [평가군별 지표](../results/v9/groups.csv)

## 인식 경로

1. [recognize.py](recognize.py)는 입력 이미지를 8비트 회색조로 읽습니다. [engine.py](engine.py)는 v8의 본문 인식과 행·열 후보 계산을 호출하고, 결과가 희소할 때는 긴 세로선을 추가 확인합니다. 빈 이미지는 빈 문자열로 돌려줍니다. 모델 초기화와 인덱스는 재사용합니다.
2. [columns.py](columns.py)는 각 행에서 숫자 높이와 기준선을 구합니다. 점·쉼표, 값 사이의 기호, 앞 부호를 구분하고 가로 위치를 기준으로 묶습니다. 해당 행을 빼고 주변 행에 반복된 기호 영상을 정규화해 픽셀별 중앙값을 구합니다. 모양 유사도, 아래 획, 기준선 아래로 내려간 길이, 뒤따르는 자릿수, 좌우 공백을 대조합니다. 고립된 기호에 열 투표를 적용하지 않습니다.
3. [resegment.py](resegment.py)는 붙거나 끊긴 획과 숫자 블록을 재검토합니다. [fields.py](fields.py)는 값과 오차를 한 표현으로 묶고, 반복되는 구분자와 세로선이 뚜렷하면 셀별 후보를 검토합니다. [layout.csv](../results/v9/layout.csv)에 경로별 통계를 기록했습니다. 빈 칸은 해당 경로에서 기록하지 않은 값입니다.
4. 결과는 일반 텍스트입니다. 양식의 빈칸, 각주, 소수 세 자리와 천 단위가 섞인 열, 희미한 기준선, 분할이 어긋난 다단 문서는 특히 취약합니다. 값의 의미나 회계 합계가 맞는지는 확인하지 않습니다. 페이지 사이에 열의 통계를 공유하지 않습니다.

v8의 글꼴 특징과 빈도 인덱스는 그대로 사용합니다. [legacy.py](legacy.py)가 v8의 기존 모듈 경로를 등록하므로 아래처럼 파일 경로로 실행하세요. 비교기는 [benchmark.py](benchmark.py)에서 비교 대상이 포함된 단계에만 불러옵니다.

## 임계값과 실험

기본 v9.2는 표시 기호와 간격을 추정할 때 [ColumnPolicy](policy.py)의 설정 17개를 사용합니다. 폭과 간격은 글자 높이 대비 비율, 행 범위는 행 수, 모양 판정은 정규화된 유사도입니다. 고정된 간격·세로선·분할 규칙이 더 남아 있습니다. [비교식 목록](../results/v9/numeric_rules.csv)은 v9 인식 모듈 5개에서 숫자 리터럴이 들어간 비교식 167곳을 찾은 것입니다. 반복 횟수나 길이 비교도 포함하고, 별도 변수에 담은 값과 v8은 빠집니다. 수동 임계값의 개수를 뜻하지 않습니다.

`--mode auto`는 열 위치 편차에 사분위 범위를 사용합니다. 아래 획과 기호 주변 공백은 제곱오차를 최소화하는 두 집단을 찾고 BIC 기준으로 분리가 타당할 때만 갱신합니다. 표본이 부족하면 기존값을 유지합니다. 기본 결과를 본 후 같은 입력을 재평가한 탐색 실험입니다. [입력별 두 모드 결과](../results/v9/modes.csv)에 손실도 포함했습니다.

| 평가군 | v9.2 일치 | auto 일치 | 정답 수 |
|---|---:|---:|---:|
| 기존 | 1,287 | 1,257 | 1,321 |
| 개발·중간 검증 | 911 | 841 | 981 |
| 고정 후 6건 | 553 | 549 | 622 |
| 별도 출처 2건 | 43 | 43 | 120 |

이 실험만으로 각 기준의 개별 기여도를 구분할 수 없습니다. 개발 중 V1·V5·V6을 확인하고 분할을 손봤고 W3에서 숫자가 누락된 뒤 세로선 기반 처리를 추가했습니다. 이후 F·B 결과를 바탕으로 기본 수치를 재조정하지 않았습니다. 후속 버전이 F·B를 보고 바뀌면 새 미사용 자료로 검증해야 합니다.

## 자료와 채점

| ID | 용도 | 입력 정보 | 원본 URL과 SHA-256 |
|---|---|---|---|
| D~S, X1 포함 | 기존 25건 | [v8/final.json](../v8/final.json) | [files.json](../v8/files.json) |
| U1~U7 | v8 때 추가한 7건 | [v8/holdout.json](../v8/holdout.json) | [files.json](../v8/files.json) |
| V1~V8 | 개발 8건 | [holdout.json](holdout.json) | [sources.json](sources.json) |
| W1~W4 | 중간 검증 4건 | [reserve.json](reserve.json) | [reserve_sources.json](reserve_sources.json) |
| F1~F6 | 인식기 고정 후 6건 | [final.json](final.json) | [final_sources.json](final_sources.json) |
| B1~B2 | 후속 발행처 2건 | [stress.json](stress.json) | [stress_sources.json](stress_sources.json) |

- `old`는 X1을 제외한 31건입니다. `all_added`는 V와 W, `new`는 F, `stress`는 B, `combined`는 F와 B를 합친 8건입니다. `all_new`는 개발 자료를 포함한 V·W·F 18건입니다. 일부 평가군은 서로 겹칩니다. 합산할 때 [정의](evaluate9.py)를 확인하세요.
- 페이지 번호는 1부터 시작합니다. `crop`은 180ppi에서 왼쪽, 위쪽, 폭, 높이 순입니다. `null`은 전체 쪽입니다. 신규 평가 8건의 원본 스캔 해상도 추정값은 300~400ppi입니다. 180ppi로 렌더링한 PDF 이미지로 시험했습니다. 스캐너에서 180ppi로 직접 읽은 상황과는 차이가 있습니다.
- 원본과 평가 영역은 직접 골랐습니다. 신규 8건은 인식 출력을 보기 전에 전사했으며 독립된 두 번째 검수자는 없었습니다. 이전 U6 전사 수정 내역은 [v8 기록](../v8/audit.json)에 있습니다. 셀·단어 사이에 공백 한 칸, 행 사이에 LF를 사용합니다.
- [v8 채점식](../v8/evaluate.py)을 유지했습니다. NFC와 LF로 통일한 출력과 정답을 편집 거리로 정렬합니다. `strict`는 공백 포함 문자 정확도, `fields_recall`은 경계까지 완전히 맞은 숫자열 수를 정답 수로 나눈 값입니다. `fields_precision`은 출력 수를 분모로 씁니다. `5.3 ± 1.5`의 중간 공백도 일치해야 합니다. 앞의 0이 없는 소수, 시간, 날짜, 부호도 대상입니다. F1은 일치 수의 두 배를 정답 수와 출력 수의 합으로 나눕니다.
- Tesseract 5.5.4는 `tesserocr`와 `tessdata_fast`의 `kor+eng`, 자동 배치 모드로 실행했습니다. 빈 줄을 제거하고 행 안 연속 공백을 한 칸으로 바꿉니다. PP-OCRv5는 RapidOCR 3.10.1로 검출한 영역을 높이와 좌표에 따라 행으로 합칩니다. [비교기 처리](../v8/competitors.py)도 경과 시간에 포함했습니다.
- 기본 측정은 PNG 파일을 읽기 시작한 시점부터 텍스트가 반환될 때까지입니다. 초기화와 별도 예열은 제외합니다. 44건에 6개 버전, 신규 8건에 4개 버전을 각 3회 실행했습니다. 입력별 중앙값을 평균하며 일부 단계는 다른 작업과 CPU 부하가 겹쳤습니다. 기존·개발 입력은 버전별로 실행 시점도 달라 근소한 차이는 해석에 주의하세요. 실행 순서는 같은 단계 안에서 순환합니다. [시간과 출력 해시](../results/v9/trials.csv)는 개발 당시 실행값이며 코드 정리 뒤 v9.2 출력 52개를 다시 확인했습니다.

## 검증 절차

[설치](../README.md) 후 저장소 루트의 PowerShell에서 실행합니다. 아래 단계는 필요한 자료가 다릅니다.

### 1. 저장소만으로 실행

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python v8\checks.py
& $python v9\checks.py
& $python v9\verify_results.py
& $python v9\inspect_rules.py
```

`checks.py`는 [배포 파일 해시](manifest.json), 평가군 분리, 예외 입력, 모양·간격·구분자 판정, 모드별 초기화를 확인합니다. `verify_results.py`는 [숫자열 정렬 기록](../results/v9/field_alignment.csv), [편집 기록](../results/v9/edits.csv), 시간과 출력 해시에서 집계가 일치하는지 대조합니다. 전사 자체의 정확성은 별도 검수가 필요합니다. `inspect_rules.py`는 새 비교식 목록을 `v9res`에 씁니다.

### 2. 원본 PDF로 입력과 인식 결과 대조

원본 URL에서 받은 PDF를 해당 JSON의 파일명으로 `scansrc`에 둡니다. 기존 32건은 Poppler 26.11.0의 `pdftoppm`이 PATH에 있어야 합니다. 추가 20건은 PyMuPDF 2.3을 사용했습니다. 렌더러나 PNG 압축 라이브러리 버전이 다르면 해시가 달라질 수 있습니다.

```powershell
& $python -m pip install pymupdf==2.3
& $python v9\render_scans.py scansrc --ids B1 B2
& $python v9\recognize.py scanpages\B1.png --output page.txt
& $python v9\render_scans.py scansrc
& $python v9\replay.py
& $python v9\replay.py --mode auto
```

처음 두 명령 뒤의 B1 예시는 `tax.pdf`, `census.pdf`만 있으면 가능합니다. 마지막 세 명령은 43개 PDF 전체 또는 재생성된 PNG 52개를 사용합니다. `replay.py`는 비교기와 채점 모듈의 가져오기를 차단하고 출력을 해시로 비교합니다. 공개본에는 원본 PDF, 스캔 PNG, 정답·예측 전문, 비교 모델과 원본 폰트를 포함하지 않습니다.

### 3. 실험 당시 자료로 전체 재측정

아래 명령은 원래 `scanpages`, `scanref`, `scanmodels`가 들어 있는 상위 폴더가 있을 때 사용할 수 있습니다. 정답 전문이 없어도 1단계 검산과 2단계 인식 대조는 가능합니다. 비교용 모델 URL과 해시는 [files.json](../v8/files.json)의 `external_models`에 있습니다.

```powershell
& $python -m pip install -r v8\compare-requirements.txt
& $python v9\reuse.py 'D:\datasets\math-ocr'
foreach ($phase in 'base','v9','new','v91','reserve','v92','final','stress') {
    & $python v9\benchmark.py $phase --loops 3
    if ($LASTEXITCODE -ne 0) { throw $phase }
}
& $python v9\evaluate9.py 3
& $python v9\compare_modes.py
```

`benchmark.py`는 PNG 해시를 검사하고 각 실행의 텍스트와 시간을 `v9res`에 기록합니다. `evaluate9.py`는 정답 해시와 반복 결과가 같은지 확인하고 CSV를 만듭니다. `compare_modes.py`는 시간 비교와 별도로 두 모드의 출력과 편집 수를 기록합니다.
