"""Export localized results from public counters without transcripts."""

import csv

from assess import ALL, OUT

# isort: split
from export_results import sources

SET_NAMES = {
    "old": "기존 57건",
    "old58": "기존 58건 (확대 포함)",
    "old51": "v10 이전 51건",
    "v10_test": "직전 신규 6건",
    "upscaled": "150ppi 확대본",
    "new": "신규 7건",
    "new_full": "신규 전체 쪽 5건",
    "new_crops": "신규 발췌 2건",
    "new_ko": "신규 한국어 위주",
    "new_en": "신규 영어 위주",
}
METHOD_NAMES = {
    "v92": "v9.2",
    "v101": "v10.1",
    "v11": "v11",
    "tess": "Tesseract",
    "paddle": "PaddleOCR",
    "pooled": "v11 페이지 후보 고정 (대조)",
}
COLS = [
    "inputs",
    "n",
    "err",
    "strict",
    "space_f1",
    "LF_f1",
    "fields_ref",
    "fields_match",
    "fields_out",
    "fields_recall",
    "fields_precision",
    "fields_f1",
    "macro_strict",
    "macro_fields_recall",
    "pm_match",
    "pm_ref",
    "comma_match",
    "comma_ref",
    "decimal_match",
    "decimal_ref",
    "ko_f1",
    "latin_f1",
    "digit_f1",
    "avg_ms",
    "avg_cpu_ms",
]
HEADER = [
    "범위",
    "코드",
    "문서",
    "인식기",
    "입력수",
    "정답문자수",
    "편집거리",
    "문자정확도%",
    "공백F1%",
    "줄바꿈F1%",
    "숫자열정답",
    "숫자열일치",
    "숫자열출력",
    "숫자열일치율%",
    "숫자열정밀도%",
    "숫자열F1%",
    "문서평균문자정확도%",
    "문서평균숫자열일치율%",
    "±일치",
    "±정답",
    "쉼표일치",
    "쉼표정답",
    "소수점일치",
    "소수점정답",
    "한글F1%",
    "영문F1%",
    "숫자F1%",
    "경과시간ms",
    "CPU시간ms",
    "원본링크",
]


def records(folder):
    yield HEADER
    links = sources()
    images = {r["id"]: r for r in ALL}
    for kind in ("groups", "per_input"):
        with (folder / (kind + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = row.get("group", row.get("id"))
                if kind == "groups":
                    title = SET_NAMES.get(
                        key, "신규 중 " + key.removeprefix("omit_") + " 제외"
                    )
                    scope = "집계"
                    url = ""
                else:
                    item = images[key]
                    title = item.get("layout", item["source"])
                    scope = "개별"
                    src = item.get("url") or links[item["source"] + ".pdf"]["url"]
                    url = f"{src}#page={item['page']}"
                yield [
                    scope,
                    key,
                    title,
                    METHOD_NAMES[row["method"]],
                    *[row[k] for k in COLS],
                    url,
                ]


if __name__ == "__main__":
    with (OUT / "ocr-v11-results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(records(OUT))
