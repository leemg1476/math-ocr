"""Make the human-readable Korean CSV using aggregate counts and the source manifests."""

import csv
import json

from bench import OUT, ROOT, cases

LABELS = {
    "old52": "기존 전부 (확대 포함)",
    "old": "기존 51건",
    "old31": "초기 31건",
    "previous_dev": "v9 개발 12건",
    "previous_eval": "v9 평가 8건",
    "upscaled": "150ppi 확대본",
    "new": "신규 6건",
    "new_full": "신규 전체 쪽 2건",
    "new_crops": "신규 발췌 4건",
    "without_dot_leaders": "신규 목차와 인용 목록 제외",
    "without_toc": "신규 목차 제외",
    "old_without_U7": "기존 51건 중 U7 제외",
}
METHODS = {
    "v10": "v10",
    "v101": "v10.1",
    "v92": "v9.2",
    "tess": "Tesseract",
    "paddle": "PaddleOCR",
}
COLUMNS = "inputs n err strict fields_match fields_ref fields_out fields_recall fields_precision fields_f1 macro_fields_recall macro_strict pm_match pm_ref comma_match comma_ref decimal_match decimal_ref digit_f1 ko_f1 latin_f1 space_f1 LF_f1 avg_ms avg_cpu_ms".split()
HEADINGS = "입력수 정답문자수 편집거리 문자정확도% 숫자열일치 숫자열정답 숫자열출력 숫자열일치율% 숫자열정밀도% 숫자열F1% 입력별평균일치율% 입력별평균문자정확도% ±일치 ±정답 쉼표일치 쉼표정답 소수점일치 소수점정답 숫자F1% 한글F1% 영문F1% 공백F1% 줄바꿈F1% 평균시간ms 평균CPU시간ms".split()


def sources():
    files = json.loads((ROOT / "v8/files.json").read_text(encoding="utf8"))["scansrc"]
    for name in ("sources", "reserve_sources", "final_sources", "stress_sources"):
        files.update(json.loads((ROOT / f"v9/{name}.json").read_text(encoding="utf8")))
    return files


def records(folder):
    files = sources()
    inputs = {r["id"]: r for r in cases("old") + cases("new")}
    for kind in ("groups", "per_input"):
        with (folder / f"{kind}.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                code = row.get("group", row.get("id"))
                if kind == "groups":
                    name = LABELS[code]
                    url = ""
                    scope = "집계"
                else:
                    rec = inputs[code]
                    name = rec.get("layout", rec["source"])
                    url = (
                        rec["url"]
                        if "url" in rec
                        else files[rec["source"] + ".pdf"]["url"]
                    )
                    url += f"#page={rec['page']}"
                    scope = "개별"
                yield [
                    scope,
                    code,
                    name,
                    METHODS[row["method"]],
                    *[row.get(k, "") for k in COLUMNS],
                    url,
                ]


PROFILE_COLUMNS = (
    "angle stroke height pitch gap score_scale fitted_shapes columns symbol_changes "
    "verticals latin_rows mixed_rows retained_bounds"
).split()


def export_profiles(folder):
    """Release only scalar layout observations, never the OCR transcripts."""
    with (folder / "profiles.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        out = csv.DictWriter(
            stream, fieldnames=["id", "method", *PROFILE_COLUMNS], lineterminator="\n"
        )
        out.writeheader()
        for rec in cases("old") + cases("new"):
            code = rec["id"]
            for method in ("v10", "v101"):
                data = json.loads(
                    (folder / f"{method}_{code}_1.json").read_text(encoding="utf8")
                )
                if data["id"] != code or data["method"] != method:
                    raise ValueError(f"Unexpected run for {code}/{method}")
                out.writerow(dict(id=code, method=method, **data["profile"]))


def export(folder):
    if len(COLUMNS) != len(HEADINGS):
        raise ValueError("CSV header mismatch")
    with (folder / "ocr-v10-results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["범위", "코드", "자료", "인식기", *HEADINGS, "원본PDF"])
        out.writerows(records(folder))


if __name__ == "__main__":
    export(OUT)
    export_profiles(OUT)
