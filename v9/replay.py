"""Run the reader on local PNGs. Require only hashes, no reference text or OCR packages."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class InferenceOnly:
    """Fail the regression test if the reader imports a comparator or scorer."""

    blocked = {
        "tesserocr",
        "pytesseract",
        "rapidocr",
        "paddle",
        "paddleocr",
        "onnxruntime",
        "competitors",
        "evaluate",
        "evaluate9",
        "score_scan",
    }

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.blocked:
            raise ImportError(f"Blocked in inference test: {fullname}")


def replay(folder, mode):
    sys.meta_path.insert(0, InferenceOnly())
    from engine import ENGINES
    from engines import read

    reader = ENGINES[mode]()
    with (ROOT / "results/v9/modes.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        expected = {
            r["id"]: r["sha256"] for r in csv.DictReader(stream) if r["mode"] == mode
        }
    inputs = {}
    for stem in [
        "v8/final",
        "v8/holdout",
        "v9/holdout",
        "v9/reserve",
        "v9/final",
        "v9/stress",
    ]:
        for case in json.loads(
            (ROOT / (stem + ".json")).read_text(encoding="utf-8-sig")
        ):
            inputs[case["id"]] = case["sha256_png"]
    if inputs.keys() != expected.keys():
        raise ValueError("Incomplete regression data")
    for key, digest in reversed(inputs.items()):
        path = folder / (key + ".png")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input changed: {key}")
        text = reader.page(read(path))
        if hashlib.sha256(text.encode("utf8")).hexdigest() != expected[key]:
            raise ValueError(f"Output changed: {key}")
        print(key, "OK", flush=True)
    print(f"{mode}: reproduced all {len(inputs)} output hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "scanpages")
    parser.add_argument("--mode", choices=("v9.2", "auto"), default="v9.2")
    args = parser.parse_args()
    replay(args.images, args.mode)
