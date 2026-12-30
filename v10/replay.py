"""Match published output hashes in a fresh process without OCR or scoring modules."""

import argparse
import csv
import hashlib
import sys

from bench import ROOT, cases


class InferenceGuard:
    blocked = {
        "paddleocr",
        "paddle",
        "tesserocr",
        "pytesseract",
        "rapidocr",
        "onnxruntime",
        "paddle_adapter",
        "competitors",
        "evaluate",
        "score_scan",
        "score",
        "evaluate9",
        "region",
        "gridocr",
        "tableprep",
        "joint",
        "seven",
        "calibrate",
        "readlatin",
        "fields",
        "resegment",
        "policy",
        "columns",
        "engine",
    }

    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in self.blocked:
            raise ImportError(f"Unexpected dependency: {fullname}")


def replay(group, ids, method):
    sys.meta_path.insert(0, InferenceGuard())
    import cv2
    import numpy as np
    from document import Document
    from revised import RevisedDocument

    reader = RevisedDocument() if method == "v101" else Document()
    with (ROOT / "results/v10/trials.csv").open(encoding="utf-8-sig", newline="") as f:
        outputs = {
            r["id"]: r["sha256"] for r in csv.DictReader(f) if r["method"] == method
        }
    checked = 0
    for section in ["new", "old"] if group == "all" else [group]:
        for rec in reversed(cases(section)):
            n = rec["id"]
            if ids and n not in ids:
                continue
            raw = (ROOT / "scanpages" / (n + ".png")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != rec["sha256_png"]:
                raise ValueError(f"Input changed for {n}")
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), 0)
            text = reader.page(image)
            if hashlib.sha256(text.encode("utf8")).hexdigest() != outputs[n]:
                raise ValueError(f"Output changed for {n}")
            checked += 1
            print(n, "OK", flush=True)
    if not checked:
        raise ValueError("No matching cases")
    print(f"Verified {checked} output hashes.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["new", "old", "all"])
    p.add_argument("--ids", nargs="+")
    p.add_argument("--method", choices=["v10", "v101"], default="v10")
    args = p.parse_args()
    replay(args.group, args.ids, args.method)
