"""Rebuild the seven new PNGs, or replay v11 independently in reverse order."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

from timing import ROOT, cases

# isort: split
import cv2
import numpy as np
from rebuild import render
from replay import InferenceGuard


def checked(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected file hash: {path}")


def rebuild(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    for r in cases("new"):
        pdf = folder / (r["source"] + ".pdf")
        checked(pdf, r["sha256_pdf"])
        data = render(pdf, r)
        if hashlib.sha256(data).hexdigest() != r["sha256_png"]:
            raise ValueError(f"Rendering changed for {pdf}")
        dest = out / (r["id"] + ".png")
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        checked(dest, r["sha256_png"])
        print(r["id"], "OK")


def replay(section, src, results):
    guard = InferenceGuard()
    guard.blocked = guard.blocked | {
        "assess",
        "export_ko",
        "verify",
        "document",
        "revised",
    }
    unexpected = guard.blocked.intersection(sys.modules)
    if unexpected:
        raise ImportError(f"Unexpected prior imports: {unexpected}")
    sys.meta_path.insert(0, guard)
    from regions import RegionalReader

    reader = RegionalReader()
    with (results / "trials.csv").open(encoding="utf-8-sig", newline="") as f:
        outputs = {r["id"]: r for r in csv.DictReader(f) if r["method"] == "v11"}
    for group in ["new", "old"] if section == "all" else [section]:
        for record in reversed(cases(group)):
            code = record["id"]
            path = src / (code + ".png")
            checked(path, record["sha256_png"])
            text = reader.page(cv2.imdecode(np.fromfile(path, dtype=np.uint8), 0))
            for key, body in [("sha256", text), ("control_sha256", reader.control)]:
                if hashlib.sha256(body.encode()).hexdigest() != outputs[code][key]:
                    raise ValueError(f"Mismatch {code}/{key}")
            print(code, "OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["render", "old", "new", "all"])
    parser.add_argument("--sources", type=Path, default=ROOT / "scansrc")
    parser.add_argument("--images", type=Path, default=ROOT / "scanpages")
    parser.add_argument("--results", type=Path, default=ROOT / "results/v11")
    args = parser.parse_args()
    if args.task == "render":
        rebuild(args.sources, args.images)
    else:
        replay(args.task, args.images, args.results)
