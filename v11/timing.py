"""Run exactly one reader per process, with no access to transcripts."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from bootstrap import ROOT

# isort: split
import bench
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = ROOT / "v11res"
METHODS = ("v92", "v101", "v11", "tess", "paddle")


def cases(group):
    if group == "old":
        return bench.cases("old") + bench.cases("new")
    if group == "new":
        return json.loads((ROOT / "v11/unseen.json").read_text(encoding="utf8"))
    raise ValueError(group)


def reader(name):
    if name == "v11":
        from regions import RegionalReader

        return RegionalReader()
    return bench.reader(name)


def batch(args):
    records = cases(args.group)
    if args.ids:
        selected = set(args.ids)
        records = [r for r in records if r["id"] in selected]
        if len(records) != len(selected):
            raise ValueError("Unknown input")
    for r in records:
        path = ROOT / "scanpages" / (r["id"] + ".png")
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256_png"]:
            raise ValueError(path)
    return [r["id"] for r in records]


def run(args):
    ids = batch(args)
    engine = reader(args.method)
    warm = Image.new("L", (508, 76), 255)
    ImageDraw.Draw(warm).text(
        (8, 12), "테스트 123 Sample", font=ImageFont.truetype("malgun.ttf", 31), fill=0
    )
    engine.page(np.asarray(warm))
    args.out.mkdir(exist_ok=True, parents=True)
    for trial in range(1, args.loops + 1):
        for code in ids if trial % 2 else reversed(ids):
            src = ROOT / "scanpages" / (code + ".png")
            dest = args.out / f"{args.method}_{code}_{trial}.json"
            gc.collect()
            start = time.perf_counter()
            cpu = time.process_time()
            image = cv2.imdecode(np.fromfile(src, dtype=np.uint8), 0)
            text = engine.page(image)
            elapsed = round(1000 * (time.perf_counter() - start), 3)
            cycles = round(1000 * (time.process_time() - cpu), 3)
            result = dict(
                method=args.method,
                id=code,
                trial=trial,
                text=text,
                wall_ms=elapsed,
                cpu_ms=cycles,
                profile=getattr(engine, "info", {}),
            )
            if args.method == "v11":
                result["control"] = engine.control
            dest.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
            print(trial, code, len(text), elapsed, cycles, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("group", choices=["old", "new"])
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.loops < 1:
        parser.error("loops must be positive")
    run(args)
