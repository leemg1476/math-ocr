"""Time a single isolated OCR engine. Only scan file hashes enter the runner."""

import argparse
import gc
import hashlib
import json
import sys
import time

from runtime import ROOT

# isort: split
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = ROOT / "v10res"
OLD = ("v8/final", "v8/holdout", "v9/holdout", "v9/reserve", "v9/final", "v9/stress")
cv2.setNumThreads(1)


def cases(group):
    files = OLD if group == "old" else ("v10/unseen",)
    return [
        r
        for f in files
        for r in json.loads((ROOT / (f + ".json")).read_text(encoding="utf-8-sig"))
    ]


def reader(name):
    if name == "v101":
        from revised import RevisedDocument

        return RevisedDocument()
    if name == "v10":
        from document import Document

        return Document()
    if name == "paddle":
        from paddle_adapter import Paddle

        return Paddle()
    sys.path.insert(0, str(ROOT / "v9"))
    sys.path.insert(0, str(ROOT / "v8"))
    if name == "v92":
        from engine import FieldGrid

        return FieldGrid()
    if name == "tess":
        from competitors import Tess

        return Tess()
    raise ValueError(name)


def run(args):
    batch = cases(args.group)
    batch = batch[args.shard :: args.workers]
    if args.ids:
        batch = [r for r in batch if r["id"] in args.ids]
    if not batch:
        raise ValueError("empty batch")
    OUT.mkdir(exist_ok=True)
    for rec in batch:
        src = ROOT / "scanpages" / (rec["id"] + ".png")
        if hashlib.sha256(src.read_bytes()).hexdigest() != rec["sha256_png"]:
            raise ValueError(f"Scan changed: {src}")
    engine = reader(args.method)
    warm = Image.new("L", (508, 76), 255)
    ImageDraw.Draw(warm).text(
        (8, 12), "테스트 123 Sample", font=ImageFont.truetype("malgun.ttf", 31), fill=0
    )
    engine.page(np.asarray(warm))
    for trial in range(1, args.loops + 1):
        sequence = batch if trial % 2 else reversed(batch)
        for rec in sequence:
            code = rec["id"]
            src = ROOT / "scanpages" / (code + ".png")
            dest = OUT / f"{args.method}_{code}_{trial}.json"
            gc.collect()
            start = time.perf_counter()
            cpu = time.process_time()
            img = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            text = engine.page(img)
            wall_ms = round(1000 * (time.perf_counter() - start), 3)
            cpu_ms = round(1000 * (time.process_time() - cpu), 3)
            result = dict(
                method=args.method,
                id=code,
                trial=trial,
                text=text,
                wall_ms=wall_ms,
                cpu_ms=cpu_ms,
                profile=getattr(engine, "info", {}),
            )
            dest.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
            print(trial, code, len(text), wall_ms, cpu_ms, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["v10", "v101", "v92", "tess", "paddle"])
    parser.add_argument("group", choices=["old", "new"])
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers or args.loops < 1:
        parser.error("Require 0 <= shard < workers and a positive number of trials.")
    run(args)
