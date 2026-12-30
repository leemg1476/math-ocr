"""Benchmark all releases with one runner. The manifest only supplies PNG hashes."""

import argparse
import gc
import hashlib
import json
import time

import numpy as np
from engine import ENGINES
from engines import read
from legacy import ROOT

RESULT = ROOT / "v9res"
PREVIOUS = ["v8/final", "v8/holdout"]
PILOT = ["v9/holdout"]
INTERMEDIATE = ["v9/reserve"]
FINAL = ["v9/final"]
PHASES = {
    "stress": (["v9/stress"], ["v8", "v92", "tess", "pp"]),
    "base": (PREVIOUS, ["v8", "tess", "pp"]),
    "v9": (PREVIOUS, ["v9"]),
    "new": (PILOT, ["v8", "tess", "pp", "v9"]),
    "v91": (PREVIOUS + PILOT, ["v91"]),
    "reserve": (INTERMEDIATE, ["v8", "v9", "tess", "pp", "v91"]),
    "v92": (PREVIOUS + PILOT + INTERMEDIATE, ["v92"]),
    "final": (FINAL, ["v8", "v92", "tess", "pp"]),
}


def bench(phase, loops, ids):
    files, names_to_run = PHASES[phase]
    available = {k.replace(".", ""): v for k, v in ENGINES.items()}
    if "tess" in names_to_run:
        from competitors import PP, Tess

        available.update(tess=Tess, pp=PP)
    pagepaths = {}
    for stem in files:
        for rec in json.loads(
            (ROOT / (stem + ".json")).read_text(encoding="utf-8-sig")
        ):
            n = rec["id"]
            if ids and n not in ids:
                continue
            p = ROOT / f"scanpages/{n}.png"
            if hashlib.sha256(p.read_bytes()).hexdigest() != rec["sha256_png"]:
                raise ValueError(f"Unexpected scan: {n}")
            pagepaths[n] = p
    if not pagepaths:
        raise ValueError("No matching scan for this phase")
    RESULT.mkdir(exist_ok=True)
    cfg = {}
    methods = [(name, available[name]) for name in names_to_run]
    for key, f in methods:
        t = time.perf_counter()
        cfg[key] = f()
        print(key, "init", round(time.perf_counter() - t, 3), flush=True)
    # separate non-benchmark warm up
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("L", (508, 76), 255)
    ImageDraw.Draw(im).text(
        (8, 12), "테스트 123 Sample", font=ImageFont.truetype("malgun.ttf", 31), fill=0
    )
    for e in cfg.values():
        e.page(np.asarray(im))
    for j in range(loops):
        for i, (n, p) in enumerate(pagepaths.items()):
            names = list(cfg)
            k = (i + j) % len(cfg)
            for key in names[k:] + names[:k]:
                gc.collect()
                engine = cfg[key]
                t = time.perf_counter()
                u = time.process_time()
                s = engine.page(read(p))
                wall_ms = (time.perf_counter() - t) * 1000
                cpu_ms = (time.process_time() - u) * 1000
                d = dict(
                    profile=getattr(engine, "info", {}),
                    method=key,
                    id=n,
                    trial=j + 1,
                    text=s,
                    wall_ms=round(wall_ms, 3),
                    cpu_ms=round(cpu_ms, 3),
                )
                (RESULT / f"{key}_{n}_{j + 1}.json").write_text(
                    json.dumps(d, ensure_ascii=False), encoding="utf-8"
                )
                print(j + 1, key, n, len(s), round(wall_ms, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=tuple(PHASES))
    parser.add_argument("--loops", type=int, default=3)
    parser.add_argument("--ids", nargs="*")
    opts = parser.parse_args()
    if opts.loops < 1:
        parser.error("Use at least one trial")
    bench(opts.phase, opts.loops, opts.ids)
