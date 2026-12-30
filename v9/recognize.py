"""Read printed Korean/English documents at 180 ppi. Outputs UTF-8 plain text."""

import argparse
import json
from pathlib import Path

from engine import ENGINES
from engines import read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--profile", type=Path, help="Write aggregate per-page evidence to a JSON file"
    )
    p.add_argument("--mode", choices=tuple(ENGINES), default="v9.2")
    p.add_argument(
        "--optical",
        action="store_true",
        help="Disable general Korean and English frequency priors",
    )
    args = p.parse_args()
    paths = [x.resolve() for x in (args.input, args.output, args.profile) if x]
    if len(set(paths)) != len(paths):
        p.error("Input, output and profile must be distinct.")
    if not args.input.is_file():
        p.error("Input file does not exist.")
    img = read(args.input)
    if img is None:
        p.error("Cannot decode the image.")
    engine = ENGINES[args.mode](prior=not args.optical)
    s = engine.page(img)
    if args.output:
        args.output.write_text(s, encoding="utf-8", newline="\n")
    else:
        print(s)
    if args.profile:
        args.profile.write_text(
            json.dumps(engine.info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
