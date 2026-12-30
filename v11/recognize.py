"""Read a local printed image with the v11 regional decoder."""

import argparse
import json
from pathlib import Path

from regions import RegionalReader

# isort: split
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile",
        type=Path,
        help="Write fitted distributions and regional choices as JSON",
    )
    parser.add_argument(
        "--optical",
        action="store_true",
        help="Disable general language frequency indexes",
    )
    args = parser.parse_args()
    names = [
        f.resolve() for f in (args.image, args.output, args.profile) if f is not None
    ]
    if len(set(names)) != len(names):
        parser.error("Input, output and profile paths must be distinct")
    if not args.image.is_file() or not args.image.stat().st_size:
        parser.error("Expected a nonempty image file")
    image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error("Cannot decode image")
    engine = RegionalReader(prior=not args.optical)
    text = engine.page(image)
    if args.output:
        args.output.write_text(text, encoding="utf8", newline="\n")
    else:
        print(text)
    if args.profile:
        args.profile.write_text(
            json.dumps(engine.info, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
