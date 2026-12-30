"""Recognize one printed image with the page-estimated reader, using no OCR package."""

import argparse
import json
from pathlib import Path

from document import Document
from revised import RevisedDocument

# isort: split
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile", type=Path, help="Write fitted page statistics to JSON"
    )
    parser.add_argument(
        "--optical", action="store_true", help="Disable general language frequencies"
    )
    parser.add_argument(
        "--experimental-margins",
        action="store_true",
        help="v10.1. May erase text near the edge. Inspect the profile.",
    )
    args = parser.parse_args()
    files = [
        path.resolve()
        for path in (args.image, args.output, args.profile)
        if path is not None
    ]
    if len(set(files)) != len(files):
        parser.error("Use different input and output paths")
    if not args.image.is_file() or not args.image.stat().st_size:
        parser.error("Expected a nonempty image file")
    data = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if data is None:
        parser.error("Unable to decode input")
    factory = RevisedDocument if args.experimental_margins else Document
    reader = factory(prior=not args.optical)
    text = reader.page(data)
    if "retained_bounds" in reader.info:
        import sys

        print(
            "Experimental margins removed content outside",
            reader.info["retained_bounds"],
            file=sys.stderr,
        )
    if args.output:
        args.output.write_text(text, encoding="utf8", newline="\n")
    else:
        print(text)
    if args.profile:
        args.profile.write_text(
            json.dumps(reader.info, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf8",
            newline="\n",
        )


if __name__ == "__main__":
    main()
