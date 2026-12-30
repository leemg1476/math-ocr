"""Recreate the benchmark inputs from local copies of the original scan PDFs."""

import argparse
import hashlib
import json
import subprocess
from io import BytesIO
from pathlib import Path

from evaluate9 import CASES, PREVIOUS, ROOT

PREVIOUS_IDS = {item["id"] for item in PREVIOUS}
# Early pages were cropped in Poppler, later ones with Pillow after rendering.
RAW_PNG = set("D1 D2 D3 T1 T2 T3 T4 T5 T6 X1 Y1 Y2 Z1 Z2 Z3 S2".split())


def poppler(path, case):
    from PIL import Image

    page = str(case["page"])
    command = [
        "pdftoppm",
        "-gray",
        "-r",
        "180",
        "-f",
        page,
        "-l",
        page,
        "-singlefile",
        "-png",
    ]
    direct = case["id"] in RAW_PNG
    if direct and case["crop"]:
        for flag, value in zip(("-x", "-y", "-W", "-H"), case["crop"], strict=True):
            command.extend([flag, str(value)])
    raw = subprocess.check_output([*command, str(path.resolve())])
    if direct:
        return raw
    with Image.open(BytesIO(raw)) as image:
        return encode(image, case, False)


def encode(image, case, metadata):
    if case["crop"]:
        x, y, width, height = case["crop"]
        image = image.crop((x, y, x + width, y + height))
    output = BytesIO()
    image.save(output, format="PNG", **({"dpi": (180, 180)} if metadata else {}))
    return output.getvalue()


def sources():
    files = json.loads((ROOT / "v8/files.json").read_text(encoding="utf8"))["scansrc"]
    for name in ("sources", "reserve_sources", "final_sources", "stress_sources"):
        extra = json.loads((ROOT / f"v9/{name}.json").read_text(encoding="utf8"))
        if files.keys() & extra.keys():
            raise ValueError(f"Duplicate PDF identifiers in {name}")
        files.update(extra)
    return files


def render(path, case):
    import pymupdf
    from PIL import Image

    with pymupdf.open(path) as document:
        page = document[case["page"] - 1]
        pix = page.get_pixmap(dpi=180, colorspace=pymupdf.csGRAY, annots=False)
        image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    return encode(image, case, True)


def build(dirs, target, ids):
    files = sources()
    checked = {}
    target.mkdir(exist_ok=True, parents=True)
    for case in CASES:
        key = case["id"]
        if ids and key not in ids:
            continue
        name = case["source"] + ".pdf"
        if name not in checked:
            path = next((d / name for d in dirs if (d / name).is_file()), None)
            if not path:
                raise FileNotFoundError(f"Need {name} from {files[name]['url']}")
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != files[name]["sha256"]:
                raise ValueError(f"Unexpected PDF hash for {name}")
            checked[name] = path
        renderer = poppler if key in PREVIOUS_IDS else render
        data = renderer(checked[name], case)
        if hashlib.sha256(data).hexdigest() != case["sha256_png"]:
            raise ValueError(f"PNG hash mismatch for {key}. Check renderer versions.")
        png = target / f"{key}.png"
        if not png.exists():
            with png.open("xb") as out:
                out.write(data)
        elif png.read_bytes() != data:
            raise FileExistsError(png)
        print(key, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dirs", type=Path, nargs="+", help="Folders containing the named PDFs"
    )
    parser.add_argument("--target", type=Path, default=ROOT / "scanpages")
    parser.add_argument("--ids", nargs="+", choices=[x["id"] for x in CASES])
    args = parser.parse_args()
    build(args.dirs, args.target, args.ids)
