"""Rebuild J1–J6 at 180 ppi from the six original image PDFs on disk."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

from bench import ROOT, cases
from PIL import Image


def render(path, rec):
    import pymupdf

    with pymupdf.open(path) as doc:
        pix = doc[rec["page"] - 1].get_pixmap(
            dpi=180, colorspace=pymupdf.csGRAY, annots=False
        )
        page = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    if rec["crop"]:
        x, y, width, height = rec["crop"]
        page = page.crop((x, y, x + width, y + height))
    buf = BytesIO()
    page.save(buf, format="PNG", dpi=(180, 180))
    return buf.getvalue()


def rebuild(src, out, ids):
    out.mkdir(exist_ok=True, parents=True)
    for rec in cases("new"):
        code = rec["id"]
        if ids and code not in ids:
            continue
        pdf = src / (rec["source"] + ".pdf")
        if not pdf.is_file():
            raise FileNotFoundError(f"{pdf} from {rec['url']}")
        with pdf.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != rec["sha256_pdf"]:
                raise ValueError(f"Changed source for {code}")
        contents = render(pdf, rec)
        if hashlib.sha256(contents).hexdigest() != rec["sha256_png"]:
            raise ValueError(
                f"Changed PNG for {code}. Check the renderer and library versions."
            )
        path = out / (code + ".png")
        if not path.exists():
            with path.open("xb") as f:
                f.write(contents)
        elif path.read_bytes() != contents:
            raise FileExistsError(path)
        print(code, "OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "scanpages")
    p.add_argument("--ids", nargs="+", choices=[x["id"] for x in cases("new")])
    args = p.parse_args()
    rebuild(args.src, args.output, args.ids)
