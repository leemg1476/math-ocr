"""Reuse exact local PNGs and reference files, verifying against the manifest."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from evaluate9 import CASES, ROOT


def check(src):
    for rec in CASES:
        for folder, suffix, key in [
            ("scanref", ".txt", "sha256_reference"),
            ("scanpages", ".png", "sha256_png"),
        ]:
            name = rec["id"] + suffix
            item = src / folder / name
            b = item.read_bytes()
            if folder == "scanref":
                b = (
                    item.read_text(encoding="utf-8-sig")
                    .removesuffix("\n")
                    .encode("utf8")
                )
            if hashlib.sha256(b).hexdigest() != rec[key]:
                raise ValueError(f"Input mismatch {item}")
            dest = ROOT / folder / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                shutil.copyfile(item, dest)
            elif item.read_bytes() != dest.read_bytes():
                raise FileExistsError(dest)
    for name, meta in json.loads((ROOT / "v8/files.json").read_text(encoding="utf8"))[
        "external_models"
    ].items():
        item = src / "scanmodels" / name
        if hashlib.sha256(item.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(item)
        dest = ROOT / "scanmodels" / name
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            shutil.copyfile(item, dest)
        elif item.read_bytes() != dest.read_bytes():
            raise FileExistsError(dest)
    print("52개 이미지와 정답 파일을 모두 확인했습니다.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
