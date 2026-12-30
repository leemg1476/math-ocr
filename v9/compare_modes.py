"""Replay saved outputs and compare fixed versus page-estimated spacing rules."""

import hashlib
import json

from engine import AutoGrid, FieldGrid
from engines import read
from evaluate9 import CASES, DIR, ROOT, exact, metric, reference, save


def main():
    engines = {"v9.2": FieldGrid(), "auto": AutoGrid()}
    rows = []
    for case in CASES:
        code = case["id"]
        scan = ROOT / "scanpages" / (code + ".png")
        if hashlib.sha256(scan.read_bytes()).hexdigest() != case["sha256_png"]:
            raise ValueError(f"Scan changed: {code}")
        image = read(scan)
        texts = {name: engine.page(image) for name, engine in engines.items()}
        expected = json.loads((DIR / f"v92_{code}_1.json").read_text(encoding="utf8"))
        if texts["v9.2"] != expected["text"]:
            raise ValueError(f"Release does not reproduce the recorded output: {code}")
        gold = reference(code)
        if hashlib.sha256(gold.encode()).hexdigest() != case["sha256_reference"]:
            raise ValueError(f"Reference changed: {code}")
        for mode, s in texts.items():
            score = exact(gold, s)
            rows.append(
                {
                    "id": code,
                    "mode": mode,
                    "fields_match": score["fields_match"],
                    "fields_ref": score["fields_ref"],
                    "errors": metric(gold, s)["err"],
                    "sha256": hashlib.sha256(s.encode()).hexdigest(),
                }
            )
    save("modes", rows)


if __name__ == "__main__":
    main()
