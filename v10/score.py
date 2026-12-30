"""Compare frozen transcripts using the same character and exact number scorers as v8."""

import csv
import hashlib
import json
import statistics
from collections import Counter

import backend  # noqa: F401
from bench import OUT, cases

# isort: split
from evaluate import exact, summary
from score_scan import metric, norm, reference

METHODS = ("v92", "v10", "v101", "tess", "paddle")
PREVIOUS = cases("old")
FRESH = cases("new")
INPUTS = PREVIOUS + FRESH
NEW = {r["id"] for r in FRESH}
IDS = [r["id"] for r in PREVIOUS]
GROUPS = {
    "old52": IDS,
    "old": [n for n in IDS if n != "X1"],
    "old31": [n for n in IDS if n[0] not in "XVWFB"],
    "previous_dev": [n for n in IDS if n[0] in "VW"],
    "previous_eval": [n for n in IDS if n[0] in "FB"],
    "upscaled": ["X1"],
    "new": [r["id"] for r in FRESH],
    "new_full": [r["id"] for r in FRESH if not r["crop"]],
    "new_crops": [r["id"] for r in FRESH if r["crop"]],
    "without_dot_leaders": ["J2", "J3", "J4", "J6"],
    "without_toc": ["J2", "J3", "J4", "J5", "J6"],
    "old_without_U7": [n for n in IDS if n not in ("X1", "U7")],
}


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(values):
    totals = Counter()
    for item in values:
        totals.update(item)
    metrics = summary(totals)
    for name in ("strict", "fields_recall"):
        data = [summary(row)[name] for row in values]
        valid = [v for v in data if v is not None]
        metrics["macro_" + name] = round(statistics.mean(valid), 4) if valid else None
    return metrics


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def evaluate(group):
    scores = {}
    trials = []
    fields = []
    for rec in INPUTS:
        n = rec["id"]
        if group == "old" and n in NEW:
            continue
        gold = reference(n)
        if digest(gold) != rec["sha256_reference"]:
            raise ValueError(f"Reference changed: {n}")
        for method in METHODS:
            runs = []
            count = 3 if n in NEW else 1
            for j in range(1, count + 1):
                obj = json.loads(
                    (OUT / f"{method}_{n}_{j}.json").read_text(encoding="utf8")
                )
                if (obj["id"], obj["method"], obj["trial"]) != (n, method, j):
                    raise ValueError(f"Wrong result: {n}/{method}/{j}")
                runs.append(obj)
                trials.append(
                    dict(
                        id=n,
                        method=method,
                        trial=j,
                        wall_ms=obj["wall_ms"],
                        cpu_ms=obj["cpu_ms"],
                        sha256=digest(obj["text"]),
                    )
                )
            if len({r["text"] for r in runs}) != 1:
                raise ValueError(f"Non-repeatable result: {n}/{method}")
            text = norm(runs[0]["text"])
            row = metric(gold, text)
            alignment = []
            row.update(exact(gold, text, alignment))
            fields.extend(dict(id=n, method=method, **a) for a in alignment)
            for key in ["wall_ms", "cpu_ms"]:
                row[key] = statistics.median(item[key] for item in runs)
            row["inputs"] = 1
            scores[n, method] = row
    groups = []
    for key, ids in GROUPS.items():
        if not set(ids) <= set(n for n, m in scores):
            continue
        for m in METHODS:
            result = aggregate([scores[n, m] for n in ids])
            groups.append(dict(group=key, method=m, **result))
    suffix = "_old" if group == "old" else ""
    write("groups" + suffix, groups)
    write(
        "per_input" + suffix,
        [dict(id=n, method=m, **summary(s)) for (n, m), s in scores.items()],
    )
    write("trials" + suffix, trials)
    write("fields" + suffix, fields)
    print(f"Scored {len(scores)} outputs from {len(trials)} timed runs.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-only", action="store_true")
    evaluate("old" if parser.parse_args().old_only else "all")
