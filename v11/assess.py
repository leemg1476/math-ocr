"""Score frozen output files after inference. The page-only control shares a v11 run."""

import csv
import json
from statistics import median

from timing import METHODS, OUT, ROOT, cases

# isort: split
import backend  # noqa: F401

# isort: split
from evaluate import exact
from score import aggregate, digest
from score_scan import metric, norm, reference

OLD = cases("old")
FRESH = cases("new")
ALL = OLD + FRESH
NEW = [r["id"] for r in FRESH]
IDS = [r["id"] for r in OLD]
CONTROL = "pooled"
SCORED = (*METHODS, CONTROL)
GROUPS = {
    "old": [n for n in IDS if n != "X1"],
    "old58": IDS,
    "old51": [n for n in IDS if n != "X1" and not n.startswith("J")],
    "v10_test": [n for n in IDS if n.startswith("J")],
    "upscaled": ["X1"],
    "new": NEW,
    "new_full": [r["id"] for r in FRESH if not r["crop"]],
    "new_crops": [r["id"] for r in FRESH if r["crop"]],
    "new_ko": NEW[:2],
    "new_en": NEW[2:],
    **{f"omit_{n}": [other for other in NEW if other != n] for n in NEW},
}
PUBLISHED = ROOT / "results/v11"


def write(folder, name, data):
    with (folder / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def groups(scores):
    for group, ids in GROUPS.items():
        for m in SCORED:
            yield dict(
                group=group, method=m, **summarize([scores[n, m] for n in ids], m)
            )


def summarize(counts, method):
    row = aggregate(counts)
    if method == CONTROL:
        for key in ["wall_ms", "cpu_ms", "avg_ms", "avg_cpu_ms"]:
            row[key] = None
    return row


def load_trial(code, method, trial):
    obj = json.loads((OUT / f"{method}_{code}_{trial}.json").read_text(encoding="utf8"))
    if (obj["id"], obj["method"], obj["trial"]) != (code, method, trial):
        raise ValueError(f"Inconsistent trial {code}/{method}/{trial}")
    return obj


def score_text(gold, text, code, method, fields, wall=0, cpu=0):
    text = norm(text)
    row = metric(gold, text)
    aligned = []
    row.update(exact(gold, text, aligned))
    fields.extend(dict(id=code, method=method, **field) for field in aligned)
    row.update(inputs=1, wall_ms=wall, cpu_ms=cpu)
    return row


def evaluate():
    scores = {}
    trials = []
    fields = []
    regions = []
    fits = []
    for rec in ALL:
        n = rec["id"]
        gold = reference(n)
        if digest(gold) != rec["sha256_reference"]:
            raise ValueError(f"Reference changed {n}")
        for method in METHODS:
            runs = [load_trial(n, method, i + 1) for i in range(3 if n in NEW else 1)]
            if len({(r["text"], r.get("control")) for r in runs}) != 1:
                raise ValueError(f"Non-repeatable text {n}/{method}")
            for r in runs:
                trials.append(
                    dict(
                        id=n,
                        method=method,
                        trial=r["trial"],
                        wall_ms=r["wall_ms"],
                        cpu_ms=r["cpu_ms"],
                        sha256=digest(r["text"]),
                        control_sha256=digest(r["control"]) if method == "v11" else "",
                    )
                )
            first = runs[0]
            scores[n, method] = score_text(
                gold,
                first["text"],
                n,
                method,
                fields,
                median(r["wall_ms"] for r in runs),
                median(r["cpu_ms"] for r in runs),
            )
            if method == "v11":
                scores[n, CONTROL] = score_text(
                    gold, first["control"], n, CONTROL, fields
                )
                profile = first["profile"]
                for record in profile["regions"]:
                    regions.append(dict(id=n, **record))
                for fit in profile["fits"]:
                    fits.append(dict(id=n, **fit))
    details = [
        dict(id=n, method=m, **summarize([scores[n, m]], m))
        for n in IDS + NEW
        for m in SCORED
    ]
    write(OUT, "per_input", details)
    write(OUT, "groups", list(groups(scores)))
    for name, records in (
        ("fields", fields),
        ("trials", trials),
        ("regions", regions),
        ("fits", fits),
    ):
        write(OUT, name, records)
    print(
        f"Scored {len(ALL)} inputs, {len(trials)} runs, {len(regions)} regional decisions."
    )


if __name__ == "__main__":
    evaluate()
