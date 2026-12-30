"""Audit coverage, timing, regional choices and scores from the public CSVs."""

import csv
from collections import Counter, defaultdict
from statistics import median

from assess import (
    ALL,
    CONTROL,
    GROUPS,
    IDS,
    METHODS,
    NEW,
    PUBLISHED,
    ROOT,
    SCORED,
    summarize,
)
from export_ko import records


def rows(name, folder=PUBLISHED):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def check(key, found, want):
    if found != want:
        raise ValueError(f"{key}: {found!r} != {want!r}")


def verify_trials():
    old = {
        (r["id"], r["method"]): r["sha256"]
        for r in rows("trials", ROOT / "results/v10")
    }
    runs = defaultdict(list)
    for r in rows("trials"):
        key = r["id"], r["method"]
        runs[key].append(r)
        if key[0] in IDS and key[1] != "v11":
            check(key, r["sha256"], old[key])
        check(key, len(r["sha256"]), 64)
        check(key, len(r["control_sha256"]), 64 if r["method"] == "v11" else 0)
        for name in ("cpu_ms", "wall_ms"):
            check(key, float(r[name]) > 0, True)
    check("runs", set(runs), {(r["id"], m) for r in ALL for m in METHODS})
    for key, items in runs.items():
        check(
            key,
            sorted(int(r["trial"]) for r in items),
            [1, 2, 3] if key[0] in NEW else [1],
        )
        check(key, len({(r["sha256"], r["control_sha256"]) for r in items}), 1)
    return runs


def verify_regions():
    import json

    options = defaultdict(set)
    for r in rows("fits"):
        for i in json.loads(r["rows"]):
            options[r["id"], i].add((r["name"], r["pitch"]))
    seen = set()
    for r in rows("regions"):
        key = r["id"], int(r["row"])
        check(key, key in seen, False)
        seen.add(key)
        check(key, int(r["estimates"]), len(options[key]))
        check(key, int(r["distinct"]) <= len(options[key]), True)
        check(key, int(r["top"]) < int(r["bottom"]), True)
        if r["source"] == "syllable":
            check(key, r["changed"], "False")
        else:
            check(key, (r["source"], r["selected_pitch"]) in options[key], True)
    check("region coverage", {k[0] for k in seen}, set(IDS + NEW))
    check("fit coverage", set(options), seen)
    return len(seen)


def aligned_fields():
    counts = defaultdict(Counter)
    seen = defaultdict(set)
    for row in rows("fields"):
        k = row["id"], row["method"]
        position = (
            int(row["offset"]),
            int(row["length"]),
            int(row["row"]),
            row["classes"],
        )
        check(k, position in seen[k], False)
        seen[k].add(position)
        check(k, row["exact"] in ("0", "1"), True)
        for family in ("fields", *row["classes"].split()):
            counts[k][family + "_ref"] += 1
            counts[k][family + "_match"] += int(row["exact"])
    check(
        "field coverage", set(seen) <= {(n, m) for n in IDS + NEW for m in SCORED}, True
    )
    for n in IDS + NEW:
        for method in SCORED:
            check((n, method), seen[n, method], seen[n, "v11"])
    return counts


def compare(key, values, result):
    for k, v in result.items():
        check((key, k), float(values[k]) if values[k] else None, v)


def verify():
    runs = verify_trials()
    fields = aligned_fields()
    regions = verify_regions()
    scores = {}
    for r in rows("per_input"):
        n, m = r["id"], r["method"]
        key = n, m
        check(key, key in scores, False)
        for column in ("wall_ms", "cpu_ms"):
            if m == CONTROL:
                check(key, r[column], "")
            else:
                check(
                    key, float(r[column]), median(float(x[column]) for x in runs[key])
                )
        check(key, int(r["inputs"]), 1)
        for family in (
            "fields",
            "decimal",
            "comma",
            "sign",
            "pm",
            "clock",
            "negative",
            "positive",
        ):
            for suffix in ("_ref", "_match"):
                check(
                    (key, family), int(r[family + suffix]), fields[key][family + suffix]
                )
        check(
            key, int(r["err"]), sum(int(r[f]) for f in ("insert", "replace", "delete"))
        )
        check(key, int(r["n"]) - int(r["delete"]) + int(r["insert"]), int(r["pred"]))
        for col, total in [("_ref", "n"), ("_out", "pred")]:
            check(
                (key, col),
                sum(
                    int(r[c + col])
                    for c in ("space", "LF", "ko", "digit", "latin", "other")
                ),
                int(r[total]),
            )
        scores[key] = {
            k: float(v or 0)
            for k, v in r.items()
            if k not in {"id", "method", "strict", "no_ws"}
            and not k.startswith(("macro_", "avg_"))
            and not k.endswith(("_recall", "_f1", "_precision"))
        }
        compare(key, r, summarize([scores[key]], m))
    check("individuals", set(scores), {(n, m) for n in IDS + NEW for m in SCORED})
    groups = set()
    for r in rows("groups"):
        group, m = r["group"], r["method"]
        check(group, (group, m) in groups, False)
        groups.add((group, m))
        compare((group, m), r, summarize([scores[n, m] for n in GROUPS[group]], m))
    check("groups", groups, {(g, m) for g in GROUPS for m in SCORED})
    with (PUBLISHED / "ocr-v11-results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        for i, (actual, want) in enumerate(
            zip(csv.reader(f), records(PUBLISHED), strict=True)
        ):
            check(i, actual, want)
    print(
        f"Verified {len(ALL)} inputs, {sum(map(len, runs.values()))} timed runs, {len(groups)} summaries, {regions} row decisions."
    )


if __name__ == "__main__":
    verify()
