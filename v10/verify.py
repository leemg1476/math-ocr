"""Recompute published metrics from the released counts, timings and alignments."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from audit import sites
from score import GROUPS, INPUTS, METHODS, NEW, aggregate

DATA = Path(__file__).resolve().parents[1] / "results/v10"


def rows(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def require(where, found, want):
    if found != want:
        raise ValueError(f"{where}: found {found!r}, expected {want!r}")


def verify():
    expected = {(r["id"], m) for r in INPUTS for m in METHODS}
    by_case = defaultdict(list)
    for run in rows("trials"):
        by_case[run["id"], run["method"]].append(run)
    require("trials", set(by_case), expected)
    counts = defaultdict(Counter)
    offsets = set()
    for field in rows("fields"):
        key = field["id"], field["method"]
        require(key, key in expected, True)
        position = key, int(field["offset"])
        require(position, position in offsets, False)
        offsets.add(position)
        require(position, field["exact"] in ("0", "1"), True)
        for group in ["fields", *field["classes"].split()]:
            counts[key][group + "_ref"] += 1
            counts[key][group + "_match"] += int(field["exact"])
    profiles = set()
    for row in rows("profiles"):
        key = row["id"], row["method"]
        require(key, key in profiles, False)
        profiles.add(key)
        for metric in ("stroke", "height", "score_scale"):
            require((key, metric), float(row[metric]) > 0, True)
        for metric in (
            "columns",
            "fitted_shapes",
            "symbol_changes",
            "verticals",
            "latin_rows",
            "mixed_rows",
        ):
            require((key, metric), int(row[metric]) >= 0, True)
        if row["method"] == "v10":
            require(key, row["retained_bounds"], "")
    require(
        "profile coverage",
        profiles,
        {key for key in expected if key[1] in ("v10", "v101")},
    )
    scores = {}
    for row in rows("per_input"):
        key = row["id"], row["method"]
        require(key, key in scores, False)
        runs = by_case[key]
        require(
            key,
            sorted(int(a["trial"]) for a in runs),
            [1, 2, 3] if key[0] in NEW else [1],
        )
        require(key, len({a["sha256"] for a in runs}), 1)
        for metric in ("wall_ms", "cpu_ms"):
            require(
                (key, metric),
                float(row[metric]),
                median(float(a[metric]) for a in runs),
            )
        for family in ("fields", "pm", "comma", "decimal", "sign"):
            for suffix in ("_ref", "_match"):
                name = family + suffix
                require((key, name), int(row[name]), counts[key][name])
        require(
            key,
            int(row["err"]),
            sum(int(row[k]) for k in ("delete", "replace", "insert")),
        )
        # Only raw counts are additive. Exclude the derived percentage columns.
        scores[key] = {
            k: float(v)
            for k, v in row.items()
            if k not in {"id", "method", "strict", "no_ws", "avg_ms", "avg_cpu_ms"}
            and not k.endswith(("_recall", "_precision", "_f1"))
        }
        require((key, "inputs"), scores[key]["inputs"], 1)
        for name, value in aggregate([scores[key]]).items():
            if not name.startswith("macro_"):
                require((key, name), float(row[name]) if row[name] else None, value)
    require("coverage", set(scores), expected)
    groups = set()
    for row in rows("groups"):
        group, method = row["group"], row["method"]
        require((group, method), (group, method) in groups, False)
        groups.add((group, method))
        pooled = aggregate([scores[n, method] for n in GROUPS[group]])
        for k, val in pooled.items():
            stored = float(row[k]) if row[k] else None
            require((group, method, k), stored, val)
    require("groups", groups, {(g, m) for g in GROUPS for m in METHODS})
    with (DATA / "ocr-v10-results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        from export_results import records

        published = csv.reader(stream)
        next(published)
        for line, want in zip(published, records(DATA), strict=True):
            require("Korean CSV", line, want)
    recorded = [
        (r["version"], r["file"], int(r["line"]), r["kind"], r["expression"])
        for r in rows("review")
    ]
    require("AST review", recorded, list(sites()))
    print(
        f"Verified {len(INPUTS)} images, {sum(map(len, by_case.values()))} runs, {len(groups)} aggregates."
    )


if __name__ == "__main__":
    verify()
