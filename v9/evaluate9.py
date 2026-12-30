"""Score all stages with the unchanged exact-field and character metrics from v8."""

import csv
import hashlib
import json
import statistics as st
import sys
from collections import Counter

from legacy import ROOT

# isort: split
# The v8 path is registered by legacy before the following imports.
from evaluate import GROUPS as EARLIER
from evaluate import exact, summary
from score_scan import CASES as PREVIOUS
from score_scan import L, category, metric, norm, reference


def dataset(name):
    return json.loads((ROOT / f"v9/{name}.json").read_text(encoding="utf8"))


CASES = (
    list(PREVIOUS)
    + dataset("holdout")
    + dataset("reserve")
    + dataset("final")
    + dataset("stress")
)
DIR = ROOT / "v9res"
METHODS = ["v8", "v92", "tess", "pp", "v9", "v91"]
OLD = " ".join(r["id"] for r in PREVIOUS if r["id"] != "X1")
PILOT = "V1 V2 V3 V4 V5 V6 V7 V8"
FRESH = "F1 F2 F3 F4 F5 F6"
GROUPS = {
    "old": OLD,
    "old32": OLD + " X1",
    "old24": EARLIER["old"],
    "prev_new": EARLIER["new"],
    "upscaled": "X1",
    "old_main": EARLIER["test"],
    "old_hard": "S1 S2",
    "old_development": "U3 U4 U5",
    "pilot": PILOT,
    "reserve": "W1 W2 W3 W4",
    "adapted": "V1 V5 V6",
    "unopened": "V2 V3 V4 V7 V8",
    "v91_holdout": "V2 V3 V4 V7 V8 W1 W2 W3 W4",
    "all_added": PILOT + " W1 W2 W3 W4",
    "new": FRESH,
    "new_academic": "F1 F2 F3 F4",
    "new_us": "F5 F6",
    "new_tables": "F1 F2 F4 F5 F6",
    "new_full": "F4",
    "final_regions": "F1 F2 F3 F5 F6",
    "stress": "B1 B2",
    "combined": FRESH + " B1 B2",
    "without_finance": "F1 F2 F3 F4 F6",
    "all_new": PILOT + " W1 W2 W3 W4 " + FRESH,
}
PUBLISHERS = {
    "F1": "Korean journal",
    "F2": "Korean journal",
    "F3": "Korean journal",
    "F4": "Korean journal",
    "F5": "Federal Reserve",
    "F6": "USGS",
    "B1": "IRS",
    "B2": "US Census Bureau",
}


def pool(inputs):
    agg = Counter()
    for result in inputs:
        agg.update(result)
    return summary(agg)


def macro(inputs, field):
    values = [summary(item)[field] for item in inputs]
    return round(st.mean(x for x in values if x is not None), 4)


def sensitivity(scores):
    rows = []
    for key in ("new", "combined"):
        ids = GROUPS[key].split()
        for method in METHODS[:4]:
            for kind, mapper in (
                ("input", lambda n: n),
                ("publisher", lambda n: PUBLISHERS[n]),
            ):
                for omit in sorted(set(map(mapper, ids))):
                    inside = [scores[n, method] for n in ids if mapper(n) == omit]
                    others = [scores[n, method] for n in ids if mapper(n) != omit]
                    row = pool(inside)
                    hold = pool(others)
                    rows.append(
                        dict(
                            group=key,
                            method=method,
                            unit=kind,
                            omitted=omit,
                            fields_in_unit=row["fields_ref"],
                            correct_in_unit=row["fields_match"],
                            unit_recall=row["fields_recall"],
                            recall_without_unit=hold["fields_recall"],
                            strict_without_unit=hold["strict"],
                        )
                    )
    return rows


def save(name, rows):
    with (DIR / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(number=3):
    scores = {}
    trials = []
    checks = []
    edits = []
    tables = []
    for rec in CASES:
        n = rec["id"]
        r = reference(n)
        if hashlib.sha256(r.encode()).hexdigest() != rec["sha256_reference"]:
            raise ValueError(f"Reference changed: {n}")
        for method in METHODS:
            if n.startswith(("F", "B")) and method in ("v9", "v91"):
                continue
            runs = []
            for t in range(1, number + 1):
                a = json.loads(
                    (DIR / f"{method}_{n}_{t}.json").read_text(encoding="utf8")
                )
                if (a["method"], a["id"], a["trial"]) != (method, n, t):
                    raise ValueError(f"Stale trial: {method}/{n}/{t}")
                runs.append(a)
                trials.append(
                    dict(
                        id=n,
                        method=method,
                        trial=t,
                        wall_ms=a["wall_ms"],
                        cpu_ms=a["cpu_ms"],
                        sha256=hashlib.sha256(a["text"].encode()).hexdigest(),
                    )
                )
            if len(set(q["text"] for q in runs)) != 1:
                raise ValueError(f"Unstable output: {method}/{n}")
            h = norm(runs[0]["text"])
            s = metric(r, h)
            fields = []
            s.update(exact(r, h, fields))
            s["inputs"] = 1
            checks.extend(dict(id=n, method=method, **info) for info in fields)
            if method == "v92":
                info = runs[0].get("profile") or {}
                tables.append(
                    dict(
                        id=n,
                        **{
                            k: info.get(k)
                            for k in [
                                "grid_rows",
                                "lines",
                                "alternatives",
                                "changed",
                                "angle",
                                "pitch",
                                "columns",
                                "separators",
                                "pm_prototypes",
                                "adjusted_lines",
                                "reopened",
                                "block_changes",
                                "scale_support",
                                "group_changes",
                                "ruled_fallback",
                            ]
                        },
                    )
                )
            for key in ["wall_ms", "cpu_ms"]:
                s[key] = round(st.median(q[key] for q in runs), 3)
            scores[n, method] = s
            for op in L.editops(r, h):
                edits.append(
                    dict(
                        id=n,
                        method=method,
                        type=op.tag,
                        ref_idx=op.src_pos,
                        hyp_idx=op.dest_pos,
                        ref_class=category(r[op.src_pos]) if op.tag != "insert" else "",
                        pred_class=category(h[op.dest_pos])
                        if op.tag != "delete"
                        else "",
                    )
                )
    rows = []
    for group, ids in GROUPS.items():
        for m in METHODS:
            if not all((n, m) in scores for n in ids.split()):
                continue
            results = [scores[n, m] for n in ids.split()]
            row = dict(group=group, method=m, **pool(results))
            row["input_mean_recall"] = macro(results, "fields_recall")
            row["input_mean_strict"] = macro(results, "strict")
            row["publisher_mean_recall"] = None
            if group in ("new", "combined"):
                publishers = {PUBLISHERS[n] for n in ids.split()}
                recalls = [
                    pool([scores[n, m] for n in ids.split() if PUBLISHERS[n] == p])[
                        "fields_recall"
                    ]
                    for p in sorted(publishers)
                ]
                row["publisher_mean_recall"] = round(st.mean(recalls), 4)
            rows.append(row)
    save("sensitivity", sensitivity(scores))
    save("groups", rows)
    save(
        "per_input",
        [dict(id=n, method=m, **summary(s)) for (n, m), s in scores.items()],
    )
    save("trials", trials)
    save("field_alignment", checks)
    save("edits", edits)
    save("layout", tables)
    print("trials", len(trials), "fields", len(checks))


if __name__ == "__main__":
    evaluate(*map(int, sys.argv[1:]))
