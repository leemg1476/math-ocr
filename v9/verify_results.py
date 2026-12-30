"""Verify published counts, trial medians and aggregates without access to the scans."""

import csv
from collections import Counter, defaultdict
from statistics import mean, median

from evaluate9 import CASES, GROUPS, METHODS, PUBLISHERS, ROOT
from render_scans import sources

DATA = ROOT / "results/v9"


def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def equal(where, actual, expected):
    if actual != expected:
        raise ValueError(f"{where}: got {actual!r}, expected {expected!r}")


def recall(items):
    num = sum(int(item["fields_match"]) for item in items)
    den = sum(int(item["fields_ref"]) for item in items)
    return round(100 * num / den, 4) if den else None


def check():
    files = sources()
    pdf = {r["id"]: files[r["source"] + ".pdf"]["sha256"] for r in CASES}
    independent = set(GROUPS["combined"].split())
    equal("split", independent, set(GROUPS["new"].split() + GROUPS["stress"].split()))
    equal(
        "PDF overlap",
        {pdf[k] for k in independent} & {pdf[k] for k in pdf if k not in independent},
        set(),
    )
    equal(
        "unique independent PDFs", len({pdf[k] for k in independent}), len(independent)
    )
    expected = {
        (n, m) for n in pdf for m in (METHODS[:4] if n in independent else METHODS)
    }
    trials = defaultdict(list)
    for a in read("trials"):
        trials[a["id"], a["method"]].append(a)
    equal("coverage", set(trials), expected)
    fields = defaultdict(Counter)
    for a in read("field_alignment"):
        totals = fields[a["id"], a["method"]]
        for key in ["fields", *a["classes"].split()]:
            totals[key + "_ref"] += 1
            totals[key + "_match"] += int(a["exact"])
    errors = Counter((a["id"], a["method"]) for a in read("edits"))
    results = {}
    for r in read("per_input"):
        key = r["id"], r["method"]
        equal(key, key in results, False)
        results[key] = r
        attempts = trials[key]
        equal(key, sorted(int(a["trial"]) for a in attempts), [1, 2, 3])
        equal(key, len({a["sha256"] for a in attempts}), 1)
        for col in ("cpu_ms", "wall_ms"):
            equal(key, float(r[col]), median(float(a[col]) for a in attempts))
        equal(key, int(r["err"]), errors[key])
        for col in ("fields", "decimal", "comma", "pm", "sign"):
            for suffix in ("_ref", "_match"):
                field = col + suffix
                equal((key, field), int(r[field]), fields[key][field])
    equal("inputs", set(results), expected)
    for r in read("modes"):
        if r["mode"] == "v9.2":
            key = r["id"], "v92"
            equal(key, r["sha256"], trials[key][0]["sha256"])
    checked = set()
    for r in read("groups"):
        name, method = r["group"], r["method"]
        key = name, method
        equal(key, key in checked, False)
        checked.add(key)
        ids = GROUPS[name].split()
        items = [results[n, method] for n in ids]
        for col in [
            "n",
            "err",
            "fields_ref",
            "fields_match",
            "fields_out",
            "pm_match",
            "comma_match",
            "decimal_match",
        ]:
            equal((key, col), int(r[col]), sum(int(a[col]) for a in items))
        equal(
            key, round(100 * (1 - int(r["err"]) / int(r["n"])), 4), float(r["strict"])
        )
        equal(key, recall(items), float(r["fields_recall"]))
        # Group averages are stored to 0.001 ms. Half-way ties depend on summation order.
        elapsed = mean(float(a["wall_ms"]) for a in items)
        if abs(elapsed - float(r["avg_ms"])) > 0.000501:
            raise ValueError(f"{key}: unexpected average wall time")
        by_input = [recall([a]) for a in items if int(a["fields_ref"])]
        equal(key, round(mean(by_input), 4), float(r["input_mean_recall"]))
        if name in ("combined", "new"):
            publishers = defaultdict(list)
            for n in ids:
                publishers[PUBLISHERS[n]].append(results[n, method])
            equal(
                key,
                round(mean(recall(v) for v in publishers.values()), 4),
                float(r["publisher_mean_recall"]),
            )
    equal(
        "groups",
        checked,
        {
            (g, m)
            for g, names in GROUPS.items()
            for m in METHODS
            if all((n, m) in expected for n in names.split())
        },
    )
    print(
        f"Verified {len(pdf)} inputs, {sum(map(len, trials.values()))} trials, {len(checked)} aggregates."
    )


if __name__ == "__main__":
    check()
