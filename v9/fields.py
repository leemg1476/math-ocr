"""Recovery for ruled arrays and mixed annotation/number blocks."""

import re
from collections import Counter, defaultdict

import numpy as np
from columns import gather, learn, line_fields
from gridocr import LE, align, is_kr, nd
from policy import FIXED
from resegment import adapt


def split_cells(row_line, xs):
    """Read physical cells even when an intra-numeric gap was marked as a space."""
    cols = defaultdict(list)
    for o in row_line.best():
        idx = np.searchsorted(xs, 0.5 * (o.x + o.r))
        cols[int(idx)].append(o)
    return cols


def financial(ls, a):
    ink, mask, rules, H, angle = a[4]
    xs = sorted(x for x, y, w, h, t in rules if t and h >= max(H * 4, len(ink) * 0.55))
    if len(xs) < 5:
        return None
    rows = []
    evidence = Counter()
    for row_line in ls:
        cells = split_cells(row_line, xs)
        first = " ".join(o.s for o in cells.get(0, []))
        numeric = []
        for k, obs in sorted(cells.items()):
            if not k:
                continue
            s = "".join(o.s for o in obs).replace("()", "0")
            if re.fullmatch(r"[\[Il]\d?[:,.]\d{3}", s):
                s = "1" + s[1:]
            m = re.fullmatch(r"(\d{1,3})([,:.])(\d{3})", s)
            if m:
                evidence[m[2]] += 1
            numeric.append(s)
        rows.append((row_line, first, numeric, cells))
    if evidence[","] < 8 or sum(evidence.values()) < len(xs) * 2:
        return None
    if evidence[","] < evidence["."] * 1.4:
        return None
    out = []
    hits = 0
    for row_line, first, items, cells in rows:
        n = sum(bool(re.fullmatch(r"\d{1,3}[:,.]\d{3}", s)) for s in items)
        if n < 0.42 * len(xs):
            out.append(row_line.line())
            continue
        hits += 1
        values = [re.sub(r"^(\d{1,3})[:.](\d{3})$", r"\1,\2", s) for s in items]
        z = re.search(r"(\d+)", first)
        if z and len(re.findall("[.,]", first[z.end() :])) >= 4:
            prefix = first[: z.start()].strip(" '")
            obs = cells[0]
            end = next(
                (
                    o.geom[nd(o.s) - 1][2]
                    for o in obs
                    if nd(o.s) and nd(o.s) <= len(o.geom)
                ),
                None,
            )
            if end:
                x0 = xs[0] - 3
                v = mask[row_line.lo : row_line.hi, end:x0].any(0)
                count = int(np.count_nonzero(np.diff(np.r_[0, v, 0]) == 1))
                first = (prefix + " " + z[1] + "." * count).strip()
        out.append(" ".join(([first] if first else []) + values))
    return "\n".join(out) if hits >= 3 else None


def groups_pm(s, row_line, j, fixes):
    # Compare anchored measurements separately from row labels and footnotes.
    forms = [(x, h, k) for x, h, k in line_fields(row_line, j, fixes) if nd(x)]
    measured = [
        x
        for x, h, k in forms
        if k == 1 and re.fullmatch(r"[+-]*\d+(?:[.,]\d+)? ?± ?\d+(?:[,.]\d+)?", x)
    ]
    if len(measured) < 2 or re.search("[가-힣]", s):
        return s
    if (
        re.search(r"\d~\d", row_line.line())
        and any(m.startswith("+") for m in measured)
        and "*" in row_line.line() + s
    ):
        # A raised footnote star can look like a full-height plus.
        measured = [m.replace("+", "*") for m in measured]
    raw = row_line.line().replace("()", "0")
    if (
        len(measured) == raw.count("±")
        and not re.search(r"\(\d+~", raw)
        and len(measured) >= 2
    ):
        # Reconstruct each neighboring value and its uncertainty from the left.
        candidate = raw
        candidate = re.sub(r"(?<=\d)([.,]) +(?=\d)", r"\1", candidate)
        candidate = re.sub(r"(?<=\d) +(?=[.,]\d)", "", candidate)
        candidate = re.sub(r"(?<!\S)- (?=\d+\.\d+±)", "-", candidate)
        candidate = re.sub(r"(?<=\d)\(\)", "0", candidate)
        m = list(re.finditer(r"[-+]?\d+(?:[.,]\d+)? *± *\d+(?:[.,]\d+)?", candidate))
        if len(m) != len(measured):
            return s
        for z, val in reversed(list(zip(m, measured))):
            left, right = val.split("±")
            if left.count(",") and right.count(".") and len(right.split(".")[-1]) == 3:
                val = left + "±" + right.replace(".", ",")
            if z[0].startswith("-") and not val.startswith("-"):
                val = "-" + val
            if val.startswith("+") and re.search(r"\d~\d", raw):
                val = val.replace("+", "*")
            if z[0].endswith("0") and nd(z[0]) > nd(val):
                val = val + "0"
            candidate = candidate[: z.start()] + val + candidate[z.end() :]
        candidate = (
            re.sub(
                r"(?<!\S)[+*]{1,3}(?=\d+[.,]\d+±)",
                lambda m: "*" * min(2, len(m[0])),
                candidate,
            )
            if re.search(r"\d~\d", raw)
            else candidate
        )
        candidate = (
            candidate.replace("++", "**")
            .replace("**+", "**")
            .replace("<:", "<")
            .replace(">:", ">")
        )
        candidate = re.sub(r"\s+\.\s+(?=[*+\d])", " ", candidate)
        candidate = re.sub(r"(?<=\d)\. +(?=\d)", ".", candidate)
        if "*" in candidate + s:
            candidate = re.sub(r"(?<!\S)\+(?=\d+[.,]\d+±)", "*", candidate)
        if re.search(r"\d~\d+ - \d+", candidate):
            candidate = candidate.replace(" - ", " — ")
        if (
            s.count("±") >= candidate.count("±")
            and nd(candidate) > nd(s)
            and "~" not in raw
        ):
            return s
        if (
            s.count("±") >= candidate.count("±")
            and not re.search(r"[\d][.,] \d|\d \d[.,]", s)
            and nd(s) == nd(candidate)
            and "~" not in raw
            and not re.search(r"\d[.,] \d", s)
        ):
            return s
        # Retain words from the original language reader when possible.
        prefix = re.match(r"^[^\d+*±-]+(?= *[-+]?\d)", candidate)
        head = re.match(r"^[^\d+*±-]+(?= *[-+]?\d)", s)
        if (
            prefix
            and head
            and abs(len(prefix[0]) - len(head[0])) <= 3
            and len(head[0].strip()) > 1
        ):
            candidate = head[0].rstrip() + " " + candidate[prefix.end() :]
        if (
            abs(nd(candidate) - nd(s)) <= max(len(m) * 2, 6)
            and LE.normalized_distance(candidate, s) < 0.69
        ):
            return candidate
    return s


def regular(text, a, ls, info, policy=FIXED):
    first = adapt(text, a, ls, info, policy)
    fixes, _ = learn(gather(ls, a[4][0]), policy)
    out = first.splitlines()
    changed = 0
    for i, j in align(out, [row_line.line() for row_line in ls]):
        if i is None or j is None:
            continue
        row_line = ls[j]
        s = groups_pm(out[i], row_line, j, fixes)
        fields = line_fields(row_line, j, fixes)
        # Underlined plus signs may belong to a separate component below the line.
        for v, h, p in fields:
            if not p or not v.startswith("±") or v in s:
                continue
            candidate = row_line.line().replace("..", ".")
            if ("+" + v[1:] in candidate or v in candidate) and len(
                re.findall(r"\b\d{3,}\b", candidate)
            ) >= 3:
                candidate = candidate.replace("+" + v[1:], v)
                if nd(candidate) > nd(s) + 1 and not is_kr.search(s):
                    s = candidate
        if out[i] != s:
            changed += 1
        out[i] = s
    info["group_changes"] = changed
    return "\n".join(out)
