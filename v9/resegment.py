"""Re-open fused symbols at recurring anchors, then reconcile numerical fields."""

import re
from collections import Counter, defaultdict

import columns as core
import numpy as np
from columns import cluster, gather, learn, line_fields, patch, raw_alternates
from gridocr import LE, align, nd
from policy import FIXED


def revisit(ls, a, policy):
    groups = cluster(gather(ls, a[4][0]), policy)
    anchors = []
    for group in groups:
        pm = [q for q in group if q.tag == "±" or q.bar > policy.lower_bar]
        if group[0].role == "sep" or len(pm) < 3 or len(pm) < 0.48 * len(group):
            continue
        anchors.append((float(np.median([q.pos for q in pm])), pm))
    if not anchors:
        return 0
    count = 0
    for i, row_line in enumerate(ls):
        if nd(row_line.line()) < 3:
            continue
        active = [
            (x, [p for p in col if p.row != i and abs(p.row - i) < 16])
            for x, col in anchors
        ]
        active = [(x, col) for x, col in active if len(col) >= 2]
        if not active:
            continue
        paths = None
        for o in row_line.best():
            if "±" in o.s or not any(o.x <= x <= o.r for x, _ in active):
                continue
            if paths is None:
                paths = raw_alternates(row_line, a)
            if o.x not in paths:
                continue
            raw, seq, boxes = paths[o.x]
            if seq.count("±") != 1:
                continue
            k = seq.index("±")
            if not re.fullmatch(r"[\d.,]*±[\d.,:]*", seq):
                continue
            x, y, r, b = boxes[k]
            pos, peer = min(active, key=lambda u: abs(u[0] - (x + r) / 2))
            if abs(pos - (x + r) / 2) > 0.32 * row_line.H:
                continue
            if seq.endswith("±:") and boxes[-1][2] - x < 1.45 * row_line.H:
                seq = seq[:-1]
                boxes = boxes[:-2] + [(x, y, boxes[-1][2], max(b, boxes[-1][3]))]
            if boxes[-1][2] < o.r - 1:
                continue
            # Reject a vertical rule or ordinary text in a similarly placed heading.
            if (
                not (0.40 * row_line.H < b - y < 1.45 * row_line.H)
                or abs(row_line.H - np.median([m.h for m in peer])) > 0.27 * row_line.H
            ):
                continue
            o.s = seq
            o.geom = boxes
            count += 1
    return count


def field_blocks(ls, a, policy):
    # A complete numeric suffix on one row can contain a single damaged field.
    # Every field is anchored by its own ± so one bad fit cannot shift the others.
    marks = gather(ls, a[4][0])
    fixes, _ = learn(marks, policy)
    result = {}
    for j, row_line in enumerate(ls):
        spans = line_fields(row_line, j, fixes)
        val = r"\d+(?:[,.]\d+)*"
        block = []
        for s, h, pm in reversed(spans):
            if pm != 1 or not re.fullmatch(val + r" ?± ?" + val, s):
                break
            block.append(s)
        if len(block) < 2:
            continue
        preceding = spans[: -len(block)]
        if any(p for s, h, p in preceding):
            continue
        digithead = [s for s, h, p in preceding if s.isdigit()]
        if len(digithead) > 3:
            continue
        result[j] = (digithead, block[::-1])
    return result


def replace_block(line, head, fields):
    target = " ".join(fields)
    if line.endswith(target):
        return line
    # Protect the nonnumeric label at the start of a row.
    matches = list(re.finditer(r"(?<!\S)\d+", line))
    if not matches:
        return line
    k = 0
    while k < len(head) and k < len(matches) and matches[k][0] == head[k]:
        k += 1
    if k >= len(matches):
        return line
    start = matches[k].start()
    tail = line[start:]

    def digits(s):
        return re.sub("[^0-9]", "", s)

    if abs(len(tail) - len(target)) > 0.22 * len(target) + 3:
        return line
    if LE.distance(digits(tail), digits(target)) > max(2, 0.26 * nd(target)):
        return line
    if LE.distance(tail, target) > 0.43 * len(target):
        return line
    if tail.count("±") > len(fields):
        return line
    if sum(c.isalpha() for c in tail) > max(2, len(fields) * 1.1):
        return line
    return line[:start] + target


def tabular(text, ls, a, info):
    """For repetitive numeric tables infer scale and separators from aligned peers."""
    out = text.splitlines()
    records = {}
    votes = defaultdict(Counter)
    marks = Counter()
    for i, j in align(out, [row_line.line() for row_line in ls]):
        if i is None or j is None:
            continue
        fields = out[i].split()
        if sum(bool(re.fullmatch(r"[+-]?\d*[.,:]\d{1,3}", s)) for s in fields) < 5:
            continue
        records[i] = (j, fields)
        for col, s in enumerate(reversed(fields)):
            match = re.fullmatch(r"[+-]?\d*([.,:])(\d{1,3})", s)
            if not match:
                continue
            sep = match[1]
            scale = len(match[2])
            if sep != ":":
                votes[col][sep, scale] += 1
                marks[sep, scale] += 1
    if len(records) < 3 or not marks:
        return text
    (base, precision), support = marks.most_common(1)[0]
    if support < 0.60 * sum(marks.values()):
        return text
    glyphs = []
    for i, (j, fields) in records.items():
        row_line = ls[j]
        for k, s in enumerate(fields):
            col = len(fields) - 1 - k
            m = re.fullmatch(r"([+-]?\d*)([.,:])(\d{1,3})", s)
            if not m:
                continue
            counter = votes[col].copy()
            counter[m[2], len(m[3])] -= 1
            if not counter:
                continue
            (sep, d), n = counter.most_common(1)[0]
            if (
                d != len(m[3])
                or sep != base
                or n < 2
                or n < 0.62 * sum(counter.values())
            ):
                continue
            fields[k] = m[1] + sep + m[3]
        if base == "," and precision == 3:
            # Numeric separators and leader dots have different spacing.
            obs = row_line.best()
            leading = re.match(
                r"^(.*?\d+)[* .,:0-9]+? (?=\d{1,3}[.,:]\d{3} )", " ".join(fields)
            )
            if leading:
                dots = [
                    o
                    for o in obs
                    if o.r - o.x < 0.5 * row_line.H and o.s in (".", ",", "'")
                ]
                if len(dots) >= 4:
                    gaps = np.diff([o.x for o in dots])
                    pitch = float(np.median(gaps))
                    group = [
                        o for o in dots if o.x <= dots[0].x + pitch * (len(dots) + 2)
                    ]
                    if (
                        pitch > 1
                        and len(group) >= 4
                        and np.percentile(
                            abs(np.diff([o.x for o in group]) - pitch), 75
                        )
                        < 0.24 * pitch
                    ):
                        start = int(group[0].x)
                        head = next((o for o in obs if re.match(r"\d+", o.s)), None)
                        if head and head.geom and start > head.x:
                            last = head.geom[min(len(head.geom), nd(head.s)) - 1][2]
                            end = group[-1].r
                            # Count actual components, avoiding rounding drift on long leaders.
                            proj = a[4][1][row_line.lo : row_line.hi, last:end].any(0)
                            n = int(np.count_nonzero(np.diff(np.r_[0, proj, 0]) == 1))
                            if n < 4:
                                continue
                            tail = " ".join(fields)[leading.end() :]
                            # Numeric path and whole glyph read can disagree on a comma.
                            tokens = tail.split()
                            physical = row_line.line()
                            physical = re.sub(
                                r"(\d) +([:,]\d{3}\b)", r"\1\2", physical
                            ).split()
                            for a0, tok in enumerate(reversed(tokens)):
                                if not re.fullmatch(r"\d{5,7}", tok) or a0 >= len(
                                    physical
                                ):
                                    continue
                                visual = physical[-a0 - 1]
                                if (
                                    re.fullmatch(r"\d{1,3}[:,]\d{3}", visual)
                                    and visual[:-4] == tok[:-4]
                                    and visual[-3:] == tok[-3:]
                                ):
                                    tokens[-a0 - 1] = visual[:-4] + "," + visual[-3:]
                            tail = " ".join(tokens)
                            if re.search(r"\b\d+\s+-\s+\d+,\d{3}\b", tail):
                                tail = re.sub(r"(?<=\d) - (?=\d+,\d{3}\b)", " ", tail)
                            label = re.sub(
                                r"\d+$", re.match(r"\d+", head.s)[0], leading[1]
                            )
                            fields[:] = (label + "." * n + " " + tail).split()
        if base == "." and precision <= 2 and row_line.H < 14:
            # Collect competing small-font digit shapes in one page only.
            cells = []
            for o in row_line.best():
                if cells and (o.x - cells[-1][1]) < 0.69 * row_line.H:
                    cells[-1] = (cells[-1][0] + o.geom, o.r)
                else:
                    cells.append((list(o.geom), o.r))
            if len(fields) != len(cells):
                continue
            for k, (term, (boxes, _)) in enumerate(zip(fields, cells)):
                if len(term) != len(boxes) or not re.fullmatch(r"\d*\.\d+", term):
                    continue
                for u, (c, (x, y, r, b)) in enumerate(zip(term, boxes)):
                    if (
                        c not in "35"
                        or not 0.71 * row_line.H <= b - y <= 1.31 * row_line.H
                    ):
                        continue
                    tile = patch(
                        a[4][0],
                        (x + r - 1) / 2,
                        (y + b - 1) / 2,
                        r - x,
                        b - y,
                        (10, 14),
                    )
                    glyphs.append((i, k, u, tile, c))
    # Median templates are fitted without using the other engine or reference text.
    if min(sum(z[4] == c for z in glyphs) for c in "35") >= 7:
        centers = []
        for c in "35":
            v = np.median([z[3] for z in glyphs if z[4] == c], axis=0)
            centers.append(v / np.linalg.norm(v))
        # Balance the contaminated clusters by robustly updating both centroids.
        for _ in range(3):
            side = [np.sum(p * (centers[0] - centers[1])) for *_, p, c in glyphs]
            for k in (0, 1):
                cluster = [z[3] for z, d in zip(glyphs, side) if (d < 0) == bool(k)]
                if len(cluster) >= 6:
                    v = np.median(cluster, axis=0)
                    centers[k] = v / np.linalg.norm(v)
        for i, k, u, p, c in glyphs:
            diff = np.sum(p * (centers[0] - centers[1]))
            if abs(diff) < 0.005:
                continue
            pred = "3" if diff > 0 else "5"
            if pred == c:
                continue
            row = records[i][1]
            row[k] = row[k][:u] + pred + row[k][u + 1 :]
    for i, (j, fields) in records.items():
        out[i] = " ".join(fields)
    info["scale_support"] = support
    return "\n".join(out)


def adapt(text, a, ls, info, policy=FIXED):
    info["reopened"] = revisit(ls, a, policy)
    first = core.refine(text, a, ls, info, policy)
    blocks = field_blocks(ls, a, policy)
    out = first.splitlines()
    changes = 0
    for i, j in align(out, [row_line.line() for row_line in ls]):
        if i is None or j is None:
            continue
        before = out[i]
        if j in blocks:
            out[i] = replace_block(before, *blocks[j])
        changes += int(before != out[i])
    info["block_changes"] = changes
    return tabular("\n".join(out), ls, a, info)
