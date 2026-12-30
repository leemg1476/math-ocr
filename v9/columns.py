"""Document-local column prototypes for v8. No persistent learned state."""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import cv2
import legacy  # noqa: F401
import numpy as np
from gridocr import LE, A, C, align, choose, combine_text, context, is_kr, nd
from policy import FIXED, ColumnPolicy


@dataclass
class Mark:
    row: int
    idx: int
    tag: str
    pos: float
    h: float
    image: np.ndarray
    bar: float
    gap: tuple
    tail: int
    role: str


def patch(ink, x, y, w, h, shape):
    # Sample the ink in baseline coordinates, including descenders beyond the row.
    a = cv2.getRectSubPix(
        ink, (max(2, round(w)), max(2, round(h))), (float(x), float(y))
    )
    a = cv2.resize(a, shape, interpolation=cv2.INTER_AREA).astype("f")
    return a / max(1.0, np.linalg.norm(a))


def component_rows(line):
    """All chosen glyphs, retaining the physical gap on either side."""
    glyphs = []
    for o in line.best():
        if len(o.s) == len(o.geom):
            glyphs.extend(zip(o.s, o.geom))
        else:
            glyphs.append(("?", (o.x, line.lo, o.r, line.hi)))
    return glyphs


def gather(lines, ink) -> list[Mark]:
    result = []
    for i, row_line in enumerate(lines):
        g = component_rows(row_line)
        if not g:
            continue
        txt = "".join(c for c, b in g)
        if nd(txt) < 2:
            continue
        H = row_line.H
        accepted = [
            b[3] for c, b in g if c.isdigit() and 0.66 * H < b[3] - b[1] < 1.27 * H
        ]
        if not accepted:
            continue
        base = np.median(accepted)
        for j, (c, (x, y, r, b)) in enumerate(g):
            if j + 1 == len(g):
                continue
            left = (x - g[j - 1][1][2]) / H if j else 10
            right = (g[j + 1][1][0] - r) / H
            if right > 1.05:
                continue
            prev = bool(j and txt[j - 1].isdigit() and left < 1.12)
            after = txt[j + 1].isdigit() or (
                txt[j + 1] == "." and txt[j + 2 : j + 3].isdigit()
            )
            if (
                c in ".,"
                and prev
                and txt[j + 1].isdigit()
                and b - y < 0.65 * H
                and r - x < 0.5 * H
            ):
                role = "sep"
            elif (
                c in "±+t*i‡土"
                and after
                and 0.35 < (r - x) / H < 1.32
                and 0.32 < (b - y) / H < 1.58
            ):
                role = "between" if prev else "prefix"
            else:
                continue
            tail = 0
            for k in range(j + 1, len(g)):
                if not g[k][0].isdigit() or g[k][1][0] - g[k - 1][1][2] > 0.50 * H:
                    break
                tail += 1
            mid = 0.5 * (x + r - 1)
            if role == "sep":
                image = patch(ink, mid, base - 1, 0.45 * H, 0.93 * H, (9, 18))
                bar = (b - base) / H
            else:
                # Horizontal projection distinguishes an ordinary + from a displaced ±.
                image = patch(ink, mid, base - 0.30 * H, 1.05 * H, 1.83 * H, (14, 26))
                prof = image[:, 2:-2].sum(1)
                main = 4 + int(np.argmax(prof[4:14]))
                low = prof[main + 5 : 25]
                bar = float(low.max() / max(0.01, prof[main]))
            result.append(
                Mark(i, j, c, mid, H, image, float(bar), (left, right), tail, role)
            )
    return result


def cluster(marks: list[Mark], policy: ColumnPolicy = FIXED) -> list[list[Mark]]:
    # Greedy complete-span grouping avoids merging adjacent punctuation columns.
    groups = []
    for role in ["between", "prefix", "sep"]:
        cols = []
        for m in sorted((m for m in marks if m.role == role), key=lambda m: m.pos):
            if (
                not cols
                or m.pos - cols[-1][0].pos
                > (policy.sign_width if role != "sep" else policy.decimal_width) * m.h
            ):
                cols.append([])
            cols[-1].append(m)
        groups.extend(c for c in cols if len(set(q.row for q in c)) >= 2)
    return groups


def prototype(samples):
    p = np.median(np.stack([m.image for m in samples]), axis=0)
    return p / max(0.001, np.linalg.norm(p))


def learn(marks: list[Mark], policy: ColumnPolicy = FIXED):
    """Fit punctuation and field grammar; only votes from other rows affect each glyph."""
    fixes = {}
    stats = Counter()
    for col in cluster(marks, policy):
        stats["columns"] += 1
        for m in col:
            peers = [
                q
                for q in col
                if q.row != m.row
                and policy.min_height_ratio < q.h / m.h < policy.max_height_ratio
                and abs(q.row - m.row) <= policy.row_radius
            ]
            if not peers:
                continue
            key = m.row, m.idx
            if m.role == "sep":
                # Learn decimal scale and comma descenders for aligned numeric fields.
                most, n = Counter((p.tag, p.tail) for p in peers).most_common(1)[0]
                sep, precision = most
                sample = [p for p in peers if (p.tag, p.tail) == most]
                if (
                    n < 2
                    or n < policy.decimal_consensus * len(peers)
                    or m.tail != precision
                ):
                    continue
                similarity = float(np.sum(prototype(sample) * m.image))
                if (
                    similarity < policy.decimal_similarity
                    or abs(m.bar - np.median([p.bar for p in sample]))
                    > policy.max_descent_delta
                ):
                    continue
                if sep == "," and precision != 3:
                    continue
                fixes[key] = (sep, False)
                stats["separators"] += 1
            else:
                pm = [q for q in peers if q.tag == "±" or q.bar > policy.lower_bar]
                if not pm or len(pm) < policy.sign_consensus * len(peers):
                    continue
                fit = float(np.sum(prototype(pm) * m.image))
                if m.tag != "±" and (
                    fit < policy.sign_similarity or m.bar < policy.faint_bar
                ):
                    continue
                if m.role == "prefix" and m.tag != "±" and m.bar < policy.prefix_bar:
                    continue
                left, right = np.median([q.gap for q in pm], axis=0)
                space = ""
                if m.role == "between":
                    if left > policy.left_space and right > policy.right_space:
                        space = "both"
                    elif right > policy.padding and m.gap[1] > policy.padded_gap:
                        space = "after"
                fixes[key] = ("±", space)
                stats["pm_prototypes"] += 1
    return fixes, dict(stats)


def nearest_hole(ink, geom):
    # A digit touching the minus sign can lose the left side of its bounding box.
    x, y, r, b = geom
    cut = ink[y:b, x:r]
    if min(cut.shape) < 4:
        return False
    mask = (cut > max(32, 0.45 * cut.max())).astype("uint8")
    n, _, st, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
    return any(
        0 < u and 0 < v and u + w < r - x and v + h < b - y and h >= 0.36 * (b - y)
        for u, v, w, h, _ in st[1:]
    )


def zero_votes(lines, ink):
    # Only repair a signed integer digit if both the aligned column and a
    # document-local shape prototype agree with the closed-counter topology.
    items = []
    for i, row_line in enumerate(lines):
        for o in row_line.best():
            q = re.fullmatch(r"([+-]?)(\d)\.\d+", o.s)
            if not q or len(o.s) != len(o.geom):
                continue
            box = o.geom[len(q[1])]
            x, y, r, b = box
            p = patch(ink, (x + r - 1) * 0.5, (y + b - 1) * 0.5, r - x, b - y, (10, 14))
            items.append((i, o, box, q, p, row_line.H))
    fixes = defaultdict(list)
    for i, o, b, q, p, h in items:
        if not q[1] or q[2] == "0":
            continue
        peers = [z for z in items if z[0] != i and abs(z[2][0] - b[0]) < 0.55 * h]
        zeros = [z[4] for z in peers if z[3][2] == "0"]
        if len(zeros) < 3 or len(zeros) < 0.72 * len(peers):
            continue
        center = np.median(zeros, axis=0)
        if np.sum(p * center) / max(
            0.001, np.linalg.norm(center)
        ) > 0.73 and nearest_hole(ink, b):
            fixes[i].append((o.s, o.s[0] + "0" + o.s[2:]))
    return fixes


def line_fields(row_line, idx, fixes):
    g = component_rows(row_line)
    spans = []
    s = ""
    last = None
    hits = 0
    pm = 0
    for j, (c, b) in enumerate(g):
        x, top, r, bot = b
        if c not in "0123456789.,±+-" and (idx, j) not in fixes:
            if s:
                spans.append((s, hits, pm))
            s = ""
            hits = pm = 0
            last = None
            continue
        if (
            last is not None
            and x - last > 0.56 * row_line.H
            and (idx, j) not in fixes
            and (idx, j - 1) not in fixes
        ):
            if s:
                spans.append((s, hits, pm))
            s = ""
            hits = pm = 0
        if (idx, j) in fixes:
            c, spaces = fixes[idx, j]
            if c == "±":
                if s and (x - last) > 1.13 * row_line.H:
                    spans.append((s, hits, pm))
                    s = ""
                    hits = pm = 0
                pm += 1
                if spaces:
                    c = " ± " if spaces == "both" else "± "
            hits += 1
        s += c
        last = r
    if s:
        spans.append((s, hits, pm))
    return spans


def numeric_suffix(old, spans):
    # Keep the running text. Replace only the suffix supported by a recurring column.
    mag = r"\d+(?:[,.]\d+)*"
    valid = re.compile(mag + r"(?: ?± ?" + mag + r")?")
    block = []
    for s, h, p in reversed(spans):
        if not valid.fullmatch(s):
            break
        block.append((s, h, p))
    if not block or not sum(t[2] for t in block):
        return old
    while block and block[-1][2] == 0:
        block.pop()
    target = " ".join(s for s, h, p in reversed(block))
    if old.endswith(target):
        return old
    if nd(target) < 3 or target.count("±") < 1:
        return old
    opts = []
    for m in re.finditer(r"(?<!\S)(?=[0-9lI])", old):
        tail = old[m.start() :]
        if abs(len(tail) - len(target)) > max(8, 0.4 * len(target)):
            continue

        def digits(x):
            return re.sub("[^0-9]", "", x)

        dd = LE.distance(digits(tail), digits(target))
        if dd > max(1, int(0.17 * nd(target))) or nd(tail) > nd(target) + target.count(
            "±"
        ):
            continue
        if nd(tail) > nd(target) and tail.count("±") >= target.count("±"):
            continue
        penalty = LE.distance(tail, target) + dd * 2
        opts.append((penalty, m.start()))
    if opts:
        penalty, k = min(opts)
        if penalty <= max(5, 0.46 * len(target)):
            return old[:k] + target
    return old


def local_headers(line, row_line, a):
    # Recover repeated numeric annotations such as (n=...) using uncorrected glyphs.
    if line.count("=") < 2:
        return line
    forms = []
    for span in a[1][row_line.lo, row_line.hi][1]:
        path = choose(span, a[2], row_line.H, 0, row_line.lo, row_line.hi)
        if not path:
            continue
        ids = [k for _, k in path]
        s = "".join(A[a[2][ids].argmax(1)])
        if re.fullmatch(r"\([a-zA-Z1]{1,3}=\d+\)", s):
            forms.append(s)
    slots = list(re.finditer(r"\([A-Za-z1]{1,3}=[a-zA-Z0-9]+\)", line))
    if len(slots) == len(forms) >= 2:
        tag, count = Counter(s.split("=")[0] for s in forms).most_common(1)[0]
        if count >= 2:
            for m, t in reversed(list(zip(slots, forms))):
                line = line[: m.start()] + tag + "=" + t.split("=")[1] + line[m.end() :]
    return line


def raw_alternates(row_line, a):
    """Compare a split numeral with a full-character path through the same ink."""
    out = {}
    for span in a[1][row_line.lo, row_line.hi][1]:
        path = choose(span, a[2], row_line.H, 0, row_line.lo, row_line.hi)
        if not path:
            continue
        ids = [k for _, k in path]
        raw = "".join(A[a[2][ids].argmax(1)])
        digits = "".join(C[j] for j in a[3][ids].argmax(1))
        out[path[0][0][0]] = raw, digits, [box for box, k in path]
    return out


def mend(ls, a):
    # A serif can look like a period. Require actual re-segmentation support
    # and a column with integer peers of the same width.
    anchors = defaultdict(list)
    for i, row_line in enumerate(ls):
        for o in row_line.best():
            if o.s.isdigit():
                anchors[round(o.r / 8)].append((o, i))
    changes = defaultdict(list)
    for i, row_line in enumerate(ls):
        paths = None
        for o in row_line.best():
            if not re.fullmatch(r"\d+\(\)|\d+\.\d+", o.s):
                continue
            if "." in o.s and not any(
                (o.geom[j][0] - o.geom[j - 1][2]) < 1
                for j, c in enumerate(o.s)
                if c == "." and j < len(o.geom)
            ):
                continue
            if paths is None:
                paths = raw_alternates(row_line, a)
            if o.x not in paths:
                continue
            raw, seq, boxes = paths[o.x]
            if not seq.isdigit():
                continue
            if o.s.endswith("()"):
                if seq != o.s[:-2] + "0":
                    continue
            else:
                if seq != o.s.replace(".", ""):
                    continue
                targets = [
                    q.s
                    for u in range(round(o.r / 8) - 1, round(o.r / 8) + 2)
                    for q, j in anchors[u]
                    if i != j
                    and abs(q.r - o.r) < 0.36 * row_line.H
                    and abs(q.x - o.x) < 0.36 * row_line.H
                ]
                if sum(len(s) == len(seq) for s in targets) < 3:
                    continue
            changes[i].append((o.s, seq))
            o.s = seq
            o.geom = boxes
    return changes


def dense_rows(ls, fixes):
    """Infer a numeric row schema from repeated physical columns, with field gaps."""
    rows = {}
    shapes = defaultdict(list)
    pure = re.compile(r"(?:[+-]?\d+(?:[.,]\d+)*|\.\d+)(?: ?± ?\d+(?:[.,]\d+)*)?")
    for i, row_line in enumerate(ls):
        spans = line_fields(row_line, i, fixes)
        if len(spans) < 4:
            continue
        if sum(nd(o.s) for o in row_line.best()) < 0.64 * len(
            row_line.line().replace(" ", "")
        ):
            continue
        if sum(c.isalpha() for c in row_line.line()) >= 2:
            continue
        if any(not pure.fullmatch(s) for s, h, p in spans):
            continue
        if sum(h for s, h, p in spans) < 3:
            continue
        fmt = tuple(re.sub(r"\d+", "#", s) for s, h, p in spans)
        line = " ".join(s for s, h, p in spans)
        key = len(spans), round(row_line.best()[-1].r / 30)
        shapes[key].append((i, fmt, line))
    for stack in shapes.values():
        for i, fmt, line in stack:
            matches = sum(
                i != j and sum(a == b for a, b in zip(fmt, t)) >= 0.66 * len(fmt)
                for j, t, s in stack
            )
            if matches >= 2:
                rows[i] = line
    return rows


def dense_merge(line, candidate):
    if not candidate or candidate == line or re.match(r"^[a-zA-Z] ", line):
        return line

    def digit(s):
        return re.sub(r"\D", "", s)

    a = digit(line)
    b = digit(candidate)
    if len(b) < len(a) - 1 or LE.distance(a, b) > max(1, 0.12 * len(b)):
        return line
    if candidate.count("±") < line.count("±"):
        return line
    if line.count(":") or is_kr.search(line) or "%" in line:
        return line
    if a == b or nd(candidate) > nd(line) or candidate.count("±") > line.count("±"):
        return candidate
    return line


def refine(text, a, ls, info, policy=FIXED):
    ink = a[4][0]
    repairs = mend(ls, a)
    marks = gather(ls, ink)
    fixes, stats = learn(marks, policy)
    dense = dense_rows(ls, fixes)
    zeros = zero_votes(ls, ink)
    out = text.splitlines()
    changed = 0
    for i, j in align(out, [row_line.line() for row_line in ls]):
        if i is None or j is None:
            continue
        row_line = ls[j]
        line = out[i]
        spans = line_fields(row_line, j, fixes)
        line = numeric_suffix(line, spans)
        line = dense_merge(line, dense.get(j))
        for src, dst in repairs[j]:
            if line.count(src) == 1:
                line = re.sub(
                    r"(?<![0-9.])" + re.escape(src) + r"(?![.0-9])", dst, line
                )
        for s, h, p in spans:
            if not h:
                continue
            if s.startswith("±") and nd(s) >= 2:
                # Repair only a unique value, avoiding ambiguous duplicate columns.
                k = line.find("+" + s[1:])
                if k >= 0 and s not in line and line.count("+" + s[1:]) == 1:
                    line = line[:k] + "±" + line[k + 1 :]
            if not p and re.fullmatch(r"\d+[.,]\d+", s):
                alt = s.translate(str.maketrans(".,", ",."))
                if line.count(alt) == 1 and s not in line:
                    line = re.sub(
                        r"(?<![\d.,])" + re.escape(alt) + r"(?![\d.,])", s, line
                    )
        for src, dst in zeros[j]:
            if line.count(src) == 1:
                line = line.replace(src, dst)
        line = local_headers(line, row_line, a)
        if line != out[i]:
            changed += 1
        out[i] = line
    info.update(stats, adjusted_lines=changed)
    return "\n".join(out)


# Row combination from v8/gridocr.py, sharing solved paths with refine().
def combine_rows(old, a, ls, meta):
    raw = old.splitlines()
    _, groups, _, _, (_, _, rules, H, angle) = a

    if not ls:
        return old
    words = context(ls, rules)
    vertical = [(x, y, w, h) for x, y, w, h, t in rules if t and h >= 3 * H and x > 5]

    def ruled(row_line):
        return (
            sum(
                y - 2 <= 0.5 * (row_line.lo + row_line.hi) <= y + h + 2
                for x, y, w, h in vertical
            )
            >= 3
        )

    mono = "pitch" in meta or "block_pitch" in meta

    def isgrid(row_line):
        return ruled(row_line) and row_line.H > 11

    gridrows = [
        isgrid(row_line)
        and (
            not mono
            or "±" in s
            or abs(row_line.H / max(1, meta.get("pitch", 0)) - 1.45) < 0.105
            and (s.count(".") >= 3 and ":" not in s or nd(s) < 6)
        )
        for row_line, s in zip(ls, words)
    ]
    if mono and not any("±" in s and nd(s) >= 4 for s in words):
        gridrows = [False] * len(ls)
    mapping = align(raw, words)
    result = []
    changes = 0
    for k, (i, j) in enumerate(mapping):
        if j is None:
            if len(raw[i]) <= 3 and any(
                t is not None and gridrows[t] for _, t in mapping[max(0, k - 2) : k + 3]
            ):
                continue
            result.append(raw[i])
            continue
        s = words[j]
        if i is None:
            if gridrows[j] and (nd(s) > 2 or len(s) > 5):
                result.append(s)
            continue
        z = combine_text(raw[i], s, ls[j], a, gridrows[j], mono)
        if z != raw[i]:
            changes += 1
        if z:
            result.append(z)
    meta.update(
        grid_rows=sum(gridrows),
        lines=len(ls),
        alternatives=len(groups),
        changed=changes,
        angle=round(angle, 2),
    )
    return "\n".join(result)
