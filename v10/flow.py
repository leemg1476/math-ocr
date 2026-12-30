"""Column consensus, whitespace and alignment with the syllable stream."""

from collections import Counter, defaultdict

import numpy as np
from distributions import gap_cutoff, modes
from optical import ALPHABET

SEPARATORS = (".,:", "+±-")


def hangul(s):
    return sum("가" <= c <= "힣" for c in s)


def refine_columns(tokens, stroke):
    """Leave the current row out of the votes. Compare glyph likelihood plus log prior."""
    points = defaultdict(list)
    for token in tokens:
        for i, c in enumerate(token.text):
            if not token.numeric:
                continue
            for family in SEPARATORS:
                if c in family:
                    x, _, r, _ = token.boxes[i]
                    suffix = token.text[i + 1 :]
                    tail = next(
                        (j for j, s in enumerate(suffix) if not s.isdigit()),
                        len(suffix),
                    )
                    points[family, tail if family == ".,:" else None].append(
                        ((x + r) / 2, token, i, c)
                    )
    edits = 0
    count = 0
    for (chars, _), marks in points.items():
        marks.sort(key=lambda m: m[0])
        distances = np.diff([m[0] for m in marks])
        fit = modes(np.log1p(distances))
        radius = max(stroke, np.expm1(fit.low) if fit else stroke)
        by_row = defaultdict(Counter)
        for _, token, _, symbol in marks:
            by_row[token.row][symbol] += 1
        global_votes = Counter(m[3] for m in marks)
        groups = []
        for item in marks:
            if not groups or item[0] - groups[-1][0][0] > 2 * radius:
                groups.append([])
            groups[-1].append(item)
        for group in groups:
            if len({t.row for _, t, _, _ in group}) < 2:
                continue
            count += 1
            for _, t, i, c in group:
                peers = Counter(k for _, v, _, k in group if v.row != t.row)

                # Hierarchical smoothing between a column and separators with
                # the same suffix length elsewhere on the page.
                def evidence(k):
                    outside = global_votes[k] - peers[k] - by_row[t.row][k]
                    return (
                        t.scores[i, ALPHABET.index(k)]
                        + np.log1p(peers[k])
                        + np.log1p(outside)
                    )

                best = max(chars, key=evidence)
                if best != c:
                    t.text = t.text[:i] + best + t.text[i + 1 :]
                    edits += 1
    return {"columns": count, "symbol_changes": edits}


def compose(tokens, page, pitch):
    inside = []
    outside = []
    lines = defaultdict(list)
    for t in tokens:
        inside.extend(
            (r[0] - left[2]) / t.cap
            for left, r in zip(t.boxes, t.boxes[1:])
            if r[0] > left[2]
        )
        if lines[t.row]:
            outside.append((t.left - lines[t.row][-1].right) / t.cap)
        lines[t.row].append(t)
    # The lattice already splits at visible whitespace. Learn the remaining
    # gap classes on these boundaries rather than within every word.
    boundary_fit = modes(np.log(outside)) if outside and min(outside) > 0 else None
    cutoff = (
        float(np.exp(boundary_fit.boundary))
        if boundary_fit
        else gap_cutoff(inside + outside)
    )

    out = []
    for row in lines.values():
        parts = []
        prev = None
        for t in row:
            if prev is not None:
                gap = t.left - prev.right
                boundary = pitch if pitch else (cutoff * t.cap if cutoff else 0)
                crosses = any(prev.right <= x <= t.left for x in page.rules)
                part = prev.text[-1] in ".,:" or t.text[0] in ".,:"
                compatible = part and (
                    prev.numeric
                    and t.text[0].isdigit()
                    or t.numeric
                    and prev.text[-1].isdigit()
                    or prev.text[-1] == t.text[0]
                )
                # Across lexical units retain the optical separation. Small gaps
                # around a separator can be part of a single measured quantity.
                if crosses or not compatible or gap > boundary:
                    parts.append(" ")
            parts.append(t.text)
            prev = t
        out.append("".join(parts))
    return out, cutoff


def merge(korean, latin):
    """Choose scripts from observed Hangul proportions. No literal string rewrites."""
    if not korean:
        return latin
    ratios = [hangul(s) / max(1, len(s.replace(" ", ""))) for s in korean]
    fit = modes(ratios)
    boundary = fit.boundary if fit else 0.5
    if max(ratios, default=0) < 0.5 and sum(map(hangul, korean)) < len(korean):
        return latin
    if len(korean) != len(latin):
        return korean if np.mean(ratios) > boundary else latin
    majority = np.median(ratios) > boundary
    return [
        kr if ratio > boundary or (hangul(kr) > 1 and majority) else en
        for kr, en, ratio in zip(korean, latin, ratios)
    ]
