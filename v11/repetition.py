"""A short run-length code competing with individual symbol segmentations."""

from dataclasses import dataclass
from math import e, lgamma, log, pi

import cv2
import numpy as np
from classify import uncertainty
from distributions import modes
from geometry import spans
from optical import ALPHABET


@dataclass(frozen=True)
class Repeat:
    start: int
    end: int
    label: str
    fraction: float
    attached: bool


def regular(boxes, total):
    """Test lattice residuals against uniform order statistics.

    A period and offset use two parameters. Identifying the interval costs
    log C(total, 2). Raster quantisation adds a uniform pixel's variance.
    """
    n = len(boxes)
    if n <= 2:
        return False
    centers = np.array([(x + r) / 2 for x, _, r, _ in boxes])
    t = np.arange(n) - (n - 1) / 2
    pitch = t @ centers / (t @ t)
    error = centers - centers.mean() - t * pitch
    variance = np.mean(error**2) + 1 / 12
    lattice = n * log(2 * pi * e * variance) / 2 + log(n) + log(total * (total - 1) / 2)
    uniform = n * log(n * pitch) - lgamma(n + 1)
    return lattice < uniform


def repeats(row, optics, ink):
    _, _, boxes, cap = row
    heights = np.array([b - y for x, y, r, b in boxes])
    fit = modes(np.log(heights))
    if not fit:
        return
    small = np.log(heights) < fit.boundary
    widths = np.array([r - x for x, y, r, b in boxes], float)
    for i, j in spans(small):
        motif = boxes[i:j]
        if not regular(motif, len(boxes)):
            continue
        tiles = [cv2.resize(ink[y:b, x:r], (18, 18)) for x, y, r, b in motif]
        scores = optics.index.predict(tiles)
        scale = uncertainty(scores)
        count = scores.shape[1]
        width, height = optics.centers[:count, :2].T
        spread = (optics.variance[:count, :2] / optics.centers[:count, :2] ** 2).sum(1)
        sizes = np.array([(r - x, b - y) for x, y, r, b in motif], float)
        error = np.log(sizes[:, 0] / sizes[:, 1])[:, None] - np.log(width / height)
        variance = spread + (sizes**-2).sum(1)[:, None]
        logits = scores / scale - np.log1p(error**2 / variance)
        best = logits.sum(0).argmax()
        # Regret is measured in observed top-two score gaps. Accept a shared
        # description only when it saves the cost of identifying the interval.
        loss = np.logaddexp.reduce(logits - logits[:, best, None], axis=1).sum()
        n = len(motif)
        code = log(len(boxes) * (len(boxes) - 1) / 2)
        if loss + code >= (n - 1) * log(scores.shape[1]):
            continue
        before, after = widths[:i].sum(), widths[j:].sum()
        if before + after == 0:
            continue
        gap = boxes[i][0] - boxes[i - 1][2] if i else 0
        yield Repeat(
            i,
            j,
            ALPHABET[best] * len(motif),
            float(before / (before + after)),
            bool(gap < np.median(widths[~small])),
        )


def isolate(page, optics):
    """Remove periodic clusters from the pitch and script samples, retaining their text."""
    marks = {}
    for index, row in enumerate(page.rows):
        lo, hi, boxes, cap = row
        selected = list(repeats(row, optics, page.ink))
        if not selected:
            continue
        keep = np.ones(len(boxes), bool)
        for mark in selected:
            keep[mark.start : mark.end] = False
            band = np.s_[lo:hi, boxes[mark.start][0] : boxes[mark.end - 1][2]]
            page.ink[band] = 0
            page.mask[band] = False
        page.rows[index] = (lo, hi, [b for b, k in zip(boxes, keep) if k], cap)
        marks[index] = selected
    return marks


def restore(text, marks):
    for mark in reversed(marks):
        target = mark.fraction * len(text)
        spaces = [i for i, c in enumerate(text) if c.isspace()]
        pos = min(spaces, key=lambda x: abs(x - target), default=round(target))
        left, right = text[:pos].rstrip(), text[pos:].lstrip()
        middle = left + ("" if not left or mark.attached else " ") + mark.label
        text = " ".join(p for p in (middle, right) if p)
    return text
