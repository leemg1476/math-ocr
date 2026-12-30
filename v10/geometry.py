"""Estimate the physical units of a scan before classifying characters."""

from dataclasses import dataclass

import cv2
import numpy as np
from distributions import modes


def spans(active):
    a = np.flatnonzero(np.diff(np.r_[0, active, 0]))
    return [(int(i), int(j)) for i, j in a.reshape(-1, 2)]


def deskew(gray):
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    y, x = np.nonzero(mask)
    if not len(x):
        return 255 - gray, mask, 0.0
    height, width = gray.shape
    step = max(1, len(x) // 65536)
    x, y = x[::step], y[::step]

    def strength(a):
        u = np.rint(y - x * np.tan(np.radians(a))).astype(int)
        hist = np.bincount(u - u.min())
        smooth = hist[1:] + hist[:-1]
        return smooth @ smooth

    # Search domain in degrees, then use subpixel displacement at the page edge.
    angles = np.linspace(-3, 3, 25)
    angle = max(angles, key=strength)
    fine = np.linspace(angle - 0.25, angle + 0.25, 9)
    angle = float(max([0.0, *fine], key=strength))
    if angle:
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
        gray = cv2.warpAffine(gray, transform, (width, height), borderValue=255)
        _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return 255 - gray, mask, angle


@dataclass
class Page:
    ink: np.ndarray
    mask: np.ndarray
    rows: list
    height: float
    stroke: float
    rules: list
    angle: float


def rule_mask(mask, height, stroke):
    """Long axis-aligned components stand out from within-letter runs."""
    result = np.zeros_like(mask)
    rules = []
    for vertical in (False, True):
        src = np.ascontiguousarray(mask.T if vertical else mask)
        thick = max(1, round(stroke))
        connected = cv2.morphologyEx(
            src, cv2.MORPH_CLOSE, np.ones((1, thick), np.uint8)
        )
        limit = max(2, round(height * 2))
        lines = cv2.morphologyEx(
            connected, cv2.MORPH_OPEN, np.ones((1, limit), np.uint8)
        )
        _, index, stats, _ = cv2.connectedComponentsWithStats(lines)
        keep = np.zeros(len(stats), np.uint8)
        for j, (x, y, w, h, _) in enumerate(stats[1:], 1):
            if h <= stroke * 2 and w >= limit:
                keep[j] = 1
                if vertical:
                    rules.append(int(y + h // 2))
        removed = cv2.dilate(keep[index], np.ones((2 * thick + 1, 1), np.uint8))
        result |= removed.T if vertical else removed
    return result, sorted(rules)


def row_ranges(mask, height, stroke):
    """Determine bands by ink density, then split merged lines at projection minima."""
    hist = mask.sum(1)
    if not hist.any():
        return []
    span = max(1, round(height))
    peaks = cv2.dilate(hist.astype("f")[:, None], np.ones((span, 1), np.uint8)).ravel()
    density = hist / np.maximum(1, peaks)
    levels = modes(np.sqrt(density))
    cutoff = levels.low if levels else 0.0
    raw = spans(density > cutoff**2)
    rows = []
    for lo, hi in raw:
        if (
            rows
            and lo - rows[-1][1] <= stroke
            and min(hi - lo, rows[-1][1] - rows[-1][0]) < height / 2
        ):
            rows[-1] = (rows[-1][0], hi)
        else:
            rows.append((lo, hi))
    widths = [b - a for a, b in rows]
    if not widths:
        return []
    result = []
    for i, (a, b) in enumerate(rows):
        if b - a < max(1, height / 2) or hist[a:b].sum() < height:
            continue
        lo = max(0, a - round(stroke), (a + rows[i - 1][1]) // 2 if i else 0)
        hi = min(
            len(hist),
            b + round(stroke),
            (b + rows[i + 1][0]) // 2 if i + 1 < len(rows) else len(hist),
        )
        edges = [lo, hi]
        if b - a > max(height + 2 * stroke, height * 1.5):
            for j in sorted(range(a + span // 2, b - span // 2), key=lambda k: hist[k]):
                if (
                    min(abs(j - e) for e in edges) >= height * 0.75
                    and levels
                    and density[j] < levels.boundary**2
                ):
                    edges.append(j)
        edges.sort()
        result.extend(zip(edges, edges[1:]))
    return result


def analyze(gray):
    ink, mask, angle = deskew(gray)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    body = stats[1:]
    body = body[body[:, cv2.CC_STAT_AREA] > 1]
    if not len(body):
        return None
    widths, heights, areas = body[:, 2:].T
    # Rectangle hydraulic radius, bounded by the raster unit.
    stroke = max(1.0, float(np.median(areas / (widths + heights))))
    height = max(stroke, float(np.quantile(heights, 0.75)))
    erased, rules = rule_mask(mask, height, stroke)
    mask[erased != 0] = 0
    _, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, 4] >= max(1, round(stroke))
    keep[0] = False
    mask = keep[cc]
    kernel = np.ones((3, 3), np.uint8)
    ink *= cv2.dilate(mask.astype(np.uint8), kernel)
    rows = []
    for lo, hi in row_ranges(mask, height, stroke):
        boxes = []
        for x, r in spans(mask[lo:hi].any(0)):
            y = np.flatnonzero(mask[lo:hi, x:r].any(1))
            if len(y):
                boxes.append((x, int(lo + y[0]), r, int(lo + y[-1] + 1)))
        if boxes:
            cap = float(np.quantile([b - y for _, y, _, b in boxes], 0.8))
            rows.append((lo, hi, boxes, max(stroke, cap)))
    if rows and rules:
        densities = np.array([mask[a:b].sum(1).max() for a, b, _, _ in rows])
        limit = modes(np.log1p(densities))
        if limit:
            # Very sparse bands crossed by rulings can be fragments of the rules.
            rows = [
                row
                for row, d in zip(rows, densities)
                if d > min(len(rules) * stroke, np.expm1(limit.boundary))
            ]
    return Page(ink, mask, rows, height, stroke, rules, angle)
