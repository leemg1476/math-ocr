"""Separate scanner margins, rulings and groups of similar text lines."""

from collections import defaultdict

import bootstrap  # noqa: F401

# isort: split
import cv2
import numpy as np
from distributions import fence, modes
from geometry import Page, deskew, row_ranges, spans
from margins import denoise


def trim(gray):
    """Treat the old margin proposal as a hypothesis about two populations."""
    cleaned, bounds = denoise(gray)
    if not bounds:
        return gray, None
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    x, y = centers[1:].T
    left, t, r, b = bounds
    inside = (left <= x) & (x < r) & (t <= y) & (y < b)
    sizes = np.log(stats[1:, cv2.CC_STAT_AREA])
    fit = modes(sizes)
    if fit and inside.any() and not inside.all():
        # Accept only if typical interior and exterior belong to distinct modes.
        if np.median(sizes[~inside]) < fit.boundary < np.median(sizes[inside]):
            return cleaned, bounds
    return gray, None


def ruling_mask(mask, width, height, stroke):
    """Fit the upper tail of component spans, then test runs in each axis."""
    # A ruling must span more than the observed envelope of normal glyphs.
    limit = max(1, int(np.ceil(fence(width + height))))
    result = np.zeros_like(mask)
    verticals = []
    for transpose in (False, True):
        src = np.ascontiguousarray(mask.T if transpose else mask)
        if limit >= src.shape[1]:
            continue
        radius = round(stroke)
        kernel = np.ones((1, 2 * (limit // 2) + 1), np.uint8)
        opened = cv2.morphologyEx(src, cv2.MORPH_OPEN, kernel)
        if transpose:
            verticals = [(a + b) // 2 for a, b in spans(opened.any(axis=1))]
        spread = cv2.dilate(opened, np.ones((2 * radius + 1, 1), np.uint8))
        result |= spread.T if transpose else spread
    return result, verticals


def detect(gray):
    ink, mask, angle = deskew(gray)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if not len(stats[1:]):
        return None
    w, h, area = stats[1:, 2:].T
    ordinary = w + h <= fence(w + h)
    fit = modes(np.log(area[ordinary]))
    body = ordinary & (np.log(area) > fit.boundary) if fit else ordinary
    stroke = max(1.0, float(np.median((area / (w + h))[body])))
    # Use the upper median height (v10's upper quartile) to keep descenders
    # attached when a mix of x-height and cap-height boxes is present.
    heights = np.sort(h[body])
    height = float(np.median(heights[len(heights) // 2 :]))
    removed, rules = ruling_mask(mask, w[body], h[body], stroke)
    mask[removed != 0] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= round(stroke)
    keep[0] = False
    mask = keep[labels]
    ink *= cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    rows = []
    for lo, hi in row_ranges(mask, height, stroke):
        boxes = []
        for x, r in spans(mask[lo:hi].any(0)):
            y = np.flatnonzero(mask[lo:hi, x:r].any(1))
            if y.size:
                boxes.append((x, int(lo + y[0]), r, int(lo + y[-1] + 1)))
        if boxes:
            sizes = np.array([b - y for _, y, _, b in boxes])
            local = modes(np.log(sizes))
            large = sizes[np.log(sizes) > local.boundary] if local else sizes
            rows.append((lo, hi, boxes, float(np.median(large))))
    return Page(ink, mask, rows, height, stroke, rules, angle)


def populations(rows):
    """Cross the fitted size and density populations. Each row is one region."""
    groups = defaultdict(list)
    heights = np.log([r[-1] for r in rows])
    density = np.array(
        [len(boxes) * cap / (boxes[-1][2] - boxes[0][0]) for _, _, boxes, cap in rows]
    )
    sizes = modes(heights)
    packing = modes(np.log(density))
    for i, value in enumerate(heights):
        key = (
            bool(sizes and value > sizes.boundary),
            bool(packing and np.log(density[i]) > packing.boundary),
        )
        groups[key].append(i)
    return list(groups.values())
