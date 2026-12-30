"""Suppress statistically isolated islands of scanner dirt at the page boundary."""

import cv2
import numpy as np
from distributions import fence, modes
from geometry import spans


def axis_edges(pos, large, length, width):
    """Only trim a side separated from the body by an empty character-wide bin.

    Test the excess of small components over both the page's robust count
    fence and the maximum fluctuation expected under a Poisson null.
    """
    bins = pos // width
    n = (length + width - 1) // width
    specks = np.bincount(bins, weights=~large, minlength=n)
    letters = np.bincount(bins, weights=large, minlength=n)
    expected = float(np.median(specks) + 1)
    limit = max(fence(specks), expected + np.sqrt(2 * expected * np.log(n)) + np.log(n))
    clean = letters == 0
    left, right = 0, length
    for a, b in spans(clean):
        if a and specks[:a].sum() > letters[:a].sum() and specks[:a].mean() > limit:
            left = a * width
            break
    for a, b in reversed(spans(clean)):
        if b < n and specks[b:].sum() > letters[b:].sum() and specks[b:].mean() > limit:
            right = b * width
            break
    return (left, right) if right > left else (0, length)


def denoise(gray):
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, area = stats[1:].T
    log_area = np.log(area)
    fit = modes(log_area)
    if not fit:
        return gray, None
    large = log_area > fit.boundary
    unit = max(1, round(np.median(h[large])))
    height, width = gray.shape
    left, right = axis_edges(x + w // 2, large, width, unit)
    top, bottom = axis_edges(y + h // 2, large, height, unit)
    if (left, top, right, bottom) == (0, 0, width, height):
        return gray, None
    result = np.full_like(gray, 255)
    result[top:bottom, left:right] = gray[top:bottom, left:right]
    return result, (left, top, right, bottom)
