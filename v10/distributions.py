"""Small-sample statistics used by every layout and transcription pass."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    low: float
    high: float
    boundary: float
    gain: float


def modes(data):
    """Equal-variance two-level least squares versus one level, with BIC.

    Both sides must have enough samples to estimate a variance. Ties cannot
    straddle a boundary. An absent split is an explicit outcome.
    """
    x = np.sort(np.asarray(data, dtype=float))
    n = len(x)
    if n < 4 or x[0] == x[-1]:
        return None
    mid = x.mean()
    x = x - mid
    steps = np.arange(2, n - 1)
    total = x @ x
    sums = x.cumsum()[steps - 1]
    reduction = sums**2 * n / (steps * (n - steps))
    reduction[x[steps - 1] == x[steps]] = 0
    i = int(reduction.argmax())
    ratio = max(np.finfo(float).eps, 1 - reduction[i] / total)
    gain = -n * np.log(ratio) - 2 * np.log(n)
    if gain <= 0:
        return None
    k = steps[i]
    lo = float(mid + sums[i] / k)
    hi = float(mid - sums[i] / (n - k))
    return Split(lo, hi, (lo + hi) / 2, float(gain))


def fence(values):
    """Upper Tukey inner fence. Used only with observations of the same unit."""
    q1, q3 = np.quantile(values, [0.25, 0.75])
    return float(q3 + 1.5 * (q3 - q1))


def gap_cutoff(values):
    """Fit character versus word gaps after censoring distant table columns."""
    x = np.asarray(values, dtype=float)
    x = x[x > 0]
    if not x.size:
        return None
    z = np.log(x)
    regular = z[z <= fence(z)]
    split = modes(regular)
    if split is None:
        return float(np.exp(fence(z)))
    return float(np.exp(split.boundary))


def period(groups):
    """Select a fixed typewriter advance by circular concentration and a null model."""
    if not groups:
        return 0.0
    height = float(np.median([g[-1] for g in groups]))
    diffs = np.concatenate(
        [np.diff([(x + r) / 2 for x, _, r, _ in row]) for _, _, row, _ in groups]
    )
    if not diffs.size:
        return 0.0
    # Search advances resolvable at this glyph size. Compare the phase jitter
    # to quantisation by the physical stroke width estimated from the page.
    steps = np.linspace(height / 2, height, max(2, round(height * 10)))
    scores = np.cos(2 * np.pi * diffs[:, None] / steps).mean(0)
    i = int(np.argmax(scores))
    best = float(steps[i])
    error = np.abs(diffs / best - np.rint(diffs / best))
    if len(diffs) * scores[i] ** 2 <= np.log(len(steps) * len(diffs)) or scores[i] <= 0:
        return 0.0
    # The median offset must fit within one pixel or one blank column.
    residual = np.median(error) * best
    return best if residual <= 1.0 else 0.0
