"""Named geometric priors and optional within-page calibration. Distances use glyph heights, row_radius counts rows, and consensus, shape and bar cutoffs are ratios."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class ColumnPolicy:
    # Original v9.2 values, retained for exact reproduction and sparse-page fallback.
    sign_width: float = 0.83
    decimal_width: float = 0.62
    min_height_ratio: float = 0.75
    max_height_ratio: float = 1.32
    row_radius: int = 22
    decimal_consensus: float = 0.70
    decimal_similarity: float = 0.58
    max_descent_delta: float = 0.18
    lower_bar: float = 0.53
    sign_consensus: float = 0.60
    sign_similarity: float = 0.47
    faint_bar: float = 0.32
    prefix_bar: float = 0.46
    left_space: float = 0.28
    right_space: float = 0.24
    padding: float = 0.39
    padded_gap: float = 0.35


FIXED = ColumnPolicy()


def split_modes(values):
    """Two-level least squares with BIC selection; return None for one mode."""
    x = np.sort(np.asarray(values, dtype=np.float64))
    n = len(x)
    if n < 4 or np.ptp(x) == 0:
        return None
    total = np.sum((x - x.mean()) ** 2)
    cs = x.cumsum()
    splits = np.arange(2, n - 1)
    left = cs[splits - 1]
    cost = np.sum(x * x) - left**2 / splits - (cs[-1] - left) ** 2 / (n - splits)
    cost[x[splits - 1] == x[splits]] = np.inf
    j = int(cost.argmin())
    # Charge one extra level and a split point. Do not force a split.
    if cost[j] >= total * np.exp(-2 * np.log(n) / n):
        return None
    k = int(splits[j])
    return float((x[k - 1] + x[k]) / 2)


def calibrate(marks):
    """Derive column jitter, spacing, and bar strength using this image only."""
    changes = {}
    for role, key in [("sep", "decimal_width"), ("between", "sign_width")]:
        group = [m for m in marks if m.role == role]
        offsets = []
        for m in group:
            near = [abs(m.pos - z.pos) / m.h for z in group if z.row != m.row]
            if near:
                offsets.append(min(near))
        if len(offsets) >= 4:
            q1, q3 = np.quantile(offsets, [0.25, 0.75])
            # Tukey fence plus one-pixel quantisation; bound by a glyph width.
            changes[key] = min(
                1.0, float(q3 + 1.5 * (q3 - q1) + 1 / np.median([m.h for m in group]))
            )
    signs = [m for m in marks if m.role != "sep"]
    bar = split_modes([m.bar for m in signs])
    if bar is not None:
        changes.update(lower_bar=bar, faint_bar=bar, prefix_bar=bar)
    gap = split_modes([v for m in signs if m.role == "between" for v in m.gap])
    if gap is not None:
        changes.update(left_space=gap, right_space=gap, padding=gap, padded_gap=gap)
    return replace(FIXED, **changes), changes
