"""Image-only top level. Only font-derived models survive between calls."""

import runtime  # noqa: F401

# isort: split
import numpy as np
from classify import classify
from distributions import period
from flow import compose, merge, refine_columns
from geometry import analyze
from optical import Optics


class Document:
    def __init__(self, prior=True):
        self.optics = Optics(prior)
        self.info = {}

    def page(self, gray):
        self.info = {}
        if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
            raise ValueError("Expected a nonempty uint8 grayscale image")
        if not np.ptp(gray):
            return ""
        page = analyze(gray)
        if not page or not page.rows:
            return ""
        pitch = period(page.rows)
        runs = self.optics.extract(page, pitch)
        tokens, stats = classify(runs, self.optics, page.stroke)
        stats.update(refine_columns(tokens, page.stroke))
        lines, space = compose(tokens, page, pitch)
        native = [] if pitch else self.optics.korean.page(gray).splitlines()
        result = merge(native, lines)
        self.info = dict(
            stats,
            angle=page.angle,
            stroke=page.stroke,
            height=page.height,
            pitch=pitch,
            gap=space,
            verticals=len(page.rules),
            latin_rows=len(lines),
            mixed_rows=len(native),
        )
        return "\n".join(result)
