"""Regional inference. No document identifiers or external OCR engines."""

from math import log

import bootstrap  # noqa: F401

# isort: split
import numpy as np
from optical import Optics
from repetition import isolate, restore
from selection import infer, medoid
from zones import detect, populations, trim

# isort: split
from layout import KS, prepare, v4


def syllable_gain(text, stats):
    """Savings against a uniform syllable code, paying for script selection."""
    symbols = [c for c in text if "가" <= c <= "힣"]
    if not symbols:
        return -log(len(text) + 1)
    # A fixed font index is shared between pages. No transcript is learned here.
    if stats is None:
        return log((1 + len(symbols)) / (1 + len(text) - len(symbols)))
    denominator = stats.tot + len(KS)
    return sum(
        log((stats.ct.get(c, 0) + 1) * len(KS) / denominator) for c in symbols
    ) - log(len(text) + 1)


def native_lines(page, reader):
    image = 255 - page.ink
    lines = reader.page(image).splitlines()
    if not lines:
        return {}
    if len(lines) == len(page.rows):
        return dict(enumerate(lines))
    # Recover the y bands used by the legacy syllable decoder. Assign by overlap
    # so a missing row never shifts all subsequent comparisons by one.
    _, mask, bands = prepare(image)
    native = v4.scale_lines(mask, bands)
    mapping = {}
    for (lo, hi, _, _), line in zip(native, lines):
        overlap = [min(b, hi) - max(y, lo) for y, b, _, _ in page.rows]
        row = int(np.argmax(overlap))
        if overlap[row] > 0 and (row not in mapping or overlap[row] > mapping[row][0]):
            mapping[row] = (overlap[row], line)
    return {k: v[1] for k, v in mapping.items()}


class RegionalReader:
    def __init__(self, prior=True):
        self.optics = Optics(prior)
        self.info = {}
        self.control = ""

    def page(self, gray):
        self.info = {}
        self.control = ""
        if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
            raise ValueError("Expected a nonempty uint8 grayscale image")
        if not np.ptp(gray):
            return ""
        clean, bounds = trim(gray)
        page = detect(clean)
        if page is None or not page.rows:
            return ""
        marks = isolate(page, self.optics)
        groups = populations(page.rows)
        candidates, fits = infer(page, self.optics, groups)
        korean = native_lines(page, self.optics.korean)
        lines = []
        pooled = []
        audit = []
        for i, (y, b, _, _) in enumerate(page.rows):
            choices = candidates[i]
            native = korean.get(i, "")
            gain = syllable_gain(native, self.optics.korean.stats)
            chosen = medoid(choices) if choices else None
            use_native = native and (not chosen or gain > 0)
            if not use_native and not chosen:
                continue
            source = "syllable" if use_native else chosen.distribution
            text = native if use_native else chosen.text
            result = restore(text, marks.get(i, []))
            lines.append(result)
            # Counterfactual: retain the same geometry and script decision but
            # always take the page fit (fixed pitch when that model exists).
            baseline = next(
                (c for c in reversed(choices) if c.distribution == "page"), chosen
            )
            pooled.append(
                result if use_native else restore(baseline.text, marks.get(i, []))
            )
            audit.append(
                dict(
                    row=i,
                    top=y,
                    bottom=b,
                    source=source,
                    selected_pitch=None if use_native else chosen.pitch,
                    changed=pooled[-1] != result,
                    estimates=len(choices),
                    distinct=len({c.text for c in choices}),
                    script_gain=gain,
                    repeats=sum(len(m.label) for m in marks.get(i, [])),
                )
            )
        self.control = "\n".join(pooled)
        self.info = dict(
            retained_bounds=bounds,
            height=page.height,
            stroke=page.stroke,
            angle=page.angle,
            verticals=len(page.rules),
            fits=fits,
            regions=audit,
        )
        return "\n".join(lines)
