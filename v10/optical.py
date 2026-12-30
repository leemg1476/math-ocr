"""Compatibility boundary for the existing glyph indexes and Hangul decoder."""

from dataclasses import dataclass

import backend  # noqa: F401

# isort: split
import cv2
import numpy as np
from adaptive import Adaptive
from digits import C, Numerals
from distributions import modes
from PIL import ImageFont
from roman import CH, Index, parse
from vocabulary import Vocab


def paths(spans, values, center, height):
    """Maximize optical support over the cut lattice, charging for severed ink."""
    for n, edges in spans:
        score = np.full(n + 1, -np.inf)
        score[0] = 0.0
        back = {}
        for i, j, box, cut, _, k in edges:
            width = (box[2] - box[0]) / height
            trial = score[i] + (values[k] - center - cut) * (1 + width)
            if trial > score[j]:
                score[j] = trial
                back[j] = (i, box, k)
        path = []
        while n in back:
            n, box, k = back[n]
            path.append((box, k))
        if path and n == 0:
            yield path[::-1]


ALPHABET = CH + "".join(c for c in C if c not in CH)
CHARACTERS = np.array(list(ALPHABET))
NUM = np.array([ALPHABET.index(c) for c in C])
DIGITS = NUM[:10]
PUNCT = np.array([not c.isalnum() for c in ALPHABET])
UPPER = np.arange(26)
LOWER = UPPER + 26


def font_geometry():
    """Estimate cap-normalized width, height, and descent priors from local fonts."""
    samples = []
    for face in (
        "arial.ttf",
        "times.ttf",
        "cour.ttf",
        "calibri.ttf",
        "malgun.ttf",
        "batang.ttc",
        "gulim.ttc",
        "consola.ttf",
    ):
        try:
            f = ImageFont.truetype(face, 64)
        except OSError:
            continue

        def measure(c):
            bitmap, offset = f.getmask2(c, anchor="ls")
            bounds = bitmap.getbbox()
            if not bounds:
                return [np.nan] * 3
            x, y, r, b = bounds
            return [r - x, b - y, b + offset[1]]

        cap = measure("8")[1]
        samples.append(np.asarray([measure(c) for c in ALPHABET]) / cap)
    if not samples:
        raise RuntimeError("Install a supported Latin font. See v10/README.md.")
    samples = np.array(samples)
    return np.nanmedian(samples, axis=0), np.nanvar(samples, axis=0)


@dataclass
class Run:
    row: int
    cap: float
    boxes: list
    raw: np.ndarray
    numbers: np.ndarray
    base: float

    @property
    def x(self):
        return self.boxes[0][0]

    @property
    def right(self):
        return self.boxes[-1][2]


class Optics:
    """Persistent immutable resources. All fitted measurements are page-local."""

    def __init__(self, prior=True):
        self.index = Index()
        self.digits = Numerals()
        self.vocab = Vocab() if prior else None
        self.korean = Adaptive(prior=prior)
        self.centers, self.variance = font_geometry()

    def extract(self, page, pitch):
        raw = (
            page.ink,
            page.mask,
            [(y, b, [(x, r) for x, _, r, _ in boxes]) for y, b, boxes, _ in page.rows],
        )
        _, rows, scores = parse(self.index, raw, pitch)
        if not len(scores):
            return []
        probability = scores.max(1)
        split = modes(probability)
        # Uniform typewriter cells have only one path. Otherwise each new cell
        # must beat the midpoint between populations of overlapping candidate boxes.
        cost = split.boundary if split else np.median(probability)
        tokens = []
        tiles = []
        for i, ((y, b, _, height), spans) in enumerate(rows):
            segments = list(paths(spans, probability, cost, height))
            bottom = [
                t
                for path in segments
                for (_, s, _, t), _ in path
                if t - s >= height / 2
            ]
            base = np.median(bottom) if bottom else b
            for path in segments:
                if not path:
                    continue
                boxes, ids = zip(*path)
                for x, s, r, t in boxes:
                    tiles.append(cv2.resize(page.ink[s:t, x:r], (18, 18)))
                tokens.append((i, height, list(boxes), scores[list(ids)], base))
        numbers = self.digits.compare(tiles)
        result = []
        k = 0
        for i, h, boxes, visual, base in tokens:
            result.append(
                Run(i, h, boxes, visual, numbers[k : k + len(boxes)], float(base))
            )
            k += len(boxes)
        return result
