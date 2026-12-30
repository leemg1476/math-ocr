"""Fit shape likelihoods, then infer text and numeric runs from a single scan."""

from dataclasses import dataclass

import numpy as np
from distributions import modes
from optical import ALPHABET, CHARACTERS, DIGITS, LOWER, NUM, UPPER


@dataclass
class Token:
    row: int
    boxes: list
    cap: float
    text: str
    scores: np.ndarray
    numeric: bool

    @property
    def left(self):
        return self.boxes[0][0]

    @property
    def right(self):
        return self.boxes[-1][2]


def observation(run):
    left, y, r, b = np.asarray(run.boxes).T
    return np.column_stack((r - left, b - y, b - run.base)) / run.cap


def visual(run):
    # Fuse responses only where both template indexes know this class.
    combined = np.full((len(run.boxes), len(ALPHABET)), -np.inf)
    combined[:, : run.raw.shape[1]] = run.raw
    overlap = np.isfinite(combined[:, NUM])
    combined[:, NUM] = np.where(
        overlap, (run.numbers + combined[:, NUM]) / 2, run.numbers
    )
    return combined


def uncertainty(scores):
    best = np.partition(scores, -2, axis=1)[:, -2:]
    margin = best[:, 1] - best[:, 0]
    return float(np.median(margin[margin > 0])) if np.any(margin > 0) else 1.0


def shape_cost(x, mean, var, noise):
    residual = x[:, None, :] - mean
    # Heavy tails tolerate a damaged or touching glyph.
    return np.log1p(residual**2 / (var + noise[:, None, None] ** 2)).sum(axis=2) / 2


def fit(runs, resources, stroke):
    x = np.concatenate([observation(r) for r in runs])
    scores = np.concatenate([visual(r) for r in runs])
    noise = np.concatenate(
        [np.full(len(r.boxes), max(1, stroke) / r.cap) for r in runs]
    )
    scale = uncertainty(scores)
    initial = scores / scale - shape_cost(
        x, resources.centers, resources.variance, noise
    )
    top = initial.argmax(1)
    best = np.partition(initial, -2, axis=1)[:, -2:]
    margin = best[:, 1] - best[:, 0]
    split = modes(margin)
    confident = margin >= (split.boundary if split else np.median(margin))
    mean = resources.centers.copy()
    var = resources.variance.copy()
    used = 0
    for k in np.unique(top[confident]):
        points = x[(top == k) & confident]
        if len(points) < 2:
            continue
        center = np.median(points, axis=0)
        local_var = np.median((points - center) ** 2, axis=0)
        # Add one font prior observation. A rare symbol cannot erase its prior.
        mean[k] = (mean[k] + len(points) * center) / (len(points) + 1)
        var[k] = (var[k] + len(points) * local_var) / (len(points) + 1)
        used += 1
    posterior = scores / scale - shape_cost(x, mean, var, noise)
    return posterior, {"score_scale": scale, "fitted_shapes": used}


def letter_word(matrix, vocab):
    # Joint case choice rather than a list of character substitutions.
    capital = matrix[:, UPPER]
    lower = matrix[:, LOWER]
    styles = [lower, capital, np.vstack([capital[0], lower[1:]])]
    selected = max(range(len(styles)), key=lambda k: float(styles[k].max(1).sum()))
    values = styles[selected]
    letters = values.argmax(1)
    if vocab is not None:
        proposal = vocab.nearest(values)
        if proposal is not None:
            alt, _ = proposal
            loss = values.max(1) - values[np.arange(len(alt)), alt]
            # Code length of the alternative spelling relative to unconstrained letters.
            savings = len(alt) * np.log(26) - np.log(len(vocab.index[len(alt)][0]))
            if loss.sum() <= savings and loss.max() <= np.log(26):
                letters = alt
    word = "".join(CHARACTERS[letters])
    return (word.lower(), word, word.capitalize())[selected]


def decode(run, matrix, vocab):
    labels = matrix.argmax(1)
    letters = labels < 52
    digits = np.isin(labels, DIGITS)
    # Estimate the prior for each run with symmetric one-count smoothing.
    odds = np.log((1 + digits.sum()) / (1 + letters.sum()))
    numeric = odds > 0
    adjusted = matrix.copy()
    adjusted[:, DIGITS] += odds
    if numeric:
        adjusted[:, NUM] += odds + np.log(len(ALPHABET) / len(NUM))
        # Numeric-run priors cover all digits equally. A letter in a run
        # carries a coding penalty proportional to the evidence for that run.
        adjusted[letters, :52] -= odds
    labels = adjusted.argmax(1)
    chars = CHARACTERS[labels]
    indices = np.flatnonzero(labels < 52)
    if letters.sum() > len(labels) / 2 and not digits.any():
        start, stop = np.flatnonzero(letters)[[0, -1]]
        indices = np.arange(start, stop + 1)
    if not numeric and len(indices) and np.all(np.diff(indices) == 1):
        chars[indices] = list(letter_word(adjusted[indices], vocab))
    return Token(run.row, run.boxes, run.cap, "".join(chars), adjusted, numeric)


def classify(runs, resources, stroke):
    if not runs:
        return [], {}
    scores, info = fit(runs, resources, stroke)
    tokens = []
    start = 0
    for run in runs:
        stop = start + len(run.boxes)
        tokens.append(decode(run, scores[start:stop], resources.vocab))
        start = stop
    return tokens, info
