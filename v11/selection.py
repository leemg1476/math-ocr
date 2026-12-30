"""Estimate alternative optical distributions, then select a text medoid."""

from collections import defaultdict
from dataclasses import dataclass, replace

import bootstrap  # noqa: F401

# isort: split
import numpy as np
from classify import classify
from distributions import period
from flow import compose, refine_columns
from optical import ALPHABET
from rapidfuzz.distance import Levenshtein

LABELS = {c: i for i, c in enumerate(ALPHABET)}


@dataclass(frozen=True)
class Hypothesis:
    text: str
    distribution: str
    pitch: float
    confidence: float


def confidence(tokens):
    """Geometric mean of normalized support for the actual decoded glyphs."""
    losses = []
    for token in tokens:
        selected = np.array([LABELS[c] for c in token.text])
        scores = token.scores
        losses.extend(
            np.logaddexp.reduce(
                scores - scores[np.arange(len(selected)), selected, None], axis=1
            )
        )
    return float(np.exp(-np.mean(losses)))


def medoid(variants):
    """Maximize agreement with all estimates, weighted by their visual support."""
    if not variants:
        raise ValueError("No optical hypothesis")

    def agreement(x):
        return sum(
            y.confidence * Levenshtein.normalized_similarity(x.text, y.text)
            for y in variants
        )

    return max(variants, key=lambda x: (agreement(x), x.confidence))


def read_runs(runs, optics, page, pitch, name, candidates, active):
    tokens, stats = classify(runs, optics, page.stroke)
    if not tokens:
        return
    votes = refine_columns(tokens, page.stroke)
    lines, gap = compose(tokens, page, pitch)
    groups = defaultdict(list)
    for t in tokens:
        groups[t.row].append(t)
    for (i, row), text in zip(groups.items(), lines, strict=True):
        candidates[i].append(Hypothesis(text, name, pitch, confidence(row)))
    active.append(
        dict(name=name, pitch=pitch, gap=gap, rows=list(groups), **stats, **votes)
    )


def infer(page, optics, populations):
    candidates = defaultdict(list)
    active = []
    whole = list(range(len(page.rows)))
    pitch = period(page.rows)
    regional = {tuple(ids): period([page.rows[j] for j in ids]) for ids in populations}
    # Reuse identical lattices. Population fits share the optics, not the local prior.
    for step in dict.fromkeys([0.0, pitch]):
        runs = optics.extract(page, step)
        read_runs(runs, optics, page, step, "page", candidates, active)
        by_line = defaultdict(list)
        for run in runs:
            by_line[run.row].append(run)
        for i, subset in by_line.items():
            read_runs(subset, optics, page, step, f"row-{i}", candidates, active)
        for k, ids in enumerate(populations):
            if ids == whole or len(ids) == 1:
                continue
            subset = [r for r in runs if r.row in ids]
            read_runs(subset, optics, page, step, f"group-{k}", candidates, active)
    for k, ids in enumerate(populations):
        local = regional[tuple(ids)]
        if local and local != pitch:
            sub = replace(page, rows=[page.rows[j] for j in ids])
            runs = optics.extract(sub, local)
            for run in runs:
                run.row = ids[run.row]
            read_runs(runs, optics, page, local, f"local-{k}", candidates, active)
    return candidates, active
