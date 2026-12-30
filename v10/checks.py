"""Regression tests with no downloads, benchmark images or reference files."""

import hashlib
import json
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from audit import inspect
from bench import ROOT, cases
from classify import Token
from distributions import gap_cutoff, modes, period
from document import Document
from flow import compose, refine_columns
from geometry import analyze, spans
from optical import ALPHABET, paths
from replay import InferenceGuard


def token(row, text, start=0):
    boxes = [(start + 10 * i, 0, start + 10 * i + 8, 14) for i in range(len(text))]
    scores = np.zeros((len(text), len(ALPHABET)))
    for i, key in enumerate(text):
        scores[i, ALPHABET.index(key)] = 0.25
    return Token(row, boxes, 14, text, scores, True)


class DistributionTests(unittest.TestCase):
    def test_insufficient_evidence(self):
        for sample in ([], [2], [1, 2, 3], [1, 1, 1, 1]):
            self.assertIsNone(modes(sample))
        self.assertIsNone(gap_cutoff([]))

    def test_invariant_to_order(self):
        a = [1.0, 2.0, 2.0, 15.0, 16.0, 17.0]
        self.assertEqual(modes(a), modes(a[::-1]))
        self.assertAlmostEqual(modes(a).boundary * 3, modes(np.array(a) * 3).boundary)

    def test_identical_clusters(self):
        self.assertEqual(modes([0, 0, 2, 2]).boundary, 1)
        self.assertIsNone(modes([1, 1, 1, 2]))

    def test_period(self):
        boxes = [(i, 0, i + 5, 12) for i in range(0, 240, 10)]
        self.assertAlmostEqual(period([(0, 12, boxes, 12)]), 10, delta=0.1)
        self.assertFalse(period([]))

    def test_spans(self):
        self.assertEqual(spans(np.array([True, False, True, True])), [(0, 1), (2, 4)])
        self.assertEqual(spans(np.array([], dtype=bool)), [])

    def test_cost_of_ink(self):
        first = (0, 0, 1, 1)
        last = (1, 0, 2, 1)
        pair = (0, 0, 2, 1)
        edges = [(0, 1, first, 0, 0, 0), (1, 2, last, 1, 0, 1), (0, 2, pair, 0, 1, 2)]
        self.assertEqual(
            list(paths([(2, edges)], [1.0, 1.0, 1.0], 0.0, 2)), [[(pair, 2)]]
        )

    def test_constant(self):
        self.assertIsNone(analyze(np.full((50, 50), 255, np.uint8)))


class ColumnTests(unittest.TestCase):
    def test_peer_vote(self):
        target = token(0, "2.001")
        result = refine_columns([target, token(1, "2,201"), token(2, "3,543")], 2)
        self.assertEqual(target.text, "2,001")
        self.assertGreater(result["symbol_changes"], 0)

    def test_same_row_cannot_vote(self):
        self.assertEqual(
            refine_columns([token(0, "2.5"), token(0, "2,5")], 1)["columns"], 0
        )

    def test_gap_and_scale(self):
        target = token(0, "2.11")
        peers = [token(j, "3,001") for j in range(1, 7)]
        refine_columns([target, *peers], 2)
        self.assertEqual(target.text, "2.11")
        elsewhere = token(8, "3.001", start=150)
        refine_columns([elsewhere, *peers], 2)
        self.assertEqual(elsewhere.text, "3.001")

    def test_strong_observation(self):
        target = token(0, "3+5")
        target.scores[1, ALPHABET.index("+")] = 10.0
        refine_columns([target, token(1, "2±8"), token(2, "9±2")], 2)
        self.assertEqual(target.text, "3+5")

    def test_line_forces_space(self):
        both = [token(0, "1."), token(0, "0", start=22)]
        self.assertEqual(compose(both, SimpleNamespace(rules=[20]), 10)[0], ["1. 0"])
        self.assertEqual(compose(both, SimpleNamespace(rules=[]), 10)[0], ["1.0"])


class MarginTests(unittest.TestCase):
    def test_no_ink(self):
        from margins import denoise

        image = np.full((30, 20), 255, dtype=np.uint8)
        out, edges = denoise(image)
        self.assertIsNone(edges)
        self.assertIs(out, image)

    def test_edge_strip(self):
        from margins import axis_edges

        x = np.array([4] * 500 + [3, 25, 35, 45, 55, 65, 75])
        labels = np.array([False] * 500 + [True] * 7)
        self.assertEqual(axis_edges(x, labels, 80, 10), (10, 80))
        self.assertEqual(axis_edges(79 - x, labels, 80, 10), (0, 70))

    def test_retain_unseparated_content(self):
        from margins import axis_edges

        x = np.array([1] * 200 + [1, 11, 21, 31, 41])
        labels = np.array([False] * 200 + [True] * 5)
        self.assertEqual(axis_edges(x, labels, 50, 10), (0, 50))

    def test_page_validation(self):
        from revised import RevisedDocument

        reader = RevisedDocument.__new__(RevisedDocument)
        with self.assertRaises(ValueError):
            reader.page(np.zeros((2, 1), float))
        self.assertEqual(reader.page(np.full((20, 20), 255, np.uint8)), "")


class IsolationTests(unittest.TestCase):
    def test_hashes(self):
        files = json.loads((ROOT / "v10/frozen.json").read_text(encoding="utf8"))
        for filename, digest in files.items():
            with self.subTest(file=filename), (ROOT / filename).open("rb") as f:
                self.assertEqual(hashlib.file_digest(f, "sha256").hexdigest(), digest)

    def test_novel_sources(self):
        previous = json.loads((ROOT / "v8/files.json").read_text(encoding="utf8"))[
            "scansrc"
        ]
        for name in ["sources", "reserve_sources", "final_sources", "stress_sources"]:
            previous.update(
                json.loads((ROOT / f"v9/{name}.json").read_text(encoding="utf8"))
            )
        from urllib.parse import urlparse

        old = {urlparse(c["url"]).hostname for c in previous.values()}
        fresh = cases("new")
        self.assertTrue(
            set(c["sha256_pdf"] for c in fresh).isdisjoint(
                c["sha256"] for c in previous.values()
            )
        )
        self.assertTrue(old.isdisjoint(urlparse(c["url"]).hostname for c in fresh))
        for field in ("publisher", "layout", "sha256_pdf"):
            self.assertEqual(len({c[field] for c in fresh}), len(fresh))
        self.assertTrue(all(min(c["source_ppi"]) >= 180 for c in fresh))
        self.assertEqual(len({c["sha256_png"] for c in cases("old") + fresh}), 58)

    def test_isolation(self):
        self.assertFalse(InferenceGuard.blocked.intersection(sys.modules))

    def test_invalid(self):
        reader = Document.__new__(Document)
        for gray in (
            np.zeros((4, 4, 3), np.uint8),
            np.zeros((4, 4), float),
            np.empty((1, 0), np.uint8),
        ):
            with self.assertRaises(ValueError):
                reader.page(gray)
        self.assertEqual(reader.page(np.full((10, 10), 255, np.uint8)), "")
        self.assertEqual(reader.info, {})

    def test_audit(self):
        self.assertEqual(
            [kind for _, kind, _ in inspect("if x < .6: x=x.replace('z','n')")],
            ["float comparison", "rewrite call"],
        )


if __name__ == "__main__":
    unittest.main()
