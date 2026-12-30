"""Distribution and integration checks. No private scans or downloaded models."""

import ast
import hashlib
import json
import sys
import unittest
from types import SimpleNamespace
from urllib.parse import urlsplit

from timing import ROOT, cases

# isort: split
import numpy as np
from export_results import sources
from regions import RegionalReader, syllable_gain
from repetition import Repeat, regular, restore
from replay import InferenceGuard
from selection import Hypothesis, confidence, medoid
from zones import detect, populations, trim


def hypothesis(text, score):
    return Hypothesis(text, "test", 0, score)


class ConsensusTests(unittest.TestCase):
    def test_one(self):
        x = hypothesis("가 1.0", 1)
        self.assertIs(medoid([x]), x)
        with self.assertRaises(ValueError):
            medoid([])

    def test_support(self):
        x = hypothesis("5.10", 0.8)
        y = hypothesis("5,10", 0.1)
        self.assertIs(medoid([x, y, y]), x)
        self.assertIs(medoid([y, x, y]), x)

    def test_agreement(self):
        x = hypothesis("±5.10", 0.6)
        y = hypothesis("±5.10", 0.6)
        z = hypothesis("55,10", 0.9)
        self.assertEqual(medoid([z, x, y]).text, x.text)

    def test_edit_distance(self):
        rows = [hypothesis(t, 1) for t in ("a1", "a 1", "a 12")]
        self.assertEqual(medoid(rows).text, "a 1")

    def test_confidence_normalization(self):
        def score(scale):
            return confidence(
                [
                    SimpleNamespace(
                        text="AA", scores=np.array([[1.0, 0.0], [0.0, 1.0]]) + scale
                    )
                ]
            )

        self.assertAlmostEqual(score(0), score(1e3))

    def test_script(self):
        stats = SimpleNamespace(tot=10000, ct={"가": 5000})
        self.assertGreater(syllable_gain("가가", stats), 0)
        self.assertLess(syllable_gain("AB 1", stats), 0)
        self.assertLess(syllable_gain("헿", stats), 0)


class LayoutTests(unittest.TestCase):
    def test_partition(self):
        rows = [(0, 20, [(0, 0, 9, h)], h) for h in [10, 10, 10, 20, 20, 20]]
        self.assertEqual(populations(rows), [[0, 1, 2], [3, 4, 5]])

    def test_partition_under_scaling(self):
        def sample(x):
            return populations(
                [
                    (0, 100, [(0, 0, x * 10, x * h)], x * h)
                    for h in (4, 10, 4, 10, 4, 10)
                ]
            )

        self.assertEqual(sample(1), sample(5))

    def test_empty(self):
        image = np.full((32, 40), 255, np.uint8)
        self.assertIsNone(detect(image))
        self.assertIsNone(trim(image)[1])

    def test_raster(self):
        image = np.full((140, 240), 255, np.uint8)
        for y in [20, 60, 100]:
            for x in range(10, 220, 20):
                image[y : y + 14, x : x + 8] = 0
        page = detect(image)
        self.assertEqual(len(page.rows), 3)
        self.assertEqual(page.height, 14)

    def test_repeat_spacing(self):
        run = [(i, 0, i + 2, 2) for i in range(0, 240, 8)]
        self.assertTrue(regular(run, 40))
        self.assertFalse(regular(run[:2], 40))
        self.assertFalse(regular(run[:6] + run[-6:], 40))

    def test_repeat_restore(self):
        self.assertEqual(
            restore("foo bar", [Repeat(3, 5, "xx", 0.5, False)]), "foo xx bar"
        )
        self.assertEqual(
            restore("foo bar", [Repeat(3, 5, "xx", 0.5, True)]), "fooxx bar"
        )
        self.assertEqual(restore("abc", []), "abc")

    def test_empty_resets(self):
        reader = RegionalReader.__new__(RegionalReader)
        reader.control = "previous"
        self.assertEqual(reader.page(np.zeros((20, 20), np.uint8)), "")
        self.assertEqual(reader.control, "")
        self.assertEqual(reader.info, {})

    def test_invalid(self):
        reader = RegionalReader.__new__(RegionalReader)
        for bad in [
            np.empty((0, 4), np.uint8),
            np.ones((10, 10), float),
            np.ones((20, 30, 3), np.uint8),
        ]:
            with self.assertRaises(ValueError):
                reader.page(bad)


class IntegrityTests(unittest.TestCase):
    def test_digests(self):
        for filename in ["v10/frozen.json", "v11/frozen.json"]:
            for name, value in json.loads(
                (ROOT / filename).read_text(encoding="utf8")
            ).items():
                with self.subTest(name=name), (ROOT / name).open("rb") as f:
                    self.assertEqual(
                        hashlib.file_digest(f, "sha256").hexdigest(), value
                    )

    def test_sources(self):
        old = cases("old")
        fresh = cases("new")
        self.assertEqual(len(old), 58)
        self.assertEqual(len(fresh), 7)
        self.assertEqual(len({r["sha256_png"] for r in old + fresh}), 65)
        hosts = {urlsplit(r["url"]).hostname for r in sources().values()}
        hosts.update(urlsplit(r["url"]).hostname for r in old if "url" in r)
        known = {r["sha256"] for r in sources().values()}
        known.update(r["sha256_pdf"] for r in old if "sha256_pdf" in r)
        self.assertTrue(hosts.isdisjoint(urlsplit(r["url"]).hostname for r in fresh))
        self.assertTrue(known.isdisjoint(r["sha256_pdf"] for r in fresh))
        for attr in ("publisher", "layout", "sha256_pdf"):
            self.assertEqual(len(set(r[attr] for r in fresh)), len(fresh))
        self.assertTrue(all(min(r["source_ppi"]) >= 180 for r in fresh))

    def test_imports(self):
        self.assertFalse(InferenceGuard.blocked.intersection(sys.modules))

    def test_recognition_sources(self):
        # A narrow regression guard. This does not count every possible constant.
        ids = {r["id"] for r in cases("old") + cases("new")}
        for stem in ("regions", "repetition", "zones", "selection"):
            tree = ast.parse((ROOT / f"v11/{stem}.py").read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotIn(node.value, ids)
                if isinstance(node, ast.Compare):
                    self.assertFalse(
                        any(
                            isinstance(n, ast.Constant) and type(n.value) is float
                            for n in ast.walk(node)
                        )
                    )
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr, {"sub", "subn", "replace", "translate"}
                    )


if __name__ == "__main__":
    unittest.main()
