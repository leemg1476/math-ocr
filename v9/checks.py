"""Self-contained tests of document-local inference; no benchmark inputs needed."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
from columns import Mark, dense_merge, learn, numeric_suffix
from evaluate9 import CASES, GROUPS, exact
from resegment import replace_block

ROOT = Path(__file__).resolve().parents[1]


def obs(row, tag, role="between", x=60, bar=0.75, gap=(0.09, 0.13), scale=2):
    pic = np.ones((12, 10), "f")
    pic /= np.linalg.norm(pic)
    return Mark(row, 0, tag, x, 15, pic, bar, gap, scale, role)


class ColumnTests(unittest.TestCase):
    def test_versions(self):
        manifest = json.loads((ROOT / "v9/manifest.json").read_text(encoding="utf8"))
        for name, expected in manifest.items():
            with self.subTest(name=name), (ROOT / name).open("rb") as stream:
                self.assertEqual(
                    hashlib.file_digest(stream, "sha256").hexdigest(), expected
                )

    def test_coverage(self):
        from benchmark import PHASES
        from evaluate9 import METHODS

        seen = set()
        for manifests, methods in PHASES.values():
            for name in manifests:
                for item in json.loads(
                    (ROOT / (name + ".json")).read_text(encoding="utf-8-sig")
                ):
                    for method in methods:
                        key = (item["id"], method)
                        self.assertNotIn(key, seen)
                        seen.add(key)
        protected = set(GROUPS["combined"].split())
        self.assertEqual(
            seen,
            {
                (item["id"], method)
                for item in CASES
                for method in (METHODS[:4] if item["id"] in protected else METHODS)
            },
        )

    def test_split_integrity(self):
        from render_scans import sources

        files = sources()
        sources_by_id = {c["id"]: files[c["source"] + ".pdf"]["sha256"] for c in CASES}
        sets = [
            set(GROUPS[group].split()) for group in ("old32", "all_added", "combined")
        ]
        self.assertEqual(set(sources_by_id), set.union(*sets))
        self.assertEqual(sum(map(len, sets)), len(CASES))
        old, dev, heldout = sets
        self.assertTrue(
            {sources_by_id[n] for n in heldout}.isdisjoint(
                {sources_by_id[n] for n in old | dev}
            )
        )
        self.assertEqual(len({sources_by_id[n] for n in heldout}), len(heldout))

    def test_thresholds_do_not_force_a_minority(self):
        # Above-threshold evidence in a different column must not flip the target.
        other = [obs(i, "±", x=120) for i in range(3, 12)]
        local = [obs(1, "+", bar=0.1), obs(2, "+", bar=0.1), obs(3, "±")]
        self.assertNotIn((1, 0), learn(local + other)[0])

    def test_incompatible_shape(self):
        test = obs(1, "+", bar=0.8)
        test.image[:] = 0
        self.assertNotIn((1, 0), learn([test, obs(2, "±"), obs(3, "±")])[0])

    def test_invalid_inputs(self):
        from engine import FieldGrid

        reader = FieldGrid()
        for image in (
            np.empty((0, 0), np.uint8),
            np.zeros((4, 4), np.float32),
            np.zeros((12, 12, 3), np.uint8),
        ):
            with self.assertRaises(ValueError):
                reader.page(image)

    def test_isolated(self):
        self.assertEqual(learn([obs(1, "±")])[0], {})
        self.assertEqual(learn([obs(1, "±"), obs(1, "±")])[0], {})
        self.assertEqual(learn([obs(1, "±"), obs(2, "+", x=110)])[0], {})

    def test_bar(self):
        peers = [obs(2, "±"), obs(3, "±")]
        self.assertIn((1, 0), learn(peers + [obs(1, "+")])[0])
        self.assertNotIn((1, 0), learn(peers + [obs(1, "+", bar=0.05)])[0])
        self.assertNotIn((1, 0), learn(peers + [obs(1, "+", role="prefix")])[0])

    def test_spacing(self):
        for gap, style in [
            ((0.09, 0.08), ""),
            ((0.39, 0.41), "both"),
            ((0.12, 0.52), "after"),
        ]:
            rows = [obs(i, "±", gap=gap) for i in range(3)]
            self.assertEqual(learn(rows)[0][0, 0], ("±", style))

    def test_comma(self):
        rows = [obs(i, ",", "sep", scale=3) for i in range(3)]
        self.assertEqual(
            learn(rows + [obs(5, ".", "sep", scale=3)])[0][5, 0], (",", False)
        )
        self.assertNotIn((5, 0), learn(rows + [obs(5, ".", "sep", scale=2)])[0])

    def test_preservation(self):
        self.assertEqual(
            numeric_suffix("x 10 ± 780", [("10 ± 78", 1, 1)]), "x 10 ± 780"
        )
        self.assertEqual(dense_merge("B 1 2.5", "1 2.5"), "B 1 2.5")
        self.assertEqual(
            replace_block("Foo 4.9+0.1 6.7+0.3", [], ["4.9±0.1", "6.7±0.3"]),
            "Foo 4.9±0.1 6.7±0.3",
        )

    def test_regression(self):
        from engine import FieldGrid
        from fields import financial

        self.assertIsNone(
            financial(
                [],
                (
                    None,
                    None,
                    None,
                    None,
                    (np.zeros((12, 12)), np.zeros((12, 12)), [], 12, 0),
                ),
            )
        )
        self.assertTrue(callable(FieldGrid.page))

    def test_holdouts(self):
        self.assertEqual(len(set(a["id"] for a in CASES)), 52)
        self.assertFalse(set(GROUPS["adapted"].split()) & set(GROUPS["new"].split()))
        self.assertFalse(set(GROUPS["old"].split()) & set(GROUPS["new"].split()))
        self.assertEqual(exact("8.0± 1.1", "8.0±1.1")["fields_match"], 0)
        self.assertEqual(exact("3,001", "3.001")["fields_match"], 0)
        self.assertEqual(exact("+.08", "+.08")["fields_match"], 1)

    def test_no_split_for_constant_or_small_sample(self):
        from policy import split_modes

        for seq in ([], [1], [1, 2, 3], [2, 2, 2, 2]):
            self.assertIsNone(split_modes(seq))

    def test_adaptive_gap(self):
        from policy import split_modes

        self.assertAlmostEqual(split_modes([0.1, 0.11, 0.12, 0.48, 0.49, 0.51]), 0.3)

    def test_no_carryover(self):
        from policy import FIXED, calibrate

        sample = [obs(j, "±", gap=(0.11, 0.5)) for j in range(8)]
        fitted, changes = calibrate(sample)
        self.assertTrue(changes)
        self.assertNotEqual(fitted, FIXED)
        self.assertEqual(calibrate([]), (FIXED, {}))

    def test_blank_page(self):
        from engine import FieldGrid

        self.assertEqual(
            FieldGrid().page(np.full((120, 320), 255, np.uint8)).strip(), ""
        )

    def test_numeric_comparisons(self):
        from inspect_rules import inspect

        self.assertEqual(list(inspect("if a < .75: pass")), [(1, "a < 0.75")])


if __name__ == "__main__":
    unittest.main()
