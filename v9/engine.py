"""Route a page once, then share the same table lattice across all steps."""

import re

import cv2
import legacy  # noqa: F401
import numpy as np
from columns import combine_rows, gather, refine
from fields import financial, regular
from gridocr import Grid, Region, is_kr, margins, nd
from joint import alternatives, make, solve
from policy import calibrate
from resegment import adapt


class DocumentReader(Grid):
    """Shared v9 execution. Learned statistics never cross page boundaries."""

    revision = 92

    def page(self, gray):
        if gray.ndim != 2 or not gray.size or gray.dtype != np.uint8:
            raise ValueError("Expected a nonempty 8-bit grayscale page")
        if np.ptp(gray) == 0:
            self.info = {"blank": True}
            return ""
        gray = margins(gray)
        old = Region.page(self, gray)
        sparse = nd(old) < 6
        if sparse:
            if self.revision < 92:
                return old
            # The text reader may be entirely wrong on tables with tall rules.
            # Require a geometric signal before incurring a second decode.
            h, w = gray.shape
            vertical = cv2.morphologyEx(
                (gray < 160).astype("uint8"),
                cv2.MORPH_OPEN,
                np.ones((max(36, int(0.33 * h)), 1), "uint8"),
            )
            count = int(np.count_nonzero(np.diff(np.r_[0, vertical.any(0), 0]) == 1))
            if count < 4:
                return old
        else:
            if "block_pitch" in self.info:
                return old
            if "pitch" in self.info:
                if (
                    old.count(":") > len(old.splitlines()) * 0.85
                    and self.info["pitch"] > 10
                    and not re.search(r"\d[>+][0-9]{2}", old)
                ):
                    return old
                if (
                    old.count(":") > len(old.splitlines()) * 0.8
                    and self.info["pitch"] < 10
                ):
                    old = re.sub(r"(?<=\d)>(?=\d{2}\b)", ":", old)
                if len(old) > 1200 and nd(old) < len(old) * 0.05:
                    return old
            if sum(len(is_kr.findall(x)) for x in old.splitlines()) > 0.28 * len(
                old
            ) and nd(old) < 0.09 * len(old):
                return old
        a = make(self.index, self.nums, gray)
        if a is None:
            return old
        ls = solve(a, alternatives(a, self.vocab))
        if self.revision >= 92 and (
            sparse or sum(row_line.nd() for row_line in ls) > 2 * nd(old)
        ):
            alternative = financial(ls, a)
            if alternative and nd(alternative) > 2 * nd(old):
                self.info["ruled_fallback"] = True
                return alternative
            if sparse:
                return old
        text = combine_rows(old, a, ls, self.info)
        if self.revision == 90:
            return refine(text, a, ls, self.info)
        if self.revision == 91:
            return adapt(text, a, ls, self.info)
        if self.revision == 93:
            policy, changes = calibrate(gather(ls, a[4][0]))
            self.info["auto"] = changes
            return regular(text, a, ls, self.info, policy)
        return regular(text, a, ls, self.info)


class AdaptiveGrid(DocumentReader):
    revision = 90


class RefinedGrid(DocumentReader):
    revision = 91


class FieldGrid(DocumentReader):
    revision = 92


class AutoGrid(DocumentReader):
    revision = 93


ENGINES = {
    "auto": AutoGrid,
    "v8": Grid,
    "v9": AdaptiveGrid,
    "v9.1": RefinedGrid,
    "v9.2": FieldGrid,
}
