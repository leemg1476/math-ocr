"""v10.1 adds one distribution-based margin pass before the frozen v10 reader."""

from document import Document
from margins import denoise


class RevisedDocument(Document):
    def page(self, gray):
        if gray.ndim != 2 or not gray.size or gray.dtype != "uint8":
            raise ValueError("Expected a nonempty uint8 grayscale image")
        cleaned, edges = denoise(gray)
        text = super().page(cleaned)
        if edges:
            self.info["retained_bounds"] = edges
        return text
