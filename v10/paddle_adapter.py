"""Independent official PaddleOCR comparator. Never imported by document.py."""

from pathlib import Path
from statistics import median

import cv2
from paddleocr import PaddleOCR

MODELS = Path(__file__).resolve().parents[1] / "scanmodels"


class Paddle:
    def __init__(self):
        det = "PP-OCRv5_mobile_det"
        rec = "korean_PP-OCRv5_mobile_rec"
        self.ocr = PaddleOCR(
            text_detection_model_name=det,
            text_detection_model_dir=str(MODELS / det),
            text_recognition_model_name=rec,
            text_recognition_model_dir=str(MODELS / rec),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device="cpu",
            cpu_threads=1,
            enable_mkldnn=True,
        )

    def page(self, gray):
        result = next(iter(self.ocr.predict(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))))
        items = []
        for box, s in zip(result["rec_polys"], result["rec_texts"], strict=True):
            h = (
                sum(
                    float(cv2.norm(box[i].astype("float32") - box[j]))
                    for i, j in [(0, 3), (1, 2)]
                )
                / 2
            )
            items.append(
                (
                    float(box[:, 1].mean()),
                    float(box[:, 0].min()),
                    h,
                    " ".join(s.split()),
                )
            )
        # Same row assembly convention as the v9 comparator. Recognition stays isolated.
        lines = []
        for y, x, h, s in sorted(items):
            if not lines or y - median(q[1] for q in lines[-1]) > 0.48 * min(
                h, median(q[2] for q in lines[-1])
            ):
                lines.append([])
            lines[-1].append((x, y, h, s))
        return "\n".join(
            " ".join(v[-1] for v in sorted(line) if v[-1]) for line in lines
        )
