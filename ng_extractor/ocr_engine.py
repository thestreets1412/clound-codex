from typing import Protocol
import numpy as np
from .models import OCRValue


class OCREngine(Protocol):
    def recognize(self, image: np.ndarray, *, numeric: bool) -> OCRValue: ...


class TesseractOCREngine:
    def __init__(self, language: str = "eng", timeout: float = 5.0):
        self.language = language
        self.timeout = timeout

    def recognize(self, image: np.ndarray, *, numeric: bool) -> OCRValue:
        import pytesseract
        # Preserve unexpected symbols; a whitelist can silently remove signs/units.
        data = pytesseract.image_to_data(image, lang=self.language, config="--oem 3 --psm 7",
                    output_type=pytesseract.Output.DICT, timeout=self.timeout)
        words = [(word.strip(), float(conf)) for word, conf in zip(data["text"], data["conf"]) if word.strip()]
        return OCRValue(" ".join(w for w, _ in words), min((c for _, c in words), default=None))
