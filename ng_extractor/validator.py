import re
from .models import OCRValue
from .config import ExtractorConfig


class ResultValidator:
    def validate(self, parameter: OCRValue, result: OCRValue, config: ExtractorConfig) -> tuple[str, ...]:
        issues = []
        for name, value in (("parameter", parameter), ("result", result)):
            if value.error:
                issues.append(f"{name}: OCR error")
            if not value.text.strip():
                issues.append(f"{name}: empty")
            if value.confidence is None or not config.min_ocr_confidence <= value.confidence <= 100:
                issues.append(f"{name}: low/unknown confidence")
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", result.text.strip()):
            issues.append("result: unexpected numeric format")
        return tuple(issues)
