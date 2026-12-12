from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class OCRValue:
    text: str = ""
    confidence: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class NGRow:
    row_index: int
    bounds_y: tuple[int, int]  # screenshot-relative, end exclusive
    red_ratio: float
    parameter: OCRValue
    result: OCRValue
    issues: tuple[str, ...]

    @property
    def value(self) -> str:
        return self.result.text

    @property
    def verification(self) -> str:
        return "UNVERIFIED" if self.issues else "OCR_READ"


@dataclass(frozen=True)
class ExtractionResult:
    ng_rows: tuple[NGRow, ...]
    row_count: int
    warnings: tuple[str, ...] = ()

    ng_round: int | None = None  # 1-based; None if absent or ambiguous
    detected_rounds: tuple[int, ...] = ()

    def to_dict(self) -> dict:
        data = asdict(self)
        data["ng_rows"] = [dict(asdict(r), verification=r.verification) for r in self.ng_rows]
        return data
