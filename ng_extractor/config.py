from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractorConfig:
    table_roi: tuple[int, int, int, int]  # screenshot x, y, width, height; no header
    parameter_column: tuple[int, int]  # table-relative x, end exclusive
    result_column: tuple[int, int]
    row_height: int | None = None  # None: detect horizontal separators
    expected_rows: int | None = None
    min_row_height: int = 12
    max_row_height: int = 100
    line_fraction: float = 0.6
    red_threshold: float = 0.3
    min_saturation: int = 100
    min_value: int = 80
    cell_inset: int = 1
    min_ocr_confidence: float = 75.0

    def __post_init__(self):
        x, y, w, h = self.table_roi
        p, q = self.parameter_column
        r, s = self.result_column
        if min(x, y) < 0 or min(w, h) <= 0 or not 0 <= p < q <= r < s <= w:
            raise ValueError("Invalid ROI or column bounds")
        if self.cell_inset < 0 or min(q-p, s-r, self.min_row_height) <= 2*self.cell_inset:
            raise ValueError("Cell inset leaves no pixels")
        if not 3 <= self.min_row_height <= self.max_row_height:
            raise ValueError("Invalid row height limits")
        if self.row_height is not None and not self.min_row_height <= self.row_height <= self.max_row_height:
            raise ValueError("Invalid fixed row height")
        if self.expected_rows is not None and self.expected_rows < 1:
            raise ValueError("Invalid expected row count")
        if not 0 < self.line_fraction <= 1 or not 0 < self.red_threshold <= 1:
            raise ValueError("Invalid ratio thresholds")
        if not 0 <= self.min_saturation <= 255 or not 0 <= self.min_value <= 255:
            raise ValueError("Invalid HSV thresholds")
        if not 0 <= self.min_ocr_confidence <= 100:
            raise ValueError("Invalid OCR confidence")
