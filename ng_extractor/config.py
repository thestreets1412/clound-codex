from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractorConfig:
    table_roi: tuple[int, int, int, int]  # screenshot x, y, width, height; no header
    parameter_column: tuple[int, int]  # table-relative x, end exclusive
    result_column: tuple[int, int] | None = None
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

    # New fields appended to preserve legacy positional arguments.
    result_columns: tuple[tuple[int, int], ...] | None = None
    hue_low_max: int = 10
    hue_high_min: int = 160

    @property
    def measurement_columns(self) -> tuple[tuple[int, int], ...]:
        if self.result_columns is not None:
            return self.result_columns
        if self.result_column is not None:
            return (self.result_column,)
        raise ValueError("Specify result_column or result_columns")

    def __post_init__(self):
        x, y, w, h = self.table_roi
        p, q = self.parameter_column
        if self.result_column is not None and self.result_columns is not None:
            raise ValueError("Specify only one of result_column or result_columns")
        columns = self.measurement_columns
        if not columns:
            raise ValueError("At least one measurement column is required")
        if min(x, y) < 0 or min(w, h) <= 0 or not 0 <= p < q <= w:
            raise ValueError("Invalid ROI or column bounds")
        previous_end = q
        for r, s in columns:
            if not previous_end <= r < s <= w:
                raise ValueError("Measurement columns must be ordered, non-overlapping and inside ROI")
            previous_end = s
        if self.cell_inset < 0 or min(q-p, self.min_row_height, *(s-r for r,s in columns)) <= 2*self.cell_inset:
            raise ValueError("Cell inset leaves no pixels")
        if not 3 <= self.min_row_height <= self.max_row_height:
            raise ValueError("Invalid row height limits")
        if self.row_height is not None and not self.min_row_height <= self.row_height <= self.max_row_height:
            raise ValueError("Invalid fixed row height")
        if self.expected_rows is not None and self.expected_rows < 1:
            raise ValueError("Invalid expected row count")
        if not 0 < self.line_fraction <= 1 or not 0 < self.red_threshold <= 1:
            raise ValueError("Invalid ratio thresholds")
        if not 0 <= self.hue_low_max < self.hue_high_min <= 179:
            raise ValueError("Invalid HSV hue bounds")
        if not 0 <= self.min_saturation <= 255 or not 0 <= self.min_value <= 255:
            raise ValueError("Invalid HSV thresholds")
        if not 0 <= self.min_ocr_confidence <= 100:
            raise ValueError("Invalid OCR confidence")
