# NG Result Extractor

Standalone CPU/offline Python 3.13 library: extract NG parameter names and values from BGR/BGRA inspection screenshots. No GUI, screen capture, threads, external service, or dependency on any other branch.

## Install and run

Install the Tesseract executable separately (English trained data required). On Windows, put it on PATH or set `pytesseract.pytesseract.tesseract_cmd` to its executable path. Install Python dependencies with `python -m pip install -e .` (for offline machines prepare wheels and Tesseract beforehand).

```python
from ng_extractor import ExtractorConfig, NGResultExtractor

config = ExtractorConfig(
    table_roi=(100, 200, 640, 160),
    parameter_column=(0, 240),
    result_column=(480, 640),
    row_height=40,
    expected_rows=4,
)
extractor = NGResultExtractor(config)
# screenshot is your existing uint8 OpenCV BGR or MSS BGRA array.
result = extractor.extract(screenshot, expect_ng=True)
for row in result.ng_rows:
    print(row.parameter.text, row.value, row.verification)
```

Coordinates are illustrative: table ROI excludes the header and partial rows; column offsets are table-relative, end exclusive. Use fixed row height when known. With `row_height=None`, the segmenter finds horizontal lines in non-result columns; use `expected_rows` where possible to detect missed separators. Adaptive mode assumes roughly uniform row spacing and visible lines. Red threshold assumes red cell backgrounds, not red text. Only the visible table is processed. Geometry errors raise `SegmentationError`; do not interpret errors or an empty result after an NG trigger as OK. The library has no serial OCR or automatic storage: call it on the same snapshot as your serial OCR and retain source evidence locally.

`OCR_READ` means format and confidence checks passed, not verified measurement accuracy. `UNVERIFIED` retains raw text and issues; numeric validation currently assumes decimal-dot numbers (scientific notation supported). Calibrate ROI, HSV, thresholds and OCR on actual screenshots before production; never commit confidential production screenshots to this public repository.

```sh
python -m unittest discover -s tests -v
python -m examples.example_usage
```

Unit tests use synthetic grids and mock OCR. Example uses actual Tesseract. See ARCHITECTURE.md for extension points.
