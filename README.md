# NG Result Extractor

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**clound-codex** is a collection of free, open-source Python tools, utilities, and reusable components for developers. Each project is maintained in its own branch so it can be explored and used independently.

The tools are free to use, study, modify, and distribute for personal and commercial purposes under the MIT License.

Standalone CPU/offline Python 3.13 library: extract NG parameter names and values from BGR/BGRA inspection screenshots. No GUI, screen capture, threads, external service, or dependency on any other branch.

## v0.2.0: sequential measurement rounds

The machine stops on the first failed round. Only one result column may contain NG cells; earlier rounds are unhighlighted and later rounds can be absent. A fixed maximum-width ROI must cover all possible result positions, with absent columns containing neutral pixels (no matching highlight). Coordinates must not move when columns appear; if the UI auto-resizes, supply a separately calibrated configuration for that layout. This version does not infer dynamic X bounds or column visibility. HSV hue defaults are 0–10 and 160–179, matching the reported sample (164,235,255); calibrate against real OK/NG screenshots. The old `result_column=(start,end)` still works as a single round; do not supply both fields.

`ng_round` is 1-based, or `None` if no round or multiple rounds are detected. `detected_rounds` lists candidate rounds. Multiple candidates produce a warning, no OCR and no rows (fail closed); retain the screenshot and do not treat that outcome as OK. No red cells after an NG trigger also produces a warning. OCR calls remain two per NG row, and `NGRow.value` is unchanged. Result status comes from the highlight, not numeric limits.

## Install and run

Install the Tesseract executable separately (English trained data required). On Windows, put it on PATH or set `pytesseract.pytesseract.tesseract_cmd` to its executable path. Install Python dependencies with `python -m pip install -e .` (for offline machines prepare wheels and Tesseract beforehand).

```python
from ng_extractor import ExtractorConfig, NGResultExtractor

config = ExtractorConfig(
    table_roi=(100, 200, 960, 160),
    parameter_column=(0, 240),
    result_columns=((480, 640), (640, 800), (800, 960)),
    hue_high_min=160,
    row_height=40,
    expected_rows=4,
)
extractor = NGResultExtractor(config)
# screenshot is your existing uint8 OpenCV BGR or MSS BGRA array.
result = extractor.extract(screenshot, expect_ng=True)
print(result.ng_round, result.detected_rounds, result.warnings)
for row in result.ng_rows:
    print(row.parameter.text, row.value, row.verification)
```

Coordinates are illustrative: table ROI excludes the header and partial rows; column offsets are table-relative, end exclusive. Use fixed row height when known. With `row_height=None`, the segmenter finds horizontal lines in non-result columns; use `expected_rows` where possible to detect missed separators. Adaptive mode assumes roughly uniform row spacing and visible lines. Red threshold assumes red cell backgrounds, not red text. Only the visible table is processed. Geometry errors raise `SegmentationError`; do not interpret errors or an empty result after an NG trigger as OK. The library has no serial OCR or automatic storage: call it on the same snapshot as your serial OCR and retain source evidence locally.

`OCR_READ` means format and confidence checks passed, not verified measurement accuracy. `UNVERIFIED` retains raw text and issues; numeric validation currently assumes decimal-dot numbers (scientific notation supported). Calibrate ROI, HSV, thresholds and OCR on actual screenshots before production; never commit confidential production screenshots to this public repository.

```sh
python -m unittest discover -s tests -v
python -m examples.example_usage --round 2
```

Unit tests use synthetic grids and mock OCR. Example uses actual Tesseract. See ARCHITECTURE.md for extension points.

## License

This project's source code is released under the [MIT License](LICENSE). You may use, modify, and redistribute it, including commercially, provided that the copyright and license notices are retained. The software is provided as-is, without warranty.

Third-party dependencies remain subject to their respective licenses.
