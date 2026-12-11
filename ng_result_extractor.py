"""Extract highlighted NG rows from a saved inspection screenshot (BGR/BGRA).

Geometry identifies rows, HSV identifies NG cells, and OCR reads their values.
No screen capture, GUI interaction, or network access is performed here.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class OCRValue:
    text: str
    confidence: float | None


@dataclass(frozen=True)
class NGRow:
    row_index: int
    y_start: int
    y_end: int
    red_ratio: float
    parameter: OCRValue
    result: OCRValue
    status: str
    verification: str


@dataclass(frozen=True)
class GridConfig:
    # Screenshot-relative (x, y, width, height), data rows ONLY.
    table_roi: tuple[int, int, int, int]
    # Column x intervals relative to table_roi; right edge exclusive.
    parameter_x: tuple[int, int]
    result_x: tuple[int, int]
    # Set for fixed-height rows; otherwise use horizontal grid-line detection.
    row_height: int | None = None
    min_row_height: int = 12
    max_row_height: int = 100
    red_threshold: float = 0.30
    min_saturation: int = 100
    min_value: int = 80
    line_fraction: float = 0.60
    min_ocr_confidence: float = 75.0


def _bgr(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Expected a uint8 BGR/BGRA screenshot")
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image


def red_mask(image: np.ndarray, min_saturation: int = 100,
             min_value: int = 80) -> np.ndarray:
    hsv = cv2.cvtColor(_bgr(image), cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, min_saturation, min_value), (10, 255, 255))
    high = cv2.inRange(hsv, (170, min_saturation, min_value), (179, 255, 255))
    return cv2.bitwise_or(low, high)


def row_boundaries(table: np.ndarray, config: GridConfig) -> list[int]:
    """Return exclusive row boundaries; reject ambiguous geometry."""
    height, width = table.shape[:2]
    if not 1 <= config.min_row_height <= config.max_row_height:
        raise ValueError("Invalid row height limits")
    if config.row_height is not None:
        step = config.row_height
        if not config.min_row_height <= step <= config.max_row_height:
            raise ValueError("Fixed row height outside configured limits")
        if height % step:
            raise ValueError("Table ROI must contain complete rows only")
        return list(range(0, height + 1, step))

    # Exclude Result: consecutive red cells may obscure grid separators.
    stable = table[:, :config.result_x[0]]
    if stable.shape[1] < 12 or height < 3:
        raise ValueError("Non-result region too small for line detection")
    gray = cv2.cvtColor(stable, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
    )
    kernel_width = max(8, int(stable.shape[1] * config.line_fraction))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    projection = np.count_nonzero(lines, axis=1)
    peaks = np.flatnonzero(projection >= stable.shape[1] * config.line_fraction)
    if peaks.size == 0:
        raise ValueError("No horizontal grid lines found; configure row_height")
    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1)
    centers = [int(round(float(group.mean()))) for group in groups]
    # The configured crop must start/end at the outer row edges.
    edges = [0] + [y for y in centers if 2 < y < height - 2] + [height]
    gaps = np.diff(edges)
    if np.any(gaps < config.min_row_height) or np.any(gaps > config.max_row_height):
        raise ValueError("Ambiguous row boundaries; check ROI or configure row_height")
    # Most desktop data grids use equal-height rows. Reject obvious missing lines.
    median = float(np.median(gaps))
    if np.any(np.abs(gaps - median) > max(3.0, median * 0.20)):
        raise ValueError("Inconsistent grid spacing; check for missing/extra separators")
    return edges


def tesseract_read(cell: np.ndarray, numeric: bool) -> OCRValue:
    # Import lazily so geometry tests do not require a Tesseract installation.
    import pytesseract

    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    binary = cv2.copyMakeBorder(binary, 12, 12, 12, 12,
                                cv2.BORDER_CONSTANT, value=255)
    options = "--oem 3 --psm 7"
    # Do not whitelist digits: unexpected units, signs, or error tokens must
    # remain visible rather than being silently dropped.
    data = pytesseract.image_to_data(
        binary, config=options, output_type=pytesseract.Output.DICT
    )
    words, scores = [], []
    for word, score in zip(data["text"], data["conf"]):
        if word.strip():
            words.append(word.strip())
            scores.append(float(score))
    return OCRValue(" ".join(words), min(scores) if scores else None)


class NGResultExtractor:
    def __init__(self, config: GridConfig,
                 reader: Callable[[np.ndarray, bool], OCRValue] = tesseract_read):
        self.config = config
        self.reader = reader

    def extract(self, screenshot: np.ndarray) -> list[NGRow]:
        c = self.config
        screenshot = _bgr(screenshot)
        x, y, w, h = c.table_roi
        if min(x, y) < 0 or min(w, h) < 1 or x + w > screenshot.shape[1] or y + h > screenshot.shape[0]:
            raise ValueError("Table ROI outside screenshot")
        p1, p2 = c.parameter_x
        r1, r2 = c.result_x
        if not 0 <= p1 < p2 <= r1 < r2 <= w:
            raise ValueError("Invalid or overlapping column intervals")
        if min(p2 - p1, r2 - r1) < 3:
            raise ValueError("Column intervals too narrow")
        if not 0 < c.red_threshold <= 1 or not 0 < c.line_fraction <= 1:
            raise ValueError("Invalid ratio threshold")
        if not 0 <= c.min_saturation <= 255 or not 0 <= c.min_value <= 255:
            raise ValueError("Invalid HSV threshold")
        if not 0 <= c.min_ocr_confidence <= 100:
            raise ValueError("Invalid OCR confidence threshold")
        table = screenshot[y:y+h, x:x+w]
        edges = row_boundaries(table, c)
        mask = red_mask(table[:, r1:r2], c.min_saturation, c.min_value)
        rows = []
        for index, (top, bottom) in enumerate(zip(edges, edges[1:])):
            # Trim one pixel around the cell to avoid grid borders.
            region = mask[top+1:bottom-1, 1:-1]
            ratio = cv2.countNonZero(region) / region.size
            if ratio < c.red_threshold:
                continue
            parameter = self.reader(table[top+1:bottom-1, p1+1:p2-1], False)
            result = self.reader(table[top+1:bottom-1, r1+1:r2-1], True)
            # Confidence is a triage signal, not proof of numeric correctness.
            readable = all(v.text and v.confidence is not None
                           and v.confidence >= c.min_ocr_confidence
                           for v in (parameter, result))
            rows.append(NGRow(index, y+top, y+bottom, ratio, parameter, result,
                              "NG", "OCR_READ" if readable else "UNVERIFIED"))
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screenshot", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    args = parser.parse_args()
    config = GridConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    image = cv2.imdecode(np.fromfile(args.screenshot, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error("Cannot decode screenshot")
    rows = NGResultExtractor(config).extract(image)
    output = json.dumps({"screenshot": str(args.screenshot),
                         "ng_count": len(rows),
                         "rows": [asdict(row) for row in rows]},
                        ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()
