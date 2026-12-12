import cv2
import numpy as np
from .config import ExtractorConfig


class SegmentationError(ValueError):
    pass


class TableSegmenter:
    def segment(self, table: np.ndarray, config: ExtractorConfig) -> list[int]:
        h = table.shape[0]
        if config.row_height is not None:
            if h % config.row_height:
                raise SegmentationError("ROI contains partial rows")
            edges = list(range(0, h+1, config.row_height))
        else:
            stable = table[:, :config.measurement_columns[0][0]]
            if stable.shape[1] < 12:
                raise SegmentationError("Non-result ROI too narrow")
            gray = cv2.cvtColor(stable, cv2.COLOR_BGR2GRAY)
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                           cv2.THRESH_BINARY_INV, 15, 5)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT,
                        (max(8, int(stable.shape[1]*config.line_fraction)), 1))
            lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            peaks = np.flatnonzero(np.count_nonzero(lines, axis=1) >= stable.shape[1]*config.line_fraction)
            groups = np.split(peaks, np.flatnonzero(np.diff(peaks)>1)+1) if peaks.size else []
            centers = [int(round(float(g.mean()))) for g in groups]
            edges = [0] + [v for v in centers if 2 < v < h-2] + [h]
            if len(edges) == 2 and config.expected_rows != 1:
                raise SegmentationError("No internal separators; set fixed row height")
            gaps = np.diff(edges)
            median = float(np.median(gaps))
            if np.any(np.abs(gaps-median) > max(3, median*0.2)):
                raise SegmentationError("Inconsistent separator spacing")
        gaps = np.diff(edges)
        if np.any(gaps < config.min_row_height) or np.any(gaps > config.max_row_height):
            raise SegmentationError("Row height outside configured range")
        if config.expected_rows is not None and len(edges)-1 != config.expected_rows:
            raise SegmentationError("Unexpected row count")
        return edges
