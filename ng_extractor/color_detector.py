import cv2
import numpy as np
from .config import ExtractorConfig


class NGColorDetector:
    def mask(self, result_column: np.ndarray, config: ExtractorConfig) -> np.ndarray:
        hsv = cv2.cvtColor(result_column, cv2.COLOR_BGR2HSV)
        s, v = config.min_saturation, config.min_value
        return cv2.bitwise_or(cv2.inRange(hsv, (0,s,v), (config.hue_low_max,255,255)),
                              cv2.inRange(hsv, (config.hue_high_min,s,v), (179,255,255)))

    def detect(self, cell_mask: np.ndarray, config: ExtractorConfig) -> tuple[bool, float]:
        ratio = cv2.countNonZero(cell_mask) / cell_mask.size
        return ratio >= config.red_threshold, ratio
