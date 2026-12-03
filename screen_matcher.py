from pathlib import Path

TEMPLATE_PATH = Path(__file__).resolve().with_name("template.png")
MONITOR_INDEX = 1  # MSS numbering starts at 1 for physical monitors.
ROI = None  # (x, y, width, height) relative to the selected monitor
THRESHOLD = 0.85

import sys

import cv2
import mss
import numpy as np


def capture_region(monitor, roi):
    width, height = monitor["width"], monitor["height"]
    if roi is None:
        roi = (0, 0, width, height)
    if not isinstance(roi, (tuple, list)) or len(roi) != 4 or any(type(n) is not int for n in roi):
        raise ValueError("ROI must contain four integers: (x, y, width, height)")
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
        raise ValueError(f"ROI {roi} is outside the {width}x{height} monitor or empty")
    return dict(left=monitor["left"] + x, top=monitor["top"] + y, width=w, height=h)


def main():
    if not TEMPLATE_PATH.is_file():
        raise ValueError(f"Missing template: {TEMPLATE_PATH}")
    template = cv2.imdecode(np.fromfile(TEMPLATE_PATH, np.uint8), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise ValueError(f"Cannot decode template: {TEMPLATE_PATH}")
    if template.min() == template.max():
        raise ValueError("The grayscale template is constant. Choose a patch with detail.")
    h, w = template.shape
    with mss.mss() as screen:
        monitors = screen.monitors
        if type(MONITOR_INDEX) is not int or not 1 <= MONITOR_INDEX < len(monitors):
            raise ValueError(f"MONITOR_INDEX must be between 1 and {len(monitors) - 1}")
        region = capture_region(monitors[MONITOR_INDEX], ROI)
        if w > region["width"] or h > region["height"]:
            raise ValueError("Template is larger than the capture region")
        try:
            while True:
                frame = np.asarray(screen.grab(region))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
                result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(result)
                preview = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                if score >= THRESHOLD:
                    cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 1)
                    label = f"score {score:.3f}  desktop ({region['left'] + x}, {region['top'] + y})"
                    cv2.putText(preview, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.imshow("Screen matcher - Q to quit", preview)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, cv2.error, mss.exception.ScreenShotError) as exc:
        sys.exit(f"Screen matcher: {exc}")
