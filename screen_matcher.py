from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
import sys

import cv2
import mss
import numpy as np

# Each entry is (label, filename, threshold, BGR preview color).
TEMPLATES = (
    ("A", "template_a.png", 0.85, (0, 255, 0)),
    ("B", "template_b.png", 0.85, (0, 200, 255)),
)
MONITOR_INDEX = 1
ROI = None  # (x, y, width, height) relative to the selected monitor
WORKERS = 2  # 1 = serial, 2 = parallel
FPS_CAP = 10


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


def load_templates(region):
    templates = []
    for label, filename, threshold, color in TEMPLATES:
        path = Path(__file__).resolve().parent / filename
        if not -1 <= threshold <= 1:
            raise ValueError(f"{label}: threshold must be between -1 and 1")
        if not path.is_file():
            raise ValueError(f"Missing template: {path}")
        data = np.fromfile(path, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
        if image is None or image.min() == image.max():
            raise ValueError(f"Unreadable or constant grayscale template: {path}")
        h, w = image.shape
        if w > region["width"] or h > region["height"]:
            raise ValueError(f"Template exceeds capture region: {path}")
        templates.append((label, threshold, color, image))
    return templates


def best_match(gray, template):
    scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(scores)
    return score, location


def main():
    if WORKERS not in (1, 2) or not isfinite(FPS_CAP) or FPS_CAP <= 0:
        raise ValueError("Set WORKERS to 1 or 2 and FPS_CAP to a positive finite number")
    cv2.setNumThreads(1)
    with mss.mss() as screen:
        monitors = screen.monitors
        if type(MONITOR_INDEX) is not int or not 1 <= MONITOR_INDEX < len(monitors):
            raise ValueError(f"MONITOR_INDEX must be between 1 and {len(monitors) - 1}")
        region = capture_region(monitors[MONITOR_INDEX], ROI)
        templates = load_templates(region)
        pool_context = ThreadPoolExecutor(max_workers=2) if WORKERS == 2 else nullcontext()
        with pool_context as pool:
            try:
                while True:
                    start = monotonic()
                    frame = np.asarray(screen.grab(region))
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
                    if pool is None:
                        results = [best_match(gray, image) for _, _, _, image in templates]
                    else:
                        jobs = [pool.submit(best_match, gray, image) for _, _, _, image in templates]
                        results = [job.result() for job in jobs]

                    preview = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    for row, (template, result) in enumerate(zip(templates, results)):
                        label, threshold, color, image = template
                        score, (x, y) = result
                        text = f"{label} {score:.3f}/{threshold:.2f}"
                        if score >= threshold:
                            h, w = image.shape
                            desktop = (region["left"] + x, region["top"] + y)
                            text += f" desktop {desktop}"
                            cv2.rectangle(preview, (x, y), (x+w-1, y+h-1), color, 1)
                        else:
                            text += " missed"
                        cv2.putText(preview, text, (4, 18 + 20*row),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                    cv2.imshow("Screen matcher - Q to quit", preview)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        break
                    sleep(max(0, start + 1 / FPS_CAP - monotonic()))
            finally:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, cv2.error, mss.exception.ScreenShotError) as exc:
        sys.exit(f"Screen matcher: {exc}")
