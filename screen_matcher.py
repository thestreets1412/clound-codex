import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic, sleep

import cv2
import mss
import numpy as np


@dataclass(frozen=True)
class TemplateSpec:
    label: str
    filename: str
    threshold: float
    color: tuple[int, int, int]  # BGR


@dataclass(frozen=True)
class MatcherConfig:
    templates: tuple[TemplateSpec, ...]
    monitor_index: int = 1
    roi: tuple[int, int, int, int] | None = None  # monitor-relative x, y, w, h
    workers: int = 2  # 1 = serial, 2 = parallel
    fps_cap: float = 10


CONFIG = MatcherConfig(templates=(
    TemplateSpec("A", "template_a.png", 0.85, (0, 255, 0)),
    TemplateSpec("B", "template_b.png", 0.85, (0, 200, 255)),
))


class ScreenCapture:
    def __init__(self, screen, config):
        self.screen = screen
        monitors = screen.monitors
        index = config.monitor_index
        if type(index) is not int or not 1 <= index < len(monitors):
            raise ValueError(f"Monitor index must be between 1 and {len(monitors) - 1}")
        monitor = monitors[index]
        width, height = monitor["width"], monitor["height"]
        roi = (0, 0, width, height) if config.roi is None else config.roi
        if not isinstance(roi, (tuple, list)) or len(roi) != 4 or any(type(n) is not int for n in roi):
            raise ValueError("ROI must contain four integers: (x, y, width, height)")
        x, y, w, h = roi
        if min(x, y) < 0 or min(w, h) < 1 or x + w > width or y + h > height:
            raise ValueError(f"ROI {roi} is empty or outside the {width}x{height} monitor")
        self.region = dict(left=monitor["left"] + x, top=monitor["top"] + y, width=w, height=h)

    def grab(self):
        frame = np.asarray(self.screen.grab(self.region))
        return frame, cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)


@dataclass(frozen=True)
class MatchResult:
    spec: TemplateSpec
    score: float
    location: tuple[int, int]
    desktop: tuple[int, int]
    size: tuple[int, int]

    def draw(self, preview, row):
        text = f"{self.spec.label} {self.score:.3f}/{self.spec.threshold:.2f}"
        if self.score >= self.spec.threshold:
            x, y = self.location
            w, h = self.size
            cv2.rectangle(preview, (x, y), (x + w - 1, y + h - 1), self.spec.color, 1)
            text += f" desktop {self.desktop}"
        else:
            text += " missed"
        cv2.putText(preview, text, (4, 18 + 20 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, self.spec.color, 1, cv2.LINE_AA)


class TemplateMatcher:
    def __init__(self, spec, region):
        self.spec = spec
        self.origin = region["left"], region["top"]
        if not -1 <= spec.threshold <= 1:
            raise ValueError(f"{spec.label}: threshold must be between -1 and 1")
        path = Path(__file__).resolve().parent / spec.filename
        if not path.is_file():
            raise ValueError(f"Missing template: {path}")
        data = np.fromfile(path, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
        if image is None or image.min() == image.max():
            raise ValueError(f"Unreadable or constant grayscale template: {path}")
        h, w = image.shape
        if w > region["width"] or h > region["height"]:
            raise ValueError(f"Template exceeds capture region: {path}")
        self.image = image
        self.size = w, h

    def match(self, gray):
        scores = cv2.matchTemplate(gray, self.image, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        desktop = self.origin[0] + x, self.origin[1] + y
        return MatchResult(self.spec, score, (x, y), desktop, self.size)


def main(config=CONFIG):
    if config.workers not in (1, 2) or not isfinite(config.fps_cap) or config.fps_cap <= 0:
        raise ValueError("Set workers to 1 or 2 and fps_cap to a positive finite number")
    cv2.setNumThreads(1)
    with mss.mss() as screen:
        capture = ScreenCapture(screen, config)
        matchers = [TemplateMatcher(spec, capture.region) for spec in config.templates]
        executor = ThreadPoolExecutor(max_workers=2) if config.workers == 2 else nullcontext()
        with executor as pool:
            try:
                while True:
                    start = monotonic()
                    frame, gray = capture.grab()
                    if pool is None:
                        results = [matcher.match(gray) for matcher in matchers]
                    else:
                        jobs = [pool.submit(matcher.match, gray) for matcher in matchers]
                        results = [job.result() for job in jobs]
                    preview = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    for row, result in enumerate(results):
                        result.draw(preview, row)
                    cv2.imshow("Screen matcher - Q to quit", preview)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                        break
                    sleep(max(0, start + 1 / config.fps_cap - monotonic()))
            finally:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, OSError, cv2.error, mss.exception.ScreenShotError) as exc:
        sys.exit(f"Screen matcher: {exc}")
