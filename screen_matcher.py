import logging
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Event, Lock, Thread, current_thread
from time import monotonic

import cv2
import mss
import numpy as np


@dataclass(frozen=True)
class TemplateSpec:
    label: str
    filename: str
    threshold: float


@dataclass(frozen=True)
class MatcherConfig:
    templates: tuple[TemplateSpec, ...]
    monitor_index: int = 1
    roi: tuple[int, int, int, int] | None = None  # monitor-relative x, y, w, h
    fps_cap: float = 10


CONFIG = MatcherConfig(templates=(
    TemplateSpec("A", "template_a.png", 0.85),
    TemplateSpec("B", "template_b.png", 0.85),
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
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)


@dataclass(frozen=True)
class MatchResult:
    spec: TemplateSpec
    score: float
    location: tuple[int, int]
    desktop: tuple[int, int]
    size: tuple[int, int]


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


class ScreenMonitor:
    def __init__(self, config=CONFIG):
        self.config = config
        self._stop = Event()
        self._lock = Lock()
        self._thread = None
        self.last_error = None

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            if not isfinite(self.config.fps_cap) or self.config.fps_cap <= 0:
                raise ValueError("fps_cap must be positive and finite")
            if len(self.config.templates) != 2:
                raise ValueError("Configure two templates in A, B order")
            self._stop.clear()
            self.last_error = None
            self._thread = Thread(target=self._run, name="ScreenMonitor")
            self._thread.start()

    def stop(self):
        with self._lock:
            self._stop.set()
            thread = self._thread
        if thread and thread is not current_thread():
            thread.join()

    def _run(self):
        try:
            cv2.setNumThreads(1)
            with mss.mss() as screen:
                capture = ScreenCapture(screen, self.config)
                a, b = [TemplateMatcher(spec, capture.region) for spec in self.config.templates]
                while not self._stop.is_set():
                    start = monotonic()
                    gray = capture.grab()
                    result_a = a.match(gray)
                    if result_a.score >= a.spec.threshold:
                        result_b = b.match(gray)
                        if result_b.score >= b.spec.threshold and not self._stop.is_set():
                            self.on_b_detected(result_a, result_b)
                    delay = start + 1 / self.config.fps_cap - monotonic()
                    self._stop.wait(max(0, delay))
        except Exception as exc:
            self.last_error = str(exc)
            logging.getLogger(__name__).exception("Screen monitor stopped")

    def on_b_detected(self, result_a, result_b):
        # TODO: Add your algorithm here. Both desktop positions are top-left pixels.
        logging.getLogger(__name__).debug("A at %s, B at %s", result_a.desktop, result_b.desktop)
