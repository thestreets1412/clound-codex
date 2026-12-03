import runpy
import sys
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread, main_thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import screen_matcher as sm

ENTRY = Path(sm.__file__).with_suffix(".pyw")
TIMEOUT = 3


def run_tray(monitor, run):
    icon = Mock()
    factory = Mock(return_value=icon)

    def dispatch():
        menu = factory.call_args.args[3]
        assert len(menu) == 1 and menu[0][0] == "Exit"
        run(icon, menu[0][1])

    icon.run.side_effect = dispatch
    tray = SimpleNamespace(Icon=factory, Menu=lambda *items: items,
                           MenuItem=lambda label, action: (label, action))
    with ExitStack() as stack:
        stack.enter_context(patch.dict(sys.modules, pystray=tray))
        if monitor is not None:
            stack.enter_context(patch.object(sm, "ScreenMonitor", return_value=monitor))
        runpy.run_path(str(ENTRY), run_name="__main__")
    icon.stop.assert_called_once()


class MatcherTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        rng = np.random.default_rng(81)
        self.a, self.b = rng.integers(0, 256, (2, 9, 11), dtype=np.uint8)
        self.gray = rng.integers(0, 256, (48, 80), dtype=np.uint8)
        specs = []
        for label, image in (("A", self.a), ("B", self.b)):
            path = folder / (label + ".png")
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            specs.append(sm.TemplateSpec(label, str(path), 0.85))
        self.config = sm.MatcherConfig(tuple(specs), roi=(8, 6, 80, 48), fps_cap=0.01)
        self.monitor = sm.ScreenMonitor(self.config)
        self.enterContext(patch.object(sm, "Thread", side_effect=lambda **kw: Thread(daemon=True, **kw)))
        self.screen = MagicMock()
        self.screen.monitors = [{}, dict(left=-200, top=-30, width=100, height=64)]
        self.screen.__enter__.return_value = self.screen
        self.open_screen = self.enterContext(patch.object(sm.mss, "mss", return_value=self.screen))
        self.monitor.on_b_detected = Mock()

    def frame(self, a=False, b=False):
        image = self.gray.copy()
        if a:
            image[12:21, 10:21] = self.a
        if b:
            image[30:39, 56:67] = self.b
        self.screen.grab.return_value = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)

    def one_frame(self):
        self.monitor._stop.wait = Mock(side_effect=lambda timeout: self.monitor._stop.set())
        self.screen.grab.side_effect = [self.screen.grab.return_value]
        self.monitor._run()
        self.assertIsNone(self.monitor.last_error)
        self.screen.grab.assert_called_once_with(dict(left=-192, top=-24, width=80, height=48))

    def test_idle_entry_and_exit(self):
        with ExitStack() as stack:
            forbidden = [stack.enter_context(patch.object(obj, name)) for obj, name in (
                (sm.ScreenMonitor, "start"), (Thread, "start"), (sm.ScreenCapture, "grab"),
                (sm, "TemplateMatcher"), (sm.np, "fromfile"))]
            stop = stack.enter_context(patch.object(sm.ScreenMonitor, "stop", autospec=True, side_effect=sm.ScreenMonitor.stop))

            def exit_idle(icon, action):
                self.assertIs(current_thread(), main_thread())
                action(icon, None)
                self.assertTrue(stop.called)
                icon.stop.assert_called_once()

            run_tray(None, exit_idle)
            for mock in [self.open_screen, *forbidden]:
                mock.assert_not_called()

    def test_gating_and_offsets(self):
        original = sm.TemplateMatcher.match
        for a, b, labels in [(False, True, ["A"]), (True, False, ["A", "B"]),
                             (True, True, ["A", "B"])]:
            with self.subTest(a=a, b=b):
                self.frame(a, b)
                self.monitor._stop.clear()
                self.monitor.on_b_detected.reset_mock()
                self.screen.grab.reset_mock()
                with patch.object(sm.TemplateMatcher, "match", autospec=True, side_effect=original) as match:
                    self.one_frame()
                calls = match.call_args_list
                self.assertEqual([c.args[0].spec.label for c in calls], labels)
                self.assertTrue(all(c.args[1] is calls[0].args[1] for c in calls))
                if a and b:
                    self.monitor.on_b_detected.assert_called_once()
                    ra, rb = self.monitor.on_b_detected.call_args.args
                    self.assertEqual((ra.desktop, rb.desktop), ((-182, -12), (-136, 6)))
                else:
                    self.monitor.on_b_detected.assert_not_called()

    def test_equality_passes_each_threshold(self):
        self.frame()
        with patch.object(sm.TemplateMatcher, "match", autospec=True,
                          side_effect=lambda matcher, gray: SimpleNamespace(score=matcher.spec.threshold)):
            self.one_frame()
        self.monitor.on_b_detected.assert_called_once()

    def test_stop_wakes_wait_and_duplicate_start(self):
        self.frame()
        waiting = Event()
        real_wait = self.monitor._stop.wait

        def bounded_wait(delay):
            waiting.set()
            return real_wait(min(delay, TIMEOUT * 2))

        self.monitor._stop.wait = bounded_wait
        self.monitor.start()
        worker = self.monitor._thread
        try:
            self.assertTrue(waiting.wait(TIMEOUT))
            self.monitor.start()
            self.assertIs(self.monitor._thread, worker)
            stopper = Thread(target=self.monitor.stop, daemon=True)
            stopper.start()
            stopper.join(TIMEOUT)
            self.assertFalse(stopper.is_alive())
            self.assertFalse(worker.is_alive())
        finally:
            self.monitor._stop.set()
            worker.join(TIMEOUT)
        self.screen.__exit__.assert_called_once()

    def test_exit_waits_for_hook(self):
        self.frame(True, True)
        entered, release = Event(), Event()

        def hook(*results):
            entered.set()
            release.wait(TIMEOUT * 3)

        self.monitor.on_b_detected.side_effect = hook
        self.monitor.start()
        worker = self.monitor._thread

        def exit_busy(icon, action):
            self.assertTrue(entered.wait(TIMEOUT))
            callback = Thread(target=action, args=(icon, None), daemon=True)
            callback.start()
            try:
                self.assertTrue(self.monitor._stop.wait(TIMEOUT))
                icon.stop.assert_not_called()
                self.assertTrue(callback.is_alive())
            finally:
                release.set()
                callback.join(TIMEOUT)
            self.assertFalse(callback.is_alive())
            self.assertFalse(worker.is_alive())

        try:
            run_tray(self.monitor, exit_busy)
        finally:
            release.set()
            self.monitor._stop.set()
            worker.join(TIMEOUT)

    def test_error_cleanup_and_restart(self):
        self.screen.grab.side_effect = RuntimeError("capture failed")
        with self.assertLogs(sm.__name__, level="ERROR"):
            self.monitor.start()
            self.monitor._thread.join(TIMEOUT)
        self.assertFalse(self.monitor._thread.is_alive())
        self.assertEqual(self.monitor.last_error, "capture failed")
        self.screen.__exit__.assert_called_once()
        self.screen.grab.side_effect = None
        self.frame(True, True)
        self.monitor.on_b_detected.side_effect = lambda *args: self.monitor.stop()
        self.monitor.start()
        self.monitor._thread.join(TIMEOUT)
        self.assertFalse(self.monitor._thread.is_alive())
        self.assertIsNone(self.monitor.last_error)
        self.assertEqual(self.screen.__exit__.call_count, 2)

    def test_invalid_region_and_missing_template(self):
        with self.assertRaises(ValueError):
            sm.ScreenCapture(self.screen, replace(self.config, roi=(60, 6, 80, 48)))
        capture = sm.ScreenCapture(self.screen, self.config)
        spec = self.config.templates[0]
        Path(spec.filename).unlink()
        with self.assertRaisesRegex(ValueError, "Missing template"):
            sm.TemplateMatcher(spec, capture.region)
