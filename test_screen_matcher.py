import runpy
import sys
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread, main_thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np
import screen_matcher as sm


class MatcherTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.root = folder / "save_ng"
        rng = np.random.default_rng(81)
        self.a, self.b = rng.integers(0, 256, (2, 9, 11), dtype=np.uint8)
        specs = []
        for name, image in (("A", self.a), ("B", self.b)):
            path = folder / (name + ".png")
            path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            specs.append(sm.TemplateSpec(name, str(path), 0.85))
        config = sm.MatcherConfig(tuple(specs), roi=(8, 6, 80, 48), save_root=self.root)
        self.monitor = sm.ScreenMonitor(config)
        self.hook = self.monitor.on_b_detected = Mock()
        self.screen = MagicMock()
        self.screen.monitors = [{}, dict(left=-200, top=-30, width=100, height=64)]
        self.screen.__enter__.return_value = self.screen
        self.open_screen = self.enterContext(patch.object(sm.mss, "mss", return_value=self.screen))

    def frame(self, patterns):
        frame = np.zeros((64, 100, 4), np.uint8)
        frame[0, 0, :3] = (17, 42, 91)
        if "A" in patterns:
            frame[18:27, 18:29, :3] = self.a[:, :, None]
        if "B" in patterns:
            frame[36:45, 64:75, :3] = self.b[:, :, None]
        return frame

    def feed(self, *frames):
        self.monitor._stop.clear()
        self.screen.grab.reset_mock()
        self.screen.grab.side_effect = frames

        def end_frame(delay):
            if self.screen.grab.call_count == len(frames):
                self.monitor._stop.set()

        with patch.object(self.monitor._stop, "wait", side_effect=end_frame):
            self.monitor._run()

    def test_sequence_full_frame_and_offsets(self):
        frames = [self.frame(p) for p in ("B", "AB", "", "B", "B", "A", "B")]
        frames[3][1, 1, 0] = 53
        frames[6][1, 1, 0] = 76
        with patch.object(sm, "datetime") as clock, patch.object(
            sm.TemplateMatcher, "match", autospec=True, side_effect=sm.TemplateMatcher.match
        ) as match:
            clock.now.side_effect = [datetime(2026, 2, 3, 4, 5, s) for s in (6, 7)]
            self.feed(*frames)
        self.assertIsNone(self.monitor.last_error)
        self.assertEqual([c.args[0].spec.label for c in match.call_args_list], list("AABBAAB"))
        self.assertTrue(all(c.args[1].shape == (48, 80) for c in match.call_args_list))
        self.assertEqual(self.screen.grab.call_count, len(frames))
        for c in self.screen.grab.call_args_list:
            self.assertEqual(c.args[0], self.screen.monitors[1])
        self.assertEqual(self.hook.call_count, 2)
        for c in self.hook.call_args_list:
            self.assertEqual([r.desktop for r in c.args], [(-182, -12), (-136, 6)])
        for name, index in (("040506", 3), ("040507", 6)):
            path = self.root / "2026/02/03" / (name + ".png")
            saved = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(saved, frames[index][:, :, :3])

    def test_restart_discards_pending_a(self):
        self.feed(self.frame("A"))
        self.feed(self.frame("B"))
        self.assertIsNone(self.monitor.last_error)
        self.hook.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_threshold_equality(self):
        def equal(matcher, gray):
            return SimpleNamespace(score=matcher.spec.threshold)

        with patch.object(sm.TemplateMatcher, "match", autospec=True, side_effect=equal):
            self.feed(self.frame(""), self.frame(""))
        self.hook.assert_called_once()

    def test_collision_and_cancel(self):
        frame = self.frame("B")
        t = datetime(2026, 12, 31, 23, 59, 59, 750000)
        next_t = datetime(2027, 1, 1)
        old = self.root / "2026/12/31/235959.png"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"original")
        with patch.object(sm, "datetime") as clock:
            clock.now.side_effect = [t, next_t, t]
            with patch.object(self.monitor._stop, "wait") as wait:
                self.assertTrue(self.monitor._save(frame))
                wait.assert_called_once_with(0.25)
            with patch.object(self.monitor._stop, "wait", side_effect=lambda _: self.monitor.stop()):
                self.assertFalse(self.monitor._save(frame))
        self.assertEqual(old.read_bytes(), b"original")
        self.assertTrue((self.root / "2027/01/01/000000.png").is_file())
        self.assertEqual(len(list(self.root.rglob("*.png"))), 2)

    def test_partial_write_cleanup_and_restart(self):
        real_open = Path.open

        def broken(path, mode):
            stream = real_open(path, mode)
            writer = MagicMock()
            writer.__enter__.return_value = writer
            writer.__exit__.side_effect = lambda *args: stream.close()

            def fail(data):
                stream.write(b"partial")
                raise OSError("disk full")

            writer.write.side_effect = fail
            return writer

        with patch.object(Path, "open", broken), self.assertLogs(sm.__name__, level="ERROR"):
            self.feed(self.frame("A"), self.frame("B"))
        self.assertEqual(self.monitor.last_error, "disk full")
        self.assertFalse(list(self.root.rglob("*.png")))
        self.hook.assert_not_called()
        self.screen.__exit__.assert_called_once()
        self.screen.grab.side_effect = [self.frame("A"), self.frame("B")]
        self.hook.side_effect = lambda *args: self.monitor.stop()
        self.monitor.start()
        self.monitor._thread.join(3)
        self.assertFalse(self.monitor._thread.is_alive())
        self.assertIsNone(self.monitor.last_error)
        self.hook.assert_called_once()

    def test_tray_idle_start_and_exit(self):
        icon = Mock()
        factory = Mock(return_value=icon)
        tray = SimpleNamespace(Icon=factory, Menu=lambda *items: dict(items),
                               MenuItem=lambda label, action: (label, action))
        waiting = Event()
        real_wait = self.monitor._stop.wait

        def wait(delay):
            waiting.set()
            return real_wait(min(delay, 3))

        def run():
            self.assertIs(current_thread(), main_thread())
            self.open_screen.assert_not_called()
            self.assertIsNone(self.monitor._thread)
            load.assert_not_called()
            self.assertFalse(self.root.exists())
            menu = factory.call_args.args[3]
            self.assertEqual(set(menu), {"Start monitoring", "Exit"})
            menu["Start monitoring"](icon, None)
            worker = self.monitor._thread
            self.assertTrue(waiting.wait(3))
            menu["Start monitoring"](icon, None)
            self.assertIs(self.monitor._thread, worker)
            menu["Exit"](icon, None)
            self.assertFalse(worker.is_alive())

        self.screen.grab.return_value = self.frame("")
        icon.run.side_effect = run
        with patch.dict(sys.modules, pystray=tray), patch.object(
            sm, "ScreenMonitor", return_value=self.monitor
        ), patch.object(sm.np, "fromfile", wraps=np.fromfile) as load, patch.object(
            self.monitor._stop, "wait", side_effect=wait
        ):
            runpy.run_path(str(Path(sm.__file__).with_suffix(".pyw")), run_name="__main__")
        icon.stop.assert_called_once()
        self.screen.__exit__.assert_called_once()

    def test_exit_waits_for_active_hook(self):
        entered, release = Event(), Event()
        self.screen.grab.side_effect = [self.frame("A"), self.frame("B")]

        def hook(*results):
            entered.set()
            release.wait(6)

        self.hook.side_effect = hook
        self.monitor.start()
        try:
            self.assertTrue(entered.wait(3))
            stopper = Thread(target=self.monitor.stop, daemon=True)
            stopper.start()
            self.assertTrue(self.monitor._stop.wait(3))
            self.assertTrue(stopper.is_alive())
        finally:
            release.set()
            self.monitor.stop()
        self.assertFalse(self.monitor._thread.is_alive())

    def test_invalid_roi_and_missing_template(self):
        with self.assertRaises(ValueError):
            sm.ScreenCapture(self.screen, SimpleNamespace(monitor_index=1, roi=(60, 6, 80, 48)))
        capture = sm.ScreenCapture(self.screen, self.monitor.config)
        spec = self.monitor.config.templates[0]
        Path(spec.filename).unlink()
        with self.assertRaisesRegex(ValueError, "Missing template"):
            sm.TemplateMatcher(spec, capture.region)
