# clound-codex

Windows system tray scaffold for screen template matching (Python 3.13).

Install once in PowerShell:

```powershell
py -3.13 -m pip install mss numpy opencv-python pystray Pillow
```

Double-click `screen_matcher.pyw`. If Windows has associated `.pyw` with a different Python, run `pyw -3.13 .\screen_matcher.pyw` from the project folder. Look for **Screen Matcher** under the hidden tray icons if it is not immediately visible. Right-click it and choose **Exit** to close it.

## Add your monitoring logic

- The launcher opens only the tray. It does not start a worker, load templates, or capture the screen.
- `ScreenCapture.grab()` returns one grayscale frame from the selected monitor or ROI. Capture is never called during tray startup.
- When you are ready to enable monitoring, put `template_a.png` and `template_b.png` beside the scripts and explicitly call `monitor.start()` on the existing `monitor` instance in the launcher. The worker checks A first and checks B only if A passes on the same frame. The default cap is 10 FPS.
- Put your algorithm in `ScreenMonitor.on_b_detected(result_a, result_b)`. It runs on the worker once per frame in which both match. `result_b.desktop` is the top-left desktop coordinate of B. Keep the hook short or make it stop-aware so **Exit** can finish promptly.
- The default code does not save or upload screenshots.
