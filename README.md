# clound-codex

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**clound-codex** is a collection of free, open-source Python tools, utilities, and reusable components for developers. Each project is maintained in its own branch so it can be explored and used independently.

The tools are free to use, study, modify, and distribute for personal and commercial purposes under the MIT License.

Windows system tray screen monitor for Python 3.13, with a separate NG result extraction proof of concept.

For the HSV/OCR extractor, see [NG_RESULT_EXTRACTION.md](NG_RESULT_EXTRACTION.md).

## Install and run

```powershell
py -3.13 -m pip install mss numpy opencv-python pystray Pillow
```

1. Put `template_a.png` and `template_b.png` beside `screen_matcher.py`.
2. Double-click `screen_matcher.pyw` (or run `pyw -3.13 .\screen_matcher.pyw`). The tray icon may be under the hidden icons. The app does not capture the screen when it opens.
3. Right-click **Screen Matcher** and choose **Start monitoring**. Choose **Exit** to stop and close it.

## Monitoring cycle

The worker starts by looking only for A. After A matches, it remembers that result and looks only for B in later frames, even when A disappears. When B matches, it saves the full selected monitor from that frame, clears both results, and returns to waiting for A. An optional ROI only limits template matching, not the saved image.

Images are stored beside the program in `save_ng/YYYY/MM/DD/hhmmss.png` (local Windows time). If a filename already exists, the existing PNG is kept and the new image waits for the next available timestamp. The app does not upload images, and `save_ng/` is ignored by Git.

Edit `CONFIG` to change the monitor, ROI, thresholds, or FPS limit. Put custom logic in `ScreenMonitor.on_b_detected(result_a, result_b)`: it runs after a screenshot is successfully saved. Keep it short or cancellation-aware so Exit can finish promptly.

## Tests

```powershell
py -3.13 -m unittest discover -v
```

Automated tests use synthetic images and a fake tray/capture backend. Run a manual smoke test on Windows before using it in production.

## License

This project's source code is released under the [MIT License](LICENSE). You may use, modify, and redistribute it, including commercially, provided that the copyright and license notices are retained. The software is provided as-is, without warranty.

Third-party dependencies remain subject to their respective licenses.
